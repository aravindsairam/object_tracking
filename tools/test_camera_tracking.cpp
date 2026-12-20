// Unit test for camera-motion compensation in MotTracker and LockManager (no
// GPU/model/video — synthetic detections).
//
// Field failure this reproduces: a gimbal move slides the whole image (ramp 0 ->
// 8 px/frame over ~18 frames, hold ~40, at 1920x1080 / 60 fps). Targets are
// ~12 px, so an 8 px slide drops a box's IoU with its last position to ~0.2,
// under OC-SORT's 0.3 gate: nearly every track was lost and re-born, and the lock
// coasted on its stale image-space velocity until it drifted off and went LOST.
//
// Each scenario runs twice: WITHOUT the camera shift (the control — it must show
// the failure, proving the scenario reproduces the bug) and WITH it (it must not).
//
//   ./build/test_camera_tracking
#include "ot/config.hpp"
#include "ot/lock_manager.hpp"
#include "ot/mot_tracker.hpp"
#include "ot/types.hpp"

#include <opencv2/core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("  [%s] %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

constexpr int W = 1920, H = 1080;
constexpr int kFps = 60;

// Tracker settings of configs/rfdetr_medium_sahi_ocsort_u8.yaml (the A/B base).
ot::TrackerCfg field_tracker_cfg(const std::string& type) {
    ot::TrackerCfg c;
    c.type = type;
    c.track_thresh = 0.4f;
    c.min_conf = 0.1f;
    c.iou_threshold = 0.3f;
    c.asso_func = "iou";
    c.max_age = 30;
    c.delta_t = 3;
    c.inertia = 0.2f;
    c.use_byte = true;
    c.q_xy_scaling = 0.01f;
    c.q_s_scaling = 0.0001f;
    return c;
}

// Per-frame camera shift magnitude: piecewise-linear holds and ramps.
struct Profile {
    std::vector<float> mag;
    void hold(float v, int n) { for (int i = 0; i < n; ++i) mag.push_back(v); }
    void ramp(float a, float b, int n) {
        for (int i = 1; i <= n; ++i) mag.push_back(a + (b - a) * static_cast<float>(i) / n);
    }
    float total() const { float s = 0; for (float m : mag) s += m; return s; }
};

// ---------------------------------------------------------------------------
// Tracker scenario
// ---------------------------------------------------------------------------

struct WorldObject {
    cv::Point2f p0;            // world top-left at frame 0
    cv::Point2f v;             // own motion, px/frame
    bool moving = false;
};

// Field-like pan: still, ramp to 8 px/frame, hold, ramp down (the measured gimbal
// move); then a long steady pan so the cumulative offset exceeds 3000 px — the
// stabilised coordinates fed to the tracker go thousands of px outside the
// image (negative here, since the scene moves right/down).
constexpr int kMoveBegin = 30, kMoveEnd = 30 + 18 + 40 + 18;
const cv::Point2f kPanDir(0.8f, 0.6f);

Profile tracker_profile() {
    Profile p;
    p.hold(0, kMoveBegin);
    p.ramp(0, 8, 18);
    p.hold(8, 40);
    p.ramp(8, 0, 18);
    p.hold(0, 10);
    p.ramp(0, 8, 18);
    while (p.total() < 3400.0f) p.mag.push_back(8);
    p.ramp(8, 0, 18);
    p.hold(0, 10);
    return p;
}

// Static objects on a jittered 300 px grid covering every part of the world the
// pan brings into view (~20 visible at a time), plus two moving at 1-2 px/frame
// along paths that stay clear of the static ones (no crossings = no legitimate
// ambiguity, so any id change is the camera's fault).
std::vector<WorldObject> make_world() {
    std::vector<WorldObject> w;
    cv::RNG rng(12345);
    for (int gy = -2700; gy < H; gy += 300)
        for (int gx = -3600; gx < W; gx += 300) {
            WorldObject o;
            o.p0 = {gx + 100.0f + rng.uniform(-60.0f, 60.0f), gy + 100.0f + rng.uniform(-60.0f, 60.0f)};
            w.push_back(o);
        }
    w.push_back({{600.0f, 545.0f}, {1.5f, 0.0f}, true});     // between grid rows
    w.push_back({{1145.0f, 200.0f}, {0.0f, 1.2f}, true});    // between grid columns
    return w;
}

struct FrameLog {
    std::map<int, int> obj_of_track;   // track id -> object index it matched (this frame)
    int unmatched_tracks = 0;          // returned boxes matching no fed detection within 2 px
    float max_dev = 0;                 // largest corner offset of a matched box from its detection
};

struct TrackerRun {
    std::vector<FrameLog> frames;
    std::vector<std::vector<int>> visible;           // per object: frames it was detected in
    std::vector<std::map<int, int>> id_at;           // per object: frame -> reported track id
    std::vector<std::map<int, ot::BBox>> boxes;      // per frame: track id -> reported box
};

// Optional run settings for the far-offset / dropout / identity tests.
struct RunOpts {
    // Prime the tracker with one empty frame carrying this camera shift: with no
    // track yet it jumps the cumulative offset (and so the stabilised coordinates)
    // straight to a far value. Unset: no priming frame (the original scenario).
    bool        prime = false;
    cv::Point2f start{0, 0};
    // Objects that go undetected for frames [drop_from, drop_to).
    std::set<int> drop_objs;
    int         drop_from = 0, drop_to = 0;
    // Pass an explicit {0,0} shift instead of omitting the argument.
    bool        explicit_zero = false;
};

TrackerRun run_tracker(const std::string& type, bool pass_shift, const RunOpts& opt = {}) {
    const Profile prof = tracker_profile();
    const std::vector<WorldObject> world = make_world();
    // The control is today's app with the feature off: no shift passed.
    ot::MotTracker tracker(field_tracker_cfg(type), kFps, nullptr);
    const cv::Mat img(H, W, CV_8UC3, cv::Scalar::all(0));
    cv::RNG rng(777);
    if (opt.prime) (void)tracker.update(img, {}, opt.start);

    TrackerRun run;
    run.visible.resize(world.size());
    run.id_at.resize(world.size());
    cv::Point2f offset(0, 0);
    const int n = static_cast<int>(prof.mag.size());
    for (int f = 0; f < n; ++f) {
        const cv::Point2f shift = kPanDir * prof.mag[f];
        if (f > 0) offset += shift;
        std::vector<ot::Detection> dets;
        std::vector<int> det_obj;
        for (size_t i = 0; i < world.size(); ++i) {
            const WorldObject& o = world[i];
            ot::Detection d;
            d.box = {o.p0.x + o.v.x * f + offset.x + rng.uniform(-0.5f, 0.5f),
                     o.p0.y + o.v.y * f + offset.y + rng.uniform(-0.5f, 0.5f), 12.0f, 12.0f};
            if (d.box.x < 0 || d.box.y < 0 || d.box.x + d.box.w > W || d.box.y + d.box.h > H) continue;
            if (f >= opt.drop_from && f < opt.drop_to && opt.drop_objs.count(static_cast<int>(i))) continue;
            d.score = 0.6f;
            d.class_id = 3;
            dets.push_back(d);
            det_obj.push_back(static_cast<int>(i));
            run.visible[i].push_back(f);
        }
        // The estimate is not exact: +-0.2 px error, as measured for the estimator.
        const cv::Point2f est = f == 0 ? cv::Point2f(0, 0)
                                       : shift + cv::Point2f(rng.uniform(-0.2f, 0.2f), rng.uniform(-0.2f, 0.2f));
        const std::vector<ot::Track> tracks =
            pass_shift          ? tracker.update(img, dets, est)
            : opt.explicit_zero ? tracker.update(img, dets, cv::Point2f(0, 0))
                                : tracker.update(img, dets);

        FrameLog log;
        std::map<int, ot::BBox> boxes;
        for (const ot::Track& t : tracks) boxes[t.id] = t.box;
        run.boxes.push_back(std::move(boxes));
        for (const ot::Track& t : tracks) {
            int obj = -1;
            for (size_t j = 0; j < dets.size(); ++j) {
                const ot::BBox& b = dets[j].box;
                if (std::abs(t.box.x - b.x) <= 2 && std::abs(t.box.y - b.y) <= 2 &&
                    std::abs(t.box.x + t.box.w - b.x - b.w) <= 2 &&
                    std::abs(t.box.y + t.box.h - b.y - b.h) <= 2) {
                    obj = det_obj[j];
                    log.max_dev = std::max({log.max_dev, std::abs(t.box.x - b.x), std::abs(t.box.y - b.y),
                                            std::abs(t.box.x + t.box.w - b.x - b.w),
                                            std::abs(t.box.y + t.box.h - b.y - b.h)});
                    break;
                }
            }
            if (obj < 0) { ++log.unmatched_tracks; continue; }
            log.obj_of_track[t.id] = obj;
            run.id_at[static_cast<size_t>(obj)][f] = t.id;
        }
        run.frames.push_back(log);
    }
    return run;
}

// An object is "held" over [from, to] if it is reported every frame there with
// one single track id.
bool held(const TrackerRun& run, size_t obj, int from, int to, int* n_ids = nullptr) {
    std::set<int> ids;
    bool every = true;
    for (int f = from; f <= to; ++f) {
        auto it = run.id_at[obj].find(f);
        if (it == run.id_at[obj].end()) every = false;
        else ids.insert(it->second);
    }
    if (n_ids) *n_ids = static_cast<int>(ids.size());
    return every && ids.size() == 1;
}

void test_tracker_control_reproduces() {
    std::printf("test (CONTROL): without the camera shift, ocsort loses the ids during the move\n");
    const TrackerRun run = run_tracker("ocsort", /*pass_shift=*/false);
    int objects = 0, broken = 0;
    std::set<int> ids_in_move;
    for (size_t i = 0; i < run.visible.size(); ++i) {
        const auto& v = run.visible[i];
        // Visible from the start through the end of the move (contiguous span).
        if (v.empty() || v.front() > 5 || v.back() < kMoveEnd) continue;
        ++objects;
        if (!held(run, i, kMoveBegin, kMoveEnd)) ++broken;
        for (int f = kMoveBegin; f <= kMoveEnd; ++f) {
            auto it = run.id_at[i].find(f);
            if (it != run.id_at[i].end()) ids_in_move.insert(it->second);
        }
    }
    std::printf("    %d objects visible through the move; %d lost or changed id; %zu distinct ids among them\n",
                objects, broken, ids_in_move.size());
    check(objects >= 15, "scenario has >= 15 objects visible through the move");
    check(broken * 2 >= objects, "control: at least half of them lose or change id (bug reproduced)");
}

// Identity / box-quality summary of one run.
struct Judgement {
    int unmatched = 0;      // returned boxes matching no fed detection within 2 px
    float max_dev = 0;      // largest corner offset of a matched box from its detection
    int objects = 0, broken = 0, late = 0, shared = 0, moving_ok = 0;
};

Judgement judge(const TrackerRun& run, bool verbose) {
    Judgement j;
    for (const auto& fl : run.frames) {
        j.unmatched += fl.unmatched_tracks;
        j.max_dev = std::max(j.max_dev, fl.max_dev);
    }
    std::map<int, std::set<int>> objs_of_id;
    for (size_t i = 0; i < run.visible.size(); ++i) {
        const auto& v = run.visible[i];
        if (v.size() < 10) continue;                 // clipped corner pass, too short to judge
        ++j.objects;
        const int first = v.front(), last = v.back();
        if (last - first + 1 != static_cast<int>(v.size())) { ++j.broken; continue; }   // not contiguous
        const auto& ids = run.id_at[i];
        if (ids.empty()) { ++j.broken; continue; }
        const int confirmed = ids.begin()->first;
        if (confirmed > first + 3) ++j.late;
        int n_ids = 0;
        const bool ok = held(run, i, confirmed, last, &n_ids);
        if (!ok) {
            ++j.broken;
            if (verbose && j.broken <= 5)
                std::printf("    object %zu: visible %d..%d confirmed %d, %d ids, %zu/%d frames reported\n",
                            i, first, last, confirmed, n_ids, ids.size(), last - confirmed + 1);
        }
        if (ok && i + 2 >= run.visible.size()) ++j.moving_ok;
        for (const auto& [f, id] : ids) objs_of_id[id].insert(static_cast<int>(i));
    }
    for (const auto& [id, objs] : objs_of_id) j.shared += objs.size() > 1 ? 1 : 0;
    return j;
}

void test_tracker_with_shift(const std::string& type) {
    std::printf("test: %s WITH the camera shift keeps one id per object through a %.0f px pan\n",
                type.c_str(), tracker_profile().total());
    const TrackerRun run = run_tracker(type, /*pass_shift=*/true);
    const Judgement j = judge(run, /*verbose=*/true);

    std::printf("    returned boxes not matching a fed detection within 2 px: %d; largest offset %.3f px\n",
                j.unmatched, j.max_dev);
    check(j.unmatched == 0, "every returned box is in image coordinates (matches its detection within 2 px)");
    // OC-SORT reports a matched track at its detection (last observation), as it
    // does in image coordinates — also where the stabilised coordinates are
    // negative (its "no observation" placeholder is a negative box).
    if (type == "ocsort")
        check(j.max_dev < 0.1f, "ocsort reports each track at its detection (< 0.1 px), as without compensation");

    std::printf("    %d objects judged; %d broken; %d confirmed late; %d ids shared by objects\n",
                j.objects, j.broken, j.late, j.shared);
    check(j.objects >= 80, "scenario covers >= 80 objects entering/leaving during the pan");
    check(j.broken == 0, "every object keeps exactly one id, reported every frame from confirmation until it leaves");
    check(j.late == 0, "every object is confirmed within 3 frames of appearing");
    check(j.shared == 0, "no track id is shared by two objects");
    check(j.moving_ok == 2, "both independently moving objects are held");
}

// Compares two runs frame by frame. Track ids come from a process-wide counter
// in motcpp, so two runs can only agree up to a constant id offset; returns
// false if the id sets differ beyond that. *max_diff: largest box coordinate
// difference between the same track in the two runs.
bool same_tracks(const TrackerRun& a, const TrackerRun& b, float* max_diff) {
    *max_diff = 0;
    if (a.boxes.size() != b.boxes.size()) return false;
    bool have_delta = false;
    int delta = 0;
    for (size_t f = 0; f < a.boxes.size(); ++f) {
        if (a.boxes[f].size() != b.boxes[f].size()) return false;
        auto ib = b.boxes[f].begin();
        for (const auto& [id, ba] : a.boxes[f]) {
            const ot::BBox& bb = ib->second;
            if (!have_delta) { delta = ib->first - id; have_delta = true; }
            if (ib->first - id != delta) return false;
            *max_diff = std::max({*max_diff, std::abs(ba.x - bb.x), std::abs(ba.y - bb.y),
                                  std::abs(ba.x + ba.w - bb.x - bb.w), std::abs(ba.y + ba.h - bb.y - bb.h)});
            ++ib;
        }
    }
    return true;
}

// Stabilised coordinates far from 0, both signs: a positive offset makes them
// strongly negative (where OC-SORT's sign-based placeholder test used to mistake
// real boxes for "no observation"), a large one costs float32 precision.
void test_far_offsets(const std::string& type) {
    std::printf("test: %s at far cumulative offsets (stabilised coordinates far from 0, both signs)\n",
                type.c_str());
    struct Case { cv::Point2f start; float tol; };
    const Case cases[] = {{{0, 0}, 0.1f},
                          {{300000, 300000}, 0.25f},
                          {{-300000, -300000}, 0.25f},
                          {{1000000, -1000000}, 0.5f}};
    TrackerRun ref;
    for (const Case& c : cases) {
        RunOpts o;
        o.prime = true;
        o.start = c.start;
        const TrackerRun run = run_tracker(type, /*pass_shift=*/true, o);
        const Judgement j = judge(run, /*verbose=*/true);
        const bool is_ref = c.start.x == 0 && c.start.y == 0;
        if (is_ref) ref = run;
        float diff = 0;
        const bool same = is_ref || same_tracks(ref, run, &diff);
        std::printf("    start (%+.0f, %+.0f): %d objects, %d broken, %d late, %d shared, %d unmatched; "
                    "largest box-to-detection %.4f px; vs offset 0: %s, largest box difference %.4f px\n",
                    c.start.x, c.start.y, j.objects, j.broken, j.late, j.shared, j.unmatched, j.max_dev,
                    same ? "same tracks" : "DIFFERENT tracks", diff);
        char what[200];
        std::snprintf(what, sizeof what, "start (%+.0f, %+.0f): 0 broken ids, 0 late confirmations, 0 shared ids",
                      c.start.x, c.start.y);
        check(j.objects >= 80 && j.broken == 0 && j.late == 0 && j.shared == 0 && j.unmatched == 0, what);
        if (type == "ocsort") {
            std::snprintf(what, sizeof what, "start (%+.0f, %+.0f): each track reported at its detection (< %.2f px)",
                          c.start.x, c.start.y, c.tol);
            check(j.max_dev < c.tol, what);
        } else if (!is_ref) {
            // ByteTrack reports its Kalman state, not the detection (~0.4 px off
            // even at offset 0), so its precision is judged against the offset-0 run.
            std::snprintf(what, sizeof what,
                          "start (%+.0f, %+.0f): same tracks as at offset 0, boxes within %.2f px of them",
                          c.start.x, c.start.y, c.tol);
            check(same && diff < c.tol, what);
        }
    }
}

// Objects undetected for 10 frames in the middle of the 8 px/frame hold, with
// stabilised coordinates strongly negative: each must resume its own id.
void test_dropout_far() {
    std::printf("test: ocsort objects missed for 10 frames during the 8 px/frame hold resume their id "
                "(stabilised coordinates negative)\n");
    constexpr int kHoldBegin = kMoveBegin + 18;          // 8 px/frame from here for 40 frames
    constexpr int kFrom = kHoldBegin + 12, kTo = kFrom + 10;
    RunOpts o;
    o.prime = true;
    o.start = {300000, 300000};
    // Pick objects detected throughout [kFrom - 5, kTo + 10] in an undisturbed run.
    const TrackerRun base = run_tracker("ocsort", /*pass_shift=*/true, o);
    for (size_t i = 0; i < base.visible.size() && o.drop_objs.size() < 8; ++i) {
        const auto& v = base.visible[i];
        if (!v.empty() && v.front() <= kFrom - 5 && v.back() >= kTo + 10 &&
            v.back() - v.front() + 1 == static_cast<int>(v.size()))
            o.drop_objs.insert(static_cast<int>(i));
    }
    // Include the two independently moving objects if they qualify.
    for (size_t i = base.visible.size() - 2; i < base.visible.size(); ++i) {
        const auto& v = base.visible[i];
        if (!v.empty() && v.front() <= kFrom - 5 && v.back() >= kTo + 10) o.drop_objs.insert(static_cast<int>(i));
    }
    o.drop_from = kFrom;
    o.drop_to = kTo;
    const TrackerRun run = run_tracker("ocsort", /*pass_shift=*/true, o);

    int resumed = 0, first_back_max = 0;
    std::set<int> ids_before;
    for (int obj : o.drop_objs) {
        const auto& ids = run.id_at[static_cast<size_t>(obj)];
        const auto before = ids.find(kFrom - 1);
        const auto after = ids.lower_bound(kTo);
        if (before == ids.end() || after == ids.end()) {
            std::printf("    object %d: %s\n", obj, before == ids.end() ? "not reported before the gap"
                                                                         : "never reported after the gap");
            continue;
        }
        ids_before.insert(before->second);
        const int back = after->first - kTo;            // frames after the first re-detection
        first_back_max = std::max(first_back_max, back);
        bool held_after = true;                         // same id every frame for 10 frames after
        for (int f = after->first; f < after->first + 10; ++f) {
            auto it = ids.find(f);
            if (it == ids.end() || it->second != before->second) held_after = false;
        }
        if (after->second == before->second && back <= 1 && held_after) ++resumed;
        else
            std::printf("    object %d: id %d before, id %d %d frame(s) after re-detection, held after: %s\n",
                        obj, before->second, after->second, back, held_after ? "yes" : "no");
    }
    const Judgement j = judge(run, /*verbose=*/false);
    std::printf("    %zu objects dropped (incl. moving: %s); %d resumed their id; reported again at most %d frame(s) "
                "after the first re-detection; largest box-to-detection %.4f px; %d unmatched boxes\n",
                o.drop_objs.size(),
                o.drop_objs.count(static_cast<int>(base.visible.size() - 1)) ? "yes" : "no", resumed,
                first_back_max, j.max_dev, j.unmatched);
    check(o.drop_objs.size() >= 5, "scenario drops >= 5 objects");
    // min_hits = 2: a track back from a gap is reported from its 2nd matched frame.
    check(resumed == static_cast<int>(o.drop_objs.size()),
          "each resumes its own id when reported again (<= 1 frame after re-detection; ocsort min_hits = 2) "
          "and holds it, within 2 px of its detection");
    check(j.unmatched == 0 && j.max_dev < 0.25f, "every returned box within 0.25 px of its detection");
}

// Compensation off is unchanged: omitting the shift and passing an explicit
// {0,0} every frame give identical tracks.
void test_zero_shift_identity(const std::string& type) {
    std::printf("test: %s with no shift and with an explicit zero shift gives identical tracks\n", type.c_str());
    const TrackerRun a = run_tracker(type, /*pass_shift=*/false);
    RunOpts o;
    o.explicit_zero = true;
    const TrackerRun b = run_tracker(type, /*pass_shift=*/false, o);
    float diff = 0;
    const bool same = same_tracks(a, b, &diff);
    size_t n = 0;
    for (const auto& m : a.boxes) n += m.size();
    std::printf("    %zu track boxes compared: %s, largest difference %g px\n", n,
                same ? "same ids (up to the global id counter)" : "DIFFERENT ids", diff);
    check(n > 0 && same && diff == 0.0f, "ids and boxes exactly equal on every frame");
}

// ---------------------------------------------------------------------------
// Lock scenario
// ---------------------------------------------------------------------------

struct LockRun {
    float max_vel_err = 0;        // |velocity - own (60,0) px/s| during the camera move
    float drop_max_err = 0;       // max |coasting box centre - true centre| during the drop
    float drop_final_err = 0;     // ... after the last drop frame
    bool  coasting_throughout = true;
};

LockRun run_lock(bool pass_shift) {
    constexpr int kSettle = 20, kRamp = 18, kHold = 40, kDrop = 20;
    Profile p;
    p.hold(0, kSettle);
    p.ramp(0, 8, kRamp);
    p.hold(8, kHold);
    p.ramp(8, 0, kDrop);           // the gimbal slows to a stop while the track is gone
    const int drop_begin = kSettle + kRamp + kHold;

    ot::LockManager lock(kFps, 60, 0.75f, nullptr);
    const cv::Mat img(H, W, CV_8UC3, cv::Scalar::all(0));
    const cv::Point2f p0(300, 500), own(1, 0);    // object top-left at frame 0, own motion px/frame
    cv::Point2f offset(0, 0);
    LockRun r;
    for (int f = 0; f < static_cast<int>(p.mag.size()); ++f) {
        const cv::Point2f shift(p.mag[f], 0);
        if (f > 0) offset += shift;
        ot::Track t;
        t.id = 5;
        t.class_id = 3;
        t.score = 0.6f;
        t.box = {p0.x + own.x * f + offset.x, p0.y + own.y * f + offset.y, 17, 17};
        std::vector<ot::Track> tracks;
        if (f < drop_begin) tracks.push_back(t);
        if (f == 0) lock.select(t.box.center(), img, tracks);
        const cv::Point2f s = f == 0 ? cv::Point2f(0, 0) : shift;
        const ot::TargetState st = pass_shift ? lock.update(img, tracks, s) : lock.update(img, tracks);
        if (f >= kSettle && f < drop_begin) {
            const float e = std::hypot(st.velocity_px_s.x - own.x * kFps, st.velocity_px_s.y - own.y * kFps);
            r.max_vel_err = std::max(r.max_vel_err, e);
        }
        if (f >= drop_begin) {
            const cv::Point2f c = t.box.center();
            const float e = std::hypot(st.center_px.x - c.x, st.center_px.y - c.y);
            r.drop_max_err = std::max(r.drop_max_err, e);
            r.drop_final_err = e;
            if (st.state != ot::LockState::Coasting) r.coasting_throughout = false;
        }
    }
    return r;
}

void test_lock() {
    std::printf("test: lock velocity and coasting through an 8 px/frame camera move\n");
    const LockRun ctl = run_lock(/*pass_shift=*/false);
    const LockRun cmc = run_lock(/*pass_shift=*/true);
    std::printf("    without shift: max velocity error %.1f px/s, coast error max %.1f / final %.1f px\n",
                ctl.max_vel_err, ctl.drop_max_err, ctl.drop_final_err);
    std::printf("    with shift:    max velocity error %.1f px/s, coast error max %.1f / final %.1f px\n",
                cmc.max_vel_err, cmc.drop_max_err, cmc.drop_final_err);
    check(ctl.max_vel_err > 100.0f, "control: without the shift the velocity spikes with the camera");
    check(ctl.drop_final_err > 50.0f, "control: without the shift the coasting box is > 50 px off after 20 frames");
    check(cmc.max_vel_err < 2.0f, "with the shift the velocity stays at the object's own 60 px/s (+-2)");
    check(cmc.drop_max_err < 3.0f, "with the shift the coasting box stays within 3 px of the object");
    check(cmc.coasting_throughout, "lock coasts (not LOST) through the 20-frame drop");
}

}  // namespace

int main() {
    test_tracker_control_reproduces();
    test_tracker_with_shift("ocsort");
    test_tracker_with_shift("bytetrack");
    test_far_offsets("ocsort");
    test_far_offsets("bytetrack");
    test_dropout_far();
    test_zero_shift_identity("ocsort");
    test_zero_shift_identity("bytetrack");
    test_lock();
    std::printf("%s (%d failure%s)\n", failures == 0 ? "ALL PASS" : "FAILED", failures,
                failures == 1 ? "" : "s");
    return failures == 0 ? 0 : 1;
}
