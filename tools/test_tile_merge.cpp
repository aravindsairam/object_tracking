// Unit test for the SAHI cross-tile merge in TiledDetector (no GPU/model/video).
//
// A fake base Detector returns scripted, tile-LOCAL detections per image index
// (tile order = rows top to bottom, columns left to right, full frame last), so the
// two merge modes can be compared on hand-built seam cases:
//   ios  (default) — greedy intersection-over-smaller over every pair, by score.
//   seam           — IoU within one tile; IOS only for seam-cut (edge) fragments;
//                    complete boxes before edge boxes, ranked by score * centrality.
//
// Geometry: a 1000x576 frame, tile 576, overlap 0.2 -> step lround(460.8) = 461,
// origins {0} then the flush tile 1000-576 = 424 -> tiles x0 = 0 and x0 = 424, one
// row. Overlap strip: frame x in [424, 576]. Interior sides: tile 0's right side,
// tile 1's left side. All other sides are the frame border. nms_iou = 0.5.
//
//   ./build/test_tile_merge
#include "tiled_detector.hpp"

#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("  [%s] %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

constexpr float kThresh = 0.5f;

ot::Detection det(float x, float y, float w, float h, float score, int cls = 1) {
    ot::Detection d;
    d.box = {x, y, w, h};
    d.score = score;
    d.class_id = cls;
    return d;
}

// Returns scripted[i] for image i; records what it was handed.
class FakeDetector : public ot::Detector {
public:
    explicit FakeDetector(std::vector<std::vector<ot::Detection>> s) : scripted_(std::move(s)) {}
    std::vector<ot::Detection> detect(const cv::Mat&) override { return {}; }
    std::vector<std::vector<ot::Detection>> detect_batch(const std::vector<cv::Mat>& imgs) override {
        seen = imgs;
        std::vector<std::vector<ot::Detection>> out(imgs.size());
        for (size_t i = 0; i < imgs.size() && i < scripted_.size(); ++i) out[i] = scripted_[i];
        return out;
    }
    std::vector<cv::Mat> seen;

private:
    std::vector<std::vector<ot::Detection>> scripted_;
};

// Frame whose pixel value encodes the column (x / 4), so a tile's first pixel
// tells which x0 it was cut at.
cv::Mat make_frame(int w, int h) {
    cv::Mat f(h, w, CV_8UC1);
    for (int x = 0; x < w; ++x) f.col(x).setTo(x / 4);
    return f;
}

std::vector<ot::Detection> run(const std::string& merge,
                               std::vector<std::vector<ot::Detection>> scripted,
                               int w = 1000, int h = 576, bool full_frame = false,
                               std::vector<cv::Mat>* seen = nullptr) {
    ot::TilingCfg cfg;
    cfg.enabled = true;
    cfg.tile = 576;
    cfg.overlap = 0.2f;
    cfg.full_frame = full_frame;
    cfg.merge = merge;
    auto fake = std::make_unique<FakeDetector>(std::move(scripted));
    FakeDetector* raw = fake.get();
    ot::TiledDetector td(std::move(fake), cfg, kThresh);
    auto out = td.detect(make_frame(w, h));
    if (seen) *seen = raw->seen;
    return out;
}

bool near(float a, float b) { return std::abs(a - b) < 1e-3f; }

void test_tile_order() {
    std::printf("test: tile order is rows then columns, full frame last\n");
    std::vector<cv::Mat> seen;
    run("ios", {}, 1000, 576, true, &seen);
    check(seen.size() == 3, "1000x576 with full_frame -> 2 tiles + 1 full frame");
    if (seen.size() != 3) return;
    check(seen[0].cols == 576 && seen[0].at<uchar>(0, 0) == 0, "image 0 = tile at x0 = 0");
    check(seen[1].cols == 576 && seen[1].at<uchar>(0, 0) == 424 / 4, "image 1 = tile at x0 = 424");
    check(seen[2].cols == 1000 && seen[2].rows == 576, "image 2 = the full frame");
}

// 1. Single 576x576 tile. A (200,200,40,100) s0.9, B (216,200,40,100) s0.4.
//    inter = 24*100 = 2400; IOS = 2400/4000 = 0.60 > 0.5; IoU = 2400/5600 = 0.43.
//    ios merges them; seam (same source -> IoU only) keeps both crossing objects.
void test_crossing_single_tile() {
    std::printf("test: crossing objects in one tile\n");
    const std::vector<std::vector<ot::Detection>> s = {
        {det(200, 200, 40, 100, 0.9f), det(216, 200, 40, 100, 0.4f)}};
    check(run("ios", s, 576, 576).size() == 1, "ios: IOS 0.60 merges them -> 1 box");
    check(run("seam", s, 576, 576).size() == 2, "seam: same tile, IoU 0.43 -> 2 boxes");
}

// 2. Object at frame x [540, 620], y [200, 260] (80x60).
//    tile 0: fragment local (540,200,36,60), right side 576 >= 570 and 576 < 1000
//            -> edge; s0.9.
//    tile 1: whole object local (116,200,80,60), not near any side; s0.5.
//    inter = 36*60 = 2160. IOS = 2160/2160 = 1.0; IoU = 2160/4800 = 0.45.
//    ios: fragment ranks first and deletes the whole box (IOS 1.0).
//    seam: whole box (non-edge) goes first; fragment IOS 1.0 > 0.5 -> dropped.
void test_fragment_loses() {
    std::printf("test: higher-scoring seam fragment vs complete view\n");
    const std::vector<std::vector<ot::Detection>> s = {
        {det(540, 200, 36, 60, 0.9f)}, {det(116, 200, 80, 60, 0.5f)}};
    const auto a = run("ios", s);
    check(a.size() == 1 && near(a[0].box.w, 36), "ios: 1 box, the 36 px fragment");
    const auto b = run("seam", s);
    check(b.size() == 1 && near(b[0].box.x, 540) && near(b[0].box.w, 80),
          "seam: 1 box, the whole 80 px object at x 540");
}

// 3. Two complete views in the strip, neither near an interior side.
//    tile 0: local (530,250,30,40) s0.62 -> centre (545,270), dx 257 dy -18, d 0.892
//            -> c 0.297, rank 0.62*(0.5+0.148) = 0.402.
//    tile 1: local (106,254,30,40) s0.60 -> centre (121,274), dx -167 dy -14, d 0.580
//            -> c 0.805, rank 0.60*(0.5+0.403) = 0.542.
//    frame boxes (530,250) / (530,254): inter 30*36 = 1080, IoU 1080/1320 = 0.82.
//    ios keeps the higher score (y 250); seam keeps the more central view (y 254).
void test_two_complete_views() {
    std::printf("test: two complete views in the overlap strip\n");
    const std::vector<std::vector<ot::Detection>> s = {
        {det(530, 250, 30, 40, 0.62f)}, {det(106, 254, 30, 40, 0.60f)}};
    const auto a = run("ios", s);
    check(a.size() == 1 && near(a[0].box.y, 250), "ios: 1 box, the higher-scoring y 250 view");
    const auto b = run("seam", s);
    check(b.size() == 1 && near(b[0].box.y, 254), "seam: 1 box, the more central y 254 view");
}

// 4. Lone fragment at tile 0's interior side (550+26 = 576), nothing covering it.
void test_lone_fragment_survives() {
    std::printf("test: lone interior-edge fragment survives\n");
    const std::vector<std::vector<ot::Detection>> s = {{det(550, 100, 26, 30, 0.7f)}};
    check(run("seam", s).size() == 1, "seam: 1 box");
    check(run("ios", s).size() == 1, "ios: 1 box");
}

// 5. Different classes are different objects unless the boxes say otherwise.
//    a) Case 2 geometry, but the fragment is class 1 and the whole box class 3:
//       the fragment is 36x60 = 2160 against 80x60 = 4800, ratio 0.45 < 0.5, so
//       it is too small to be "the same thing cut by the seam" -> both stay.
//    b) Case 1 geometry (IoU 0.43 < 0.7) with two classes -> both stay.
void test_classes_independent() {
    std::printf("test: different classes with ordinary overlap stay separate\n");
    const std::vector<std::vector<ot::Detection>> s = {
        {det(540, 200, 36, 60, 0.9f, 1)}, {det(116, 200, 80, 60, 0.5f, 3)}};
    check(run("seam", s).size() == 2, "seam: small other-class box at a seam -> 2 boxes");
    const std::vector<std::vector<ot::Detection>> cross = {
        {det(200, 200, 40, 100, 0.9f, 1), det(216, 200, 40, 100, 0.4f, 3)}};
    check(run("seam", cross, 576, 576).size() == 2, "seam: IoU 0.43, different classes -> 2 boxes");
}

// 5b. One object reported under two classes (numbers from a field trace: a van
//     seen as car = 3 and truck = 8 at once). The tracker ignores class, so each
//     surviving duplicate becomes its own track on the same object.
//     a) same tile, identical boxes: IoU 1.0 > 0.7 -> one box, the higher score.
//     b) two tiles, near-identical boxes in the overlap strip:
//        tile 0 (460,200,30,36) c8 s0.83; tile 1 local (36,200,31,37) c3 s0.63
//        -> frame (460,200,31,37). IoU = 1080/1147 = 0.94 -> one box. Ranks:
//        tile 0 centre x 475, d 0.65 -> c 0.71, 0.83*0.855 = 0.71;
//        tile 1 centre x 51.5, d 0.82 -> c 0.42, 0.63*0.71 = 0.45 -> class 8 stays.
//     c) seam fragment of another class: tile 0 (493,200,83,73) c8 s0.86, right
//        side 576 = interior edge; tile 1 local (70,202,118,72) c3 s0.79 -> frame
//        (494,202,118,72), not edge. inter 82*70 = 5740; IoU 5740/8815 = 0.65;
//        inside the fragment 5740/6059 = 0.95 > 0.8; size ratio 6059/8496 = 0.71
//        >= 0.5 -> the fragment goes, the whole class-3 box stays.
void test_cross_class_duplicates() {
    std::printf("test: one object under two classes is merged\n");
    const std::vector<std::vector<ot::Detection>> same = {
        {det(200, 200, 114, 73, 0.62f, 3), det(200, 200, 114, 73, 0.31f, 8)}};
    auto o = run("seam", same, 576, 576);
    check(o.size() == 1 && o[0].class_id == 3, "seam: identical boxes, two classes -> 1 box, higher score");
    check(run("ios", same, 576, 576).size() == 2, "ios: unchanged, class-aware -> 2 boxes");

    const std::vector<std::vector<ot::Detection>> strip = {
        {det(460, 200, 30, 36, 0.83f, 8)}, {det(36, 200, 31, 37, 0.63f, 3)}};
    o = run("seam", strip);
    check(o.size() == 1 && o[0].class_id == 8, "seam: near-identical boxes from two tiles -> 1 box");

    const std::vector<std::vector<ot::Detection>> frag = {
        {det(493, 200, 83, 73, 0.86f, 8)}, {det(70, 202, 118, 72, 0.79f, 3)}};
    o = run("seam", frag);
    check(o.size() == 1 && o[0].class_id == 3 && near(o[0].box.w, 118),
          "seam: other-class seam fragment -> 1 box, the whole one");
}

// 6. Object 600 px wide at frame x [200, 800], wider than the 152 px strip.
//    tile 0: local (200,100,376,50) -> right side 576, edge.
//    tile 1: local (0,100,376,50)   -> left side 0, edge.
//    frame boxes [200,576] / [424,800]: inter 152*50 = 7600, each area 18800.
//    IOS 0.40, IoU 7600/30000 = 0.25 -> neither test fires; both survive.
//    (Known limitation of tile-only SAHI; the full-frame pass covers this.)
void test_large_object_fragments() {
    std::printf("test: two fragments of an object larger than the overlap\n");
    const std::vector<std::vector<ot::Detection>> s = {
        {det(200, 100, 376, 50, 0.8f)}, {det(0, 100, 376, 50, 0.7f)}};
    check(run("ios", s).size() == 2, "ios: IOS 0.40 -> 2 boxes");
    check(run("seam", s).size() == 2, "seam: IOS 0.40, IoU 0.25 -> 2 boxes");
}

// 7. Tile 0, same source. A (0,250,40,40) s0.9 touches the LEFT FRAME border
//    (x0 = 0, so not an interior side); B (8,250,40,40) s0.5, x 8 > 6.
//    IoU = 32*40 / (3200-1280) = 0.67 > 0.5 -> one of them goes.
//    A: centre (20,270), d 0.931 -> c 0.238, rank 0.9*(0.5+0.119) = 0.557.
//    B: centre (28,270), d 0.903 -> c 0.280, rank 0.5*(0.5+0.140) = 0.320.
//    Correct: A is non-edge and ranks first -> A (x 0) kept. Were A wrongly treated
//    as edge it would be sorted after B, and B (x 8) would survive instead.
void test_frame_border_not_edge() {
    std::printf("test: frame-border box is not a seam fragment\n");
    const std::vector<std::vector<ot::Detection>> s = {
        {det(0, 250, 40, 40, 0.9f), det(8, 250, 40, 40, 0.5f)}};
    const auto b = run("seam", s);
    check(b.size() == 1 && near(b[0].box.x, 0), "seam: 1 box, the frame-border box at x 0");
}

// 8. full_frame. Object at frame x [300, 700], y [100, 400] (400x300).
//    tile 0: local (300,100,276,300) edge, s0.9.  tile 1: local (0,100,276,300) edge, s0.85.
//    full frame: (300,100,400,300) s0.6, never edge, longer side 400 > 160 -> c 1,
//    rank 0.6.
//    seam: full box first; each fragment IoU 82800/120000 = 0.69 -> dropped.
//    ios: tile-0 fragment (0.9) first; tile-1 fragment IOS 45600/82800 = 0.55 and
//    full box IOS 82800/82800 = 1.0 -> both dropped; the 276 px fragment survives.
void test_full_frame_beats_fragment() {
    std::printf("test: full-frame whole box vs higher-scoring tile fragments\n");
    const std::vector<std::vector<ot::Detection>> s = {
        {det(300, 100, 276, 300, 0.9f)}, {det(0, 100, 276, 300, 0.85f)},
        {det(300, 100, 400, 300, 0.6f)}};
    const auto a = run("ios", s, 1000, 576, true);
    check(a.size() == 1 && near(a[0].box.w, 276), "ios: 1 box, the 276 px fragment");
    const auto b = run("seam", s, 1000, 576, true);
    check(b.size() == 1 && near(b[0].box.x, 300) && near(b[0].box.w, 400),
          "seam: 1 box, the whole 400 px full-frame box");
}

// 9. Default stays the existing behaviour.
void test_default_mode() {
    std::printf("test: default merge mode\n");
    check(ot::TilingCfg{}.merge == "ios", "default-constructed TilingCfg uses ios");
}

}  // namespace

int main() {
    test_tile_order();
    test_crossing_single_tile();
    test_fragment_loses();
    test_two_complete_views();
    test_lone_fragment_survives();
    test_classes_independent();
    test_cross_class_duplicates();
    test_large_object_fragments();
    test_frame_border_not_edge();
    test_full_frame_beats_fragment();
    test_default_mode();
    std::printf("%s (%d failure%s)\n", failures == 0 ? "ALL PASS" : "FAILED", failures,
                failures == 1 ? "" : "s");
    return failures == 0 ? 0 : 1;
}
