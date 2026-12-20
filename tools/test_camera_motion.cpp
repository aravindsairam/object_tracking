// Unit test for CameraMotionEstimator (no GPU/model/video — synthetic frames).
//
// A gimbal move slides the whole image (field clip: up to 8 px/frame at 1920x1080).
// The estimator must recover that slide with the right SIGN (scene content at p in
// the previous frame is at p + shift in this one), to well under a pixel, ignore
// small objects moving on their own, and refuse frames that do not match.
//
// Shifted frames are cut from one larger texture after cv::warpAffine, so content
// slides in at the borders the way a real pan does (no wrap-around).
//
//   ./build/test_camera_motion
#include "ot/camera_motion.hpp"

#include <opencv2/imgproc.hpp>

#include <chrono>
#include <cmath>
#include <cstdio>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("  [%s] %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

constexpr int W = 1920, H = 1080;
constexpr int kPad = 140;              // texture margin beyond the frame on every side
constexpr float kMinResponse = 0.3f;   // the config default (see CameraMotionCfg)

// Deterministic texture: blurred noise plus flat rectangles (edges, low texture).
cv::Mat texture(uint64_t seed) {
    cv::RNG rng(seed);
    cv::Mat t(H + 2 * kPad, W + 2 * kPad, CV_8UC3);
    rng.fill(t, cv::RNG::UNIFORM, 0, 256);
    cv::GaussianBlur(t, t, cv::Size(0, 0), 1.5);
    for (int i = 0; i < 60; ++i) {
        const cv::Rect r(rng.uniform(0, t.cols - 200), rng.uniform(0, t.rows - 200),
                         rng.uniform(20, 200), rng.uniform(20, 200));
        cv::rectangle(t, r, cv::Scalar(rng.uniform(0, 256), rng.uniform(0, 256), rng.uniform(0, 256)),
                      cv::FILLED);
    }
    return t;
}

// The frame after the scene moved by (dx, dy): warp the texture, cut the centre.
cv::Mat frame(const cv::Mat& tex, double dx, double dy) {
    const cv::Mat m = (cv::Mat_<double>(2, 3) << 1, 0, dx, 0, 1, dy);
    cv::Mat warped;
    cv::warpAffine(tex, warped, m, tex.size(), cv::INTER_LINEAR, cv::BORDER_REFLECT);
    return warped(cv::Rect(kPad, kPad, W, H)).clone();
}

void test_first_and_reset_invalid(const cv::Mat& tex) {
    std::printf("test: first frame and the frame after reset() are invalid, zero shift\n");
    ot::CameraMotionEstimator est(kMinResponse);
    const ot::CameraShift a = est.update(frame(tex, 0, 0));
    check(!a.valid && a.px.x == 0.0f && a.px.y == 0.0f, "first update: invalid, (0,0)");
    const ot::CameraShift b = est.update(frame(tex, 4, 0));
    check(b.valid, "second update: valid");
    est.reset();
    const ot::CameraShift c = est.update(frame(tex, 8, 0));
    check(!c.valid && c.px.x == 0.0f && c.px.y == 0.0f, "after reset(): invalid, (0,0)");
    const ot::CameraShift d = est.update(frame(tex, 12, 0));
    check(d.valid && std::abs(d.px.x - 4.0f) < 0.5f, "and the next one is valid again (+4,0)");
    const ot::CameraShift e = est.update(frame(tex, 12, 0)(cv::Rect(0, 0, 1280, 720)).clone());
    check(!e.valid && e.px.x == 0.0f, "input size change: restarts (invalid)");
}

void test_recovers_shift(const cv::Mat& tex) {
    std::printf("test: recovers the scene shift (sign and value) within 0.5 px\n");
    const double shifts[][2] = {{0, 0}, {0, -8}, {8, 0}, {-3.5, 2.25}, {0, -30}, {25, -25}};
    const cv::Mat prev = frame(tex, 0, 0);
    std::printf("    %10s %10s | %9s %9s | %6s %6s\n", "true dx", "true dy", "est dx", "est dy",
                "err", "resp");
    for (const auto& s : shifts) {
        ot::CameraMotionEstimator est(kMinResponse);
        est.update(prev);
        const ot::CameraShift r = est.update(frame(tex, s[0], s[1]));
        const double err = std::hypot(r.px.x - s[0], r.px.y - s[1]);
        std::printf("    %10.2f %10.2f | %9.3f %9.3f | %6.3f %6.3f\n", s[0], s[1], r.px.x, r.px.y,
                    err, r.response);
        char what[96];
        std::snprintf(what, sizeof what, "shift (%.2f, %.2f): valid, error %.3f px < 0.5", s[0], s[1], err);
        check(r.valid && err < 0.5, what);
    }
}

void test_unrelated_rejected(const cv::Mat& tex) {
    std::printf("test: two unrelated frames are rejected\n");
    const cv::Mat other = texture(99);
    ot::CameraMotionEstimator est(kMinResponse);
    est.update(frame(tex, 0, 0));
    const ot::CameraShift r = est.update(frame(other, 0, 0));
    std::printf("    response %.3f (min_response %.2f)\n", r.response, kMinResponse);
    check(!r.valid && r.px.x == 0.0f && r.px.y == 0.0f, "unrelated pair: invalid, (0,0)");
}

void test_independent_movers_ignored(const cv::Mat& tex) {
    std::printf("test: ~5%% of the area moving the other way does not pull the estimate\n");
    const double bg = 8.0;                 // background moves +8 px in x
    const cv::Mat prev = frame(tex, 0, 0);
    cv::Mat cur = frame(tex, bg, 0);
    // Small patches whose content moves -8 px instead: copy prev shifted left.
    cv::RNG rng(7);
    double area = 0;
    while (area < 0.05 * W * H) {
        const int w = rng.uniform(16, 60), h = rng.uniform(16, 60);
        const cv::Rect r(rng.uniform(20, W - w - 20), rng.uniform(20, H - h - 20), w, h);
        prev(r + cv::Point(8, 0)).copyTo(cur(r));
        area += w * h;
    }
    ot::CameraMotionEstimator est(kMinResponse);
    est.update(prev);
    const ot::CameraShift r = est.update(cur);
    std::printf("    movers cover %.1f%% of the frame; est (%.3f, %.3f) resp %.3f\n",
                100.0 * area / (W * H), r.px.x, r.px.y, r.response);
    check(r.valid && std::hypot(r.px.x - bg, r.px.y) < 0.5, "background shift (+8, 0) within 0.5 px");
}

void test_cost(const cv::Mat& tex) {
    std::printf("test: cost per update() on 1920x1080\n");
    const cv::Mat a = frame(tex, 0, 0), b = frame(tex, 5, -3);
    ot::CameraMotionEstimator est(kMinResponse);
    est.update(a);
    est.update(b);                         // warm up (allocations, window)
    const int n = 200;
    const auto t0 = std::chrono::steady_clock::now();
    int valid = 0;
    for (int i = 0; i < n; ++i) valid += est.update(i % 2 ? a : b).valid ? 1 : 0;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / n;
    std::printf("    mean %.3f ms per update() over %d calls\n", ms, n);
    check(valid == n, "every timed update was valid");
}

}  // namespace

int main() {
    const cv::Mat tex = texture(1);
    test_first_and_reset_invalid(tex);
    test_recovers_shift(tex);
    test_unrelated_rejected(tex);
    test_independent_movers_ignored(tex);
    test_cost(tex);
    std::printf("%s (%d failure%s)\n", failures == 0 ? "ALL PASS" : "FAILED", failures,
                failures == 1 ? "" : "s");
    return failures == 0 ? 0 : 1;
}
