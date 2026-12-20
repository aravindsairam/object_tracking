// Camera-motion estimate by phase correlation on a downscaled grayscale frame.
//
// Same algorithm as cv::phaseCorrelate, done by hand for two reasons measured on
// a 1920x1080 input: (1) the previous frame's spectrum is cached, so each call
// runs one forward DFT instead of two (cv::phaseCorrelate alone cost 3.4 ms at
// 480x270); (2) the sub-pixel peak uses Foroosh's sinc-model estimate instead of
// a 5x5 centroid, which kept the error under 0.2 px at 1/8 scale where the
// centroid was off by up to 0.6 px.
#include "ot/camera_motion.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>

namespace ot {

namespace {
// Halve the frame while its short side stays at least this large: 1920x1080 ->
// 240x135 (1/8). Smaller is cheaper (DFT cost) but loses sub-pixel accuracy.
constexpr int kMinSide = 128;

// Normalise a CCS-packed cross-power spectrum to unit magnitude (phase only).
// Layout (OpenCV CCS, rows M x cols N): column 0, and column N-1 when N is even,
// hold a vertically packed 1-D spectrum (row 0 real, then Re/Im pairs down the
// column, row M-1 real when M is even); every other element pair along a row is
// one Re/Im complex value.
void normalise_ccs(cv::Mat& s) {
    const int M = s.rows, N = s.cols;
    auto unit = [](float& re, float& im) {
        const float m = std::sqrt(re * re + im * im);
        if (m > 1e-20f) { re /= m; im /= m; } else { re = 0.0f; im = 0.0f; }
    };
    auto unit_real = [](float& re) { re = re > 0.0f ? 1.0f : (re < 0.0f ? -1.0f : 0.0f); };

    for (int y = 0; y < M; ++y) {
        float* p = s.ptr<float>(y);
        for (int x = 1; x + 1 < N; x += 2) unit(p[x], p[x + 1]);
    }
    const int packed_cols[2] = {0, N % 2 == 0 ? N - 1 : -1};
    for (int c : packed_cols) {
        if (c < 0) continue;
        unit_real(s.at<float>(0, c));
        for (int y = 1; y + 1 < M; y += 2) unit(s.at<float>(y, c), s.at<float>(y + 1, c));
        if (M % 2 == 0 && M > 1) unit_real(s.at<float>(M - 1, c));
    }
}

// Sub-pixel offset of a correlation peak along one axis from the peak value and
// its two neighbours (Foroosh et al. 2002): for a sinc-shaped peak the fraction
// is n / (n + c), n = the larger neighbour, toward that neighbour.
double subpixel(double c, double left, double right) {
    const bool to_right = right > left;
    const double n = to_right ? right : left;
    if (!(n > 0.0) || !(c > 0.0)) return 0.0;
    const double d = n / (n + c);
    return to_right ? d : -d;
}
}  // namespace

CameraMotionEstimator::CameraMotionEstimator(float min_response)
    : min_response_(min_response) {}

void CameraMotionEstimator::reset() { have_prev_ = false; }

CameraShift CameraMotionEstimator::update(const cv::Mat& bgr) {
    CameraShift out;
    if (bgr.empty()) { have_prev_ = false; return out; }
    if (bgr.size() != in_size_) {           // new source size: restart
        in_size_ = bgr.size();
        have_prev_ = false;
        win_.release();
    }

    // Downscale: gray first (one channel to filter), then 2x area halvings,
    // which hit OpenCV's fast path and anti-alias as they go.
    if (bgr.channels() == 3) cv::cvtColor(bgr, gray_, cv::COLOR_BGR2GRAY);
    else if (bgr.channels() == 4) cv::cvtColor(bgr, gray_, cv::COLOR_BGRA2GRAY);
    else gray_ = bgr;
    const cv::Mat* src = &gray_;
    int k = 0;
    while (std::min(src->cols, src->rows) / 2 >= kMinSide) {
        cv::resize(*src, half_[k], cv::Size(src->cols / 2, src->rows / 2), 0, 0, cv::INTER_AREA);
        src = &half_[k];
        k ^= 1;
    }
    src->convertTo(small_, CV_32F);
    if (win_.empty()) cv::createHanningWindow(win_, small_.size(), CV_32F);
    cv::subtract(small_, cv::mean(small_), small_);   // no DC leak into the window
    cv::multiply(small_, win_, small_);
    cv::dft(small_, spec_cur_);

    if (!have_prev_) {
        std::swap(spec_prev_, spec_cur_);
        have_prev_ = true;
        return out;
    }

    // Phase correlation: IDFT(F_cur * conj(F_prev) / |.|) peaks at the shift d
    // with cur(x) = prev(x - d).
    cv::mulSpectrums(spec_cur_, spec_prev_, cross_, 0, /*conjB=*/true);
    normalise_ccs(cross_);
    cv::idft(cross_, corr_, cv::DFT_REAL_OUTPUT | cv::DFT_SCALE);
    std::swap(spec_prev_, spec_cur_);       // this frame is the next one's reference

    cv::Point pk;
    cv::minMaxLoc(corr_, nullptr, nullptr, nullptr, &pk);
    const int M = corr_.rows, N = corr_.cols;
    auto at = [&](int y, int x) {           // circular indexing (the surface wraps)
        y = (y % M + M) % M;
        x = (x % N + N) % N;
        return static_cast<double>(corr_.at<float>(y, x));
    };
    // Response: energy within the 5x5 around the peak; ~1 for a clean single
    // translation, near 0 for unrelated frames (same measure as cv::phaseCorrelate).
    double resp = 0.0;
    for (int dy = -2; dy <= 2; ++dy)
        for (int dx = -2; dx <= 2; ++dx) resp += at(pk.y + dy, pk.x + dx);

    const double c = at(pk.y, pk.x);
    double sx = pk.x + subpixel(c, at(pk.y, pk.x - 1), at(pk.y, pk.x + 1));
    double sy = pk.y + subpixel(c, at(pk.y - 1, pk.x), at(pk.y + 1, pk.x));
    if (sx > N / 2.0) sx -= N;              // wrap to a signed shift
    if (sy > M / 2.0) sy -= M;

    const double scale_x = static_cast<double>(bgr.cols) / N;
    const double scale_y = static_cast<double>(bgr.rows) / M;
    const cv::Point2f shift(static_cast<float>(sx * scale_x), static_cast<float>(sy * scale_y));
    out.response = static_cast<float>(resp);

    const float max_shift = 0.25f * static_cast<float>(std::min(bgr.cols, bgr.rows));
    const bool finite = std::isfinite(shift.x) && std::isfinite(shift.y) && std::isfinite(resp);
    if (!finite || resp < min_response_ || std::hypot(shift.x, shift.y) > max_shift) {
        if (!finite) out.response = 0.0f;
        return out;                          // rejected: zero shift, invalid
    }
    out.px = shift;
    out.valid = true;
    return out;
}

}  // namespace ot
