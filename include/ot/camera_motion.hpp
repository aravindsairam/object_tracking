#pragma once

#include <opencv2/core.hpp>

namespace ot {

// Global image translation between two consecutive processed frames.
struct CameraShift {
    cv::Point2f px{0, 0};      // how far the scene moved from the previous frame to this one, in input-frame pixels
    float       response = 0;  // phase-correlation peak response (confidence)
    bool        valid = false; // false: first frame, after reset(), or rejected -> px is {0,0}
};

// Estimates how far the whole scene slid between consecutive frames (gimbal /
// airframe motion), so the tracker and the lock can separate camera motion from
// each object's own motion. Translation only: phase correlation on a small
// grayscale copy of the frame. Small moving targets barely register at that
// scale, so the result follows the background.
//
// Sign: an object at p in the previous frame that did not move in the world is
// at p + px in this frame.
class CameraMotionEstimator {
public:
    // `min_response`: shifts whose correlation peak response is below this are
    // rejected (valid=false, zero shift).
    explicit CameraMotionEstimator(float min_response);

    // Call once per processed frame, in order. A size change restarts (invalid).
    CameraShift update(const cv::Mat& bgr);

    // Forget the previous frame (the next update() is invalid).
    void reset();

private:
    float    min_response_;
    cv::Size in_size_;       // input size the cached state belongs to
    cv::Mat  win_;           // Hanning window for the small frame
    cv::Mat  spec_prev_;     // previous small frame's spectrum (CCS packed)
    bool     have_prev_ = false;
    // Scratch buffers, kept to avoid per-frame allocation.
    cv::Mat  gray_, half_[2], small_, spec_cur_, cross_, corr_;
};

}  // namespace ot
