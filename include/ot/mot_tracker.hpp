#pragma once

#include "ot/config.hpp"
#include "ot/types.hpp"

#include <opencv2/core.hpp>
#include <memory>
#include <vector>

namespace ot {

class ReidEmbedder;  // appearance embedder, shared with the lock (BoT-SORT only)

// Multi-object tracker: associates per-frame detections into persistent tracks
// with stable IDs. The concrete MOT engine (ByteTrack / BoT-SORT / OC-SORT,
// selected by TrackerCfg) is hidden behind a pimpl so its dependency (motcpp,
// AGPL) stays isolated to a single .cpp — swapping the engine touches nothing else.
class MotTracker {
public:
    // Config-driven: selects the tracker (ByteTrack / BoT-SORT / OC-SORT) and its
    // association tuning. For
    // BoT-SORT with ReID, pass the same embedder the lock uses — it is run on every
    // detection each frame to fuse appearance into association. `reid` may be null
    // (BoT-SORT then runs motion + GMC only, regardless of cfg.with_reid).
    // `camera_motion` turns on camera-motion compensation (bytetrack / ocsort; see
    // update()). Off, the camera shift passed to update() is ignored.
    MotTracker(const TrackerCfg& cfg, int frame_rate, std::shared_ptr<ReidEmbedder> reid,
               bool camera_motion = false);

    ~MotTracker();

    MotTracker(MotTracker&&) noexcept;
    MotTracker& operator=(MotTracker&&) noexcept;

    // Feeds this frame's detections; returns the currently active tracks.
    // `camera_shift`: how far the scene moved since the previous update() (see
    // CameraMotionEstimator). With camera_motion on, bytetrack / ocsort associate in
    // stabilised coordinates (image minus the cumulative shift), so their motion
    // model sees each object's own motion only; boxes in and out stay in image
    // coordinates. BoT-SORT ignores it (its own GMC compensates on the image).
    std::vector<Track> update(const cv::Mat& frame, const std::vector<Detection>& dets,
                              const cv::Point2f& camera_shift = {0, 0});

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace ot
