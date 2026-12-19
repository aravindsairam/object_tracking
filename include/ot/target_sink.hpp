#pragma once

#include "ot/target_state.hpp"

#include <memory>
#include <string>

namespace ot {

// Per-frame diagnostics written next to the target record: how the frame was
// detected and how well the detector saw the locked target.
struct FrameDiag {
    const char* path      = "full";   // full | roi (which detection path ran)
    double      infer_ms  = 0.0;      // detect + track time for this frame
    int         n_dets    = 0;        // detections handed to the tracker
    float       det_score = -1.0f;    // detector score of the locked track; -1 = not matched
    cv::Point2f cam_shift{0, 0};      // camera-motion estimate for this frame (px); 0 = off/rejected
    float       cam_resp  = 0.0f;     // its phase-correlation response; 0 = off
};

// Sink for the per-frame locked-target record. Implementations write it
// somewhere durable (a JSON-lines file now; a network publisher later).
class TargetSink {
public:
    virtual ~TargetSink() = default;
    // `diag` (optional) adds per-frame diagnostics to the record, for A/B analysis.
    virtual void write(const TargetState& s, const FrameDiag* diag = nullptr) = 0;
};

// Builds a sink for `kind` ("jsonl" | "none"), writing to `path`. "none" returns
// a no-op sink. Throws std::runtime_error if a file sink can't be opened.
std::unique_ptr<TargetSink> make_sink(const std::string& kind, const std::string& path);

}  // namespace ot
