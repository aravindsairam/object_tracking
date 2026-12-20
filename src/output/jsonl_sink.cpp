// TargetSink implementations + factory. JsonlSink appends one JSON object per
// frame (JSON Lines) so a downstream control loop can stream/parse the locked
// target; NullSink discards everything. make_sink picks one from the
// output.sink config string ("jsonl" | "none").
#include "ot/target_sink.hpp"

#include <nlohmann/json.hpp>

#include <fstream>
#include <stdexcept>

namespace ot {

namespace {
const char* state_name(LockState s) {
    switch (s) {
        case LockState::Acquiring: return "acquiring";
        case LockState::Locked:    return "locked";
        case LockState::Coasting:  return "coasting";
        case LockState::Lost:      return "lost";
    }
    return "unknown";
}

// Writes one JSON object per line (JSON Lines) — easy to stream/parse downstream.
class JsonlSink : public TargetSink {
public:
    explicit JsonlSink(const std::string& path) : out_(path, std::ios::trunc) {
        if (!out_) throw std::runtime_error("JsonlSink: cannot open '" + path + "'");
    }
    void write(const TargetState& s, const FrameDiag* diag) override {
        nlohmann::json j = {
            {"frame", s.frame_index},
            {"t", s.timestamp_s},
            {"state", state_name(s.state)},
            {"box", {s.box.x, s.box.y, s.box.w, s.box.h}},
            {"center_px", {s.center_px.x, s.center_px.y}},
            {"center_norm", {s.center_norm.x, s.center_norm.y}},
            {"vel_px_s", {s.velocity_px_s.x, s.velocity_px_s.y}},
            {"conf", s.confidence},
            {"class_id", s.class_id},     // voted/stable class of the locked target
            {"lock_id", s.lock_id},       // stable id for this lock (kept across re-acquire)
            {"track_id", s.track_id},     // raw MOT id (churns across re-acquires)
        };
        if (s.range_method != RangeMethod::None && s.range_slant_m > 0.0f) {
            j["range_slant_m"] = s.range_slant_m;
            if (s.range_ground_m > 0.0f) j["range_ground_m"] = s.range_ground_m;
            // "gp" = ground-plane (attitude); "est" = class-size prior
            j["range_method"] = s.range_method == RangeMethod::GroundPlane ? "gp" : "est";
        }
        if (s.has_geo) {   // rough map position of the target (see TargetState)
            j["target_lat"] = s.target_lat;
            j["target_lon"] = s.target_lon;
            j["bearing_deg"] = s.bearing_deg;
        }
        if (diag) {
            j["path"]      = diag->path;
            j["infer_ms"]  = diag->infer_ms;
            j["n_dets"]    = diag->n_dets;
            j["det_score"] = diag->det_score;
            j["cam_shift"] = {diag->cam_shift.x, diag->cam_shift.y};
            j["cam_resp"]  = diag->cam_resp;
        }
        out_ << j.dump() << '\n';
        out_.flush();
    }

private:
    std::ofstream out_;
};

class NullSink : public TargetSink {
public:
    void write(const TargetState&, const FrameDiag*) override {}
};
}  // namespace

std::unique_ptr<TargetSink> make_sink(const std::string& kind, const std::string& path) {
    if (kind == "jsonl") return std::make_unique<JsonlSink>(path);
    if (kind == "none" || kind.empty()) return std::make_unique<NullSink>();
    throw std::runtime_error("make_sink: unknown sink '" + kind + "' (expected jsonl | none)");
}

}  // namespace ot
