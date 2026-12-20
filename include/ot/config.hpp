#pragma once

#include <limits>
#include <map>
#include <string>

namespace ot {

// How to build and run the detector. Everything here is set from YAML so the
// model can be swapped without recompiling.
struct DetectorCfg {
    std::string family     = "yolo";   // yolo | waldo | unidrone | rfdetr (decode family)
    std::string model_path = "";       // path to the .onnx (or engine, later)
    std::string backend    = "onnxruntime";  // onnxruntime | tensorrt
    std::string device     = "cuda";    // cuda | cpu (onnxruntime execution provider)
    std::string precision  = "fp32";    // fp32 | fp16 | int8 (TensorRT EP only)
    std::string int8_calib = "";        // INT8 calibration table path (precision: int8 only)
    int         input_size = 640;       // square network input
    bool        input_u8   = false;     // model has in-graph preprocessing and takes
                                        // raw uint8 NHWC BGR pixels (rfdetr only;
                                        // export with scripts/make_uint8_onnx.py)
    bool        b1_session = false;     // extra fixed-batch-1 TRT session for the
                                        // locked-ROI path (own specialized engine)
    float       conf       = 0.25f;     // score threshold
    float       nms_iou    = 0.45f;     // NMS IoU (raw-head models only)
    std::string class_map  = "coco";    // coco | waldo | unidrone — which ids are people/vehicles
};

// SAHI-style tiled inference for small objects: slice the frame into overlapping
// tiles, detect each, merge. Best paired with a higher work_height.
struct TilingCfg {
    bool  enabled    = false;
    int   tile       = 640;    // tile size (px); match detector input_size
    float overlap    = 0.2f;   // fractional overlap between adjacent tiles
    bool  full_frame = true;   // also run one whole-frame pass (catches large objects)
    std::string merge = "ios"; // ios | seam — cross-tile duplicate merge (see TiledDetector)
};

// Multi-object tracker selection and association tuning. The detector feeds the
// same boxes to whichever tracker is chosen here, so switching is purely a config
// change (no recompile). ByteTrack is IoU + motion only (fast, the default).
// BoT-SORT adds camera-motion compensation (GMC) and appearance (ReID) fusion to
// the association — costlier per frame, but far steadier under camera motion and
// when similar-looking targets cross, which is the aerial failure mode.
struct TrackerCfg {
    std::string type = "bytetrack";   // bytetrack | botsort | ocsort

    // Shared association knobs (same meaning for both trackers).
    float track_thresh = 0.4f;   // high-confidence cut: above it a det can start/extend a
                                 // track in the first association pass (BoT-SORT: track_high_thresh).
    float match_thresh = 0.8f;   // max association cost (1-IoU, or fused) to accept a match.
    int   track_buffer = 30;     // frames a lost track is retained before deletion
                                 // (scaled by frame_rate/30 internally).
    float min_conf     = 0.1f;   // low-confidence floor: dets between this and track_thresh feed
                                 // the second association pass (BoT-SORT: track_low_thresh).
    float iou_threshold = 0.3f;  // IoU gate for association (all trackers). Small fast aerial
                                 // boxes can move >1 box-width/frame at high fps, dropping IoU
                                 // to ~0 even for the right match — lower this (e.g. 0.2) if
                                 // small targets fragment; raise it to reject clutter matches.
    std::string asso_func = "iou";  // association metric (all trackers): how box-to-box similarity
                                 // is scored before the iou_threshold gate. Options:
                                 //   iou   - plain IoU. Default; identical to previous behavior.
                                 //   diou  - IoU minus normalized center distance. Rewards boxes
                                 //           whose CENTERS stay close even when overlap drops to ~0
                                 //           -> built for small/fast aerial targets that jump
                                 //           >1 box-width/frame. The natural fit for this case.
                                 //   biou  - Buffered IoU: inflate every box by buffer_ratio (below)
                                 //           then plain IoU. Small/fast boxes that just miss now
                                 //           overlap -> stay associated. C-BIoU's core mechanism;
                                 //           buffer_ratio is the main knob to tune.
                                 //   giou  - IoU penalized by enclosing-box slack (helps occlusion).
                                 //   ciou  - diou + an aspect-ratio consistency term.
                                 //   hmiou - height-modified IoU (weights vertical overlap).
                                 // giou/diou/ciou are internally rescaled to [0,1], so iou_threshold
                                 // applies to that rescaled score: diou 0.3 is MORE permissive than
                                 // iou 0.3 for nearby non-overlapping boxes — which is the intended
                                 // help. If matches get too loose, raise iou_threshold (e.g. 0.5).
                                 // (biou stays in [0,1] without rescaling but is likewise more
                                 // permissive the larger buffer_ratio is.)
    float buffer_ratio = 0.3f;   // box inflation for asso_func: biou ONLY (ignored otherwise). Each
                                 // box grows w->(1+2*r)*w, h->(1+2*r)*h about its center before IoU.
                                 // 0.3 (paper default) is small for aerial; a ~1-box-width jump needs
                                 // r~0.5 to overlap. Sweep 0.3->1.0; pair larger r with a higher
                                 // iou_threshold to avoid nearby-target id hopping.

    // BoT-SORT only. Ignored when type: bytetrack.
    float new_track_thresh  = 0.6f;   // min confidence to spawn a brand-new id.
    float proximity_thresh  = 0.5f;   // IoU gate: appearance is only trusted for box pairs that
                                      // already overlap enough (rejects far look-alikes).
    float appearance_thresh = 0.25f;  // max embedding distance for appearance to fuse into the cost.
    std::string cmc_method  = "ecc";  // camera-motion compensation: "ecc" (OpenCV ECC) enables GMC;
                                      // any other value (e.g. "none") disables it.
    bool  with_reid         = true;   // fuse ReID appearance into association. Reuses the same
                                      // embedder as the lock (see ReidCfg); costs one embed per
                                      // detection per frame. Set false for motion + GMC only.

    // OC-SORT only. Ignored unless type: ocsort. Motion-only tracker (no ReID, no
    // GMC, no per-detection embedding cost) with an observation-centric motion model
    // that handles erratic/non-linear motion better than ByteTrack's linear Kalman —
    // the cheaper, more aerial-appropriate upgrade. Uses track_thresh (high-conf cut)
    // and min_conf (low floor) from the shared knobs above.
    // max_age and delta_t are frame counts referenced to 30 fps and AUTO-SCALED to
    // the source fps (OC-SORT, unlike ByteTrack/BoT-SORT, has no frame_rate input, so
    // a raw 30 = only 0.5 s of occlusion tolerance at 60 fps — scaling restores the
    // intended time window). So the values below mean "@30 fps"; at 60 fps they double.
    int   max_age  = 30;      // lost-track lifetime before deletion (@30 fps => 1 s). Raise to
                              // hold a track longer through occlusion (fewer LOSTs, more drift risk).
    int   delta_t  = 3;       // observation window for the velocity-direction estimate (@30 fps =>
                              // 100 ms). Too short at high fps = jitter-dominated, noisy direction.
    float inertia  = 0.2f;    // weight of velocity-direction consistency in the cost (OCM term);
                              // higher trusts smooth motion more, lower lets IoU dominate.
    bool  use_byte = true;    // also run a ByteTrack-style low-conf second association pass — keeps
                              // flickering small targets (recommended for aerial small objects).
    float q_xy_scaling = 0.01f;    // OC-SORT Kalman position process-noise scale. LOWER = smoother,
                                   // laggier box (damps jitter at the source); higher = snappier.
    float q_s_scaling  = 0.0001f;  // OC-SORT Kalman scale/size process-noise scale (box-size jitter).
};

// Camera-motion compensation (see ot::CameraMotionEstimator): measures how far the
// whole image slid between frames (gimbal / airframe motion) and removes it from
// the tracker's association, the lock's velocity/coasting and the locked-crop
// position. Without it, an 8 px/frame gimbal move breaks the IoU match of every
// small (~12 px) target. Costs ~1 ms CPU per frame on the inference thread.
struct CameraMotionCfg {
    bool  enabled      = false;
    float min_response = 0.3f;   // phase-correlation peak response below which a frame's
                                 // shift is rejected (treated as no motion). Measured:
                                 // consecutive real frames 0.89-1.0, unrelated frames <= 0.2.
};

// Single-target lock behavior.
struct LockCfg {
    int   coast_to_lost = 30;          // missing frames tolerated before declaring LOST. Referenced
                                       // to 30 fps and AUTO-SCALED to source fps (=> ~1 s), so the
                                       // lock doesn't give up after 0.5 s on 60 fps footage.
    float reacquire_thresh = 0.6f;     // appearance cosine needed to auto re-lock

    // One-Euro smoothing applied to the DISPLAYED/LOGGED target box only (not the
    // tracker's internal state, and not the ROI-prediction box — those stay raw and
    // responsive). 0 = off (raw, current behavior). Raise toward ~1 for a steadier
    // box at the cost of a little lag — useful for aiming. Tunable; re-measure jitter
    // with scripts/eval_tracks.py. Internally maps to One-Euro min_cutoff/beta.
    float smoothing = 0.0f;

    // Per-frame appearance gate on the id-matched track: ByteTrack reuses a track
    // id across different objects, so a surviving id is not proof of identity. A
    // matched track whose appearance cosine to the template falls below this is
    // treated as a miss (coast) instead of a confident lock — the guard against
    // silently following an id-switch. Set <= 0 to disable (pure id-continuity).
    float verify_thresh = 0.35f;

    // Caps the appearance re-acquire search radius to this fraction of the frame's
    // short side. A lost target can't teleport across the screen, so re-acquiring a
    // far object is almost always wrong. Lower = stricter (fewer far mis-locks,
    // more genuine losses left for a re-click). Raise toward old behavior with care.
    float reacquire_max_frac = 0.2f;

    // How far the best re-acquire candidate's appearance cosine must beat the
    // runner-up's to re-lock. Refuses an ambiguous match when two nearby objects
    // look almost equally like the target. Higher = stricter (won't gamble on a
    // coin-flip; stays LOST for a re-click instead).
    float reacquire_margin = 0.10f;

    // Stricter absolute cosine required to re-acquire when there is NO runner-up.
    // A lone candidate that drifts within range is not proof of identity, and the
    // margin guard above cannot apply — so it must clear this high bar or we stay
    // LOST for a re-click. Guards the wrong-object grab where a single ~0.86 object
    // bound the lock after a full miss (reacquire_thresh alone was too low). Must be
    // >= reacquire_thresh (clamped). Lower toward reacquire_thresh to re-acquire more
    // eagerly (more wrong grabs); raise toward 1.0 to demand near-certain identity.
    float reacquire_thresh_single = 0.90f;

    // Locked-ROI fast-path (the main speed lever): once a target is LOCKED, detect a
    // cropped window around its predicted position instead of running full-frame
    // SAHI every frame — far cheaper, and a tight crop is stretched up so the
    // target gets MORE detail. Full SAHI still runs periodically (and whenever
    // not solidly locked) to catch new objects and recover from drift.
    bool  roi_fastpath       = true;   // enable the locked ROI fast-path
    int   roi_full_interval  = 20;     // run full SAHI every Nth frame while locked
    float roi_scale          = 3.0f;   // ROI side = roi_scale * target max-dimension
};

// Appearance ReID for re-acquiring the locked target.
struct ReidCfg {
    std::string kind       = "histogram";   // histogram (model-free) | onnx (neural)
    std::string model_path = "";            // ReID ONNX (kind: onnx)
    std::string backend    = "onnxruntime"; // onnxruntime | tensorrt (kind: onnx)
    std::string device     = "cuda";        // cuda | cpu
    std::string precision  = "fp16";        // fp32 | fp16 | int8 (tensorrt only)
    int         input_w    = 128;           // ReID model input width  (OSNet: 128)
    int         input_h    = 256;           // ReID model input height (OSNet: 256)
};

// Structured per-frame output of the locked target.
struct OutputCfg {
    std::string sink = "none";         // none | jsonl
    std::string path = "out/track.jsonl";
};

// Distance-to-target estimation for the LOCKED target (see ot::RangeEstimator).
// Works out of the box when the video has a drone telemetry file; without one, set
// equiv_focal_mm to enable the size-prior method.
struct RangeCfg {
    bool enabled = true;

    // Typical real-world size [m] of a class's LONGEST dimension, keyed by the
    // class map's label (all presets' spellings included). Drives the
    // no-attitude fallback ("est"). Config entries override/extend these.
    std::map<std::string, float> size_priors = {
        {"person", 1.7f},     {"Person", 1.7f},
        {"bicycle", 1.8f},    {"Bike", 1.8f},          {"bike", 1.8f},
        {"car", 4.6f},        {"LightVehicle", 4.6f},  {"light_vehicle", 4.6f},
        {"motorcycle", 2.2f},
        {"bus", 12.0f},       {"Bus", 12.0f},
        {"truck", 8.0f},      {"Truck", 8.0f},
    };

    int   smooth_window       = 15;       // rolling-median window [frames]
    float max_range_m         = 10000.f;  // discard implausible fixes beyond this
    float min_depression_deg  = 1.0f;     // ground-plane: reject rays this close to horizon
    float ground_alt_offset_m = 0.0f;     // target-ground elevation vs takeoff point [m]
    float equiv_focal_mm      = 0.0f;     // 0 = per-frame from telemetry; set a 35mm-equiv
                                          // value for videos without telemetry
    // Camera heading = gimbal yaw + this offset [deg]. NaN (key absent) = measure
    // it from the clip (see ot::resolve_heading). Set it for a clip where the
    // camera is panned away from the airframe's nose the whole time.
    float heading_offset_deg  = std::numeric_limits<float>::quiet_NaN();
};

// Map side panel (--map): where the drone is and, once locked, a rough position
// and trail for the target. Tiles follow the standard {z}/{x}/{y} "slippy map"
// scheme; they are fetched in the background and cached on disk, so each area
// is downloaded once and the panel keeps working offline (plain grid where a
// tile is missing). Respect the tile provider's usage policy when changing
// tile_url, and keep its attribution text.
struct MapCfg {
    std::string tile_url    = "https://tile.openstreetmap.org/{z}/{x}/{y}.png";
    std::string attribution = "(c) OpenStreetMap contributors";
    std::string user_agent  = "map-tile-viewer/1.0";   // sent with tile requests
    std::string cache_dir;                // "" = $XDG_CACHE_HOME or ~/.cache, /map_tiles
    bool offline       = false;           // true = never download, cached tiles only
    int  default_zoom  = 17;              // zoom while only the drone is shown
    int  max_zoom      = 19;              // closest zoom the provider serves
    int  min_zoom      = 3;
};

// Top-level runtime configuration. Grows with later milestones.
struct Config {
    DetectorCfg detector;
    TilingCfg   tiling;
    TrackerCfg  tracker;
    LockCfg     lock;
    CameraMotionCfg camera_motion;
    ReidCfg     reid;
    OutputCfg   output;
    RangeCfg    range;
    MapCfg      map;
    int work_height = 640;              // working resolution (downscale target); 0 = native
    std::string decoder = "auto";       // video decode backend: auto | nvdec | software
};

// Loads a Config from a YAML file. Missing keys fall back to the defaults above.
// Throws std::runtime_error if the file cannot be read or parsed.
Config load_config(const std::string& yaml_path);

}  // namespace ot
