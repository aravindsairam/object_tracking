#include "tiled_detector.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace ot {

namespace {
// Tile origins along one axis: step by tile*(1-overlap), last tile flush to edge.
std::vector<int> axis_origins(int length, int tile, float overlap) {
    std::vector<int> origins;
    if (length <= tile) { origins.push_back(0); return origins; }
    const int step = std::max(1, static_cast<int>(std::lround(tile * (1.0f - overlap))));
    for (int o = 0; o + tile < length; o += step) origins.push_back(o);
    origins.push_back(length - tile);  // flush last tile to the right/bottom edge
    // dedupe (the flush tile may coincide with the last stepped one)
    std::sort(origins.begin(), origins.end());
    origins.erase(std::unique(origins.begin(), origins.end()), origins.end());
    return origins;
}

// Intersection-over-Smaller: intersection area / area of the smaller box. A box
// split across a tile seam (a fragment) sits almost entirely inside its full
// counterpart, so IOS ~= 1.0 even though their IOU is low — which is exactly the
// seam-duplicate case plain IOU NMS fails to merge. SAHI's recommended metric.
float ios(const BBox& a, const BBox& b) {
    const float ix1 = std::max(a.x, b.x);
    const float iy1 = std::max(a.y, b.y);
    const float ix2 = std::min(a.x + a.w, b.x + b.w);
    const float iy2 = std::min(a.y + a.h, b.y + b.h);
    const float inter = std::max(0.0f, ix2 - ix1) * std::max(0.0f, iy2 - iy1);
    if (inter <= 0.0f) return 0.0f;
    const float smaller = std::min(a.area(), b.area());
    return smaller > 0.0f ? inter / smaller : 0.0f;
}

// Greedy non-max merge using the IOS metric (SAHI's GREEDYNMM/IOS). Keeps the
// highest-scoring detections first and drops any later, lower-scoring box that
// overlaps a kept SAME-CLASS box by more than `thresh` IOS. Class-aware so a
// person overlapping a car (different classes) can't suppress each other — only
// genuine cross-tile duplicates of the same object are merged.
std::vector<Detection> greedy_ios_merge(std::vector<Detection> dets, float thresh) {
    std::sort(dets.begin(), dets.end(),
              [](const Detection& a, const Detection& b) { return a.score > b.score; });
    std::vector<Detection> kept;
    kept.reserve(dets.size());
    for (const auto& d : dets) {
        bool dup = false;
        for (const auto& k : kept) {
            if (d.class_id == k.class_id && ios(d.box, k.box) > thresh) { dup = true; break; }
        }
        if (!dup) kept.push_back(d);
    }
    return kept;
}

// ---- seam merge (tiling.merge: seam) ---------------------------------------
// A detection tagged with where it came from: `src` = index of the image handed to
// detect_batch (one per tile, plus the full-frame pass), `edge` = the box touches
// an INTERIOR side of its tile (so it is probably cut off by the seam), and `rank`
// = score weighted by how central the box sits in its source image.
struct SeamDet {
    Detection det;
    int   src  = 0;
    bool  edge = false;
    float rank = 0.0f;
};

float inter_area(const BBox& a, const BBox& b) {
    const float iw = std::min(a.x + a.w, b.x + b.w) - std::max(a.x, b.x);
    const float ih = std::min(a.y + a.h, b.y + b.h) - std::max(a.y, b.y);
    return std::max(0.0f, iw) * std::max(0.0f, ih);
}

// Centrality in [0,1] of the box centre inside a tw x th image: a flat-top
// super-Gaussian of the centre's distance from the image centre, normalised by
// the distance to the image border along the same ray (1 in the middle, ~0.89 at
// half-way, ~0.15 at the border). Centrality-weighted ranking is the idea of YOLF
// (arXiv 2612.08125): a model sees more context around a central object, so its
// box there is more trustworthy than a same-score box near the image border.
float centrality(const BBox& b, float tw, float th) {
    const cv::Point2f c = b.center();
    const float dx = c.x - tw * 0.5f, dy = c.y - th * 0.5f;
    const float dist = std::hypot(dx, dy);
    if (dist < 1e-6f) return 1.0f;
    const float inf = std::numeric_limits<float>::infinity();
    const float ac = std::abs(dx / dist), as = std::abs(dy / dist);
    const float R = std::min(ac > 0.0f ? tw * 0.5f / ac : inf, as > 0.0f ? th * 0.5f / as : inf);
    const float d = std::min(1.0f, dist / R);
    return std::exp(-std::pow(d / 0.85f, 4.0f));
}

// Tag a source-local detection from image `src` (rect `r` of a W x H frame) and
// shift it to frame coordinates. The full-frame pass never has interior edges, and
// a big box there (> 160 px) is exactly what that pass exists for, so it gets c = 1.
SeamDet seam_tag(Detection d, const cv::Rect& r, int src, bool full, int W, int H) {
    constexpr float kEdgePx = 6.0f;
    const BBox& b = d.box;
    const float tw = static_cast<float>(r.width), th = static_cast<float>(r.height);
    SeamDet s;
    s.src  = src;
    s.edge = !full && ((b.x <= kEdgePx && r.x > 0) || (b.y <= kEdgePx && r.y > 0) ||
                       (b.x + b.w >= tw - kEdgePx && r.x + r.width < W) ||
                       (b.y + b.h >= th - kEdgePx && r.y + r.height < H));
    const float c = (full && std::max(b.w, b.h) > 160.0f) ? 1.0f : centrality(b, tw, th);
    s.rank = d.score * (0.5f + 0.5f * c);
    d.box.x += r.x;
    d.box.y += r.y;
    s.det = d;
    return s;
}

// One object reported under two classes (a van as both car and truck) gives boxes
// that coincide. The tracker ignores class, so each surviving copy would become its
// own track on the same object. Different-class boxes are therefore still merged
// when they overlap this much, or when one is a seam-cut piece of the other: mostly
// inside it and at least half its size (a small box of another class inside a big
// one, e.g. a person in front of a truck, is a real second object and stays).
constexpr float kCrossClassIou    = 0.7f;
constexpr float kCrossClassInside = 0.8f;
constexpr float kCrossClassSize   = 0.5f;

// Is `d` a duplicate of the kept box `k`? Within one source only IoU counts
// (RF-DETR has no NMS, but two crossing objects in one image are real, so the
// lenient IOS test must not merge them). Across sources IoU, or IOS of the
// fragment when at least one box is a seam (edge) box. Boxes of different classes
// need the stricter kCrossClass* overlap above.
bool seam_dup(const SeamDet& d, const SeamDet& k, float thresh) {
    const BBox& a = d.det.box;
    const BBox& b = k.det.box;
    const float in = inter_area(a, b);
    if (in <= 0.0f) return false;
    const bool same_class = d.det.class_id == k.det.class_id;
    const float uni = a.area() + b.area() - in;
    if (uni > 0.0f && in / uni > (same_class ? thresh : kCrossClassIou)) return true;
    if (d.src == k.src || (!d.edge && !k.edge)) return false;
    const bool a_frag = d.edge != k.edge ? d.edge : a.area() <= b.area();
    const BBox& frag  = a_frag ? a : b;
    const BBox& other = a_frag ? b : a;
    if (frag.area() <= 0.0f) return false;
    const float inside = in / frag.area();
    if (same_class) return inside > thresh;
    return inside > kCrossClassInside && frag.area() >= kCrossClassSize * other.area();
}

// Greedy merge: every non-edge box before every edge box, each group by rank. Edge
// boxes go last because a fragment cut by a seam can out-score the complete view of
// the same object from the neighbouring tile; ranked first it would survive and
// delete the complete box. Last, it only survives if nothing complete covers it.
std::vector<Detection> greedy_seam_merge(std::vector<SeamDet> dets, float thresh) {
    std::stable_sort(dets.begin(), dets.end(), [](const SeamDet& a, const SeamDet& b) {
        return a.edge != b.edge ? !a.edge : a.rank > b.rank;
    });
    std::vector<const SeamDet*> kept;
    std::vector<Detection> out;
    for (const auto& d : dets) {
        const bool dup = std::any_of(kept.begin(), kept.end(),
                                     [&](const SeamDet* k) { return seam_dup(d, *k, thresh); });
        if (dup) continue;
        kept.push_back(&d);
        out.push_back(d.det);
    }
    return out;
}
}  // namespace

TiledDetector::TiledDetector(std::unique_ptr<Detector> base, const TilingCfg& cfg, float nms_iou)
    : base_(std::move(base)), cfg_(cfg), nms_iou_(nms_iou) {}

std::vector<Detection> TiledDetector::detect(const cv::Mat& frame) {
    const int tile = std::min({cfg_.tile, frame.cols, frame.rows});

    // Collect all tile ROIs (+ optional full frame) and their frame-space rects,
    // then run ONE batched inference over the whole set. Order: tile rows top to
    // bottom, columns left to right within a row, full frame last.
    std::vector<cv::Mat>   imgs;
    std::vector<cv::Rect>  rects;
    for (int y0 : axis_origins(frame.rows, tile, cfg_.overlap)) {
        for (int x0 : axis_origins(frame.cols, tile, cfg_.overlap)) {
            const cv::Rect roi(x0, y0, std::min(tile, frame.cols - x0),
                               std::min(tile, frame.rows - y0));
            imgs.push_back(frame(roi));
            rects.push_back(roi);
        }
    }
    const size_t n_tiles = rects.size();
    if (cfg_.full_frame) { imgs.push_back(frame); rects.emplace_back(0, 0, frame.cols, frame.rows); }

    const auto per_image = base_->detect_batch(imgs);

    if (cfg_.merge == "seam") {
        std::vector<SeamDet> tagged;
        for (size_t i = 0; i < per_image.size(); ++i)
            for (const Detection& d : per_image[i])
                tagged.push_back(seam_tag(d, rects[i], static_cast<int>(i), i >= n_tiles,
                                          frame.cols, frame.rows));
        return greedy_seam_merge(std::move(tagged), nms_iou_);
    }

    std::vector<Detection> all;
    for (size_t i = 0; i < per_image.size(); ++i) {
        for (Detection d : per_image[i]) {
            d.box.x += rects[i].x;
            d.box.y += rects[i].y;
            all.push_back(d);
        }
    }

    // Merge duplicates from overlapping tiles / full frame with greedy IOS
    // (intersection-over-smaller), class-aware — correctly dedups seam fragments
    // that plain IOU NMS leaves behind, so overlap can be lowered without spawning
    // duplicate boxes. `nms_iou_` is reused as the IOS match threshold.
    return greedy_ios_merge(std::move(all), nms_iou_);
}

}  // namespace ot
