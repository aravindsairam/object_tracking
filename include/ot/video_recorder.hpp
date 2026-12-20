#pragma once

#include <opencv2/core.hpp>

#include <memory>
#include <string>

namespace ot {

// Writes BGR frames to an H.264 MP4 on its own thread (libavcodec/libavformat).
//
// Encoding on the caller's thread cost ~15-20 ms per frame and back-pressured the
// whole display pipeline down to ~30 fps; here write() only copies the frame into
// a small queue. The queue BLOCKS when full rather than dropping: a recording must
// contain every displayed frame.
//
// Encoder: h264_nvenc (constant-quality VBR), else libx264 (crf 18), else mpeg4.
// Output is yuv420p, BT.709 limited range (converted and tagged), GOP 2 s.
// close() (or the destructor) drains, flushes and writes the trailer, so the file
// is playable afterwards. Worker failures are rethrown from write()/close().
class VideoRecorder {
public:
    struct Stats {
        long long frames = 0;          // frames encoded
        double    write_ms_mean = 0;   // caller time inside write() (queue wait + copy)
        double    encode_ms_mean = 0;  // worker time per frame (convert + encode + mux)
        int       queue_peak = 0;      // highest queue depth seen
    };

    // `width` x `height` is the size of the frames passed to write(). An odd
    // dimension is encoded one pixel smaller (yuv420p needs even sizes).
    // Throws std::runtime_error if no encoder opens or the file cannot be created.
    VideoRecorder(const std::string& path, int width, int height, double fps);
    ~VideoRecorder();
    VideoRecorder(const VideoRecorder&) = delete;
    VideoRecorder& operator=(const VideoRecorder&) = delete;

    const char* encoder_name() const;
    // The encoder options that were accepted, e.g. "preset=p5 rc=vbr cq=18".
    const std::string& encoder_settings() const;
    int encoded_width() const;
    int encoded_height() const;

    // Queues a copy of `bgr` (CV_8UC3, exactly width x height, else throws).
    void write(const cv::Mat& bgr);
    // Drains the queue, flushes the encoder, writes the trailer. Idempotent.
    void close();

    Stats stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace ot
