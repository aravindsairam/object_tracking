// VideoRecorder: H.264 MP4 writer with its own encode thread. The display thread
// only copies each frame into a bounded queue; colour conversion (swscale, BT.709),
// encoding (NVENC / x264 / mpeg4 fallback) and muxing happen on the worker.
#include "ot/video_recorder.hpp"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/dict.h>
#include <libavutil/error.h>
#include <libavutil/opt.h>
#include <libswscale/swscale.h>
}

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace ot {

namespace {

constexpr std::size_t kQueueCap = 6;

std::string av_err(int r) {
    char buf[AV_ERROR_MAX_STRING_SIZE] = {0};
    av_strerror(r, buf, sizeof buf);
    return buf;
}

std::runtime_error fail(const std::string& msg) {
    return std::runtime_error("VideoRecorder: " + msg);
}

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// One way of opening an encoder. NVENC appears twice: its newer preset names
// (p1..p7) only exist when FFmpeg was built against a recent NVENC SDK.
struct Variant {
    const char* codec;
    const char* preset;   // nullptr = none
};
constexpr Variant kVariants[] = {
    {"h264_nvenc", "p5"},
    {"h264_nvenc", "slow"},
    {"libx264", "veryfast"},
    {"mpeg4", nullptr},
};

}  // namespace

struct VideoRecorder::Impl {
    int in_w = 0, in_h = 0;     // size of the frames passed to write()
    int enc_w = 0, enc_h = 0;   // encoded size (even)
    AVRational rate{0, 1};

    AVFormatContext* fmt = nullptr;
    AVCodecContext*  enc = nullptr;
    AVStream*        st = nullptr;
    SwsContext*      sws = nullptr;
    AVFrame*         frame = nullptr;
    AVPacket*        pkt = nullptr;
    bool             header_written = false;
    std::string      enc_name, settings;
    int64_t          next_pts = 0;

    // Queue + state shared between write() and the worker, all under `m`.
    mutable std::mutex      m;
    std::condition_variable not_full, not_empty;
    std::deque<cv::Mat>     q;
    std::vector<cv::Mat>    pool;      // recycled frame buffers (avoids a 9 MB alloc per frame)
    bool                    closing = false;   // no more frames; worker drains and flushes
    bool                    closed = false;    // close() has run (or is running)
    bool                    failed = false;
    std::string             error;
    long long frames = 0, writes = 0;
    double    write_ms_sum = 0.0, encode_ms_sum = 0.0;
    int       peak = 0;

    std::thread worker;

    ~Impl() {
        if (worker.joinable()) {   // only if close() never ran
            {
                std::lock_guard<std::mutex> g(m);
                closing = true;
            }
            not_empty.notify_all();
            worker.join();
        }
        release();
    }

    void release() {
        if (sws)   { sws_freeContext(sws); sws = nullptr; }
        if (frame) av_frame_free(&frame);
        if (pkt)   av_packet_free(&pkt);
        if (enc)   avcodec_free_context(&enc);
        if (fmt) {
            if (fmt->pb && !(fmt->oformat->flags & AVFMT_NOFILE)) avio_closep(&fmt->pb);
            avformat_free_context(fmt);
            fmt = nullptr;
        }
    }

    // Allocates and configures a context for one encoder variant and opens it.
    // Returns nullptr (and leaves nothing allocated) if the variant is unusable.
    AVCodecContext* try_variant(const Variant& v, std::string& opts) {
        const AVCodec* codec = avcodec_find_encoder_by_name(v.codec);
        if (!codec) return nullptr;
        AVPixelFormat pix = AV_PIX_FMT_NONE;
        for (const AVPixelFormat* p = codec->pix_fmts; p && *p != AV_PIX_FMT_NONE; ++p)
            if (*p == AV_PIX_FMT_YUV420P) { pix = *p; break; }
        if (pix == AV_PIX_FMT_NONE)
            for (const AVPixelFormat* p = codec->pix_fmts; p && *p != AV_PIX_FMT_NONE; ++p)
                if (*p == AV_PIX_FMT_NV12) { pix = *p; break; }
        if (pix == AV_PIX_FMT_NONE) return nullptr;

        AVCodecContext* c = avcodec_alloc_context3(codec);
        if (!c) return nullptr;
        c->width = enc_w;
        c->height = enc_h;
        c->pix_fmt = pix;
        c->framerate = rate;
        c->time_base = av_inv_q(rate);
        c->gop_size = std::max(1, static_cast<int>(std::lround(2.0 * av_q2d(rate))));
        c->sample_aspect_ratio = AVRational{1, 1};
        c->color_primaries = AVCOL_PRI_BT709;
        c->color_trc = AVCOL_TRC_BT709;
        c->colorspace = AVCOL_SPC_BT709;
        c->color_range = AVCOL_RANGE_MPEG;
        c->bit_rate = 0;   // codec defaults (e.g. nvenc's 2M) would cap the quality modes
        if (fmt->oformat->flags & AVFMT_GLOBALHEADER) c->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;

        bool ok = true;
        opts.clear();
        const auto set = [&](const char* k, const char* val) {
            if (!ok) return;
            if (av_opt_set(c->priv_data, k, val, 0) < 0) { ok = false; return; }
            opts += std::string(opts.empty() ? "" : " ") + k + "=" + val;
        };
        const std::string codec_name = v.codec;
        if (codec_name == "h264_nvenc") {
            set("preset", v.preset);
            set("rc", "vbr");
            set("cq", "18");
            set("profile", "high");
        } else if (codec_name == "libx264") {
            set("preset", v.preset);
            set("crf", "18");
            set("profile", "high");
        } else {   // mpeg4: fixed quantiser 3
            c->flags |= AV_CODEC_FLAG_QSCALE;
            c->global_quality = FF_QP2LAMBDA * 3;
            opts = "qscale=3";
        }
        if (ok) {
            opts += " b=0 g=" + std::to_string(c->gop_size);
            ok = avcodec_open2(c, codec, nullptr) >= 0;
        }
        if (!ok) {
            avcodec_free_context(&c);
            return nullptr;
        }
        return c;
    }

    void open(const std::string& path, int width, int height, double fps) {
        if (width < 2 || height < 2) throw fail("frame size too small");
        if (!(fps > 0.0) || !std::isfinite(fps)) throw fail("bad frame rate");
        in_w = width;
        in_h = height;
        enc_w = width & ~1;
        enc_h = height & ~1;
        if (enc_w != in_w || enc_h != in_h)
            std::printf("[rec] frames are %dx%d; encoding %dx%d (yuv420p needs an even size, "
                        "last column/row dropped)\n", in_w, in_h, enc_w, enc_h);
        rate = av_d2q(fps, 100000);

        // Quiet libav's info chatter (x264 stats, muxer notes); real errors still print.
        if (av_log_get_level() > AV_LOG_ERROR) av_log_set_level(AV_LOG_ERROR);

        // Container from the file name; MP4 when the name does not say.
        const char* container = av_guess_format(nullptr, path.c_str(), nullptr) ? nullptr : "mp4";
        if (avformat_alloc_output_context2(&fmt, nullptr, container, path.c_str()) < 0 || !fmt)
            throw fail("cannot create an output for '" + path + "'");

        for (const Variant& v : kVariants) {
            std::string opts;
            enc = try_variant(v, opts);
            if (enc) {
                enc_name = v.codec;
                settings = opts;
                break;
            }
        }
        if (!enc)
            throw fail("no usable encoder (tried h264_nvenc, libx264, mpeg4) for " +
                       std::to_string(enc_w) + "x" + std::to_string(enc_h));

        st = avformat_new_stream(fmt, nullptr);
        if (!st) throw fail("cannot add a stream");
        st->time_base = enc->time_base;
        st->avg_frame_rate = rate;
        if (avcodec_parameters_from_context(st->codecpar, enc) < 0)
            throw fail("cannot copy encoder parameters");

        if (!(fmt->oformat->flags & AVFMT_NOFILE)) {
            const int r = avio_open(&fmt->pb, path.c_str(), AVIO_FLAG_WRITE);
            if (r < 0) throw fail("cannot open '" + path + "': " + av_err(r));
        }
        AVDictionary* mux_opts = nullptr;
        av_dict_set(&mux_opts, "movflags", "+faststart", 0);   // moov first: plays while downloading
        const int hr = avformat_write_header(fmt, &mux_opts);
        av_dict_free(&mux_opts);
        if (hr < 0) throw fail("cannot write the header of '" + path + "': " + av_err(hr));
        header_written = true;

        // BGR -> YUV with the BT.709 matrix into limited range, matching the tags
        // above. swscale's default would be BT.601 and shift every colour on playback.
        sws = sws_getContext(enc_w, enc_h, AV_PIX_FMT_BGR24, enc_w, enc_h, enc->pix_fmt,
                             SWS_BILINEAR, nullptr, nullptr, nullptr);
        if (!sws) throw fail("cannot create the colour converter");
        int *inv_table = nullptr, *table = nullptr;
        int src_range = 0, dst_range = 0, brightness = 0, contrast = 0, saturation = 0;
        sws_getColorspaceDetails(sws, &inv_table, &src_range, &table, &dst_range,
                                 &brightness, &contrast, &saturation);
        const int* bt709 = sws_getCoefficients(SWS_CS_ITU709);
        if (sws_setColorspaceDetails(sws, bt709, 1, bt709, 0, brightness, contrast, saturation) < 0)
            throw fail("colour converter rejected the BT.709 matrix");

        frame = av_frame_alloc();
        pkt = av_packet_alloc();
        if (!frame || !pkt) throw fail("frame/packet alloc failed");
        frame->format = enc->pix_fmt;
        frame->width = enc_w;
        frame->height = enc_h;
        frame->color_primaries = AVCOL_PRI_BT709;
        frame->color_trc = AVCOL_TRC_BT709;
        frame->colorspace = AVCOL_SPC_BT709;
        frame->color_range = AVCOL_RANGE_MPEG;
        if (av_frame_get_buffer(frame, 0) < 0) throw fail("frame buffer alloc failed");

        worker = std::thread([this] { run(); });
    }

    // Moves every packet the encoder has ready into the muxer.
    void drain_packets() {
        for (;;) {
            int r = avcodec_receive_packet(enc, pkt);
            if (r == AVERROR(EAGAIN) || r == AVERROR_EOF) return;
            if (r < 0) throw fail("encode failed: " + av_err(r));
            if (pkt->duration <= 0) pkt->duration = 1;   // keeps the last sample's duration
            av_packet_rescale_ts(pkt, enc->time_base, st->time_base);
            pkt->stream_index = st->index;
            r = av_interleaved_write_frame(fmt, pkt);    // takes the packet's reference
            if (r < 0) throw fail("write failed: " + av_err(r));
        }
    }

    void encode(const cv::Mat& img) {
        int r = av_frame_make_writable(frame);
        if (r < 0) throw fail("frame not writable: " + av_err(r));
        const uint8_t* src[4] = {img.data, nullptr, nullptr, nullptr};
        const int src_stride[4] = {static_cast<int>(img.step[0]), 0, 0, 0};
        sws_scale(sws, src, src_stride, 0, enc_h, frame->data, frame->linesize);
        frame->pts = next_pts++;
        frame->pkt_duration = 1;
        if (enc->flags & AV_CODEC_FLAG_QSCALE) frame->quality = enc->global_quality;
        r = avcodec_send_frame(enc, frame);
        if (r < 0) throw fail("encode failed: " + av_err(r));
        drain_packets();
    }

    void run() {
        try {
            for (;;) {
                cv::Mat img;
                {
                    std::unique_lock<std::mutex> lk(m);
                    not_empty.wait(lk, [&] { return !q.empty() || closing; });
                    if (q.empty()) break;   // closing and drained
                    img = std::move(q.front());
                    q.pop_front();
                }
                not_full.notify_one();
                const auto t0 = std::chrono::steady_clock::now();
                encode(img);
                const double ms = ms_since(t0);
                std::lock_guard<std::mutex> g(m);
                encode_ms_sum += ms;
                ++frames;
                pool.push_back(std::move(img));
            }
            // End of stream: flush the encoder's delayed frames.
            const int r = avcodec_send_frame(enc, nullptr);
            if (r < 0 && r != AVERROR_EOF) throw fail("flush failed: " + av_err(r));
            drain_packets();
        } catch (const std::exception& e) {
            {
                std::lock_guard<std::mutex> g(m);
                failed = true;
                error = e.what();
            }
            not_full.notify_all();   // a blocked write() must wake up and see it
        }
    }
};

VideoRecorder::VideoRecorder(const std::string& path, int width, int height, double fps)
    : impl_(std::make_unique<Impl>()) {
    impl_->open(path, width, height, fps);
}

VideoRecorder::~VideoRecorder() {
    try {
        close();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[rec] %s\n", e.what());
    }
}

const char* VideoRecorder::encoder_name() const { return impl_->enc_name.c_str(); }
const std::string& VideoRecorder::encoder_settings() const { return impl_->settings; }
int VideoRecorder::encoded_width() const { return impl_->enc_w; }
int VideoRecorder::encoded_height() const { return impl_->enc_h; }

void VideoRecorder::write(const cv::Mat& bgr) {
    Impl& s = *impl_;
    const auto t0 = std::chrono::steady_clock::now();
    if (bgr.type() != CV_8UC3 || bgr.cols != s.in_w || bgr.rows != s.in_h)
        throw fail("frame is " + std::to_string(bgr.cols) + "x" + std::to_string(bgr.rows) +
                   " type " + std::to_string(bgr.type()) + ", expected " + std::to_string(s.in_w) +
                   "x" + std::to_string(s.in_h) + " BGR");

    cv::Mat buf;
    {
        std::lock_guard<std::mutex> g(s.m);
        if (s.failed) throw std::runtime_error(s.error);
        if (s.closed) throw fail("write() after close()");
        if (!s.pool.empty()) {
            buf = std::move(s.pool.back());
            s.pool.pop_back();
        }
    }
    // Copy outside the lock; an odd-sized frame loses its last column/row here.
    bgr(cv::Rect(0, 0, s.enc_w, s.enc_h)).copyTo(buf);

    std::unique_lock<std::mutex> lk(s.m);
    s.not_full.wait(lk, [&] { return s.q.size() < kQueueCap || s.failed; });
    if (s.failed) throw std::runtime_error(s.error);
    s.q.push_back(std::move(buf));
    s.peak = std::max(s.peak, static_cast<int>(s.q.size()));
    s.write_ms_sum += ms_since(t0);
    ++s.writes;
    lk.unlock();
    s.not_empty.notify_one();
}

void VideoRecorder::close() {
    Impl& s = *impl_;
    {
        std::lock_guard<std::mutex> g(s.m);
        if (s.closed) return;
        s.closed = true;
        s.closing = true;
    }
    s.not_empty.notify_all();
    if (s.worker.joinable()) s.worker.join();

    std::string err;
    {
        std::lock_guard<std::mutex> g(s.m);
        if (s.failed) err = s.error;
        s.q.clear();
        s.pool.clear();
    }
    if (s.header_written) {
        // Even after a worker failure: a trailer may still salvage what was written.
        const int r = av_write_trailer(s.fmt);
        if (r < 0 && err.empty()) err = "VideoRecorder: cannot finalise the file: " + av_err(r);
    }
    if (s.fmt && s.fmt->pb && !(s.fmt->oformat->flags & AVFMT_NOFILE)) {
        const int r = avio_closep(&s.fmt->pb);
        if (r < 0 && err.empty()) err = "VideoRecorder: cannot close the file: " + av_err(r);
    }
    s.release();
    if (!err.empty()) throw std::runtime_error(err);
}

VideoRecorder::Stats VideoRecorder::stats() const {
    const Impl& s = *impl_;
    std::lock_guard<std::mutex> g(s.m);
    Stats st;
    st.frames = s.frames;
    st.write_ms_mean = s.writes > 0 ? s.write_ms_sum / static_cast<double>(s.writes) : 0.0;
    st.encode_ms_mean = s.frames > 0 ? s.encode_ms_sum / static_cast<double>(s.frames) : 0.0;
    st.queue_peak = s.peak;
    return st;
}

}  // namespace ot
