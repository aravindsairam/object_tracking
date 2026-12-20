// Smoke test for ot::VideoRecorder (no model; uses the GPU video encoder only).
//
// Writes synthetic frames (moving gradient + moving box + frame number + two flat
// colour patches) through VideoRecorder at 59.94 fps, then decodes the file with
// libavformat/libavcodec and checks: it opens, codec, exactly N frames, size,
// average rate, and that a flat patch decodes to the written colour through the
// BT.709 limited-range matrix (a BT.601 mix-up shifts the green patch by ~19 levels).
//
// Three runs: real-time paced at the panel-composite size, an odd size (encoded
// one pixel smaller), and unpaced (the queue must block, not drop).
//
//   ./build/video_recorder_smoke OUT.mp4 [N]
//   -> OUT.mp4, OUT_odd.mp4, OUT_fast.mp4
#include "ot/video_recorder.hpp"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
}

#include <opencv2/imgproc.hpp>

#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <thread>

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("  [%s] %s\n", ok ? "ok" : "FAIL", what.c_str());
    if (!ok) ++failures;
}

constexpr double kFps = 60000.0 / 1001.0;   // 59.94, as the source clips report it

// Flat patches at fixed spots, never touched by the moving box or the text.
struct Patch {
    cv::Rect   rect;
    cv::Scalar bgr;
    const char* name;
};
const Patch kPatches[] = {
    {{100, 100, 160, 160}, {40, 200, 60}, "green"},
    {{300, 100, 160, 160}, {200, 50, 180}, "magenta"},
};
constexpr int kPeriod = 512;   // gradient repeat, px

cv::Mat make_base(int w, int h) {
    cv::Mat base(h, w + kPeriod, CV_8UC3);
    for (int y = 0; y < h; ++y) {
        auto* row = base.ptr<cv::Vec3b>(y);
        const auto g = static_cast<uchar>(30 + 170 * y / h);
        for (int x = 0; x < base.cols; ++x) {
            const auto b = static_cast<uchar>((x % kPeriod) / 2);
            row[x] = {b, g, static_cast<uchar>(255 - b)};
        }
    }
    return base;
}

void make_frame(const cv::Mat& base, int w, int h, int i, cv::Mat& out) {
    base(cv::Rect((i * 7) % kPeriod, 0, w, h)).copyTo(out);
    const int bx = (i * 13) % (w - 200);
    const int by = h / 2 + static_cast<int>(200 * std::sin(i / 20.0)) - 75;
    cv::rectangle(out, cv::Rect(bx, by, 200, 150), {255, 255, 255}, cv::FILLED);
    for (const Patch& p : kPatches) cv::rectangle(out, p.rect, p.bgr, cv::FILLED);
    cv::putText(out, "frame " + std::to_string(i), {100, 320}, cv::FONT_HERSHEY_SIMPLEX, 2.0,
                {255, 255, 255}, 3, cv::LINE_AA);
}

// Expected limited-range BT.709 Y'CbCr of an 8-bit BGR colour.
void bgr_to_ycc709(const cv::Scalar& bgr, double& Y, double& Cb, double& Cr) {
    const double b = bgr[0], g = bgr[1], r = bgr[2];
    const double l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    Y  = 16.0 + 219.0 * l / 255.0;
    Cb = 128.0 + 224.0 * (b - l) / (1.8556 * 255.0);
    Cr = 128.0 + 224.0 * (r - l) / (1.5748 * 255.0);
}

// Limited-range Y'CbCr -> 8-bit BGR with the given luma weights (kr, kb).
cv::Scalar ycc_to_bgr(double Y, double Cb, double Cr, double kr, double kb) {
    const double kg = 1.0 - kr - kb;
    const double l = (Y - 16.0) * 255.0 / 219.0;
    const double pb = (Cb - 128.0) * 255.0 / 224.0, pr = (Cr - 128.0) * 255.0 / 224.0;
    const double r = l + 2.0 * (1.0 - kr) * pr;
    const double b = l + 2.0 * (1.0 - kb) * pb;
    const double g = (l - kr * r - kb * b) / kg;
    return {b, g, r};
}

struct Probe {
    bool opened = false;
    std::string codec;
    int profile = -1;
    int width = 0, height = 0;
    double avg_fps = 0.0;
    long long nb_frames = 0, decoded = 0;
    int color_space = -1, color_range = -1, color_primaries = -1, color_trc = -1;
    double patch_ycc[2][3] = {};   // mean Y, Cb, Cr per patch in frame k
};

double plane_mean(const AVFrame* f, int plane, const cv::Rect& r) {
    // yuv420p: chroma planes are half size.
    const int s = plane == 0 ? 1 : 2;
    const int x0 = r.x / s, y0 = r.y / s, x1 = (r.x + r.width) / s, y1 = (r.y + r.height) / s;
    double sum = 0.0;
    for (int y = y0; y < y1; ++y)
        for (int x = x0; x < x1; ++x) sum += f->data[plane][y * f->linesize[plane] + x];
    return sum / static_cast<double>((x1 - x0) * (y1 - y0));
}

Probe probe(const std::string& path, int k) {
    Probe p;
    AVFormatContext* fmt = nullptr;
    if (avformat_open_input(&fmt, path.c_str(), nullptr, nullptr) < 0) return p;
    if (avformat_find_stream_info(fmt, nullptr) < 0) { avformat_close_input(&fmt); return p; }
    const int si = av_find_best_stream(fmt, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    if (si < 0) { avformat_close_input(&fmt); return p; }
    p.opened = true;
    const AVStream* st = fmt->streams[si];
    const AVCodecParameters* par = st->codecpar;
    p.codec = avcodec_get_name(par->codec_id);
    p.profile = par->profile;
    p.width = par->width;
    p.height = par->height;
    p.avg_fps = av_q2d(st->avg_frame_rate);
    p.nb_frames = st->nb_frames;
    p.color_space = par->color_space;
    p.color_range = par->color_range;
    p.color_primaries = par->color_primaries;
    p.color_trc = par->color_trc;

    const AVCodec* dec = avcodec_find_decoder(par->codec_id);   // software decoder
    AVCodecContext* ctx = avcodec_alloc_context3(dec);
    avcodec_parameters_to_context(ctx, par);
    avcodec_open2(ctx, dec, nullptr);
    AVPacket* pkt = av_packet_alloc();
    AVFrame* f = av_frame_alloc();
    const auto take = [&] {
        while (avcodec_receive_frame(ctx, f) == 0) {
            if (p.decoded == k && f->format == AV_PIX_FMT_YUV420P)
                for (int i = 0; i < 2; ++i) {
                    const cv::Rect inner = kPatches[i].rect + cv::Point(16, 16) - cv::Size(32, 32);
                    for (int pl = 0; pl < 3; ++pl) p.patch_ycc[i][pl] = plane_mean(f, pl, inner);
                }
            ++p.decoded;
            av_frame_unref(f);
        }
    };
    while (av_read_frame(fmt, pkt) >= 0) {
        if (pkt->stream_index == si) avcodec_send_packet(ctx, pkt);
        av_packet_unref(pkt);
        take();
    }
    avcodec_send_packet(ctx, nullptr);
    take();
    av_frame_free(&f);
    av_packet_free(&pkt);
    avcodec_free_context(&ctx);
    avformat_close_input(&fmt);
    return p;
}

void run(const std::string& path, int w, int h, int n, bool paced, const char* label) {
    std::printf("run: %s  %dx%d  %d frames  %s -> %s\n", label, w, h, n,
                paced ? "paced at 59.94 fps" : "as fast as possible", path.c_str());
    const cv::Mat base = make_base(w, h);
    cv::Mat img;
    ot::VideoRecorder::Stats st;
    int ew = 0, eh = 0;
    double wall_s = 0.0;
    try {
        ot::VideoRecorder rec(path, w, h, kFps);
        ew = rec.encoded_width();
        eh = rec.encoded_height();
        std::printf("  encoder %s (%s), encoding %dx%d\n", rec.encoder_name(),
                    rec.encoder_settings().c_str(), ew, eh);
        const auto t0 = std::chrono::steady_clock::now();
        const auto slot = std::chrono::duration<double>(1.0 / kFps);
        for (int i = 0; i < n; ++i) {
            make_frame(base, w, h, i, img);
            if (paced)
                std::this_thread::sleep_until(
                    t0 + std::chrono::duration_cast<std::chrono::steady_clock::duration>(slot * i));
            rec.write(img);
        }
        rec.close();
        wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        st = rec.stats();
        bool threw = false;
        try { rec.write(img); } catch (const std::exception&) { threw = true; }
        check(threw, "write() after close() throws");
        rec.close();   // idempotent
        threw = false;
        try { rec.write(cv::Mat(h, w + 2, CV_8UC3)); } catch (const std::exception&) { threw = true; }
        check(threw, "write() of a wrong-size frame throws");
    } catch (const std::exception& e) {
        check(false, std::string("recorder threw: ") + e.what());
        return;
    }
    std::printf("  stats: frames %lld  write %.2f ms  worker %.2f ms/frame  queue peak %d  (wall %.2f s, %.1f fps)\n",
                st.frames, st.write_ms_mean, st.encode_ms_mean, st.queue_peak, wall_s, n / wall_s);
    check(st.frames == n, "every frame encoded (" + std::to_string(st.frames) + ")");

    const int k = n / 2;
    const Probe p = probe(path, k);
    check(p.opened, "file opens");
    if (!p.opened) return;
    std::printf("  probe: codec %s profile %d  %dx%d  avg %.5f fps  nb_frames %lld  decoded %lld  "
                "colour space/range/primaries/trc %d/%d/%d/%d\n",
                p.codec.c_str(), p.profile, p.width, p.height, p.avg_fps, p.nb_frames, p.decoded,
                p.color_space, p.color_range, p.color_primaries, p.color_trc);
    check(p.codec == "h264" || p.codec == "mpeg4", "codec h264 (or the mpeg4 fallback): " + p.codec);
    if (p.codec == "h264") check(p.profile == FF_PROFILE_H264_HIGH, "H.264 High profile");
    check(p.decoded == n, "exactly " + std::to_string(n) + " frames decodable");
    check(p.width == ew && p.height == eh && ew == (w & ~1) && eh == (h & ~1),
          "size " + std::to_string(p.width) + "x" + std::to_string(p.height));
    check(std::abs(p.avg_fps - 59.94) < 0.01, "average rate within 0.01 of 59.94");
    check(p.color_space == AVCOL_SPC_BT709 && p.color_range == AVCOL_RANGE_MPEG &&
          p.color_primaries == AVCOL_PRI_BT709 && p.color_trc == AVCOL_TRC_BT709,
          "tagged BT.709 limited range");

    for (int i = 0; i < 2; ++i) {
        const Patch& pa = kPatches[i];
        double eY, eCb, eCr;
        bgr_to_ycc709(pa.bgr, eY, eCb, eCr);
        const double* got = p.patch_ycc[i];
        const cv::Scalar back = ycc_to_bgr(got[0], got[1], got[2], 0.2126, 0.0722);
        const cv::Scalar as601 = ycc_to_bgr(got[0], got[1], got[2], 0.299, 0.114);
        double err = 0.0, err601 = 0.0;
        for (int c = 0; c < 3; ++c) {
            err = std::max(err, std::abs(back[c] - pa.bgr[c]));
            err601 = std::max(err601, std::abs(as601[c] - pa.bgr[c]));
        }
        std::printf("  %s patch frame %d: wrote BGR %.0f,%.0f,%.0f  YCbCr expected %.1f,%.1f,%.1f "
                    "got %.1f,%.1f,%.1f -> BT.709 BGR %.1f,%.1f,%.1f (max err %.1f; read as BT.601: %.1f)\n",
                    pa.name, k, pa.bgr[0], pa.bgr[1], pa.bgr[2], eY, eCb, eCr, got[0], got[1], got[2],
                    back[0], back[1], back[2], err, err601);
        check(err <= 6.0, std::string(pa.name) + " patch colour within 6/255 per channel");
    }
}

// Failures must surface: an unopenable path throws from the constructor, and a
// write error on the worker (file-size limit hit mid-stream, like a full disk)
// comes back from write()/close() instead of being swallowed.
void run_errors(const std::string& path) {
    std::printf("run: error paths\n");
    bool threw = false;
    try { ot::VideoRecorder bad("/nonexistent-dir/x.mp4", 640, 480, kFps); }
    catch (const std::exception& e) { threw = true; std::printf("  ctor: %s\n", e.what()); }
    check(threw, "unopenable path throws from the constructor");

    // The header fits under the limit; the frames do not. SIGXFSZ ignored -> EFBIG.
    rlimit old{};
    getrlimit(RLIMIT_FSIZE, &old);
    rlimit lim = old;
    lim.rlim_cur = 256 * 1024;
    std::signal(SIGXFSZ, SIG_IGN);
    setrlimit(RLIMIT_FSIZE, &lim);
    threw = false;
    bool from_worker = false;
    int written = 0;
    try {
        ot::VideoRecorder rec(path, 1280, 720, kFps);
        from_worker = true;   // the constructor (header) got through
        const cv::Mat base = make_base(1280, 720);
        cv::Mat img;
        for (; written < 1200; ++written) {
            make_frame(base, 1280, 720, written, img);
            rec.write(img);
        }
        rec.close();
    } catch (const std::exception& e) {
        threw = true;
        std::printf("  after %d writes: %s\n", written, e.what());
    }
    setrlimit(RLIMIT_FSIZE, &old);
    std::signal(SIGXFSZ, SIG_DFL);
    check(threw && from_worker, "a mid-stream write failure is rethrown, not swallowed");
}

std::string with_suffix(const std::string& path, const std::string& suffix) {
    const std::size_t dot = path.find_last_of('.');
    const std::size_t slash = path.find_last_of('/');
    if (dot == std::string::npos || (slash != std::string::npos && dot < slash))
        return path + suffix;
    return path.substr(0, dot) + suffix + path.substr(dot);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s OUT.mp4 [N]\n", argv[0]);
        return 2;
    }
    const std::string out = argv[1];
    const int n = argc > 2 ? std::max(10, std::atoi(argv[2])) : 300;
    run(out, 2760, 1080, n, true, "composite size");
    run(with_suffix(out, "_odd"), 2761, 1081, n, true, "odd size");
    run(with_suffix(out, "_fast"), 2760, 1080, n, false, "unpaced");
    run_errors(with_suffix(out, "_limit"));
    std::printf("%s (%d failure%s)\n", failures == 0 ? "ALL PASS" : "FAILED", failures,
                failures == 1 ? "" : "s");
    return failures == 0 ? 0 : 1;
}
