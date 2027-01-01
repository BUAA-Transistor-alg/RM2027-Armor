#include "video.hpp"
#include <cmath>
#include <stdexcept>
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libswscale/swscale.h>
}

namespace demo {
namespace {
void require_av(int code, const char *operation) {
    if (code >= 0)
        return;
    char buffer[AV_ERROR_MAX_STRING_SIZE]{};
    av_strerror(code, buffer, sizeof(buffer));
    throw std::runtime_error(std::string(operation) + ": " + buffer);
}
} // namespace

struct Video::Impl {
    AVFormatContext *format = nullptr;
    AVCodecContext *decoder = nullptr;
    AVPacket *packet = av_packet_alloc();
    AVFrame *frame = av_frame_alloc();
    SwsContext *converter = nullptr;
    int stream = -1;
    bool draining = false;
    double fps = 0, tick = 0;
    int64_t start = AV_NOPTS_VALUE, last = AV_NOPTS_VALUE;
    uint64_t index = 0;

    ~Impl() {
        sws_freeContext(converter);
        av_frame_free(&frame);
        av_packet_free(&packet);
        avcodec_free_context(&decoder);
        avformat_close_input(&format);
    }
    void open(const std::string &path) {
        if (!frame || !packet)
            throw std::bad_alloc();
        require_av(avformat_open_input(&format, path.c_str(), nullptr, nullptr), "open input");
        require_av(avformat_find_stream_info(format, nullptr), "probe streams");
        stream = av_find_best_stream(format, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
        require_av(stream, "find video");
        const auto *st = format->streams[stream];
        fps = av_q2d(st->avg_frame_rate);
        if (!(fps > 0 && std::isfinite(fps)))
            fps = av_q2d(st->r_frame_rate);
        tick = av_q2d(st->time_base);
        const auto *codec = avcodec_find_decoder(st->codecpar->codec_id);
        if (!codec)
            throw std::runtime_error("missing FFmpeg decoder");
        decoder = avcodec_alloc_context3(codec);
        if (!decoder)
            throw std::bad_alloc();
        require_av(avcodec_parameters_to_context(decoder, st->codecpar), "decoder parameters");
        decoder->thread_count = 4;
        require_av(avcodec_open2(decoder, codec, nullptr), "open decoder");
    }
    bool receive() {
        for (;;) {
            const int status = avcodec_receive_frame(decoder, frame);
            if (!status)
                return true;
            if (status == AVERROR_EOF)
                return false;
            if (status != AVERROR(EAGAIN) || draining)
                require_av(status, "decode video");
            while (!draining) {
                const int ret = av_read_frame(format, packet);
                if (ret == AVERROR_EOF) {
                    require_av(avcodec_send_packet(decoder, nullptr), "drain decoder");
                    draining = true;
                    break;
                }
                require_av(ret, "read packet");
                const bool video = packet->stream_index == stream;
                if (video)
                    require_av(avcodec_send_packet(decoder, packet), "submit packet");
                av_packet_unref(packet);
                if (video)
                    break;
            }
        }
    }
    bool next(Frame &f, double begin_s) {
        for (;;) {
            if (!receive())
                return false;
            const auto pts = frame->best_effort_timestamp;
            if (pts == AV_NOPTS_VALUE || pts <= last || !(tick > 0))
                throw std::runtime_error("video must have strictly increasing timestamps");
            if (index == 0)
                start = pts;
            last = pts;
            f.id = index++;
            f.t = (pts - start) * tick;
            if (f.t >= begin_s)
                break;
            av_frame_unref(frame);
        }
        const int w = frame->width, h = frame->height;
        converter = sws_getCachedContext(converter, w, h, AVPixelFormat(frame->format), w, h,
                                         AV_PIX_FMT_BGR24, SWS_BILINEAR, nullptr, nullptr, nullptr);
        if (!converter)
            throw std::runtime_error("cannot convert frame to BGR");
        const int *matrix =
            sws_getCoefficients(frame->colorspace == AVCOL_SPC_BT709 ? SWS_CS_ITU709 : SWS_CS_DEFAULT);
        require_av(sws_setColorspaceDetails(converter, matrix, frame->color_range == AVCOL_RANGE_JPEG,
                                            matrix, 1, 0, 1 << 16, 1 << 16),
                   "set color conversion");
        // Do not reuse the previous frame's storage while another request is pending.
        f.bgr = cv::Mat(h, w, CV_8UC3);
        uint8_t *dst[4]{f.bgr.data};
        int lines[4]{int(f.bgr.step)};
        if (sws_scale(converter, frame->data, frame->linesize, 0, h, dst, lines) != h)
            throw std::runtime_error("incomplete video frame");
        av_frame_unref(frame);
        return true;
    }
};
Video::Video(const std::string &path) : impl(std::make_unique<Impl>()) {
    impl->open(path);
}
Video::~Video() = default;
double Video::nominal_fps() const {
    return impl->fps;
}
bool Video::next(Frame &f, double begin_s) {
    return impl->next(f, begin_s);
}
} // namespace demo
