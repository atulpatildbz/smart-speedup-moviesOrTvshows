/*
 * fast_speedup.c — Native multi-threaded streaming zero-reencode video speedup engine.
 *
 * Key properties:
 *  - O(1) bounded RAM (~150 MB even on 4-hour 4K 8-channel Blu-ray remuxes)
 *    via 120-second streaming output windows
 *  - Single sequential disk read + single sequential disk write (uses MP4
 *    moov_size reservation so moov is at the front with zero 2nd-pass copy)
 *  - Video stream-copy with exact piecewise-linear VFR PTS/DTS warping
 *  - Spec-compliant H.264/HEVC NAL non-reference B-frame thinning during
 *    high-speed silence segments so playback stays smooth (~35-48 fps)
 *  - N-thread parallel audio decode + per-chunk atempo time-stretch (0-sample
 *    cumulative A/V drift) + MDCT-primed seamless parallel AAC encoding
 *  - Warped soft subtitle muxing: SRT -> mov_text (MP4) / subrip (MKV) or
 *    stream-copied PGS (MKV) with default + forced disposition flags
 *  - --audio-only mode for driving the optimized --hard_burn video path
 */

#include <errno.h>
#include <math.h>
#ifndef FAST_SPEEDUP_NO_PTHREADS
#include <pthread.h>
#endif
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <libavcodec/avcodec.h>
#include <libavfilter/avfilter.h>
#include <libavfilter/buffersink.h>
#include <libavfilter/buffersrc.h>
#include <libavformat/avformat.h>
#include <libavutil/avutil.h>
#include <libavutil/channel_layout.h>
#include <libavutil/mathematics.h>
#include <libavutil/opt.h>
#include <libavutil/rational.h>
#include <libavutil/time.h>
#include <libswresample/swresample.h>

#ifdef FAST_SPEEDUP_CUSTOM_IO
extern int fs_custom_open_input(AVFormatContext **out_fmt, const char *path);
extern void fs_custom_close_input(AVFormatContext **fmt);
extern int fs_custom_open_output(AVFormatContext *out_fmt, const char *path);
extern void fs_custom_close_output(AVFormatContext *out_fmt);
extern void fs_custom_progress(double prog_frac, int64_t v_kept, double prog_s, double total_s);
#endif

/* ── Speed map ─────────────────────────────────────────────────────────── */

typedef struct {
    double start;
    double end;
    double speed;
    double out_start;
    double out_end;
} Chunk;

typedef struct {
    Chunk *items;
    int count;
    int cap;
    double total_out;
} SpeedMap;

static int load_chunks(const char *path, SpeedMap *sm) {
    memset(sm, 0, sizeof(*sm));
    FILE *f = fopen(path, "r");
    if (!f) {
        fprintf(stderr, "fast_speedup: cannot open chunks file %s: %s\n", path, strerror(errno));
        return -1;
    }
    double cum = 0.0;
    double s, e, v;
    while (fscanf(f, "%lf %lf %lf", &s, &e, &v) == 3) {
        if (e <= s || v <= 0.0) continue;
        if (sm->count == sm->cap) {
            sm->cap = sm->cap ? sm->cap * 2 : 256;
            sm->items = realloc(sm->items, (size_t)sm->cap * sizeof(Chunk));
            if (!sm->items) { fclose(f); return -1; }
        }
        Chunk *c = &sm->items[sm->count++];
        c->start = s;
        c->end = e;
        c->speed = v;
        c->out_start = cum;
        cum += (e - s) / v;
        c->out_end = cum;
    }
    fclose(f);
    sm->total_out = cum;
    return sm->count > 0 ? 0 : -1;
}

static int find_chunk(const SpeedMap *sm, double t) {
    int lo = 0, hi = sm->count - 1;
    if (t <= sm->items[0].start) return 0;
    if (t >= sm->items[hi].end) return hi;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        if (t < sm->items[mid].start) hi = mid - 1;
        else if (t >= sm->items[mid].end) lo = mid + 1;
        else return mid;
    }
    return lo >= sm->count ? sm->count - 1 : lo;
}

static double warp_time(const SpeedMap *sm, double t) {
    if (sm->count == 0) return t;
    const Chunk *first = &sm->items[0];
    const Chunk *last = &sm->items[sm->count - 1];
    if (t <= first->start) return (t - first->start) / first->speed;
    if (t >= last->end) return last->out_end + (t - last->end) / last->speed;
    int idx = find_chunk(sm, t);
    const Chunk *c = &sm->items[idx];
    if (t < c->start) return idx > 0 ? sm->items[idx - 1].out_end : 0.0;
    return c->out_start + (t - c->start) / c->speed;
}

static double unwarp_time(const SpeedMap *sm, double t_out) {
    if (t_out <= 0.0) return sm->items[0].start + t_out * sm->items[0].speed;
    if (t_out >= sm->total_out) {
        const Chunk *last = &sm->items[sm->count - 1];
        return last->end + (t_out - last->out_end) * last->speed;
    }
    int lo = 0, hi = sm->count - 1;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        if (t_out < sm->items[mid].out_start) hi = mid - 1;
        else if (t_out >= sm->items[mid].out_end) lo = mid + 1;
        else return sm->items[mid].start + (t_out - sm->items[mid].out_start) * sm->items[mid].speed;
    }
    return sm->items[sm->count - 1].end;
}

static double speed_at(const SpeedMap *sm, double t) {
    if (sm->count == 0) return 1.0;
    return sm->items[find_chunk(sm, t)].speed;
}

static int near_slow_chunk(const SpeedMap *sm, double t, double margin, double fast_thresh) {
    int idx = find_chunk(sm, t);
    const Chunk *c = &sm->items[idx];
    if (c->speed < fast_thresh) return 1;
    if (idx > 0 && sm->items[idx - 1].speed < fast_thresh && (t - c->start) < margin) return 1;
    if (idx + 1 < sm->count && sm->items[idx + 1].speed < fast_thresh && (c->end - t) < margin) return 1;
    return 0;
}

/* ── NAL non-reference frame detector (H.264 / HEVC) ───────────────────── */

static int get_nal_len_size(const AVCodecParameters *par) {
    if (!par->extradata || par->extradata_size < 7) return 0;
    if (par->codec_id == AV_CODEC_ID_H264 && par->extradata[0] == 1) {
        return (par->extradata[4] & 0x03) + 1;
    }
    if (par->codec_id == AV_CODEC_ID_HEVC && par->extradata_size >= 23 && par->extradata[0] == 1) {
        return (par->extradata[21] & 0x03) + 1;
    }
    return 0;
}

static int check_nal_nonref(enum AVCodecID codec_id, const uint8_t *nal, int len, int *saw_vcl) {
    if (len < 1) return 1;
    if (codec_id == AV_CODEC_ID_H264) {
        uint8_t hdr = nal[0];
        int ref_idc = (hdr >> 5) & 0x03;
        int ntype = hdr & 0x1f;
        if (ntype == 5 || ntype == 7 || ntype == 8) return 0;
        if (ntype >= 1 && ntype <= 5) {
            *saw_vcl = 1;
            if (ref_idc != 0) return 0;
        }
        return 1;
    } else if (codec_id == AV_CODEC_ID_HEVC) {
        if (len < 2) return 0;
        int ntype = (nal[0] >> 1) & 0x3f;
        if (ntype == 32 || ntype == 33 || ntype == 34) return 0;
        if (ntype < 32) {
            *saw_vcl = 1;
            if (!(ntype == 0 || ntype == 2 || ntype == 4 || ntype == 6 || ntype == 8)) return 0;
        }
        return 1;
    }
    return 0;
}

static int is_packet_nonref(enum AVCodecID codec_id, int nal_len_size, const AVPacket *pkt) {
    if (pkt->flags & AV_PKT_FLAG_KEY) return 0;
    if (codec_id != AV_CODEC_ID_H264 && codec_id != AV_CODEC_ID_HEVC) return 0;
    const uint8_t *d = pkt->data;
    int sz = pkt->size;
    int saw_vcl = 0;

    if (nal_len_size > 0) {
        int pos = 0;
        while (pos + nal_len_size <= sz) {
            uint32_t nlen = 0;
            for (int k = 0; k < nal_len_size; k++) nlen = (nlen << 8) | d[pos + k];
            pos += nal_len_size;
            if (nlen == 0 || pos + (int)nlen > sz) return 0;
            if (!check_nal_nonref(codec_id, d + pos, (int)nlen, &saw_vcl)) return 0;
            pos += (int)nlen;
        }
    } else {
        int pos = 0;
        while (pos + 3 < sz) {
            int sc = 0;
            if (d[pos] == 0 && d[pos + 1] == 0 && d[pos + 2] == 1) sc = 3;
            else if (pos + 4 < sz && d[pos] == 0 && d[pos + 1] == 0 && d[pos + 2] == 0 && d[pos + 3] == 1) sc = 4;
            if (!sc) { pos++; continue; }
            int nstart = pos + sc;
            int nend = nstart;
            while (nend + 3 < sz) {
                if (d[nend] == 0 && d[nend + 1] == 0 &&
                    (d[nend + 2] == 1 || (d[nend + 2] == 0 && nend + 3 < sz && d[nend + 3] == 1))) break;
                nend++;
            }
            if (nend + 3 >= sz) nend = sz;
            if (!check_nal_nonref(codec_id, d + nstart, nend - nstart, &saw_vcl)) return 0;
            pos = nend;
        }
    }
    return saw_vcl;
}

/* ── Packet queue (supports prefix trimming for streaming windows) ─────── */

typedef struct {
    AVPacket **pkts;
    double *pts_sec;
    int count;
    int cap;
} PacketList;

static int pktlist_push(PacketList *pl, AVPacket *pkt, double pts_sec) {
    if (pl->count == pl->cap) {
        pl->cap = pl->cap ? pl->cap * 2 : 2048;
        pl->pkts = realloc(pl->pkts, (size_t)pl->cap * sizeof(AVPacket *));
        pl->pts_sec = realloc(pl->pts_sec, (size_t)pl->cap * sizeof(double));
        if (!pl->pkts || !pl->pts_sec) return -1;
    }
    AVPacket *cloned = av_packet_clone(pkt);
    if (!cloned) return -1;
    pl->pkts[pl->count] = cloned;
    pl->pts_sec[pl->count] = pts_sec;
    pl->count++;
    return 0;
}

/* Drop packets with pts_sec < keep_from_sec from the front */
static void pktlist_trim_before(PacketList *pl, double keep_from_sec) {
    int cut = 0;
    while (cut < pl->count && pl->pts_sec[cut] < keep_from_sec) {
        av_packet_free(&pl->pkts[cut]);
        cut++;
    }
    if (cut > 0) {
        int rem = pl->count - cut;
        if (rem > 0) {
            memmove(pl->pkts, pl->pkts + cut, (size_t)rem * sizeof(AVPacket *));
            memmove(pl->pts_sec, pl->pts_sec + cut, (size_t)rem * sizeof(double));
        }
        pl->count = rem;
    }
}

static void pktlist_clear(PacketList *pl) {
    for (int i = 0; i < pl->count; i++) av_packet_free(&pl->pkts[i]);
    pl->count = 0;
}

static void pktlist_free(PacketList *pl) {
    pktlist_clear(pl);
    free(pl->pkts);
    free(pl->pts_sec);
    memset(pl, 0, sizeof(*pl));
}

/* ── Float PCM buffer (interleaved) ────────────────────────────────────── */

typedef struct {
    float *data;
    int64_t samples;
    int64_t cap;
    int channels;
} FloatBuf;

static int fbuf_append(FloatBuf *fb, const float *src, int64_t n) {
    if (n <= 0) return 0;
    if (fb->samples + n > fb->cap) {
        int64_t ncap = fb->cap ? fb->cap * 2 : 32768;
        while (ncap < fb->samples + n) ncap *= 2;
        float *nd = realloc(fb->data, (size_t)ncap * (size_t)fb->channels * sizeof(float));
        if (!nd) return -1;
        fb->data = nd;
        fb->cap = ncap;
    }
    memcpy(fb->data + fb->samples * fb->channels, src, (size_t)n * (size_t)fb->channels * sizeof(float));
    fb->samples += n;
    return 0;
}

static void fbuf_free(FloatBuf *fb) {
    free(fb->data);
    memset(fb, 0, sizeof(*fb));
}

/* ── Per-chunk atempo helper ───────────────────────────────────────────── */

static void build_atempo_chain(double speed, char *buf, size_t bufsz) {
    buf[0] = '\0';
    double s = speed;
    size_t off = 0;
    while (s > 2.0) {
        off += (size_t)snprintf(buf + off, bufsz - off, "%satempo=2.0", off ? "," : "");
        s /= 2.0;
    }
    while (s < 0.5) {
        off += (size_t)snprintf(buf + off, bufsz - off, "%satempo=0.5", off ? "," : "");
        s /= 0.5;
    }
    snprintf(buf + off, bufsz - off, "%satempo=%.8f", off ? "," : "", s);
}

static int run_atempo_chunk(const float *in_pcm, int64_t in_samples,
                            int sample_rate, const AVChannelLayout *ch_layout,
                            double speed, FloatBuf *out_buf) {
    if (in_samples <= 0) return 0;
    int channels = ch_layout->nb_channels;
    if (fabs(speed - 1.0) < 1e-6) {
        return fbuf_append(out_buf, in_pcm, in_samples);
    }

    int ret = -1;
    AVFilterGraph *graph = avfilter_graph_alloc();
    AVFilterContext *src_ctx = NULL, *sink_ctx = NULL;
    AVFilterInOut *outputs = avfilter_inout_alloc();
    AVFilterInOut *inputs = avfilter_inout_alloc();
    AVFrame *frame = av_frame_alloc();
    AVFrame *ofrm = av_frame_alloc();
    if (!graph || !outputs || !inputs || !frame || !ofrm) goto end;

    graph->nb_threads = 1;

    char ch_desc[64];
    av_channel_layout_describe(ch_layout, ch_desc, sizeof(ch_desc));

    char args[256];
    snprintf(args, sizeof(args),
             "time_base=1/%d:sample_rate=%d:sample_fmt=flt:channel_layout=%s",
             sample_rate, sample_rate, ch_desc);

    const AVFilter *abuffer = avfilter_get_by_name("abuffer");
    const AVFilter *abuffersink = avfilter_get_by_name("abuffersink");
    if (!abuffer || !abuffersink) goto end;

    if (avfilter_graph_create_filter(&src_ctx, abuffer, "in", args, NULL, graph) < 0) goto end;
    if (avfilter_graph_create_filter(&sink_ctx, abuffersink, "out", NULL, NULL, graph) < 0) goto end;

    char fspec[256];
    build_atempo_chain(speed, fspec, sizeof(fspec));

    outputs->name = av_strdup("in");
    outputs->filter_ctx = src_ctx;
    outputs->pad_idx = 0;
    outputs->next = NULL;

    inputs->name = av_strdup("out");
    inputs->filter_ctx = sink_ctx;
    inputs->pad_idx = 0;
    inputs->next = NULL;

    if (avfilter_graph_parse_ptr(graph, fspec, &inputs, &outputs, NULL) < 0) goto end;
    if (avfilter_graph_config(graph, NULL) < 0) goto end;

    int64_t pos = 0;
    const int block = 4096;
    while (pos < in_samples) {
        int n = (int)((in_samples - pos) > block ? block : (in_samples - pos));
        av_frame_unref(frame);
        frame->format = AV_SAMPLE_FMT_FLT;
        frame->sample_rate = sample_rate;
        frame->nb_samples = n;
        av_channel_layout_copy(&frame->ch_layout, ch_layout);
        frame->pts = pos;
        if (av_frame_get_buffer(frame, 0) < 0) goto end;
        memcpy(frame->data[0], in_pcm + pos * channels, (size_t)n * (size_t)channels * sizeof(float));

        if (av_buffersrc_add_frame_flags(src_ctx, frame, 0) < 0) goto end;
        pos += n;

        while (1) {
            int r = av_buffersink_get_frame(sink_ctx, ofrm);
            if (r == AVERROR(EAGAIN) || r == AVERROR_EOF) break;
            if (r < 0) goto end;
            if (fbuf_append(out_buf, (const float *)ofrm->data[0], ofrm->nb_samples) < 0) {
                av_frame_unref(ofrm);
                goto end;
            }
            av_frame_unref(ofrm);
        }
    }

    if (av_buffersrc_add_frame_flags(src_ctx, NULL, 0) < 0) goto end;
    while (1) {
        int r = av_buffersink_get_frame(sink_ctx, ofrm);
        if (r == AVERROR(EAGAIN) || r == AVERROR_EOF) break;
        if (r < 0) goto end;
        if (fbuf_append(out_buf, (const float *)ofrm->data[0], ofrm->nb_samples) < 0) {
            av_frame_unref(ofrm);
            goto end;
        }
        av_frame_unref(ofrm);
    }
    ret = 0;

end:
    av_frame_free(&frame);
    av_frame_free(&ofrm);
    avfilter_inout_free(&inputs);
    avfilter_inout_free(&outputs);
    avfilter_graph_free(&graph);
    return ret;
}

/* ── Audio worker thread (windowed, bounded RAM, seamless AAC) ─────────── */

static const int AAC_FRAME_SAMPLES = 1024;
static const int OVERLAP_FRAMES = 4; /* 4096 samples MDCT priming on each side */

typedef struct {
    const SpeedMap *sm;
    const PacketList *in_audio;
    AVCodecParameters *in_apar;
    AVRational in_atb;

    const AVCodec *enc_codec;
    int enc_bitrate;
    enum AVSampleFormat enc_sample_fmt;
    AVChannelLayout enc_ch_layout;
    int sample_rate;
    int use_fast_aac;
    int aac_at_quality;

    int64_t out_sample_start; /* multiple of 1024 */
    int64_t out_sample_end;   /* multiple of 1024 except very last frame of file */
    int64_t total_out_samples;
    int is_very_last;

    AVPacket **out_pkts;
    int out_count;
    int out_cap;
    int err;
} AudioWorker;

static int worker_push_pkt(AudioWorker *w, AVPacket *pkt) {
    if (w->out_count == w->out_cap) {
        w->out_cap = w->out_cap ? w->out_cap * 2 : 512;
        w->out_pkts = realloc(w->out_pkts, (size_t)w->out_cap * sizeof(AVPacket *));
        if (!w->out_pkts) return -1;
    }
    w->out_pkts[w->out_count++] = pkt;
    return 0;
}

static int find_first_audio_pkt(const PacketList *pl, double target_sec) {
    int lo = 0, hi = pl->count - 1;
    int ans = 0;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        if (pl->pts_sec[mid] <= target_sec) {
            ans = mid;
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    return ans;
}

static void configure_aac_ctx(AVCodecContext *enc_ctx, const AVCodec *enc_codec,
                              int sr, const AVChannelLayout *ch_layout,
                              enum AVSampleFormat sfmt, int bitrate,
                              int use_fast_aac, int aac_at_quality) {
    enc_ctx->sample_rate = sr;
    av_channel_layout_copy(&enc_ctx->ch_layout, ch_layout);
    enc_ctx->sample_fmt = sfmt;
    enc_ctx->bit_rate = bitrate;
    enc_ctx->time_base = (AVRational){1, sr};
    enc_ctx->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
    enc_ctx->thread_count = 1;
    if (use_fast_aac) {
        av_opt_set(enc_ctx->priv_data, "aac_coder", "fast", 0);
    }
    if (strcmp(enc_codec->name, "aac_at") == 0 && aac_at_quality >= 0) {
        av_opt_set_int(enc_ctx->priv_data, "aac_at_quality", aac_at_quality, 0);
    }
}

static void *audio_worker_main(void *arg) {
    AudioWorker *w = (AudioWorker *)arg;
    const int sr = w->sample_rate;
    const int ch = w->enc_ch_layout.nb_channels;
    const int prime_frames = (w->out_sample_start > 0) ? OVERLAP_FRAMES : 0;
    const int tail_frames = (!w->is_very_last) ? OVERLAP_FRAMES : 0;

    int64_t gen_start = w->out_sample_start - (int64_t)prime_frames * AAC_FRAME_SAMPLES;
    if (gen_start < 0) gen_start = 0;
    int64_t gen_end = w->out_sample_end + (int64_t)tail_frames * AAC_FRAME_SAMPLES;
    if (gen_end > w->total_out_samples) gen_end = w->total_out_samples;
    int64_t gen_len = gen_end - gen_start;
    if (gen_len <= 0) return NULL;

    double out_t0 = (double)gen_start / (double)sr;
    double out_t1 = (double)gen_end / (double)sr;
    double in_t0 = unwarp_time(w->sm, out_t0);
    double in_t1 = unwarp_time(w->sm, out_t1);

    const double pad_sec = 0.08;
    const double dec_prime_sec = 0.25;
    double decode_from = in_t0 - pad_sec - dec_prime_sec;
    double decode_to = in_t1 + pad_sec + 0.10;

    /* 1. Decode only this worker's small input audio slice (~15-30s) */
    const AVCodec *dec = avcodec_find_decoder(w->in_apar->codec_id);
    if (!dec) { w->err = -1; return NULL; }
    AVCodecContext *dec_ctx = avcodec_alloc_context3(dec);
    if (!dec_ctx) { w->err = -1; return NULL; }
    avcodec_parameters_to_context(dec_ctx, w->in_apar);
    dec_ctx->thread_count = 1;
    if (avcodec_open2(dec_ctx, dec, NULL) < 0) {
        avcodec_free_context(&dec_ctx);
        w->err = -1;
        return NULL;
    }

    SwrContext *swr_in = NULL;
    if (swr_alloc_set_opts2(&swr_in,
                            &w->enc_ch_layout, AV_SAMPLE_FMT_FLT, sr,
                            &dec_ctx->ch_layout, dec_ctx->sample_fmt, dec_ctx->sample_rate,
                            0, NULL) < 0 || swr_init(swr_in) < 0) {
        avcodec_free_context(&dec_ctx);
        swr_free(&swr_in);
        w->err = -1;
        return NULL;
    }

    FloatBuf raw_pcm = {0};
    raw_pcm.channels = ch;
    double raw_start_sec = 0.0;
    int have_raw_start = 0;

    AVFrame *dfrm = av_frame_alloc();
    float *tmp_flt = NULL;
    int tmp_flt_cap = 0;

    int start_idx = find_first_audio_pkt(w->in_audio, decode_from);
    for (int i = start_idx; i <= w->in_audio->count; i++) {
        AVPacket *pkt = (i < w->in_audio->count) ? w->in_audio->pkts[i] : NULL;
        if (pkt && w->in_audio->pts_sec[i] > decode_to) {
            pkt = NULL;
            i = w->in_audio->count;
        }
        int r = avcodec_send_packet(dec_ctx, pkt);
        if (r < 0 && r != AVERROR(EAGAIN) && r != AVERROR_EOF) continue;
        while (1) {
            r = avcodec_receive_frame(dec_ctx, dfrm);
            if (r == AVERROR(EAGAIN) || r == AVERROR_EOF) break;
            if (r < 0) break;

            double f_sec = 0.0;
            if (dfrm->pts != AV_NOPTS_VALUE) {
                f_sec = dfrm->pts * av_q2d(w->in_atb);
            } else if (have_raw_start) {
                f_sec = raw_start_sec + (double)raw_pcm.samples / (double)sr;
            }
            if (!have_raw_start) {
                raw_start_sec = f_sec;
                have_raw_start = 1;
            }

            int out_n = swr_get_out_samples(swr_in, dfrm->nb_samples);
            if (out_n > tmp_flt_cap) {
                tmp_flt_cap = out_n + 4096;
                tmp_flt = realloc(tmp_flt, (size_t)tmp_flt_cap * (size_t)ch * sizeof(float));
            }
            uint8_t *out_planes[1] = { (uint8_t *)tmp_flt };
            int conv = swr_convert(swr_in, out_planes, out_n,
                                   (const uint8_t **)dfrm->extended_data, dfrm->nb_samples);
            if (conv > 0) fbuf_append(&raw_pcm, tmp_flt, conv);
            av_frame_unref(dfrm);
        }
        if (!pkt) break;
    }
    {
        int out_n = swr_get_out_samples(swr_in, 0);
        if (out_n > 0) {
            if (out_n > tmp_flt_cap) {
                tmp_flt_cap = out_n + 1024;
                tmp_flt = realloc(tmp_flt, (size_t)tmp_flt_cap * (size_t)ch * sizeof(float));
            }
            uint8_t *out_planes[1] = { (uint8_t *)tmp_flt };
            int conv = swr_convert(swr_in, out_planes, out_n, NULL, 0);
            if (conv > 0) fbuf_append(&raw_pcm, tmp_flt, conv);
        }
    }
    free(tmp_flt);
    av_frame_free(&dfrm);
    swr_free(&swr_in);
    avcodec_free_context(&dec_ctx);

    /* 2. Build exact output float PCM for [gen_start, gen_end) */
    float *out_pcm = calloc((size_t)gen_len * (size_t)ch, sizeof(float));
    if (!out_pcm) {
        fbuf_free(&raw_pcm);
        w->err = -1;
        return NULL;
    }

    const int xfade_samples = (sr * 4) / 1000; /* 4ms raised-cosine crossfade */
    int c0 = find_chunk(w->sm, in_t0);
    if (c0 > 0 && w->sm->items[c0 - 1].out_end > out_t0 - 0.02) c0--;
    int c1 = find_chunk(w->sm, in_t1);
    if (c1 + 1 < w->sm->count && w->sm->items[c1 + 1].out_start < out_t1 + 0.02) c1++;

    for (int ci = c0; ci <= c1; ci++) {
        const Chunk *c = &w->sm->items[ci];
        int64_t c_out_s = llround(c->out_start * sr);
        int64_t c_out_e = llround(c->out_end * sr);
        if (c_out_e <= gen_start || c_out_s >= gen_end) continue;

        int64_t need_s = c_out_s > (gen_start - xfade_samples) ? c_out_s : (gen_start - xfade_samples);
        int64_t need_e = c_out_e < (gen_end + xfade_samples) ? c_out_e : (gen_end + xfade_samples);
        if (need_e <= need_s) continue;

        double sub_in_s = c->start + ((double)(need_s - c_out_s) / (double)sr) * c->speed;
        double sub_in_e = c->start + ((double)(need_e - c_out_s) / (double)sr) * c->speed;

        double req_in_s = sub_in_s - pad_sec;
        double req_in_e = sub_in_e + pad_sec;

        int64_t idx_s = llround((req_in_s - raw_start_sec) * sr);
        int64_t idx_e = llround((req_in_e - raw_start_sec) * sr);
        int64_t slice_n = idx_e - idx_s;
        if (slice_n <= 0) continue;

        float *in_slice = calloc((size_t)slice_n * (size_t)ch, sizeof(float));
        if (!in_slice) { w->err = -1; break; }
        int64_t copy_s = idx_s < 0 ? 0 : idx_s;
        int64_t copy_e = idx_e > raw_pcm.samples ? raw_pcm.samples : idx_e;
        if (copy_e > copy_s) {
            memcpy(in_slice + (copy_s - idx_s) * ch,
                   raw_pcm.data + copy_s * ch,
                   (size_t)(copy_e - copy_s) * (size_t)ch * sizeof(float));
        }

        FloatBuf stretched = {0};
        stretched.channels = ch;
        int ar = run_atempo_chunk(in_slice, slice_n, sr, &w->enc_ch_layout, c->speed, &stretched);
        free(in_slice);
        if (ar < 0) {
            fbuf_free(&stretched);
            w->err = -1;
            break;
        }

        int64_t trim_pre = llround((pad_sec / c->speed) * sr);
        int64_t need_len = need_e - need_s;

        for (int64_t k = 0; k < need_len; k++) {
            int64_t global_s = need_s + k;
            if (global_s < gen_start || global_s >= gen_end) continue;
            int64_t dst_i = global_s - gen_start;
            int64_t src_i = trim_pre + k;
            if (src_i < 0) src_i = 0;
            if (src_i >= stretched.samples) src_i = stretched.samples - 1;
            if (src_i < 0) continue;

            int64_t from_c_start = global_s - c_out_s;
            if (ci > 0 && from_c_start >= 0 && from_c_start < xfade_samples) {
                float a = (float)from_c_start / (float)xfade_samples;
                float gain = 0.5f * (1.0f - cosf(3.14159265f * a));
                for (int j = 0; j < ch; j++) {
                    out_pcm[dst_i * ch + j] = out_pcm[dst_i * ch + j] * (1.0f - gain) +
                                              stretched.data[src_i * ch + j] * gain;
                }
            } else if (global_s >= c_out_s && global_s < c_out_e) {
                for (int j = 0; j < ch; j++) {
                    out_pcm[dst_i * ch + j] = stretched.data[src_i * ch + j];
                }
            }
        }
        fbuf_free(&stretched);
    }
    fbuf_free(&raw_pcm);
    if (w->err) {
        free(out_pcm);
        return NULL;
    }

    /* 3. Encode [gen_start, gen_end) with AAC encoder, dropping overlap frames seamlessly */
    AVCodecContext *enc_ctx = avcodec_alloc_context3(w->enc_codec);
    if (!enc_ctx) { free(out_pcm); w->err = -1; return NULL; }
    configure_aac_ctx(enc_ctx, w->enc_codec, sr, &w->enc_ch_layout,
                      w->enc_sample_fmt, w->enc_bitrate, w->use_fast_aac, w->aac_at_quality);

    if (avcodec_open2(enc_ctx, w->enc_codec, NULL) < 0) {
        avcodec_free_context(&enc_ctx);
        free(out_pcm);
        w->err = -1;
        return NULL;
    }

    SwrContext *swr_out = NULL;
    if (swr_alloc_set_opts2(&swr_out,
                            &enc_ctx->ch_layout, enc_ctx->sample_fmt, sr,
                            &w->enc_ch_layout, AV_SAMPLE_FMT_FLT, sr,
                            0, NULL) < 0 || swr_init(swr_out) < 0) {
        avcodec_free_context(&enc_ctx);
        swr_free(&swr_out);
        free(out_pcm);
        w->err = -1;
        return NULL;
    }

    int fsize = enc_ctx->frame_size > 0 ? enc_ctx->frame_size : AAC_FRAME_SAMPLES;
    AVFrame *efrm = av_frame_alloc();
    AVPacket *epkt = av_packet_alloc();

    int64_t keep_frame_start = prime_frames;
    int64_t owned_samples = w->out_sample_end - w->out_sample_start;
    int64_t keep_frames = (!w->is_very_last)
                          ? (owned_samples / fsize)
                          : ((owned_samples + fsize - 1) / fsize + 2);

    int64_t emitted_idx = 0;
    int64_t pos = 0;
    while (pos < gen_len) {
        int n = (int)((gen_len - pos) >= fsize ? fsize : (gen_len - pos));
        av_frame_unref(efrm);
        efrm->format = enc_ctx->sample_fmt;
        efrm->sample_rate = sr;
        efrm->nb_samples = (pos + n >= gen_len && (w->enc_codec->capabilities & AV_CODEC_CAP_VARIABLE_FRAME_SIZE)) ? n : fsize;
        av_channel_layout_copy(&efrm->ch_layout, &enc_ctx->ch_layout);
        efrm->pts = gen_start + pos;
        if (av_frame_get_buffer(efrm, 0) < 0) { w->err = -1; break; }

        if (n < efrm->nb_samples) {
            float *zbuf = calloc((size_t)efrm->nb_samples * (size_t)ch, sizeof(float));
            memcpy(zbuf, out_pcm + pos * ch, (size_t)n * (size_t)ch * sizeof(float));
            const uint8_t *in_p[1] = { (const uint8_t *)zbuf };
            swr_convert(swr_out, efrm->extended_data, efrm->nb_samples, in_p, efrm->nb_samples);
            free(zbuf);
        } else {
            const uint8_t *in_p[1] = { (const uint8_t *)(out_pcm + pos * ch) };
            swr_convert(swr_out, efrm->extended_data, efrm->nb_samples, in_p, n);
        }
        pos += n;

        if (avcodec_send_frame(enc_ctx, efrm) < 0) { w->err = -1; break; }
        while (1) {
            int r = avcodec_receive_packet(enc_ctx, epkt);
            if (r == AVERROR(EAGAIN) || r == AVERROR_EOF) break;
            if (r < 0) { w->err = -1; break; }
            if (emitted_idx >= keep_frame_start && emitted_idx < keep_frame_start + keep_frames) {
                AVPacket *cp = av_packet_clone(epkt);
                int64_t global_frame = (w->out_sample_start / fsize) + (emitted_idx - keep_frame_start);
                cp->pts = global_frame * fsize - enc_ctx->initial_padding;
                cp->dts = cp->pts;
                cp->duration = fsize;
                worker_push_pkt(w, cp);
            }
            emitted_idx++;
            av_packet_unref(epkt);
        }
    }

    if (!w->err) {
        avcodec_send_frame(enc_ctx, NULL);
        while (1) {
            int r = avcodec_receive_packet(enc_ctx, epkt);
            if (r == AVERROR(EAGAIN) || r == AVERROR_EOF) break;
            if (r < 0) break;
            if (emitted_idx >= keep_frame_start && emitted_idx < keep_frame_start + keep_frames) {
                AVPacket *cp = av_packet_clone(epkt);
                int64_t global_frame = (w->out_sample_start / fsize) + (emitted_idx - keep_frame_start);
                cp->pts = global_frame * fsize - enc_ctx->initial_padding;
                cp->dts = cp->pts;
                cp->duration = fsize;
                worker_push_pkt(w, cp);
            }
            emitted_idx++;
            av_packet_unref(epkt);
        }
    }

    av_packet_free(&epkt);
    av_frame_free(&efrm);
    swr_free(&swr_out);
    avcodec_free_context(&enc_ctx);
    free(out_pcm);
    return NULL;
}

/* ── SRT parser ────────────────────────────────────────────────────────── */

typedef struct {
    int64_t start_ms;
    int64_t end_ms;
    char *text;
} SrtCue;

typedef struct {
    SrtCue *items;
    int count;
    int cap;
} SrtList;

static int parse_srt_ts(const char *s, int64_t *out_ms) {
    int h, m, sec, ms;
    if (sscanf(s, "%d:%d:%d,%d", &h, &m, &sec, &ms) == 4 ||
        sscanf(s, "%d:%d:%d.%d", &h, &m, &sec, &ms) == 4) {
        *out_ms = ((int64_t)h * 3600 + (int64_t)m * 60 + sec) * 1000 + ms;
        return 0;
    }
    return -1;
}

static int load_srt(const char *path, SrtList *sl) {
    memset(sl, 0, sizeof(*sl));
    FILE *f = fopen(path, "r");
    if (!f) return -1;

    char line[4096];
    while (fgets(line, sizeof(line), f)) {
        char *arrow = strstr(line, "-->");
        if (!arrow) continue;
        int64_t s_ms = 0, e_ms = 0;
        if (parse_srt_ts(line, &s_ms) != 0) continue;
        char *rhs = arrow + 3;
        while (*rhs == ' ' || *rhs == '\t') rhs++;
        if (parse_srt_ts(rhs, &e_ms) != 0) continue;

        char text[8192];
        size_t tlen = 0;
        text[0] = '\0';
        while (fgets(line, sizeof(line), f)) {
            size_t l = strlen(line);
            while (l > 0 && (line[l - 1] == '\r' || line[l - 1] == '\n')) line[--l] = '\0';
            if (l == 0) break;
            if (tlen > 0 && tlen + 1 < sizeof(text)) text[tlen++] = '\n';
            if (tlen + l < sizeof(text)) {
                memcpy(text + tlen, line, l);
                tlen += l;
                text[tlen] = '\0';
            }
        }
        if (tlen == 0 || e_ms <= s_ms) continue;

        if (sl->count == sl->cap) {
            sl->cap = sl->cap ? sl->cap * 2 : 512;
            sl->items = realloc(sl->items, (size_t)sl->cap * sizeof(SrtCue));
        }
        sl->items[sl->count].start_ms = s_ms;
        sl->items[sl->count].end_ms = e_ms;
        sl->items[sl->count].text = strdup(text);
        sl->count++;
    }
    fclose(f);
    return 0;
}

static void free_srt(SrtList *sl) {
    for (int i = 0; i < sl->count; i++) free(sl->items[i].text);
    free(sl->items);
    memset(sl, 0, sizeof(*sl));
}

static void choose_enc_channel_layout(const AVCodec *enc, const AVChannelLayout *src, AVChannelLayout *dst) {
    const AVChannelLayout *layouts = NULL;
    int nb = 0;
    if (avcodec_get_supported_config(NULL, enc, AV_CODEC_CONFIG_CHANNEL_LAYOUT, 0,
                                     (const void **)&layouts, &nb) >= 0 && layouts && nb > 0) {
        for (int i = 0; i < nb; i++) {
            if (av_channel_layout_compare(&layouts[i], src) == 0) {
                av_channel_layout_copy(dst, &layouts[i]);
                return;
            }
        }
        for (int i = 0; i < nb; i++) {
            if (layouts[i].nb_channels == src->nb_channels) {
                av_channel_layout_copy(dst, &layouts[i]);
                return;
            }
        }
        av_channel_layout_default(dst, 2);
        return;
    }
    av_channel_layout_copy(dst, src);
}

static enum AVSampleFormat choose_enc_sample_fmt(const AVCodec *enc) {
    const enum AVSampleFormat *fmts = NULL;
    int nb = 0;
    if (avcodec_get_supported_config(NULL, enc, AV_CODEC_CONFIG_SAMPLE_FORMAT, 0,
                                     (const void **)&fmts, &nb) >= 0 && fmts && nb > 0) {
        for (int i = 0; i < nb; i++) if (fmts[i] == AV_SAMPLE_FMT_FLTP) return AV_SAMPLE_FMT_FLTP;
        for (int i = 0; i < nb; i++) if (fmts[i] == AV_SAMPLE_FMT_S16) return AV_SAMPLE_FMT_S16;
        return fmts[0];
    }
    return AV_SAMPLE_FMT_FLTP;
}

static int is_mkv_path(const char *path) {
    size_t n = strlen(path);
    if (n < 4) return 0;
    const char *ext = path + n - 4;
    return strcasecmp(ext, ".mkv") == 0 || strcasecmp(ext, ".mka") == 0;
}

static int write_srt_cue(AVFormatContext *out_fmt, AVCodecContext *sub_enc_ctx,
                         AVStream *out_s, int out_s_idx, int cue_idx, const SrtCue *cue) {
    uint8_t sbuf[16384];
    AVSubtitle sub;
    memset(&sub, 0, sizeof(sub));
    sub.format = 1;
    sub.start_display_time = 0;
    sub.end_display_time = (uint32_t)(cue->end_ms - cue->start_ms);

    AVSubtitleRect rect;
    memset(&rect, 0, sizeof(rect));
    rect.type = SUBTITLE_ASS;
    char ass_line[8192];
    char escaped[8000];
    size_t ei = 0;
    for (const char *p = cue->text; *p && ei + 2 < sizeof(escaped); p++) {
        if (*p == '\n') { escaped[ei++] = '\\'; escaped[ei++] = 'N'; }
        else escaped[ei++] = *p;
    }
    escaped[ei] = '\0';
    snprintf(ass_line, sizeof(ass_line), "%d,0,Default,,0,0,0,,%s", cue_idx, escaped);
    rect.ass = ass_line;
    AVSubtitleRect *rects[1] = { &rect };
    sub.num_rects = 1;
    sub.rects = rects;

    int enc_sz = avcodec_encode_subtitle(sub_enc_ctx, sbuf, sizeof(sbuf), &sub);
    if (enc_sz > 0) {
        AVPacket *sp = av_packet_alloc();
        av_new_packet(sp, enc_sz);
        memcpy(sp->data, sbuf, (size_t)enc_sz);
        sp->stream_index = out_s_idx;
        sp->pts = av_rescale_q(cue->start_ms, (AVRational){1, 1000}, out_s->time_base);
        sp->dts = sp->pts;
        sp->duration = av_rescale_q(cue->end_ms - cue->start_ms, (AVRational){1, 1000}, out_s->time_base);
        int r = av_interleaved_write_frame(out_fmt, sp);
        av_packet_free(&sp);
        return r;
    }
    return 0;
}

/* ── Main ──────────────────────────────────────────────────────────────── */

#ifdef FAST_SPEEDUP_LIBRARY
int fast_speedup_main(int argc, char **argv) {
#else
int main(int argc, char **argv) {
#endif
    const char *input_path = NULL;
    const char *output_path = NULL;
    const char *chunks_path = NULL;
    const char *sub_srt_path = NULL;
    const char *audio_enc_name = "auto";
    int audio_track = 0;
    int sub_copy_track = -1;
    double drop_nonref_fps = 48.0;
    int audio_bitrate = 0;
    int aac_at_quality = 2; /* fast high-quality Apple AudioToolbox AAC */
#ifdef FAST_SPEEDUP_NO_PTHREADS
    int num_threads = 1;
#else
    int num_threads = (int)sysconf(_SC_NPROCESSORS_ONLN);
    if (num_threads < 1) num_threads = 4;
#endif
    int audio_only = 0;
    int has_slice = 0;
    double slice_start = 0.0, slice_end = 0.0;
#ifdef __EMSCRIPTEN__
    double window_secs = 45.0;
#else
    double window_secs = 150.0;
#endif

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--input") == 0 && i + 1 < argc) input_path = argv[++i];
        else if (strcmp(argv[i], "--output") == 0 && i + 1 < argc) output_path = argv[++i];
        else if (strcmp(argv[i], "--chunks") == 0 && i + 1 < argc) chunks_path = argv[++i];
        else if (strcmp(argv[i], "--audio-track") == 0 && i + 1 < argc) audio_track = atoi(argv[++i]);
        else if (strcmp(argv[i], "--sub-srt") == 0 && i + 1 < argc) sub_srt_path = argv[++i];
        else if (strcmp(argv[i], "--sub-track") == 0 && i + 1 < argc) sub_copy_track = atoi(argv[++i]);
        else if (strcmp(argv[i], "--drop-nonref") == 0 && i + 1 < argc) drop_nonref_fps = atof(argv[++i]);
        else if (strcmp(argv[i], "--audio-encoder") == 0 && i + 1 < argc) audio_enc_name = argv[++i];
        else if (strcmp(argv[i], "--audio-bitrate") == 0 && i + 1 < argc) audio_bitrate = atoi(argv[++i]);
        else if (strcmp(argv[i], "--aac-at-quality") == 0 && i + 1 < argc) aac_at_quality = atoi(argv[++i]);
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) num_threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--window-secs") == 0 && i + 1 < argc) window_secs = atof(argv[++i]);
        else if (strcmp(argv[i], "--audio-only") == 0) audio_only = 1;
        else if (strcmp(argv[i], "--start") == 0 && i + 1 < argc) { slice_start = atof(argv[++i]); has_slice = 1; }
        else if (strcmp(argv[i], "--end") == 0 && i + 1 < argc) { slice_end = atof(argv[++i]); has_slice = 1; }
    }
#ifdef FAST_SPEEDUP_NO_PTHREADS
    num_threads = 1;
#else
    if (num_threads < 1) num_threads = 1;
#endif
    if (window_secs < 10.0) window_secs = 10.0;

    if (!input_path || !output_path || !chunks_path) {
        fprintf(stderr, "Usage: fast_speedup --input IN --output OUT --chunks TSV [options]\n");
        return 2;
    }

    av_log_set_level(AV_LOG_ERROR);
    int64_t t_start_us = av_gettime_relative();

    SpeedMap sm;
    if (load_chunks(chunks_path, &sm) < 0) {
        fprintf(stderr, "fast_speedup: failed to load chunks\n");
        return 1;
    }

    if (!has_slice) {
        slice_start = sm.items[0].start;
        slice_end = sm.items[sm.count - 1].end;
    }

    /* 1. Open input */
    AVFormatContext *in_fmt = NULL;
#ifdef FAST_SPEEDUP_CUSTOM_IO
    if (fs_custom_open_input(&in_fmt, input_path) < 0) {
        fprintf(stderr, "fast_speedup: cannot open input %s\n", input_path);
        free(sm.items);
        return 1;
    }
#else
    if (avformat_open_input(&in_fmt, input_path, NULL, NULL) < 0) {
        fprintf(stderr, "fast_speedup: cannot open input %s\n", input_path);
        return 1;
    }
#endif
    if (avformat_find_stream_info(in_fmt, NULL) < 0) {
        fprintf(stderr, "fast_speedup: cannot read stream info\n");
#ifdef FAST_SPEEDUP_CUSTOM_IO
        fs_custom_close_input(&in_fmt);
        free(sm.items);
#endif
        return 1;
    }

    int in_v_idx = -1, in_a_idx = -1, in_s_idx = -1;
    int a_seen = 0, s_seen = 0;
    for (unsigned i = 0; i < in_fmt->nb_streams; i++) {
        AVStream *st = in_fmt->streams[i];
        if (st->codecpar->codec_type == AVMEDIA_TYPE_VIDEO && in_v_idx < 0) {
            if (!(st->disposition & AV_DISPOSITION_ATTACHED_PIC)) in_v_idx = (int)i;
        } else if (st->codecpar->codec_type == AVMEDIA_TYPE_AUDIO) {
            if (a_seen == audio_track) in_a_idx = (int)i;
            a_seen++;
        } else if (st->codecpar->codec_type == AVMEDIA_TYPE_SUBTITLE) {
            if (s_seen == sub_copy_track) in_s_idx = (int)i;
            s_seen++;
        }
    }
    if (!audio_only && in_v_idx < 0) {
        fprintf(stderr, "fast_speedup: no video stream found\n");
        return 1;
    }
    if (in_a_idx < 0) {
        fprintf(stderr, "fast_speedup: audio track %d not found\n", audio_track);
        return 1;
    }

    for (unsigned i = 0; i < in_fmt->nb_streams; i++) {
        int keep = ((int)i == in_a_idx) ||
                   (!audio_only && (int)i == in_v_idx) ||
                   (!audio_only && sub_copy_track >= 0 && (int)i == in_s_idx);
        if (!keep) in_fmt->streams[i]->discard = AVDISCARD_ALL;
    }

    if (slice_start > 1.0) {
        int64_t seek_ts = (int64_t)((slice_start - 0.5) * AV_TIME_BASE);
        if (seek_ts < 0) seek_ts = 0;
        av_seek_frame(in_fmt, -1, seek_ts, AVSEEK_FLAG_BACKWARD);
    }

    /* 2. Probe AAC encoder extradata & initial_padding once (0.1ms) so we can open output immediately */
    const AVCodec *a_enc = NULL;
    int use_fast_aac = 0;
    if (strcmp(audio_enc_name, "auto") == 0) {
        a_enc = avcodec_find_encoder_by_name("aac_at");
        if (!a_enc) {
            a_enc = avcodec_find_encoder_by_name("aac");
            use_fast_aac = 1;
        }
    } else if (strcmp(audio_enc_name, "aac_fast") == 0) {
        a_enc = avcodec_find_encoder_by_name("aac");
        use_fast_aac = 1;
    } else {
        a_enc = avcodec_find_encoder_by_name(audio_enc_name);
    }
    if (!a_enc) a_enc = avcodec_find_encoder(AV_CODEC_ID_AAC);
    if (!a_enc) {
        fprintf(stderr, "fast_speedup: no AAC encoder available\n");
        return 1;
    }

    AVCodecParameters *in_apar = in_fmt->streams[in_a_idx]->codecpar;
    int sr = in_apar->sample_rate > 0 ? in_apar->sample_rate : 48000;
    AVChannelLayout enc_ch_layout;
    av_channel_layout_default(&enc_ch_layout, 2);
    choose_enc_channel_layout(a_enc, &in_apar->ch_layout, &enc_ch_layout);
    enum AVSampleFormat enc_sfmt = choose_enc_sample_fmt(a_enc);

    if (audio_bitrate <= 0) {
        int ch = enc_ch_layout.nb_channels;
        audio_bitrate = ch * 64000;
        if (audio_bitrate < 128000) audio_bitrate = 128000;
        if (audio_bitrate > 512000) audio_bitrate = 512000;
    }

    AVCodecContext *probe_enc = avcodec_alloc_context3(a_enc);
    configure_aac_ctx(probe_enc, a_enc, sr, &enc_ch_layout, enc_sfmt,
                      audio_bitrate, use_fast_aac, aac_at_quality);
    if (avcodec_open2(probe_enc, a_enc, NULL) < 0) {
        fprintf(stderr, "fast_speedup: cannot open audio encoder %s\n", a_enc->name);
        return 1;
    }

    /* 3. Open output container immediately with moov_size reservation (zero 2nd-pass rewrite!) */
    AVFormatContext *out_fmt = NULL;
    if (avformat_alloc_output_context2(&out_fmt, NULL, NULL, output_path) < 0 || !out_fmt) {
        fprintf(stderr, "fast_speedup: cannot allocate output context for %s\n", output_path);
        return 1;
    }
    int is_mkv = is_mkv_path(output_path);

    AVStream *out_v = NULL;
    int out_v_idx = -1;
    int nal_len_size = 0;
    double src_fps = 24.0;
    if (!audio_only) {
        AVStream *in_v = in_fmt->streams[in_v_idx];
        out_v = avformat_new_stream(out_fmt, NULL);
        out_v_idx = out_v->index;
        avcodec_parameters_copy(out_v->codecpar, in_v->codecpar);
        if (!is_mkv && out_v->codecpar->codec_id == AV_CODEC_ID_HEVC) {
            out_v->codecpar->codec_tag = MKTAG('h', 'v', 'c', '1');
        } else {
            out_v->codecpar->codec_tag = 0;
        }
        out_v->time_base = (AVRational){1, 90000};
        out_v->sample_aspect_ratio = in_v->sample_aspect_ratio;
        nal_len_size = get_nal_len_size(in_v->codecpar);
        if (in_v->avg_frame_rate.num > 0 && in_v->avg_frame_rate.den > 0) src_fps = av_q2d(in_v->avg_frame_rate);
        else if (in_v->r_frame_rate.num > 0 && in_v->r_frame_rate.den > 0) src_fps = av_q2d(in_v->r_frame_rate);
        if (src_fps < 1.0 || src_fps > 240.0) src_fps = 24.0;
    }

    AVStream *out_a = avformat_new_stream(out_fmt, NULL);
    int out_a_idx = out_a->index;
    avcodec_parameters_from_context(out_a->codecpar, probe_enc);
    out_a->codecpar->codec_tag = 0;
    out_a->time_base = (AVRational){1, sr};
    out_a->disposition = AV_DISPOSITION_DEFAULT;
    avcodec_free_context(&probe_enc);

    AVStream *out_s = NULL;
    int out_s_idx = -1;
    AVCodecContext *sub_enc_ctx = NULL;
    SrtList srt_cues = {0};

    if (!audio_only && sub_srt_path) {
        if (load_srt(sub_srt_path, &srt_cues) == 0 && srt_cues.count > 0) {
            enum AVCodecID sub_cid = is_mkv ? AV_CODEC_ID_SUBRIP : AV_CODEC_ID_MOV_TEXT;
            const AVCodec *s_enc = avcodec_find_encoder(sub_cid);
            if (s_enc) {
                sub_enc_ctx = avcodec_alloc_context3(s_enc);
                sub_enc_ctx->time_base = (AVRational){1, 1000};
                static const char ass_hdr[] =
                    "[Script Info]\r\n"
                    "ScriptType: v4.00+\r\n"
                    "PlayResX: 384\r\n"
                    "PlayResY: 288\r\n"
                    "ScaledBorderAndShadow: yes\r\n"
                    "\r\n"
                    "[V4+ Styles]\r\n"
                    "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\r\n"
                    "Style: Default,Arial,16,&Hffffff,&Hffffff,&H0,&H0,0,0,0,0,100,100,0,0,1,1,0,2,10,10,10,1\r\n"
                    "\r\n"
                    "[Events]\r\n"
                    "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\r\n";
                sub_enc_ctx->subtitle_header = av_mallocz(sizeof(ass_hdr) + AV_INPUT_BUFFER_PADDING_SIZE);
                memcpy(sub_enc_ctx->subtitle_header, ass_hdr, sizeof(ass_hdr) - 1);
                sub_enc_ctx->subtitle_header_size = (int)(sizeof(ass_hdr) - 1);
                if (!is_mkv && in_v_idx >= 0) {
                    sub_enc_ctx->width = in_fmt->streams[in_v_idx]->codecpar->width;
                    sub_enc_ctx->height = in_fmt->streams[in_v_idx]->codecpar->height / 6;
                    if (sub_enc_ctx->height < 60) sub_enc_ctx->height = 60;
                }
                int s_open = avcodec_open2(sub_enc_ctx, s_enc, NULL);
                if (s_open == 0) {
                    out_s = avformat_new_stream(out_fmt, NULL);
                    out_s_idx = out_s->index;
                    avcodec_parameters_from_context(out_s->codecpar, sub_enc_ctx);
                    out_s->codecpar->codec_tag = is_mkv ? 0 : MKTAG('t', 'x', '3', 'g');
                    out_s->time_base = (AVRational){1, 1000};
                    out_s->disposition = AV_DISPOSITION_DEFAULT | AV_DISPOSITION_FORCED;
                    av_dict_set(&out_s->metadata, "language", "eng", 0);
                } else {
                    fprintf(stderr, "fast_speedup: warning: subtitle encoder %s open failed (%d)\n", s_enc->name, s_open);
                    avcodec_free_context(&sub_enc_ctx);
                }
            }
        }
    } else if (!audio_only && sub_copy_track >= 0 && in_s_idx >= 0 && is_mkv) {
        AVStream *in_s = in_fmt->streams[in_s_idx];
        out_s = avformat_new_stream(out_fmt, NULL);
        out_s_idx = out_s->index;
        avcodec_parameters_copy(out_s->codecpar, in_s->codecpar);
        out_s->codecpar->codec_tag = 0;
        out_s->time_base = (AVRational){1, 1000};
        out_s->disposition = AV_DISPOSITION_DEFAULT | AV_DISPOSITION_FORCED;
        av_dict_copy(&out_s->metadata, in_s->metadata, 0);
    }

#ifdef FAST_SPEEDUP_CUSTOM_IO
    if (fs_custom_open_output(out_fmt, output_path) < 0) {
        fprintf(stderr, "fast_speedup: cannot open output %s\n", output_path);
        return 1;
    }
#else
    if (!(out_fmt->oformat->flags & AVFMT_NOFILE)) {
        if (avio_open(&out_fmt->pb, output_path, AVIO_FLAG_WRITE) < 0) {
            fprintf(stderr, "fast_speedup: cannot open output %s\n", output_path);
            return 1;
        }
    }
#endif

    AVDictionary *mux_opts = NULL;
    if (!is_mkv && !audio_only) {
        /* Reserve moov space at file front: ~2.5 KB/s of output (min 512 KB, max 32 MB) */
        int64_t est_moov = (int64_t)(sm.total_out * 2800.0) + 524288;
        if (est_moov > 33554432) est_moov = 33554432;
        char mbuf[32];
        snprintf(mbuf, sizeof(mbuf), "%lld", (long long)est_moov);
        av_dict_set(&mux_opts, "moov_size", mbuf, 0);
    }
    if (avformat_write_header(out_fmt, &mux_opts) < 0) {
        fprintf(stderr, "fast_speedup: avformat_write_header failed\n");
        return 1;
    }
    av_dict_free(&mux_opts);

    /* 4. Streaming windowed loop (bounded RAM) */
    AVRational v_tb = (!audio_only && in_v_idx >= 0) ? in_fmt->streams[in_v_idx]->time_base : (AVRational){1, 1000};
    AVRational a_tb = in_fmt->streams[in_a_idx]->time_base;
    AVRational s_tb = (in_s_idx >= 0) ? in_fmt->streams[in_s_idx]->time_base : (AVRational){1, 1000};

    int64_t total_out_samples = llround(sm.total_out * sr);
    int64_t total_aac_frames = (total_out_samples + AAC_FRAME_SAMPLES - 1) / AAC_FRAME_SAMPLES;
    /* window_secs per window, aligned to AAC frames */
    int64_t window_frames = (int64_t)((window_secs * sr) / AAC_FRAME_SAMPLES);
    if (window_frames < 256) window_frames = 256;

    PacketList v_pkts = {0}, a_pkts = {0}, s_pkts = {0};
    AVPacket *rpkt = av_packet_alloc();
    int input_eof = 0;
    int got_v_keyframe = (slice_start <= 1.0);
    double last_a_sec = -1e9, last_v_sec = -1e9;
    double read_stop_final = slice_end + 1.5;

    int64_t v_kept = 0, v_dropped = 0, a_written = 0;
    int64_t prev_v_dts = INT64_MIN;
    int64_t prev_s_dts = INT64_MIN;
    double last_in_v_dts_sec = slice_start - 1.0;
    int next_srt_idx = 0;
    double mkv_shift_s = 0.0;
    int mkv_shift_computed = 0;

    int64_t t_demux_us = 0, t_audio_us = 0, t_mux_us = 0;

    AudioWorker *workers = calloc((size_t)num_threads, sizeof(AudioWorker));
#ifndef FAST_SPEEDUP_NO_PTHREADS
    pthread_t *tids = calloc((size_t)num_threads, sizeof(pthread_t));
#endif

    for (int64_t wf_start = 0; wf_start < total_aac_frames; wf_start += window_frames) {
        int64_t wf_end = wf_start + window_frames;
        int is_last_window = 0;
        if (wf_end >= total_aac_frames) {
            wf_end = total_aac_frames;
            is_last_window = 1;
        }

        double win_out_end = (double)(wf_end * AAC_FRAME_SAMPLES) / (double)sr;
        double need_in_end = is_last_window ? read_stop_final : (unwarp_time(&sm, win_out_end + 0.5) + 1.0);
        if (need_in_end > read_stop_final) need_in_end = read_stop_final;

        /* 4a. Read from input until audio (and video) cover this window */
        int64_t td0 = av_gettime_relative();
        while (!input_eof) {
            if (!is_last_window && last_a_sec >= need_in_end && (audio_only || last_v_sec >= need_in_end)) {
                break;
            }
            int r = av_read_frame(in_fmt, rpkt);
            if (r < 0) {
                input_eof = 1;
                break;
            }
            if (rpkt->stream_index == in_v_idx && !audio_only) {
                int64_t ts = (rpkt->pts != AV_NOPTS_VALUE) ? rpkt->pts : rpkt->dts;
                double sec = (ts != AV_NOPTS_VALUE) ? ts * av_q2d(v_tb) : (last_v_sec > -1e8 ? last_v_sec : 0.0);
                if (!got_v_keyframe) {
                    if (rpkt->flags & AV_PKT_FLAG_KEY) got_v_keyframe = 1;
                    else { av_packet_unref(rpkt); continue; }
                }
                last_v_sec = sec;
                if (sec <= read_stop_final) {
                    pktlist_push(&v_pkts, rpkt, sec);
                }
            } else if (rpkt->stream_index == in_a_idx) {
                int64_t ts = (rpkt->pts != AV_NOPTS_VALUE) ? rpkt->pts : rpkt->dts;
                double sec = (ts != AV_NOPTS_VALUE) ? ts * av_q2d(a_tb) : (last_a_sec > -1e8 ? last_a_sec : 0.0);
                last_a_sec = sec;
                if (sec >= slice_start - 2.0 && sec <= read_stop_final) {
                    pktlist_push(&a_pkts, rpkt, sec);
                }
            } else if (rpkt->stream_index == in_s_idx && !audio_only && sub_copy_track >= 0) {
                int64_t ts = (rpkt->pts != AV_NOPTS_VALUE) ? rpkt->pts : rpkt->dts;
                double sec = (ts != AV_NOPTS_VALUE) ? ts * av_q2d(s_tb) : 0.0;
                if (sec >= slice_start - 5.0 && sec <= read_stop_final) {
                    pktlist_push(&s_pkts, rpkt, sec);
                }
            }
            av_packet_unref(rpkt);
            if (is_last_window && last_a_sec > read_stop_final && (audio_only || last_v_sec > read_stop_final)) {
                input_eof = 1;
                break;
            }
        }
        t_demux_us += av_gettime_relative() - td0;

        /* 4b. Process this window's audio across N threads in parallel */
        int64_t ta0 = av_gettime_relative();
        int64_t w_nframes = wf_end - wf_start;
        int nw = num_threads;
        if (w_nframes < nw * 24) {
            nw = (int)(w_nframes / 24);
            if (nw < 1) nw = 1;
        }
        int64_t fpw = w_nframes / nw;

        for (int i = 0; i < nw; i++) {
            AudioWorker *w = &workers[i];
            memset(w, 0, sizeof(*w));
            w->sm = &sm;
            w->in_audio = &a_pkts;
            w->in_apar = in_apar;
            w->in_atb = a_tb;
            w->enc_codec = a_enc;
            w->enc_bitrate = audio_bitrate;
            w->enc_sample_fmt = enc_sfmt;
            av_channel_layout_copy(&w->enc_ch_layout, &enc_ch_layout);
            w->sample_rate = sr;
            w->use_fast_aac = use_fast_aac;
            w->aac_at_quality = aac_at_quality;

            int64_t f0 = wf_start + (int64_t)i * fpw;
            int64_t f1 = (i + 1 < nw) ? (wf_start + (int64_t)(i + 1) * fpw) : wf_end;
            w->out_sample_start = f0 * AAC_FRAME_SAMPLES;
            w->is_very_last = (is_last_window && i + 1 == nw);
            w->out_sample_end = w->is_very_last ? total_out_samples : (f1 * AAC_FRAME_SAMPLES);
            w->total_out_samples = total_out_samples;
#ifndef FAST_SPEEDUP_NO_PTHREADS
            if (nw > 1) {
                pthread_create(&tids[i], NULL, audio_worker_main, w);
            } else {
                audio_worker_main(w);
            }
#else
            audio_worker_main(w);
#endif
        }

        int audio_err = 0;
        for (int i = 0; i < nw; i++) {
#ifndef FAST_SPEEDUP_NO_PTHREADS
            if (nw > 1) pthread_join(tids[i], NULL);
#endif
            if (workers[i].err) audio_err = 1;
        }
        t_audio_us += av_gettime_relative() - ta0;
        if (audio_err) {
            fprintf(stderr, "fast_speedup: audio worker failed\n");
            return 1;
        }

        /* 4c. Mux this window's video, audio, and subtitles to disk and free packets immediately */
        int64_t tm0 = av_gettime_relative();

        if (!audio_only && out_v) {
            if (is_mkv && !mkv_shift_computed && v_pkts.count > 0) {
                double min_ts = 0.0;
                int lim = v_pkts.count < 32 ? v_pkts.count : 32;
                for (int i = 0; i < lim; i++) {
                    AVPacket *vp = v_pkts.pkts[i];
                    double p_s = (vp->pts != AV_NOPTS_VALUE) ? vp->pts * av_q2d(v_tb) : v_pkts.pts_sec[i];
                    double op = warp_time(&sm, p_s);
                    if (op < min_ts) min_ts = op;
                    if (vp->dts != AV_NOPTS_VALUE) {
                        double od = warp_time(&sm, vp->dts * av_q2d(v_tb));
                        if (od < min_ts) min_ts = od;
                    }
                }
                mkv_shift_s = (min_ts < 0.0) ? -min_ts : 0.0;
                mkv_shift_computed = 1;
            }
            AVRational vtb = out_v->time_base;
            double vtb_inv = (double)vtb.den / (double)vtb.num;
            double v_in_cut = is_last_window ? (slice_end + 0.05) : unwarp_time(&sm, win_out_end);
            int consumed_v = 0;

            for (int i = 0; i < v_pkts.count; i++) {
                AVPacket *vp = v_pkts.pkts[i];
                double in_pts_s = (vp->pts != AV_NOPTS_VALUE) ? vp->pts * av_q2d(v_tb) : v_pkts.pts_sec[i];
                if (!is_last_window && in_pts_s >= v_in_cut) break;
                consumed_v = i + 1;

                double in_dts_s;
                if (vp->dts != AV_NOPTS_VALUE) {
                    in_dts_s = vp->dts * av_q2d(v_tb);
                } else {
                    /* Look ahead for first valid DTS to synthesize exact B-frame decode offset */
                    int found_k = -1;
                    for (int k = i + 1; k < v_pkts.count && k <= i + 16; k++) {
                        if (v_pkts.pkts[k]->dts != AV_NOPTS_VALUE) {
                            found_k = k;
                            break;
                        }
                    }
                    if (found_k >= 0) {
                        in_dts_s = v_pkts.pkts[found_k]->dts * av_q2d(v_tb) - (double)(found_k - i) / src_fps;
                    } else if (v_kept > 0) {
                        in_dts_s = last_in_v_dts_sec + (1.0 / src_fps);
                    } else {
                        in_dts_s = in_pts_s;
                    }
                }
                last_in_v_dts_sec = in_dts_s;
                if (in_pts_s > slice_end + 0.05) continue;

                if (drop_nonref_fps > 0.0 && in_pts_s >= slice_start) {
                    double sp = speed_at(&sm, in_pts_s);
                    if (src_fps * sp > drop_nonref_fps &&
                        !near_slow_chunk(&sm, in_pts_s, 0.15, drop_nonref_fps / src_fps) &&
                        is_packet_nonref(out_v->codecpar->codec_id, nal_len_size, vp)) {
                        v_dropped++;
                        continue;
                    }
                }

                double out_pts_s = warp_time(&sm, in_pts_s) + mkv_shift_s;
                double out_dts_s = warp_time(&sm, in_dts_s) + mkv_shift_s;
                if (out_dts_s > out_pts_s && in_dts_s <= in_pts_s) out_dts_s = out_pts_s;

                int64_t out_pts = llround(out_pts_s * vtb_inv);
                int64_t out_dts = llround(out_dts_s * vtb_inv);
                if (prev_v_dts != INT64_MIN && out_dts <= prev_v_dts) out_dts = prev_v_dts + 1;
                if (out_pts < out_dts) out_pts = out_dts;
                prev_v_dts = out_dts;

                double sp = speed_at(&sm, in_pts_s);
                double in_dur_s = (vp->duration > 0) ? (vp->duration * av_q2d(v_tb)) : (1.0 / src_fps);
                int64_t out_dur = llround((in_dur_s / sp) * vtb_inv);
                if (out_dur < 1) out_dur = 1;

                vp->stream_index = out_v_idx;
                vp->pts = out_pts;
                vp->dts = out_dts;
                vp->duration = out_dur;
                vp->pos = -1;

                if (av_interleaved_write_frame(out_fmt, vp) < 0) {
                    fprintf(stderr, "fast_speedup: error writing video packet\n");
                    return 1;
                }
                v_kept++;
            }
            /* Free consumed video packets, keep remaining for next window */
            for (int i = 0; i < consumed_v; i++) av_packet_free(&v_pkts.pkts[i]);
            int rem_v = v_pkts.count - consumed_v;
            if (rem_v > 0) {
                memmove(v_pkts.pkts, v_pkts.pkts + consumed_v, (size_t)rem_v * sizeof(AVPacket *));
                memmove(v_pkts.pts_sec, v_pkts.pts_sec + consumed_v, (size_t)rem_v * sizeof(double));
            }
            v_pkts.count = rem_v;
        }

        /* Write this window's audio packets */
        AVRational atb = out_a->time_base;
        int64_t a_shift_samples = llround(mkv_shift_s * sr);
        for (int i = 0; i < nw; i++) {
            for (int j = 0; j < workers[i].out_count; j++) {
                AVPacket *ap = workers[i].out_pkts[j];
                ap->stream_index = out_a_idx;
                ap->pts = av_rescale_q(ap->pts + a_shift_samples, (AVRational){1, sr}, atb);
                ap->dts = av_rescale_q(ap->dts + a_shift_samples, (AVRational){1, sr}, atb);
                ap->duration = av_rescale_q(ap->duration, (AVRational){1, sr}, atb);
                ap->pos = -1;
                if (av_interleaved_write_frame(out_fmt, ap) < 0) {
                    fprintf(stderr, "fast_speedup: error writing audio packet\n");
                    return 1;
                }
                av_packet_free(&workers[i].out_pkts[j]);
                a_written++;
            }
            free(workers[i].out_pkts);
            av_channel_layout_uninit(&workers[i].enc_ch_layout);
        }

        /* Write subtitles for this window */
        if (!audio_only && out_s) {
            if (sub_enc_ctx && srt_cues.count > 0) {
                int64_t win_ms = is_last_window ? INT64_MAX : llround(win_out_end * 1000.0);
                int64_t s_shift_ms = llround(mkv_shift_s * 1000.0);
                while (next_srt_idx < srt_cues.count && srt_cues.items[next_srt_idx].start_ms <= win_ms) {
                    SrtCue shifted = srt_cues.items[next_srt_idx];
                    shifted.start_ms += s_shift_ms;
                    shifted.end_ms += s_shift_ms;
                    write_srt_cue(out_fmt, sub_enc_ctx, out_s, out_s_idx, next_srt_idx, &shifted);
                    next_srt_idx++;
                }
                if (is_last_window && !is_mkv && srt_cues.count > 0) {
                    int64_t end_ms = srt_cues.items[srt_cues.count - 1].end_ms + s_shift_ms;
                    AVPacket *ep = av_packet_alloc();
                    av_new_packet(ep, 2);
                    ep->data[0] = 0; ep->data[1] = 0;
                    ep->stream_index = out_s_idx;
                    ep->pts = av_rescale_q(end_ms, (AVRational){1, 1000}, out_s->time_base);
                    ep->dts = ep->pts;
                    ep->duration = 1;
                    av_interleaved_write_frame(out_fmt, ep);
                    av_packet_free(&ep);
                }
            } else if (sub_copy_track >= 0 && is_mkv) {
                AVRational stb = out_s->time_base;
                double stb_inv = (double)stb.den / (double)stb.num;
                double s_in_cut = is_last_window ? (slice_end + 0.05) : unwarp_time(&sm, win_out_end);
                int consumed_s = 0;
                for (int i = 0; i < s_pkts.count; i++) {
                    AVPacket *sp = s_pkts.pkts[i];
                    double in_pts_s = (sp->pts != AV_NOPTS_VALUE) ? sp->pts * av_q2d(s_tb) : s_pkts.pts_sec[i];
                    if (!is_last_window && in_pts_s >= s_in_cut) break;
                    consumed_s = i + 1;
                    if (in_pts_s < slice_start - 0.05 || in_pts_s > slice_end + 0.05) continue;
                    double out_pts_s = warp_time(&sm, in_pts_s) + mkv_shift_s;
                    if (out_pts_s < 0.0) out_pts_s = 0.0;
                    int64_t out_pts = llround(out_pts_s * stb_inv);
                    if (prev_s_dts != INT64_MIN && out_pts < prev_s_dts) out_pts = prev_s_dts;
                    prev_s_dts = out_pts;
                    sp->stream_index = out_s_idx;
                    sp->pts = out_pts;
                    sp->dts = out_pts;
                    if (sp->duration > 0) {
                        double d_s = sp->duration * av_q2d(s_tb) / speed_at(&sm, in_pts_s);
                        sp->duration = llround(d_s * stb_inv);
                    }
                    sp->pos = -1;
                    av_interleaved_write_frame(out_fmt, sp);
                }
                for (int i = 0; i < consumed_s; i++) av_packet_free(&s_pkts.pkts[i]);
                int rem_s = s_pkts.count - consumed_s;
                if (rem_s > 0) {
                    memmove(s_pkts.pkts, s_pkts.pkts + consumed_s, (size_t)rem_s * sizeof(AVPacket *));
                    memmove(s_pkts.pts_sec, s_pkts.pts_sec + consumed_s, (size_t)rem_s * sizeof(double));
                }
                s_pkts.count = rem_s;
            }
        }

        /* Trim consumed audio packets, keeping 1.5s carry-over for next window's MDCT priming */
        if (!is_last_window) {
            double keep_from = unwarp_time(&sm, win_out_end) - 1.5;
            pktlist_trim_before(&a_pkts, keep_from);
        } else {
            pktlist_clear(&a_pkts);
        }

        t_mux_us += av_gettime_relative() - tm0;

        /* Emit progress for GUI (frame=<kept>) and TVRotate (time=HH:MM:SS.xx) */
        if (!audio_only) {
            double prog_s = is_last_window ? sm.total_out : win_out_end;
            int ph = (int)(prog_s / 3600.0);
            int pm = (int)(fmod(prog_s, 3600.0) / 60.0);
            double ps = fmod(prog_s, 60.0);
            fprintf(stderr, "frame=%lld time=%02d:%02d:%05.2f\r", (long long)v_kept, ph, pm, ps);
            fflush(stderr);
#ifdef FAST_SPEEDUP_CUSTOM_IO
            double frac = sm.total_out > 0.0 ? (prog_s / sm.total_out) : 1.0;
            if (frac > 0.999 && !is_last_window) frac = 0.999;
            fs_custom_progress(frac, v_kept, prog_s, sm.total_out);
#endif
        }
    }

    int64_t tt0 = av_gettime_relative();
    av_write_trailer(out_fmt);
#ifdef FAST_SPEEDUP_CUSTOM_IO
    fs_custom_close_output(out_fmt);
#else
    if (!(out_fmt->oformat->flags & AVFMT_NOFILE)) {
        avio_closep(&out_fmt->pb);
    }
#endif
    t_mux_us += av_gettime_relative() - tt0;

    double total_s = (av_gettime_relative() - t_start_us) / 1e6;
    fprintf(stderr, "\nfast_speedup: ok total=%.2fs (demux=%.2fs audio=%.2fs mux=%.2fs) video_kept=%lld video_dropped=%lld audio_pkts=%lld enc=%s\n",
            total_s, t_demux_us / 1e6, t_audio_us / 1e6, t_mux_us / 1e6,
            (long long)v_kept, (long long)v_dropped, (long long)a_written, a_enc->name);

    av_packet_free(&rpkt);
    if (sub_enc_ctx) avcodec_free_context(&sub_enc_ctx);
    free_srt(&srt_cues);
    avformat_free_context(out_fmt);
    free(workers);
#ifndef FAST_SPEEDUP_NO_PTHREADS
    free(tids);
#endif
    av_channel_layout_uninit(&enc_ch_layout);
    pktlist_free(&v_pkts);
    pktlist_free(&a_pkts);
    pktlist_free(&s_pkts);
#ifdef FAST_SPEEDUP_CUSTOM_IO
    fs_custom_close_input(&in_fmt);
#else
    avformat_close_input(&in_fmt);
#endif
    free(sm.items);
    return 0;
}
