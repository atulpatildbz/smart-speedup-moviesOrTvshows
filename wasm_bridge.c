/*
 * wasm_bridge.c — WebAssembly bridge for fast_speedup.c.
 *
 * Provides:
 *  - Custom 64-bit streaming AVIOContext input (backed by JS FileReaderSync / File.slice)
 *  - Custom 64-bit streaming AVIOContext output (backed by JS OPFS FileSystemSyncAccessHandle
 *    or chunked buffer fallback — O(1) RAM even on multi-GB 4K movies!)
 *  - wasm_probe(): fast container/track inspection returning JSON
 *  - wasm_extract_subs(): embedded SRT/ASS/MOV_TEXT/WebVTT AND binary PGS extraction
 *  - wasm_speedup(): invokes fast_speedup_main() with streaming I/O and progress callbacks
 */

#include <emscripten.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/avutil.h>
#include <libavutil/dict.h>
#include <libavutil/mathematics.h>

extern int fast_speedup_main(int argc, char **argv);

/* ── JS streaming I/O callbacks (always called on the worker main thread) ─ */

EM_JS(int, js_in_read, (uint8_t *buf, int buf_size), {
    return Module._io.readIn(buf, buf_size);
});

EM_JS(int64_t, js_in_seek, (int64_t offset, int whence), {
    return BigInt(Module._io.seekIn(Number(offset), whence));
});

EM_JS(int, js_out_read, (uint8_t *buf, int buf_size), {
    return Module._io.readOut(buf, buf_size);
});

EM_JS(int, js_out_write, (const uint8_t *buf, int buf_size), {
    return Module._io.writeOut(buf, buf_size);
});

EM_JS(int64_t, js_out_seek, (int64_t offset, int whence), {
    return BigInt(Module._io.seekOut(Number(offset), whence));
});

EM_JS(void, js_on_progress, (double frac, double v_kept, double prog_s, double total_s), {
    if (Module._io && Module._io.onProgress) {
        Module._io.onProgress(frac, v_kept, prog_s, total_s);
    }
});

/* ── Custom AVIOContext wrappers ───────────────────────────────────────── */

#define CUSTOM_AVIO_BUFSIZE (512 * 1024)

static int cb_in_read(void *opaque, uint8_t *buf, int buf_size) {
    (void)opaque;
    int n = js_in_read(buf, buf_size);
    return n <= 0 ? AVERROR_EOF : n;
}

static int64_t cb_in_seek(void *opaque, int64_t offset, int whence) {
    (void)opaque;
    if (whence & AVSEEK_SIZE) {
        return js_in_seek(0, 0x10000);
    }
    int w = whence & ~AVSEEK_FORCE;
    return js_in_seek(offset, w);
}

static int cb_out_read(void *opaque, uint8_t *buf, int buf_size) {
    (void)opaque;
    int n = js_out_read(buf, buf_size);
    return n <= 0 ? AVERROR_EOF : n;
}

static int cb_out_write(void *opaque, const uint8_t *buf, int buf_size) {
    (void)opaque;
    int n = js_out_write(buf, buf_size);
    return n < 0 ? AVERROR(EIO) : n;
}

static int64_t cb_out_seek(void *opaque, int64_t offset, int whence) {
    (void)opaque;
    if (whence & AVSEEK_SIZE) {
        return js_out_seek(0, 0x10000);
    }
    int w = whence & ~AVSEEK_FORCE;
    return js_out_seek(offset, w);
}

int fs_custom_open_input(AVFormatContext **out_fmt, const char *path) {
    js_in_seek(0, SEEK_SET);
    AVFormatContext *fmt = avformat_alloc_context();
    if (!fmt) return -1;
    uint8_t *buf = av_malloc(CUSTOM_AVIO_BUFSIZE);
    if (!buf) {
        avformat_free_context(fmt);
        return -1;
    }
    AVIOContext *pb = avio_alloc_context(buf, CUSTOM_AVIO_BUFSIZE, 0, NULL,
                                         cb_in_read, NULL, cb_in_seek);
    if (!pb) {
        av_free(buf);
        avformat_free_context(fmt);
        return -1;
    }
    pb->seekable = AVIO_SEEKABLE_NORMAL;
    fmt->pb = pb;
    fmt->flags |= AVFMT_FLAG_CUSTOM_IO;
    int ret = avformat_open_input(&fmt, path, NULL, NULL);
    if (ret < 0) {
        if (fmt) {
            if (fmt->pb) {
                av_freep(&fmt->pb->buffer);
                avio_context_free(&fmt->pb);
            }
            avformat_free_context(fmt);
        }
        return ret;
    }
    *out_fmt = fmt;
    return 0;
}

void fs_custom_close_input(AVFormatContext **fmt) {
    if (!fmt || !*fmt) return;
    AVIOContext *pb = (*fmt)->pb;
    avformat_close_input(fmt);
    if (pb) {
        av_freep(&pb->buffer);
        avio_context_free(&pb);
    }
}

int fs_custom_open_output(AVFormatContext *out_fmt, const char *path) {
    (void)path;
    js_out_seek(0, SEEK_SET);
    uint8_t *buf = av_malloc(CUSTOM_AVIO_BUFSIZE);
    if (!buf) return -1;
    AVIOContext *pb = avio_alloc_context(buf, CUSTOM_AVIO_BUFSIZE, 1, NULL,
                                         cb_out_read, cb_out_write, cb_out_seek);
    if (!pb) {
        av_free(buf);
        return -1;
    }
    pb->seekable = AVIO_SEEKABLE_NORMAL;
    out_fmt->pb = pb;
    out_fmt->flags |= AVFMT_FLAG_CUSTOM_IO;
    return 0;
}

void fs_custom_close_output(AVFormatContext *out_fmt) {
    if (!out_fmt || !out_fmt->pb) return;
    avio_flush(out_fmt->pb);
    AVIOContext *pb = out_fmt->pb;
    out_fmt->pb = NULL;
    av_freep(&pb->buffer);
    avio_context_free(&pb);
}

void fs_custom_progress(double prog_frac, int64_t v_kept, double prog_s, double total_s) {
    js_on_progress(prog_frac, (double)v_kept, prog_s, total_s);
}

/* ── Growable string buffer ────────────────────────────────────────────── */

typedef struct {
    char *data;
    size_t len;
    size_t cap;
} StrBuf;

static int sb_reserve(StrBuf *sb, size_t extra) {
    if (sb->len + extra + 1 <= sb->cap) return 0;
    size_t ncap = sb->cap ? sb->cap * 2 : 4096;
    while (ncap < sb->len + extra + 1) ncap *= 2;
    char *nd = realloc(sb->data, ncap);
    if (!nd) return -1;
    sb->data = nd;
    sb->cap = ncap;
    return 0;
}

static int sb_append_n(StrBuf *sb, const char *s, size_t n) {
    if (sb_reserve(sb, n) < 0) return -1;
    memcpy(sb->data + sb->len, s, n);
    sb->len += n;
    sb->data[sb->len] = '\0';
    return 0;
}

static int sb_append(StrBuf *sb, const char *s) {
    return sb_append_n(sb, s, strlen(s));
}

static int sb_append_json_str(StrBuf *sb, const char *s) {
    if (!s) s = "";
    sb_append_n(sb, "\"", 1);
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        char esc[8];
        if (*p == '"') sb_append_n(sb, "\\\"", 2);
        else if (*p == '\\') sb_append_n(sb, "\\\\", 2);
        else if (*p == '\n') sb_append_n(sb, "\\n", 2);
        else if (*p == '\r') sb_append_n(sb, "\\r", 2);
        else if (*p == '\t') sb_append_n(sb, "\\t", 2);
        else if (*p < 0x20) {
            int n = snprintf(esc, sizeof(esc), "\\u%04x", *p);
            sb_append_n(sb, esc, (size_t)n);
        } else {
            sb_append_n(sb, (const char *)p, 1);
        }
    }
    sb_append_n(sb, "\"", 1);
    return 0;
}

/* ── Exported API: Probe media ─────────────────────────────────────────── */

EMSCRIPTEN_KEEPALIVE
char *wasm_probe(const char *filename) {
    av_log_set_level(AV_LOG_ERROR);
    AVFormatContext *fmt = NULL;
    if (fs_custom_open_input(&fmt, filename ? filename : "input.mkv") < 0) {
        return NULL;
    }
    if (avformat_find_stream_info(fmt, NULL) < 0) {
        fs_custom_close_input(&fmt);
        return NULL;
    }

    double duration = (fmt->duration != AV_NOPTS_VALUE && fmt->duration > 0)
                      ? (double)fmt->duration / (double)AV_TIME_BASE
                      : 0.0;

    int width = 0, height = 0;
    double fps = 24.0;
    const char *v_codec = "";
    int has_video = 0;

    for (unsigned i = 0; i < fmt->nb_streams; i++) {
        AVStream *st = fmt->streams[i];
        if (st->codecpar->codec_type == AVMEDIA_TYPE_VIDEO &&
            !(st->disposition & AV_DISPOSITION_ATTACHED_PIC)) {
            has_video = 1;
            width = st->codecpar->width;
            height = st->codecpar->height;
            const AVCodecDescriptor *desc = avcodec_descriptor_get(st->codecpar->codec_id);
            v_codec = desc ? desc->name : "unknown";
            if (st->avg_frame_rate.num > 0 && st->avg_frame_rate.den > 0) {
                double v = av_q2d(st->avg_frame_rate);
                if (v >= 1.0 && v <= 240.0) fps = v;
            } else if (st->r_frame_rate.num > 0 && st->r_frame_rate.den > 0) {
                double v = av_q2d(st->r_frame_rate);
                if (v >= 1.0 && v <= 240.0) fps = v;
            }
            if (duration <= 0.0 && st->duration != AV_NOPTS_VALUE && st->duration > 0) {
                duration = st->duration * av_q2d(st->time_base);
            }
            break;
        }
    }

    StrBuf sb = {0};
    char tmp[256];
    snprintf(tmp, sizeof(tmp),
             "{\"has_video\":%s,\"duration\":%.3f,\"fps\":%.4f,\"width\":%d,\"height\":%d,\"video_codec\":",
             has_video ? "true" : "false", duration, fps, width, height);
    sb_append(&sb, tmp);
    sb_append_json_str(&sb, v_codec);

    /* Audio tracks */
    sb_append(&sb, ",\"audio\":[");
    int a_idx = 0;
    for (unsigned i = 0; i < fmt->nb_streams; i++) {
        AVStream *st = fmt->streams[i];
        if (st->codecpar->codec_type != AVMEDIA_TYPE_AUDIO) continue;
        if (a_idx > 0) sb_append(&sb, ",");
        const AVCodecDescriptor *desc = avcodec_descriptor_get(st->codecpar->codec_id);
        const char *cname = desc ? desc->name : "unknown";
        AVDictionaryEntry *lang = av_dict_get(st->metadata, "language", NULL, 0);
        AVDictionaryEntry *title = av_dict_get(st->metadata, "title", NULL, 0);
        int ch = st->codecpar->ch_layout.nb_channels;
        int is_def = (st->disposition & AV_DISPOSITION_DEFAULT) != 0;
        int is_frc = (st->disposition & AV_DISPOSITION_FORCED) != 0;
        snprintf(tmp, sizeof(tmp), "{\"index\":%d,\"channels\":%d,\"default\":%s,\"forced\":%s,\"codec\":",
                 a_idx, ch, is_def ? "true" : "false", is_frc ? "true" : "false");
        sb_append(&sb, tmp);
        sb_append_json_str(&sb, cname);
        sb_append(&sb, ",\"lang\":");
        sb_append_json_str(&sb, lang ? lang->value : "und");
        sb_append(&sb, ",\"title\":");
        sb_append_json_str(&sb, title ? title->value : "");
        sb_append(&sb, "}");
        a_idx++;
    }
    sb_append(&sb, "]");

    /* Subtitle tracks */
    sb_append(&sb, ",\"subs\":[");
    int s_idx = 0;
    for (unsigned i = 0; i < fmt->nb_streams; i++) {
        AVStream *st = fmt->streams[i];
        if (st->codecpar->codec_type != AVMEDIA_TYPE_SUBTITLE) continue;
        if (s_idx > 0) sb_append(&sb, ",");
        const AVCodecDescriptor *desc = avcodec_descriptor_get(st->codecpar->codec_id);
        const char *cname = desc ? desc->name : "unknown";
        AVDictionaryEntry *lang = av_dict_get(st->metadata, "language", NULL, 0);
        AVDictionaryEntry *title = av_dict_get(st->metadata, "title", NULL, 0);
        int is_def = (st->disposition & AV_DISPOSITION_DEFAULT) != 0;
        int is_frc = (st->disposition & AV_DISPOSITION_FORCED) != 0;
        int is_pgs = (st->codecpar->codec_id == AV_CODEC_ID_HDMV_PGS_SUBTITLE);
        snprintf(tmp, sizeof(tmp),
                 "{\"index\":%d,\"default\":%s,\"forced\":%s,\"pgs\":%s,\"codec\":",
                 s_idx, is_def ? "true" : "false", is_frc ? "true" : "false",
                 is_pgs ? "true" : "false");
        sb_append(&sb, tmp);
        sb_append_json_str(&sb, cname);
        sb_append(&sb, ",\"lang\":");
        sb_append_json_str(&sb, lang ? lang->value : "und");
        sb_append(&sb, ",\"title\":");
        sb_append_json_str(&sb, title ? title->value : "");
        sb_append(&sb, "}");
        s_idx++;
    }
    sb_append(&sb, "]}");

    fs_custom_close_input(&fmt);
    return sb.data;
}

/* ── Helpers for subtitle extraction ───────────────────────────────────── */

static void fmt_srt_ms(int64_t ms, char *out, size_t sz) {
    if (ms < 0) ms = 0;
    int64_t h = ms / 3600000;
    int64_t rem = ms % 3600000;
    int64_t m = rem / 60000;
    rem %= 60000;
    int64_t s = rem / 1000;
    int64_t f = rem % 1000;
    snprintf(out, sz, "%02lld:%02lld:%02lld,%03lld",
             (long long)h, (long long)m, (long long)s, (long long)f);
}

/* Strip ASS Dialogue header (first 8 commas) and {\...} override tags, converting \N to \n */
static void clean_ass_to_text(const char *ass, StrBuf *dst) {
    const char *p = ass;
    /* FFmpeg AVSubtitleRect.ass format: ReadOrder,Layer,Style,Name,MarginL,MarginR,MarginV,Effect,Text
     * (8 commas before Text, or "Dialogue: ..." with 9 commas) */
    int commas_needed = (strncmp(p, "Dialogue:", 9) == 0) ? 9 : 8;
    int commas = 0;
    while (*p && commas < commas_needed) {
        if (*p == ',') commas++;
        p++;
    }
    if (commas < commas_needed) p = ass;

    int in_brace = 0;
    while (*p) {
        if (*p == '{') { in_brace = 1; p++; continue; }
        if (*p == '}') { in_brace = 0; p++; continue; }
        if (in_brace) { p++; continue; }
        if (*p == '\\' && (p[1] == 'N' || p[1] == 'n')) {
            sb_append_n(dst, "\n", 1);
            p += 2;
            continue;
        }
        if (*p == '\\' && p[1] == 'h') {
            sb_append_n(dst, " ", 1);
            p += 2;
            continue;
        }
        if (*p == '\r') { p++; continue; }
        sb_append_n(dst, p, 1);
        p++;
    }
}

/* ── Exported API: Extract embedded subtitle track to SRT ──────────────── */

EMSCRIPTEN_KEEPALIVE
char *wasm_extract_subs(const char *filename, int sub_track) {
    av_log_set_level(AV_LOG_ERROR);
    AVFormatContext *fmt = NULL;
    if (fs_custom_open_input(&fmt, filename ? filename : "input.mkv") < 0) {
        return NULL;
    }
    if (avformat_find_stream_info(fmt, NULL) < 0) {
        fs_custom_close_input(&fmt);
        return NULL;
    }

    int target_idx = -1, seen = 0;
    for (unsigned i = 0; i < fmt->nb_streams; i++) {
        if (fmt->streams[i]->codecpar->codec_type == AVMEDIA_TYPE_SUBTITLE) {
            if (seen == sub_track) target_idx = (int)i;
            seen++;
        }
    }
    if (target_idx < 0) {
        fs_custom_close_input(&fmt);
        return NULL;
    }

    for (unsigned i = 0; i < fmt->nb_streams; i++) {
        if ((int)i != target_idx) fmt->streams[i]->discard = AVDISCARD_ALL;
    }

    AVStream *st = fmt->streams[target_idx];
    enum AVCodecID cid = st->codecpar->codec_id;
    int is_pgs = (cid == AV_CODEC_ID_HDMV_PGS_SUBTITLE);
    double total_dur = (fmt->duration != AV_NOPTS_VALUE && fmt->duration > 0)
                       ? (double)fmt->duration / (double)AV_TIME_BASE : 0.0;

    AVCodecContext *dec_ctx = NULL;
    if (!is_pgs) {
        const AVCodec *dec = avcodec_find_decoder(cid);
        if (dec) {
            dec_ctx = avcodec_alloc_context3(dec);
            avcodec_parameters_to_context(dec_ctx, st->codecpar);
            if (avcodec_open2(dec_ctx, dec, NULL) < 0) {
                avcodec_free_context(&dec_ctx);
            }
        }
    }

    StrBuf out = {0};
    sb_reserve(&out, 4096);
    if (out.data) out.data[0] = '\0';

    AVPacket *pkt = av_packet_alloc();
    int cue_num = 0;
    int has_open_pgs = 0;
    double open_pgs_ms = 0.0;
    int64_t pkts_read = 0;
    double last_prog_report = -1.0;

    while (av_read_frame(fmt, pkt) >= 0) {
        pkts_read++;
        if (pkt->stream_index != target_idx) {
            av_packet_unref(pkt);
            continue;
        }

        double pts_s = (pkt->pts != AV_NOPTS_VALUE) ? pkt->pts * av_q2d(st->time_base)
                     : ((pkt->dts != AV_NOPTS_VALUE) ? pkt->dts * av_q2d(st->time_base) : 0.0);
        if (total_dur > 0.0 && pts_s - last_prog_report > total_dur * 0.04) {
            last_prog_report = pts_s;
            double f = pts_s / total_dur;
            if (f > 0.99) f = 0.99;
            js_on_progress(f, 0, pts_s, total_dur);
        }

        if (is_pgs) {
            const uint8_t *p = pkt->data;
            const uint8_t *end = pkt->data + pkt->size;
            while (p + 3 <= end) {
                uint8_t seg_type = p[0];
                uint16_t seg_len = (uint16_t)(((uint16_t)p[1] << 8) | p[2]);
                p += 3;
                if (seg_type != 0x80 && seg_len > (size_t)(end - p)) break;
                if (seg_type == 0x16 && seg_len >= 11) {
                    double t_ms = pts_s * 1000.0;
                    uint8_t num_comps = p[10];
                    if (has_open_pgs && t_ms > open_pgs_ms) {
                        char t1[32], t2[32], hdr[96];
                        fmt_srt_ms((int64_t)open_pgs_ms, t1, sizeof(t1));
                        fmt_srt_ms((int64_t)t_ms, t2, sizeof(t2));
                        snprintf(hdr, sizeof(hdr), "%d\n%s --> %s\nPGS\n\n", ++cue_num, t1, t2);
                        sb_append(&out, hdr);
                    }
                    if (num_comps > 0) {
                        has_open_pgs = 1;
                        open_pgs_ms = t_ms;
                    } else {
                        has_open_pgs = 0;
                    }
                }
                p += seg_len;
            }
        } else if (dec_ctx) {
            AVSubtitle sub;
            int got_sub = 0;
            if (avcodec_decode_subtitle2(dec_ctx, &sub, &got_sub, pkt) >= 0 && got_sub) {
                double base_ms = pts_s * 1000.0;
                int64_t s_ms = (int64_t)(base_ms + sub.start_display_time);
                int64_t dur_ms = sub.end_display_time;
                if (dur_ms <= 0 && pkt->duration > 0) {
                    dur_ms = (int64_t)(pkt->duration * av_q2d(st->time_base) * 1000.0);
                }
                int64_t e_ms = s_ms + (dur_ms > 0 ? dur_ms : 2000);

                StrBuf txt = {0};
                for (unsigned r = 0; r < sub.num_rects; r++) {
                    AVSubtitleRect *rect = sub.rects[r];
                    if (txt.len > 0) sb_append_n(&txt, "\n", 1);
                    if (rect->type == SUBTITLE_ASS && rect->ass) {
                        clean_ass_to_text(rect->ass, &txt);
                    } else if (rect->type == SUBTITLE_TEXT && rect->text) {
                        sb_append(&txt, rect->text);
                    }
                }
                /* Trim trailing whitespace/newlines */
                while (txt.len > 0 && (txt.data[txt.len - 1] == '\n' ||
                                       txt.data[txt.len - 1] == '\r' ||
                                       txt.data[txt.len - 1] == ' ')) {
                    txt.data[--txt.len] = '\0';
                }
                if (txt.len > 0 && e_ms > s_ms) {
                    char t1[32], t2[32], hdr[96];
                    fmt_srt_ms(s_ms, t1, sizeof(t1));
                    fmt_srt_ms(e_ms, t2, sizeof(t2));
                    snprintf(hdr, sizeof(hdr), "%d\n%s --> %s\n", ++cue_num, t1, t2);
                    sb_append(&out, hdr);
                    sb_append_n(&out, txt.data, txt.len);
                    sb_append(&out, "\n\n");
                }
                free(txt.data);
                avsubtitle_free(&sub);
            }
        }
        av_packet_unref(pkt);
    }

    av_packet_free(&pkt);
    if (dec_ctx) avcodec_free_context(&dec_ctx);
    fs_custom_close_input(&fmt);
    js_on_progress(1.0, 0, total_dur, total_dur);
    return out.data ? out.data : strdup("");
}

/* ── Exported API: Run speedup engine ──────────────────────────────────── */

static int write_text_file(const char *path, const char *content) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    size_t len = strlen(content);
    size_t w = fwrite(content, 1, len, f);
    fclose(f);
    return (w == len) ? 0 : -1;
}

EMSCRIPTEN_KEEPALIVE
int wasm_speedup(const char *input_name,
                 const char *output_name,
                 const char *chunks_tsv,
                 const char *sub_srt,
                 int audio_track,
                 int sub_copy_track,
                 double drop_nonref_fps,
                 double slice_start,
                 double slice_end,
                 int has_slice,
                 int num_threads) {
    const char *chunks_path = "/tmp/chunks.tsv";
    const char *sub_path = "/tmp/subs.srt";

    if (write_text_file(chunks_path, chunks_tsv) < 0) return -1;

    char *argv[32];
    int argc = 0;
    char a_track_buf[16], s_track_buf[16], drop_buf[32], start_buf[32], end_buf[32], thr_buf[16];

    argv[argc++] = "fast_speedup";
    argv[argc++] = "--input";
    argv[argc++] = (char *)(input_name ? input_name : "input.mkv");
    argv[argc++] = "--output";
    argv[argc++] = (char *)(output_name ? output_name : "output.mp4");
    argv[argc++] = "--chunks";
    argv[argc++] = (char *)chunks_path;
    argv[argc++] = "--audio-track";
    snprintf(a_track_buf, sizeof(a_track_buf), "%d", audio_track);
    argv[argc++] = a_track_buf;
    argv[argc++] = "--audio-encoder";
    argv[argc++] = "aac_fast";
    argv[argc++] = "--drop-nonref";
    snprintf(drop_buf, sizeof(drop_buf), "%.2f", drop_nonref_fps);
    argv[argc++] = drop_buf;

    if (num_threads > 0) {
        argv[argc++] = "--threads";
        snprintf(thr_buf, sizeof(thr_buf), "%d", num_threads);
        argv[argc++] = thr_buf;
    }

    if (sub_srt && sub_srt[0] != '\0') {
        if (write_text_file(sub_path, sub_srt) < 0) return -1;
        argv[argc++] = "--sub-srt";
        argv[argc++] = (char *)sub_path;
    } else if (sub_copy_track >= 0) {
        argv[argc++] = "--sub-track";
        snprintf(s_track_buf, sizeof(s_track_buf), "%d", sub_copy_track);
        argv[argc++] = s_track_buf;
    }

    if (has_slice) {
        argv[argc++] = "--start";
        snprintf(start_buf, sizeof(start_buf), "%.6f", slice_start);
        argv[argc++] = start_buf;
        argv[argc++] = "--end";
        snprintf(end_buf, sizeof(end_buf), "%.6f", slice_end);
        argv[argc++] = end_buf;
    }

    int rc = fast_speedup_main(argc, argv);
    remove(chunks_path);
    if (sub_srt && sub_srt[0] != '\0') remove(sub_path);
    return rc;
}

EMSCRIPTEN_KEEPALIVE
void wasm_free(void *ptr) {
    free(ptr);
}
