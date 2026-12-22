"""
Smart Fast Forward for movies and TV shows.

Speeds up the silent parts (gaps between subtitles) and the dialog parts
to user-specified rates, keeping subtitles synced.

Default (lossless ~100x mode):
  Runs the native C libav engine (`fast_speedup.c`) which stream-copies the
  original compressed video bitstream untouched while warping packet PTS/DTS
  (optionally thinning non-reference B-frames during fast silence so playback
  stays smooth), stretches & encodes audio in parallel across all CPU cores
  with zero cumulative A/V drift and seamless MDCT seams, and muxes re-timed
  default+forced soft subtitles (mov_text in MP4, subrip/PGS in MKV).

Pixel burn-in mode (`--hard_burn`):
  Uses the native engine for a lossless warped intermediate + parallel audio,
  then burns subtitles in a single linear pass (no split=N / concat=N blowup,
  frame-dropping before libass/overlay, hardware encoding on macOS).
"""

import argparse
import hashlib
import json
import logging
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import timeit
from datetime import datetime

import pysrt


HERE = os.path.dirname(os.path.abspath(__file__))
FAST_SRC = next(
    (p for p in (
        os.path.join(HERE, 'fast_speedup.c'),
        os.path.join(sys.prefix, 'share', 'smart-speedup', 'fast_speedup.c'),
    ) if os.path.exists(p)),
    os.path.join(HERE, 'fast_speedup.c'),
)
_CACHED_ENGINE = None
_CACHED_VT_CHECK = None


def time_to_secs(t):
    return t.hours * 3600 + t.minutes * 60 + t.seconds + t.milliseconds / 1000


def probe_media(path, subtitle_track=0):
    """Single ffprobe call returning (duration, fps, v_codec, sub_codec)."""
    out = subprocess.check_output([
        'ffprobe', '-v', 'error', '-of', 'json',
        '-show_entries',
        'format=duration:stream=codec_type,codec_name,avg_frame_rate,r_frame_rate:stream_disposition=attached_pic',
        path,
    ])
    info = json.loads(out)
    duration = float(info.get('format', {}).get('duration') or 0.0)
    streams = info.get('streams', [])
    videos = [s for s in streams if s.get('codec_type') == 'video'
              and not s.get('disposition', {}).get('attached_pic')]
    subs = [s for s in streams if s.get('codec_type') == 'subtitle']

    fps = 24.0
    v_codec = ''
    if videos:
        v_codec = videos[0].get('codec_name', '')
        rate = videos[0].get('avg_frame_rate') or videos[0].get('r_frame_rate') or '24/1'
        if rate == '0/0':
            rate = videos[0].get('r_frame_rate') or '24/1'
        num, _, den = rate.partition('/')
        try:
            v = float(num) / float(den or 1)
            if 1.0 <= v <= 240.0:
                fps = v
        except (ValueError, ZeroDivisionError):
            pass

    sub_codec = subs[subtitle_track].get('codec_name', '') if 0 <= subtitle_track < len(subs) else ''
    return duration, fps, v_codec, sub_codec


def get_duration(path):
    out = subprocess.check_output([
        'ffprobe', '-v', 'error',
        '-show_entries', 'format=duration',
        '-of', 'default=noprint_wrappers=1:nokey=1',
        path,
    ])
    return float(out.strip())


def clean_srt_content(content):
    content = re.sub(r'\d+\n[\d:, ->]+\n\[[\D]*\]\n\n', '', content)
    content = re.sub(r'[^A-Za-z\n\d: ->?]', '', content)
    return content


def clean_srt_display(content):
    """Clean SDH-only cues like [MUSIC] while preserving full UTF-8 punctuation
    and non-ASCII scripts for displayed soft/hard subtitles."""
    content = content.replace('\r\n', '\n').replace('\r', '\n')
    content = re.sub(r'\d+\n[\d:,.\s\->]+\n\[[^\]]*\]\n(?:\n|$)', '', content)
    return content


def end_subtitle_block(duration):
    """Final 0.5s dialog block at the very end of the video — preserves the
    original script's behavior of forcing the tail of the video into a dialog
    chunk rather than letting it become an open-ended trailing silence."""
    millis = ('%.3f' % (duration - int(duration)))[2:5]
    s_start = max(0.0, duration - 0.5)
    millis_start = ('%.3f' % (s_start - int(s_start)))[2:5]
    h_end = int(duration // 3600); rem = duration % 3600
    m_end = int(rem // 60); sec_end = int(rem % 60)
    h_start = int(s_start // 3600); rem = s_start % 3600
    m_start = int(rem // 60); sec_start = int(rem % 60)
    return "\n\n%02d:%02d:%02d,%s --> %02d:%02d:%02d,%s\n.\n" % (
        h_start, m_start, sec_start, millis_start,
        h_end, m_end, sec_end, millis,
    )


def compute_chunks(srt_path, duration):
    """Return [(kind, start_sec, end_sec)] covering the full video, where
    kind is 's' (silence/gap) or 'd' (dialog). Mirrors the merging rule from
    the original: if a sub starts <1 whole second after the previous one,
    merge into a single dialog block.
    """
    subs = pysrt.open(srt_path, encoding='iso-8859-1')

    list_of_times = []
    for idx, sub in enumerate(subs):
        if idx == 0:
            last_end = pysrt.SubRipTime(0, 0, 0, 0)
        else:
            last_end = list_of_times[-1][1]
        diff = sub.start - last_end
        if (diff.seconds == 0 and idx != 0) or (diff < pysrt.SubRipTime(0, 0, 0, 0)):
            list_of_times[-1][1] = sub.end
            continue
        list_of_times.append([sub.start, sub.end])

    chunks = []
    for idx, t in enumerate(list_of_times):
        start_s = time_to_secs(t[0])
        end_s = time_to_secs(t[1])
        prev_end_s = 0.0 if idx == 0 else time_to_secs(list_of_times[idx - 1][1])
        if start_s > prev_end_s:
            chunks.append(('s', prev_end_s, start_s))
        chunks.append(('d', start_s, end_s))
    if chunks and chunks[-1][2] < duration:
        chunks.append(('s', chunks[-1][2], duration))
    if not chunks and duration > 0:
        chunks.append(('s', 0.0, duration))
    return chunks


def clip_chunks(chunks, start, end):
    """Keep only the parts of chunks inside [start, end] (for previews)."""
    out = []
    for kind, s, e in chunks:
        s, e = max(s, start), min(e, end)
        if e > s:
            out.append((kind, s, e))
    return out


def af_atempo(speed):
    parts = []
    s = speed
    while s > 2:
        parts.append('atempo=2.0')
        s /= 2
    while s < 0.5:
        parts.append('atempo=0.5')
        s /= 0.5
    parts.append('atempo=%s' % float(s))
    return ','.join(parts)


def build_filtergraph(chunks, vsrc, dspeed, sspeed, audio_track=0):
    """Fallback single-pass filtergraph (used only if native engine unavailable)."""
    n = len(chunks)
    vsrc += 'split=%d' % n + ''.join('[b%d]' % i for i in range(n))
    parts = [
        vsrc,
        '[0:a:%d]asplit=%d' % (audio_track, n) + ''.join('[ain%d]' % i for i in range(n)),
    ]
    cat = []
    for i, (kind, start, end) in enumerate(chunks):
        speed = sspeed if kind == 's' else dspeed
        vspeed = 1.0 / speed
        parts.append(
            '[b%d]trim=start=%s:end=%s,setpts=PTS-STARTPTS,setpts=%s*PTS[v%d]'
            % (i, start, end, vspeed, i)
        )
        parts.append(
            '[ain%d]atrim=start=%s:end=%s,asetpts=PTS-STARTPTS,%s[a%d]'
            % (i, start, end, af_atempo(speed), i)
        )
        cat.append('[v%d][a%d]' % (i, i))
    parts.append(''.join(cat) + 'concat=n=%d:v=1:a=1[vout][aout]' % n)
    return ';'.join(parts)


def get_sub_codec(input_path, track):
    out = subprocess.check_output([
        'ffprobe', '-v', 'error',
        '-select_streams', 's:%d' % track,
        '-show_entries', 'stream=codec_name',
        '-of', 'default=noprint_wrappers=1:nokey=1',
        input_path,
    ])
    return out.decode().strip()


def _fmt_srt_ms(ms):
    if ms < 0:
        ms = 0
    h, rem = divmod(ms, 3600000)
    m, rem = divmod(rem, 60000)
    s, ms = divmod(rem, 1000)
    return '%02d:%02d:%02d,%03d' % (h, m, s, ms)


def _fmt_vtt_ms(ms):
    if ms < 0:
        ms = 0
    h, rem = divmod(ms, 3600000)
    m, rem = divmod(rem, 60000)
    s, ms = divmod(rem, 1000)
    return '%02d:%02d:%02d.%03d' % (h, m, s, ms)


def pgs_to_srt(sup_path, srt_path):
    """Fast binary scan of PGS (.sup) segment headers to extract cue timings.

    Only reads 13-byte segment headers and PCS (0x16) composition counts,
    skipping ODS/PDS/WDS image payloads in O(1) jumps (~50x faster than
    decoding every palette and RLE bitmap).
    """
    with open(sup_path, 'rb') as f:
        data = memoryview(f.read())

    n_bytes = len(data)
    pos = 0
    open_start = None
    cues = []
    unpack_hdr = struct.Struct('>IIBH').unpack_from

    while pos + 13 <= n_bytes:
        if data[pos] != 0x50 or data[pos + 1] != 0x47:  # 'PG'
            break
        pts_90k, _dts_90k, seg_type, seg_size = unpack_hdr(data, pos + 2)
        payload = pos + 13
        pos = payload + seg_size
        if seg_type == 0x16 and seg_size >= 11 and pos <= n_bytes:  # PCS
            t_ms = pts_90k / 90.0
            num_comps = data[payload + 10]
            if open_start is not None and t_ms > open_start:
                cues.append((int(open_start), int(t_ms)))
            open_start = t_ms if num_comps > 0 else None

    with open(srt_path, 'w', encoding='utf-8') as f:
        for idx, (s_ms, e_ms) in enumerate(cues, 1):
            f.write('%d\n%s --> %s\nPGS\n\n' % (idx, _fmt_srt_ms(s_ms), _fmt_srt_ms(e_ms)))
    return len(cues)


def extract_subs_from_mkv(input_path, track, out_path, codec=None):
    """Extract embedded sub stream `track` to SRT at out_path. Returns True
    if the stream is PGS (image-based), whose SRT then has timings only."""
    if codec is None:
        codec = get_sub_codec(input_path, track)
    is_pgs = codec == 'hdmv_pgs_subtitle'
    if is_pgs:
        sup_path = os.path.splitext(out_path)[0] + '.sup'
        src_args, dst = ['-c', 'copy'], sup_path
    else:
        src_args, dst = ['-c', 'srt'], out_path
    # -vn -an skips video/audio demuxing & decoding overhead (~2.3x faster)
    subprocess.check_call([
        'ffmpeg', '-hide_banner', '-loglevel', 'error', '-y',
        '-vn', '-an', '-i', input_path,
        '-map', '0:s:%d' % track,
    ] + src_args + [dst])
    if is_pgs:
        n = pgs_to_srt(sup_path, out_path)
        print('Subtitle track %d is PGS: read %d cue timings (no text)' % (track, n))
        logging.info('PGS subtitle track %d: %d cues', track, n)
    return is_pgs


def speed_map(
    raw,
    workdir,
    subtitle_file=None,
    subtitle_track=0,
    *,
    detect_speech=False,
    audio_track=0,
    vocal_extract='auto',
    speech_threshold=0.35,
    min_silence=0.90,
    pad_start=0.22,
    pad_end=0.28,
):
    """Chunks for `raw` from an external SRT, embedded sub stream `subtitle_track`,
    or neural audio speech/silence detection (`detect_speech=True`).

    Returns (chunks, duration, is_pgs, cleaned_srt_path).
    """
    duration, _fps, _vc, sub_codec = probe_media(raw, subtitle_track)
    if detect_speech:
        import speech_detect
        chunks, _meta = speech_detect.detect_speech_chunks(
            raw,
            duration,
            audio_track=audio_track,
            vocal_extract=vocal_extract,
            threshold=speech_threshold,
            min_silence=min_silence,
            pad_start=pad_start,
            pad_end=pad_end,
        )
        return chunks, duration, False, None

    is_pgs = False
    if subtitle_file:
        srt_in = subtitle_file
    else:
        srt_in = os.path.join(workdir, 'subs.srt')
        is_pgs = extract_subs_from_mkv(raw, subtitle_track, srt_in, codec=sub_codec)

    with open(srt_in, 'r', encoding='utf-8', errors='ignore') as f:
        raw_content = f.read()

    # Keep a display-clean UTF-8 copy alongside cleaned.srt for soft/hard subs
    display_srt_path = os.path.join(workdir, 'display.srt')
    with open(display_srt_path, 'w', encoding='utf-8') as f:
        f.write(clean_srt_display(raw_content))

    content = clean_srt_content(raw_content) + end_subtitle_block(duration)
    clean_srt_path = os.path.join(workdir, 'cleaned.srt')
    with open(clean_srt_path, 'w', encoding='utf-8') as f:
        f.write(content)
    return compute_chunks(clean_srt_path, duration), duration, is_pgs, clean_srt_path


def _parse_srt_cues(srt_path):
    """Fast regex SRT parser returning [(start_sec, end_sec, text)]."""
    with open(srt_path, 'r', encoding='utf-8', errors='ignore') as f:
        raw = f.read().lstrip('\ufeff')
    raw = raw.replace('\r\n', '\n').replace('\r', '\n')
    ts_re = re.compile(
        r'(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)'
    )
    cues = []
    for block in re.split(r'\n{2,}', raw):
        lines = [l for l in block.split('\n') if l.strip()]
        if not lines:
            continue
        m = None
        ts_idx = -1
        for i, line in enumerate(lines[:2]):
            m = ts_re.search(line)
            if m:
                ts_idx = i
                break
        if not m or ts_idx + 1 >= len(lines):
            continue
        h1, m1, s1, ms1, h2, m2, s2, ms2 = m.groups()
        s_sec = int(h1) * 3600 + int(m1) * 60 + int(s1) + int(ms1.ljust(3, '0')[:3]) / 1000.0
        e_sec = int(h2) * 3600 + int(m2) * 60 + int(s2) + int(ms2.ljust(3, '0')[:3]) / 1000.0
        text = '\n'.join(lines[ts_idx + 1:]).strip()
        if text and e_sec > s_sec:
            cues.append((s_sec, e_sec, text))
    return cues


def warp_srt(srt_path, chunks, dspeed, sspeed, out_srt_path, out_vtt_path=None):
    """Warp subtitle cue timings through the exact piecewise-linear speed map.
    Clamps overlaps so MP4 mov_text (tx3g) streams stay strictly monotonic."""
    import bisect

    starts = []
    ends = []
    speeds = []
    out_starts = []
    cum = 0.0
    for k, s, e in chunks:
        sp = sspeed if k == 's' else dspeed
        starts.append(s)
        ends.append(e)
        speeds.append(sp)
        out_starts.append(cum)
        cum += (e - s) / sp

    if not starts:
        return 0

    win_s, win_e = starts[0], ends[-1]

    def warp(t):
        if t <= win_s:
            return 0.0
        if t >= win_e:
            return cum
        idx = bisect.bisect_right(starts, t) - 1
        if idx < 0:
            idx = 0
        if t >= ends[idx]:
            return out_starts[idx] + (ends[idx] - starts[idx]) / speeds[idx]
        return out_starts[idx] + (t - starts[idx]) / speeds[idx]

    raw_cues = _parse_srt_cues(srt_path)
    warped = []
    for s, e, text in raw_cues:
        if e <= win_s or s >= win_e:
            continue
        ws_ms = int(round(warp(max(s, win_s)) * 1000.0))
        we_ms = int(round(warp(min(e, win_e)) * 1000.0))
        if we_ms <= ws_ms + 20:
            continue
        warped.append([ws_ms, we_ms, text])

    warped.sort(key=lambda c: (c[0], c[1]))
    # Ensure non-overlapping cues for MP4 mov_text compatibility
    merged = []
    for ws_ms, we_ms, text in warped:
        if merged:
            prev = merged[-1]
            if ws_ms == prev[0]:
                prev[1] = max(prev[1], we_ms)
                if text not in prev[2]:
                    prev[2] = prev[2] + '\n' + text
                continue
            if ws_ms < prev[1]:
                prev[1] = ws_ms
                if prev[1] <= prev[0] + 10:
                    merged.pop()
        merged.append([ws_ms, we_ms, text])

    with open(out_srt_path, 'w', encoding='utf-8') as f:
        for i, (ws_ms, we_ms, text) in enumerate(merged, 1):
            f.write('%d\n%s --> %s\n%s\n\n' % (i, _fmt_srt_ms(ws_ms), _fmt_srt_ms(we_ms), text))

    if out_vtt_path:
        with open(out_vtt_path, 'w', encoding='utf-8') as f:
            f.write('WEBVTT\n\n')
            for ws_ms, we_ms, text in merged:
                f.write('%s --> %s\n%s\n\n' % (_fmt_vtt_ms(ws_ms), _fmt_vtt_ms(we_ms), text))

    return len(merged)


def ensure_fast_engine():
    """Return path to compiled native _fast_speedup binary, compiling once if needed."""
    global _CACHED_ENGINE
    if _CACHED_ENGINE and os.path.exists(_CACHED_ENGINE):
        return _CACHED_ENGINE

    if not os.path.exists(FAST_SRC):
        local_bin = os.path.join(HERE, '_fast_speedup')
        if os.path.exists(local_bin) and os.access(local_bin, os.X_OK):
            _CACHED_ENGINE = local_bin
            return local_bin
        return None

    with open(FAST_SRC, 'rb') as f:
        src_hash = hashlib.sha256(f.read()).hexdigest()[:16]

    # Prefer local _fast_speedup if newer than fast_speedup.c
    local_bin = os.path.join(HERE, '_fast_speedup')
    if os.path.exists(local_bin) and os.access(local_bin, os.X_OK):
        if os.path.getmtime(local_bin) >= os.path.getmtime(FAST_SRC):
            _CACHED_ENGINE = local_bin
            return local_bin

    cache_dir = os.path.join(os.path.expanduser('~'), '.cache', 'smart-speedup')
    cached_bin = os.path.join(cache_dir, 'fast_speedup_%s' % src_hash)
    if os.path.exists(cached_bin) and os.access(cached_bin, os.X_OK):
        _CACHED_ENGINE = cached_bin
        return cached_bin

    cc = shutil.which('clang') or shutil.which('gcc') or shutil.which('cc')
    pkg = shutil.which('pkg-config')
    if not cc or not pkg:
        return None

    try:
        flags = subprocess.check_output([
            pkg, '--cflags', '--libs',
            'libavformat', 'libavcodec', 'libavfilter', 'libswresample', 'libavutil',
        ], stderr=subprocess.DEVNULL).decode().split()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None

    os.makedirs(cache_dir, exist_ok=True)
    tmp_bin = cached_bin + '.tmp.%d' % os.getpid()
    cmd = [cc, '-O3', FAST_SRC, '-o', tmp_bin] + flags + ['-lm', '-lpthread']
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode != 0:
        logging.warning('Failed to compile fast_speedup.c: %s', p.stderr.decode(errors='replace'))
        try:
            os.unlink(tmp_bin)
        except OSError:
            pass
        return None

    os.replace(tmp_bin, cached_bin)
    _CACHED_ENGINE = cached_bin
    return cached_bin


def has_videotoolbox():
    global _CACHED_VT_CHECK
    if _CACHED_VT_CHECK is not None:
        return _CACHED_VT_CHECK
    if sys.platform != 'darwin':
        _CACHED_VT_CHECK = False
        return False
    try:
        out = subprocess.check_output(
            ['ffmpeg', '-hide_banner', '-encoders'],
            stderr=subprocess.DEVNULL,
        ).decode(errors='ignore')
        _CACHED_VT_CHECK = 'h264_videotoolbox' in out
    except Exception:
        _CACHED_VT_CHECK = False
    return _CACHED_VT_CHECK


def write_chunks_tsv(chunks, dspeed, sspeed, tsv_path):
    with open(tsv_path, 'w', encoding='utf-8') as f:
        for k, s, e in chunks:
            f.write('%.6f\t%.6f\t%.6f\n' % (s, e, sspeed if k == 's' else dspeed))


def _escape_filter_path(p):
    return p.replace('\\', '\\\\').replace(':', '\\:').replace("'", "\\'").replace('[', '\\[').replace(']', '\\]')


def run_fast_zero_reencode(engine, raw, out_file, chunks, args, is_pgs, display_srt, slice_bounds=None, workdir=None):
    workdir = workdir or (os.path.dirname(display_srt) if display_srt else tempfile.gettempdir())
    tsv_path = os.path.join(workdir, 'chunks.tsv')
    write_chunks_tsv(chunks, args.dialogue_speed, args.silence_speed, tsv_path)

    cmd = [
        engine,
        '--input', raw,
        '--output', out_file,
        '--chunks', tsv_path,
        '--audio-track', str(args.audio_track),
        '--audio-encoder', args.audio_encoder,
        '--drop-nonref', '0' if args.no_thin else str(args.max_fps),
    ]
    if slice_bounds:
        cmd += ['--start', '%.6f' % slice_bounds[0], '--end', '%.6f' % slice_bounds[1]]

    if args.burn_subtitles:
        if is_pgs:
            cmd += ['--sub-track', str(args.subtitle_track)]
        elif display_srt:
            wsrt = os.path.join(workdir, 'warped.srt')
            vtt_path = args.write_vtt if getattr(args, 'write_vtt', None) else None
            warp_srt(display_srt, chunks, args.dialogue_speed, args.silence_speed, wsrt, out_vtt_path=vtt_path)
            cmd += ['--sub-srt', wsrt]

    logging.info('Running native fast engine: %s', ' '.join(cmd))
    subprocess.check_call(cmd)


def run_hard_burn(engine, raw, out_file, chunks, args, is_pgs, display_srt, src_fps, slice_bounds=None):
    """Optimized 2-stage pixel burn-in:
    Stage 1: native engine builds lossless warped video + 10-thread seamless AAC audio (~1s)
    Stage 2: single linear ffmpeg pass (fps -> subtitles/overlay -> encoder, -c:a copy)
             with ZERO split=N / concat=N overhead!
    """
    workdir = os.path.dirname(display_srt)
    tsv_path = os.path.join(workdir, 'chunks.tsv')
    write_chunks_tsv(chunks, args.dialogue_speed, args.silence_speed, tsv_path)

    inter_ext = '.mkv' if is_pgs else '.mp4'
    inter_path = os.path.join(workdir, 'warped_inter' + inter_ext)

    stage1 = [
        engine,
        '--input', raw,
        '--output', inter_path,
        '--chunks', tsv_path,
        '--audio-track', str(args.audio_track),
        '--audio-encoder', args.audio_encoder,
        '--drop-nonref', '0' if args.no_thin else str(args.max_fps),
    ]
    if slice_bounds:
        stage1 += ['--start', '%.6f' % slice_bounds[0], '--end', '%.6f' % slice_bounds[1]]
    if is_pgs:
        stage1 += ['--sub-track', str(args.subtitle_track)]

    logging.info('Hard-burn stage 1 (lossless warp + parallel audio)')
    subprocess.check_call(stage1)

    fps_str = '%.6f' % src_fps
    if is_pgs:
        # Burn warped PGS images onto CFR video (scale PGS to video dimensions if needed)
        fc = (
            '[0:v:0]fps=%s[vbase];'
            '[0:s:0][vbase]scale2ref[sscaled][vref];'
            '[vref][sscaled]overlay=eof_action=pass[vout]'
        ) % fps_str
        filter_args = ['-filter_complex', fc, '-map', '[vout]', '-map', '0:a:0']
    else:
        wsrt = os.path.join(workdir, 'warped.srt')
        warp_srt(display_srt, chunks, args.dialogue_speed, args.silence_speed, wsrt)
        vf = "fps=%s,subtitles='%s'" % (fps_str, _escape_filter_path(wsrt))
        filter_args = ['-vf', vf, '-map', '0:v:0', '-map', '0:a:0']

    explicit_x264 = (args.crf is not None) or (args.preset is not None)
    if explicit_x264:
        crf = 18 if (args.high_quality and args.crf is None) else (args.crf if args.crf is not None else 27)
        preset = 'medium' if (args.high_quality and args.preset is None) else (args.preset or 'ultrafast')
        enc_args = ['-vcodec', 'libx264', '-crf', str(crf), '-preset', preset]
        enc_desc = 'libx264 crf=%s preset=%s' % (crf, preset)
    elif has_videotoolbox():
        q = 72 if args.high_quality else 62
        enc_args = ['-vcodec', 'h264_videotoolbox', '-q:v', str(q), '-pix_fmt', 'yuv420p']
        enc_desc = 'h264_videotoolbox q=%d' % q
    else:
        crf, preset = (18, 'medium') if args.high_quality else (27, 'ultrafast')
        enc_args = ['-vcodec', 'libx264', '-crf', str(crf), '-preset', preset]
        enc_desc = 'libx264 crf=%s preset=%s' % (crf, preset)

    print('Hard-burn encoder: %s' % enc_desc, flush=True)
    logging.info('Hard-burn stage 2 encoder: %s', enc_desc)

    cmd = [
        'ffmpeg', '-hide_banner', '-loglevel', 'error', '-stats', '-y',
        '-i', inter_path,
    ] + filter_args + [
        '-dn', '-map_chapters', '-1',
    ] + enc_args + [
        '-c:a', 'copy',
        '-movflags', '+faststart',
        '-max_muxing_queue_size', '1024',
        out_file,
    ]
    subprocess.check_call(cmd)


def run_legacy_ffmpeg(raw, out_file, chunks, args, is_pgs, clean_srt_path):
    """Pure-FFmpeg fallback if native C engine cannot be compiled."""
    vsrc = '[0:v]'
    if args.burn_subtitles and is_pgs:
        vsrc += '[0:s:%d]overlay,' % args.subtitle_track
    elif args.burn_subtitles:
        vsrc += "subtitles='%s'," % _escape_filter_path(clean_srt_path)
    filtergraph = build_filtergraph(
        chunks, vsrc,
        args.dialogue_speed, args.silence_speed, args.audio_track,
    )

    if args.high_quality:
        crf, preset = 18, 'medium'
    else:
        crf = args.crf if args.crf is not None else 27
        preset = args.preset or 'ultrafast'
    logging.info('Fallback encoder: libx264 crf=%s preset=%s', crf, preset)
    print('Encoder: libx264 crf=%s preset=%s' % (crf, preset))

    seek = []
    if args.start or args.duration:
        seek = ['-ss', str(chunks[0][1]), '-t', str(chunks[-1][2] - chunks[0][1]),
                '-copyts', '-start_at_zero']
    cmd = [
        'ffmpeg', '-hide_banner', '-loglevel', 'error', '-stats', '-y',
    ] + seek + [
        '-i', raw,
        '-filter_complex', filtergraph,
        '-map', '[vout]', '-map', '[aout]',
        '-dn', '-map_chapters', '-1',
        '-vcodec', 'libx264', '-crf', str(crf), '-preset', preset,
        '-c:a', 'aac',
        '-max_muxing_queue_size', '1024',
        out_file,
    ]
    logging.info('Running fallback ffmpeg (%d-byte filtergraph)', len(filtergraph))
    subprocess.check_call(cmd)


def main():
    parser = argparse.ArgumentParser(
        description='Modifies a video file (or YouTube URL) to play at different speeds during speech vs. silence.'
    )
    parser.add_argument('-i', '--input_file', help='local video file or YouTube / yt-dlp URL')
    parser.add_argument('--url', help='YouTube / yt-dlp video URL (alias for passing a URL to -i)')
    parser.add_argument('-s', '--subtitle_file', help='SRT file driving the speed map')
    parser.add_argument('-emkv', '--extract_subs_mkv', action='store_true', help='extract subs from input mkv')
    parser.add_argument('--subtitle_track', type=int, default=0, help='which embedded sub stream to use with -emkv (0-indexed within subtitle streams)')
    parser.add_argument('--audio_track', type=int, default=0, help='which audio stream to keep (0-indexed within audio streams, default 0)')
    parser.add_argument('-ds', '--dialogue_speed', type=float, required=True, help='speed when someone is speaking')
    parser.add_argument('-ss', '--silence_speed', type=float, required=True, help='speed when there is silence')
    parser.add_argument('-b', '--burn_subtitles', action='store_true', help='include synced subtitles (default+forced soft subs in lossless mode, or pixel-burned with --hard_burn)')
    parser.add_argument('--hard_burn', action='store_true', help='pixel-burn subtitles into video frames (slower; re-encodes video)')
    parser.add_argument('-o', '--output', help='output path (default: <input>_output.mp4, or .mkv for PGS lossless subs)')
    parser.add_argument('--start', type=float, default=0, help='preview: start this many seconds into the input')
    parser.add_argument('--duration', type=float, help='preview: only process this many seconds of the input')
    parser.add_argument('--no_cleanup', action='store_true', help='keep temp files after completion')
    parser.add_argument('--crf', type=int, default=None, help='libx264 CRF for --hard_burn (lower = better quality)')
    parser.add_argument('--preset', default=None, help='libx264 preset for --hard_burn (e.g. ultrafast, veryfast, medium)')
    parser.add_argument('--high_quality', action='store_true', help='near-source quality for --hard_burn (lossless mode is already bit-exact)')
    parser.add_argument('--no_thin', action='store_true', help='keep all non-reference B-frames even during high-speed silence')
    parser.add_argument('--max_fps', type=float, default=48.0, help='thin non-ref B-frames during silence when effective fps exceeds this (default 48.0)')
    parser.add_argument('--audio_encoder', default='auto', choices=['auto', 'aac_at', 'aac_fast', 'aac'], help='audio encoder for fast engine (default auto)')
    # Audio speech/silence detection (for videos without subtitles)
    parser.add_argument('--detect_speech', action='store_true', help='detect speech vs silence directly from audio (automatic when no -s/-emkv given)')
    parser.add_argument('--vocal_extract', default='auto', choices=['auto', 'always', 'never'], help='extract vocals before silence analysis to ignore music/SFX/noise (default auto)')
    parser.add_argument('--speech_threshold', type=float, default=0.35, help='neural VAD speech threshold 0..1 (default 0.35; lower = more sensitive)')
    parser.add_argument('--min_silence', type=float, default=0.90, help='minimum silence gap in seconds to speed up (default 0.90)')
    parser.add_argument('--pad_start', type=float, default=0.22, help='safety padding in seconds before each speech segment (default 0.22)')
    parser.add_argument('--pad_end', type=float, default=0.28, help='safety padding in seconds after each speech segment (default 0.28)')
    # YouTube / yt-dlp options
    parser.add_argument('--yt_subs', action='store_true', help='for URLs, download subtitles via yt-dlp instead of using audio speech detection')
    parser.add_argument('--yt_lang', default='en', help='subtitle language for --yt_subs (default en)')
    parser.add_argument('--yt_max_height', type=int, default=None, help='cap downloaded YouTube video height (e.g. 1080)')
    parser.add_argument('--keep_download', action='store_true', help='keep the source video downloaded by yt-dlp')
    parser.add_argument('--chunks_json', help=argparse.SUPPRESS)
    parser.add_argument('--write_vtt', help=argparse.SUPPRESS)
    args = parser.parse_args()

    t0 = timeit.default_timer()
    src_arg = args.url or args.input_file
    if not src_arg:
        sys.exit('Error: provide -i <video_or_url> or --url <url>')

    workdir = tempfile.mkdtemp(prefix='ssfwd_')
    downloaded_from_url = False
    url_default_out = None
    try:
        import yt_downloader
        if yt_downloader.is_url(src_arg):
            downloaded_from_url = True
            dl_dir = os.path.dirname(os.path.abspath(args.output)) if (args.keep_download and args.output) else (
                os.getcwd() if args.keep_download else os.path.join(workdir, 'yt')
            )
            dl = yt_downloader.download_url(
                src_arg,
                dl_dir,
                want_subs=args.yt_subs,
                sub_lang=args.yt_lang,
                max_height=args.yt_max_height,
            )
            raw = dl['video_path']
            if args.yt_subs and dl['subtitle_path'] and not args.subtitle_file:
                args.subtitle_file = dl['subtitle_path']
            elif args.yt_subs and not dl['subtitle_path']:
                print('Note: no YouTube subtitles found; falling back to neural speech detection.', flush=True)
            if not args.output:
                stem = os.path.splitext(os.path.basename(raw))[0]
                url_default_out = os.path.join(os.getcwd(), stem + '_output.mp4')
        else:
            raw = src_arg

        log_path = os.path.join(workdir, 'run.log') if downloaded_from_url else (raw + '.log')
        logging.basicConfig(filename=log_path, level=logging.INFO)
        logging.info('Start %s', datetime.now().isoformat())

        duration, src_fps, _v_codec, sub_codec = probe_media(raw, args.subtitle_track)
        has_sub_source = bool(args.extract_subs_mkv or args.subtitle_file)
        use_speech_detect = args.detect_speech or not has_sub_source

        is_pgs = False
        display_srt_path = None
        clean_srt_path = None

        if has_sub_source:
            if args.extract_subs_mkv:
                srt_in = os.path.join(workdir, 'subs.srt')
                is_pgs = extract_subs_from_mkv(raw, args.subtitle_track, srt_in, codec=sub_codec)
            else:
                srt_in = args.subtitle_file

            with open(srt_in, 'r', encoding='utf-8', errors='ignore') as f:
                raw_content = f.read()
            display_srt_path = os.path.join(workdir, 'display.srt')
            with open(display_srt_path, 'w', encoding='utf-8') as f:
                f.write(clean_srt_display(raw_content))
            clean_srt_path = os.path.join(workdir, 'cleaned.srt')
            with open(clean_srt_path, 'w', encoding='utf-8') as f:
                f.write(clean_srt_content(raw_content) + end_subtitle_block(duration))

        if args.chunks_json and os.path.exists(args.chunks_json):
            with open(args.chunks_json, 'r', encoding='utf-8') as f:
                chunks = [(c[0], float(c[1]), float(c[2])) for c in json.load(f)]
        elif use_speech_detect:
            import speech_detect
            chunks, _meta = speech_detect.detect_speech_chunks(
                raw,
                duration,
                audio_track=args.audio_track,
                vocal_extract=args.vocal_extract,
                threshold=args.speech_threshold,
                min_silence=args.min_silence,
                pad_start=args.pad_start,
                pad_end=args.pad_end,
            )
        else:
            chunks = compute_chunks(clean_srt_path, duration)

        slice_bounds = None
        if args.start or args.duration:
            end = min(duration, args.start + args.duration) if args.duration else duration
            chunks = clip_chunks(chunks, args.start, end)
            if not chunks:
                sys.exit('--start/--duration selects nothing (video is %.1fs)' % duration)
            slice_bounds = (chunks[0][1], chunks[-1][2])

        n_d = sum(1 for k, _, _ in chunks if k == 'd')
        n_s = sum(1 for k, _, _ in chunks if k == 's')
        logging.info('Duration: %.2fs, chunks: %d (dialog=%d, silence=%d)', duration, len(chunks), n_d, n_s)
        print('Computed %d chunks (%d dialog, %d silence) over %.1fs of video' % (len(chunks), n_d, n_s, duration))
        out_secs = sum((e - s) / (args.silence_speed if k == 's' else args.dialogue_speed) for k, s, e in chunks)
        print('Expected output duration: %.1fs' % out_secs, flush=True)

        # Smart output path & PGS container handling
        use_hard_burn = args.hard_burn and bool(display_srt_path or is_pgs)
        if args.output:
            out_file = args.output
        elif url_default_out:
            out_file = url_default_out
        elif is_pgs and args.burn_subtitles and not use_hard_burn:
            out_file = raw + '_output.mkv'
        else:
            out_file = raw + '_output.mp4'

        is_out_mkv = out_file.lower().endswith(('.mkv', '.mka'))
        if is_pgs and args.burn_subtitles and not is_out_mkv and not use_hard_burn:
            print('Note: MP4 cannot hold PGS image subtitles; using optimized --hard_burn (pass -o *.mkv for ~100x lossless PGS)', flush=True)
            use_hard_burn = True

        engine = ensure_fast_engine()
        if engine:
            if use_hard_burn and args.burn_subtitles:
                print('Mode: optimized hard-burn (lossless warp + parallel audio + single-pass burn)', flush=True)
                run_hard_burn(engine, raw, out_file, chunks, args, is_pgs, display_srt_path, src_fps, slice_bounds)
            else:
                has_subs_out = args.burn_subtitles and (is_pgs or bool(display_srt_path))
                sub_mode = ('warped PGS (MKV)' if is_pgs else ('warped soft subs (%s)' % ('SRT' if is_out_mkv else 'mov_text'))) if has_subs_out else 'none'
                print('Mode: lossless zero-reencode (video copy + parallel audio, subs=%s)' % sub_mode, flush=True)
                run_fast_zero_reencode(engine, raw, out_file, chunks, args, is_pgs, display_srt_path, slice_bounds, workdir=workdir)
        else:
            print('Note: native engine unavailable; using ffmpeg filtergraph fallback', flush=True)
            run_legacy_ffmpeg(raw, out_file, chunks, args, is_pgs, clean_srt_path)
    finally:
        if not args.no_cleanup:
            shutil.rmtree(workdir, ignore_errors=True)
        else:
            print('Kept workdir:', workdir)

    elapsed = timeit.default_timer() - t0
    print('Completed! took %.2fs' % elapsed)
    logging.info('Completed in %.2fs', elapsed)


if __name__ == '__main__':
    main()
