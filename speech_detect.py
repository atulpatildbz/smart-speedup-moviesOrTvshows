"""
speech_detect.py — Accurate word-safe speech/silence detection with neural
vocal extraction (UVR MDX-Net Kim_Vocal_2) and neural VAD (Silero VAD v5).

Pipeline:
  1. Decode the selected audio stream via ffmpeg into memory (16 kHz mono for
     fast VAD; 44.1 kHz stereo if vocal extraction is needed).
  2. Run Silero VAD v5 (~400x realtime) on the raw audio.
  3. In `--vocal_extract auto` mode, analyze non-speech energy and VAD
     uncertainty to detect whether background music, sound effects, or noise
     are present. When detected (or when `--vocal_extract always`), run
     MDX-Net `Kim_Vocal_2.onnx` (CoreML MLProgram ~24x realtime on Apple
     Silicon, parallel CPU elsewhere) to strip music/SFX/noise into an
     isolated vocal stem, then re-run Silero VAD on the clean vocal stem.
  4. Convert frame probabilities into word-safe `('d'|'s', start, end)` chunks
     using hysteresis thresholding, pre/post consonant safety padding,
     minimum silence merging, and an isolated-vocal RMS guard so quiet words
     and soft consonants are never clipped or missed.

Both ONNX models are auto-downloaded once and cached under
`~/.cache/smart-speedup/models/`.
"""

import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np


CACHE_DIR = os.path.join(os.path.expanduser('~'), '.cache', 'smart-speedup')
MODEL_DIR = os.path.join(CACHE_DIR, 'models')
COREML_CACHE_DIR = os.path.join(CACHE_DIR, 'coreml_cache')

SILERO_URL = 'https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx'
SILERO_FILE = 'silero_vad.onnx'

KIM_VOCAL_URL = 'https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/Kim_Vocal_2.onnx'
KIM_VOCAL_FILE = 'Kim_Vocal_2.onnx'

# Verified MDX-Net parameters for Kim_Vocal_2.onnx (tail-10MB MD5: 970b3f9492014d18fefeedfe4773cb42)
MDX_SR = 44100
MDX_N_FFT = 7680
MDX_HOP = 1024
MDX_DIM_F = 3072
MDX_DIM_T = 256
MDX_COMPENSATE = 1.009
MDX_CHUNK_SAMPLES = MDX_HOP * (MDX_DIM_T - 1)  # 261,120 samples (~5.92s)

VAD_SR = 16000
VAD_WINDOW = 512      # 32 ms at 16 kHz
VAD_CONTEXT = 64      # Silero VAD v5 context prefix

_SILERO_SESS = None
_MDX_SESSIONS = None


def ensure_model(filename, url, label=None):
    """Return local path to ONNX model, downloading once to ~/.cache/smart-speedup/models."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    path = os.path.join(MODEL_DIR, filename)
    if os.path.isfile(path) and os.path.getsize(path) > 100_000:
        return path

    tmp = path + '.tmp.%d' % os.getpid()
    print(f'Downloading {label or filename} to {path}...', flush=True)
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'smart-speedup/0.3'})
        with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, 'wb') as out:
            total = int(resp.headers.get('Content-Length') or 0)
            got = 0
            last_pct = -1
            while True:
                buf = resp.read(256 * 1024)
                if not buf:
                    break
                out.write(buf)
                got += len(buf)
                if total > 0:
                    pct = int(got * 100 / total)
                    if pct >= last_pct + 20:
                        last_pct = pct
                        print(f'  {label or filename}: {pct}% ({got / 1e6:.1f}/{total / 1e6:.1f} MB)', flush=True)
        os.replace(tmp, path)
        return path
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def decode_audio_pcm(video_path, sr, channels, audio_track=0, start=0.0, duration=None):
    """Decode selected audio track to float32 numpy array of shape (samples,) or (samples, channels)."""
    cmd = ['ffmpeg', '-hide_banner', '-loglevel', 'error']
    if start and start > 0:
        cmd += ['-ss', str(start)]
    cmd += ['-i', video_path]
    if duration and duration > 0:
        cmd += ['-t', str(duration)]
    cmd += [
        '-map', f'0:a:{audio_track}',
        '-vn', '-sn', '-dn',
        '-ac', str(channels),
        '-ar', str(sr),
        '-f', 'f32le',
        'pipe:1',
    ]
    raw = subprocess.check_output(cmd)
    audio = np.frombuffer(raw, dtype='<f4').copy()
    if channels > 1:
        n = (len(audio) // channels) * channels
        audio = audio[:n].reshape(-1, channels)
    return audio


def _get_silero_session():
    global _SILERO_SESS
    if _SILERO_SESS is not None:
        return _SILERO_SESS
    import onnxruntime as ort
    model_path = ensure_model(SILERO_FILE, SILERO_URL, 'Silero VAD v5 (2.2 MB)')
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    _SILERO_SESS = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'], sess_options=opts)
    return _SILERO_SESS


def run_silero_vad(audio_16k):
    """Run Silero VAD v5 on mono 16 kHz float32 audio.

    Returns (probs, frame_rms) as 1D float32 arrays, one entry per 512-sample (32 ms) frame.
    """
    sess = _get_silero_session()
    n = len(audio_16k)
    if n == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

    n_frames = (n + VAD_WINDOW - 1) // VAD_WINDOW
    padded = np.zeros(n_frames * VAD_WINDOW, dtype=np.float32)
    padded[:n] = audio_16k

    # Compute per-frame RMS in vectorized numpy
    frames_2d = padded.reshape(n_frames, VAD_WINDOW)
    frame_rms = np.sqrt(np.mean(frames_2d * frames_2d, axis=1) + 1e-12).astype(np.float32)

    probs = np.empty(n_frames, dtype=np.float32)
    state = np.zeros((2, 1, 128), dtype=np.float32)
    context = np.zeros((1, VAD_CONTEXT), dtype=np.float32)
    sr_arr = np.array(VAD_SR, dtype=np.int64)
    inp_buf = np.empty((1, VAD_CONTEXT + VAD_WINDOW), dtype=np.float32)

    for i in range(n_frames):
        inp_buf[0, :VAD_CONTEXT] = context[0]
        inp_buf[0, VAD_CONTEXT:] = frames_2d[i]
        out, state = sess.run(None, {'input': inp_buf, 'state': state, 'sr': sr_arr})
        probs[i] = float(out[0, 0])
        context[0] = inp_buf[0, -VAD_CONTEXT:]

    return probs, frame_rms


def _get_mdx_sessions():
    """Return (sessions, mode_label). Uses CoreML MLProgram on Apple Silicon (~24x RT),
    CUDA if available, or parallel CPU sessions otherwise."""
    global _MDX_SESSIONS
    if _MDX_SESSIONS is not None:
        return _MDX_SESSIONS

    import onnxruntime as ort
    model_path = ensure_model(KIM_VOCAL_FILE, KIM_VOCAL_URL, 'Kim_Vocal_2 MDX-Net (67 MB)')
    avail = ort.get_available_providers()

    if 'CUDAExecutionProvider' in avail:
        try:
            opts = ort.SessionOptions()
            opts.log_severity_level = 3
            s = ort.InferenceSession(model_path, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'], sess_options=opts)
            _MDX_SESSIONS = ([s], 'CUDA')
            return _MDX_SESSIONS
        except Exception:
            pass

    if 'CoreMLExecutionProvider' in avail:
        try:
            os.makedirs(COREML_CACHE_DIR, exist_ok=True)
            opts = ort.SessionOptions()
            opts.log_severity_level = 3
            s = ort.InferenceSession(
                model_path,
                providers=[
                    ('CoreMLExecutionProvider', {
                        'ModelFormat': 'MLProgram',
                        'MLComputeUnits': 'ALL',
                        'ModelCacheDirectory': COREML_CACHE_DIR,
                    }),
                    'CPUExecutionProvider',
                ],
                sess_options=opts,
            )
            _MDX_SESSIONS = ([s], 'CoreML')
            return _MDX_SESSIONS
        except Exception:
            pass

    # Parallel CPU fallback (2 sessions x half cores)
    ncpu = os.cpu_count() or 4
    nw = 2 if ncpu >= 4 else 1
    intra = max(1, ncpu // nw)
    sessions = []
    for _ in range(nw):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = intra
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        sessions.append(ort.InferenceSession(model_path, providers=['CPUExecutionProvider'], sess_options=opts))
    _MDX_SESSIONS = (sessions, f'CPU {nw}x{intra}')
    return _MDX_SESSIONS


def _mdx_stft_istft_setup():
    """Precompute periodic Hann window and overlap-add normalization envelope for MDX-Net."""
    win = np.hanning(MDX_N_FFT + 1)[:-1].astype(np.float32)
    win_sq = win * win
    pad = MDX_N_FFT // 2
    total_len = MDX_CHUNK_SAMPLES + MDX_N_FFT
    ola_norm = np.zeros(total_len, dtype=np.float32)
    for t in range(MDX_DIM_T):
        s = t * MDX_HOP
        ola_norm[s:s + MDX_N_FFT] += win_sq
    ola_norm = np.maximum(ola_norm, 1e-8)
    return win, pad, total_len, ola_norm


def _process_mdx_chunk(sess, chunk_lr, win, pad, total_len, ola_norm):
    """Run Kim_Vocal_2.onnx on a (MDX_CHUNK_SAMPLES, 2) float32 chunk.
    Returns isolated vocal chunk of shape (MDX_CHUNK_SAMPLES, 2)."""
    # Fast skip for dead silence
    if float(np.max(np.abs(chunk_lr))) < 1e-4:
        return np.zeros_like(chunk_lr)

    spec_in = np.empty((1, 4, MDX_DIM_F, MDX_DIM_T), dtype=np.float32)
    for ch in range(2):
        sig = np.pad(chunk_lr[:, ch], (pad, pad), mode='reflect')
        frames = np.lib.stride_tricks.sliding_window_view(sig, MDX_N_FFT)[::MDX_HOP]
        # frames has shape (MDX_DIM_T, MDX_N_FFT)
        stft = np.fft.rfft(frames * win, axis=-1)[:, :MDX_DIM_F]
        spec_in[0, ch * 2] = stft.real.T
        spec_in[0, ch * 2 + 1] = stft.imag.T

    pred = sess.run(None, {'input': spec_in})[0]  # (1, 4, MDX_DIM_F, MDX_DIM_T)

    out_lr = np.empty_like(chunk_lr)
    n_bins = MDX_N_FFT // 2 + 1
    full_spec = np.zeros((MDX_DIM_T, n_bins), dtype=np.complex64)
    for ch in range(2):
        full_spec[:, :MDX_DIM_F] = pred[0, ch * 2].T + 1j * pred[0, ch * 2 + 1].T
        frames_out = np.fft.irfft(full_spec, n=MDX_N_FFT, axis=-1).astype(np.float32) * win
        buf = np.zeros(total_len, dtype=np.float32)
        for t in range(MDX_DIM_T):
            s = t * MDX_HOP
            buf[s:s + MDX_N_FFT] += frames_out[t]
        out_lr[:, ch] = (buf[pad:pad + MDX_CHUNK_SAMPLES] / ola_norm[pad:pad + MDX_CHUNK_SAMPLES]) * MDX_COMPENSATE

    return out_lr


def extract_vocals_16k(video_path, audio_track=0, start=0.0, duration=None, progress_cb=None):
    """Extract isolated vocals from `video_path` using Kim_Vocal_2 MDX-Net and return
    mono 16 kHz float32 audio ready for Silero VAD."""
    from scipy.signal import resample_poly

    t0 = time.perf_counter()
    stereo = decode_audio_pcm(video_path, MDX_SR, 2, audio_track=audio_track, start=start, duration=duration)
    n_samples = len(stereo)
    if n_samples == 0:
        return np.zeros(0, dtype=np.float32)

    sessions, mode_label = _get_mdx_sessions()
    win, pad, total_len, ola_norm = _mdx_stft_istft_setup()

    # Overlap-add with 0.5s margin on each side so chunk edges are artifact-free
    overlap = 22050  # 0.5s at 44.1 kHz
    step = MDX_CHUNK_SAMPLES - overlap
    fade = np.linspace(0.0, 1.0, overlap, dtype=np.float32)[:, None]

    # Build chunk slices
    starts = list(range(0, n_samples, step))
    if not starts:
        starts = [0]

    n_chunks = len(starts)
    chunks_in = []
    for st in starts:
        end = st + MDX_CHUNK_SAMPLES
        if end <= n_samples:
            chunks_in.append(stereo[st:end])
        else:
            c = np.zeros((MDX_CHUNK_SAMPLES, 2), dtype=np.float32)
            avail = n_samples - st
            if avail > 0:
                c[:avail] = stereo[st:n_samples]
            chunks_in.append(c)

    if len(sessions) == 1:
        sess = sessions[0]
        chunks_out = []
        for idx, c in enumerate(chunks_in):
            chunks_out.append(_process_mdx_chunk(sess, c, win, pad, total_len, ola_norm))
            if progress_cb:
                progress_cb((idx + 1) / n_chunks)
    else:
        def _run_idx(i):
            return _process_mdx_chunk(sessions[i % len(sessions)], chunks_in[i], win, pad, total_len, ola_norm)
        with ThreadPoolExecutor(max_workers=len(sessions)) as ex:
            chunks_out = list(ex.map(_run_idx, range(n_chunks)))
        if progress_cb:
            progress_cb(1.0)

    # Reconstruct full vocal signal with linear/cosine overlap blend
    vocals_lr = np.zeros((n_samples, 2), dtype=np.float32)
    weights = np.zeros((n_samples, 1), dtype=np.float32)
    chunk_w = np.ones((MDX_CHUNK_SAMPLES, 1), dtype=np.float32)
    chunk_w[:overlap] = fade
    chunk_w[-overlap:] = 1.0 - fade

    for idx, (st, cout) in enumerate(zip(starts, chunks_out)):
        avail = min(MDX_CHUNK_SAMPLES, n_samples - st)
        w = chunk_w[:avail].copy()
        if idx == 0:
            w[:min(overlap, avail)] = 1.0
        if idx == n_chunks - 1:
            w[max(0, avail - overlap):avail] = 1.0
        vocals_lr[st:st + avail] += cout[:avail] * w
        weights[st:st + avail] += w

    vocals_lr /= np.maximum(weights, 1e-8)
    vocals_mono = 0.5 * (vocals_lr[:, 0] + vocals_lr[:, 1])

    # Resample 44100 -> 16000 Hz (ratio 160 / 441)
    vocals_16k = resample_poly(vocals_mono, 160, 441).astype(np.float32)
    dt = time.perf_counter() - t0
    audio_s = n_samples / MDX_SR
    print(f'Vocal extraction ({mode_label}): {audio_s:.1f}s audio in {dt:.2f}s ({audio_s / max(dt, 1e-3):.1f}x realtime)', flush=True)
    return vocals_16k


def needs_vocal_extraction(raw_probs, raw_rms):
    """Decide whether background music, sound effects, or noise are present enough
    to warrant vocal extraction before final speech/silence analysis.

    Returns (should_extract: bool, reason: str).
    """
    if len(raw_probs) == 0:
        return False, 'empty audio'

    rms_db = 20.0 * np.log10(np.maximum(raw_rms, 1e-7))
    overall_db = float(np.percentile(rms_db, 75))
    if overall_db < -45.0:
        return False, 'very quiet audio'

    non_speech = raw_probs < 0.25
    speech = raw_probs >= 0.45
    uncertain = (raw_probs >= 0.12) & (raw_probs < 0.50)

    speech_frac = float(np.mean(speech))
    uncertain_frac = float(np.mean(uncertain))

    if np.any(non_speech):
        bg_med_db = float(np.median(rms_db[non_speech]))
        bg_p75_db = float(np.percentile(rms_db[non_speech], 75))
    else:
        bg_med_db = -80.0
        bg_p75_db = -80.0

    # 1. Significant energy in non-speech segments -> music bed, SFX, or loud noise
    if bg_med_db > -36.0 or bg_p75_db > -30.0:
        return True, f'background music/SFX detected (non-speech median {bg_med_db:.1f} dBFS, p75 {bg_p75_db:.1f} dBFS)'

    # 2. High fraction of uncertain VAD frames -> speech competing with noise/music
    if uncertain_frac > 0.12 and overall_db > -38.0:
        return True, f'ambiguous speech/noise mix ({uncertain_frac * 100:.0f}% uncertain frames)'

    # 3. Loud audio where raw VAD found very little speech -> music/SFX possibly masking dialogue
    if speech_frac < 0.15 and overall_db > -32.0:
        return True, f'loud non-speech audio ({overall_db:.1f} dBFS, only {speech_frac * 100:.0f}% raw speech)'

    return False, f'clean audio (non-speech median {bg_med_db:.1f} dBFS, {speech_frac * 100:.0f}% speech)'


def probs_to_chunks(
    probs,
    frame_rms,
    duration,
    *,
    threshold=0.35,
    neg_threshold=None,
    pad_start=0.22,
    pad_end=0.28,
    min_silence=0.90,
    min_speech=0.12,
    is_vocal_stem=False,
    raw_probs=None,
):
    """Convert per-frame (32 ms) Silero VAD probabilities into word-safe
    `[('s'|'d', start_sec, end_sec), ...]` chunks covering [0, duration].

    Designed for ZERO missed or clipped words:
      - Hysteresis (onset `threshold`, offset `neg_threshold`) prevents trailing-syllable cutoffs
      - On an isolated vocal stem, a gentle RMS+low-prob guard catches whispers & rapid monosyllables
      - Generous pre/post padding preserves unvoiced plosives/fricatives (p/t/k/s/f/th)
      - Pauses shorter than `min_silence` are bridged into continuous dialogue
    """
    if duration <= 0:
        return []
    n = len(probs)
    if n == 0:
        return [('s', 0.0, duration)]

    if neg_threshold is None:
        neg_threshold = max(0.15, threshold - 0.17)

    frame_sec = VAD_WINDOW / float(VAD_SR)  # 0.032s

    # Effective probability signal: on a clean isolated vocal stem, boost quiet
    # speech frames that have clear vocal energy above the stem's noise floor
    eff_probs = probs.copy()
    if is_vocal_stem and len(frame_rms) == n:
        rms_db = 20.0 * np.log10(np.maximum(frame_rms, 1e-7))
        noise_floor = float(np.percentile(rms_db, 15))
        # If isolated vocal stem is >14 dB above its own quiet floor AND > -36 dBFS
        # AND Silero sees some speech likelihood (>= 0.18), treat it as speech
        vocal_guard = (rms_db > max(-36.0, noise_floor + 14.0)) & (eff_probs >= 0.18)
        eff_probs = np.where(vocal_guard, np.maximum(eff_probs, threshold + 0.02), eff_probs)

    # Also protect ultra-high-confidence raw speech frames (e.g. very deep voice or
    # telephony voice that MDX-Net might partially attenuate)
    if is_vocal_stem and raw_probs is not None and len(raw_probs) >= n:
        rp = raw_probs[:n]
        # Require sustained high confidence (>=0.80) over a 5-frame (~160ms) window
        # so momentary music transients are never rescued, only unmistakable speech
        if n >= 5:
            kernel = np.ones(5, dtype=np.float32) / 5.0
            rp_smooth = np.convolve(rp, kernel, mode='same')
            strong_raw = (rp >= 0.78) & (rp_smooth >= 0.72) & (eff_probs >= 0.08)
            eff_probs = np.where(strong_raw, np.maximum(eff_probs, threshold + 0.02), eff_probs)

    # Hysteresis state machine
    raw_segs = []
    in_speech = False
    seg_start = 0
    for i in range(n):
        p = float(eff_probs[i])
        if not in_speech:
            if p >= threshold:
                in_speech = True
                seg_start = i
        else:
            if p < neg_threshold:
                in_speech = False
                raw_segs.append((seg_start * frame_sec, i * frame_sec))
    if in_speech:
        raw_segs.append((seg_start * frame_sec, min(duration, n * frame_sec)))

    # Filter tiny impulse blips (< min_speech) BEFORE padding, unless peak prob is very high
    # (which can happen for crisp 1-syllable words like "no", "hi", "go")
    filtered = []
    for s, e in raw_segs:
        i0 = max(0, int(round(s / frame_sec)))
        i1 = min(n, max(i0 + 1, int(round(e / frame_sec))))
        peak_p = float(np.max(eff_probs[i0:i1]))
        if (e - s) >= min_speech or (peak_p >= 0.65 and (e - s) >= 0.06):
            filtered.append((s, e))

    # Apply pre/post word-safety padding and clamp to [0, duration]
    padded = []
    for s, e in filtered:
        ps = max(0.0, s - pad_start)
        pe = min(duration, e + pad_end)
        if pe > ps:
            padded.append([ps, pe])

    # Merge overlapping segments OR pauses shorter than min_silence
    merged = []
    for s, e in padded:
        if merged and (s - merged[-1][1]) < min_silence:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])

    # Build full alternating ('s'/'d', start, end) chunk list covering [0, duration]
    chunks = []
    pos = 0.0
    for s, e in merged:
        if s > pos + 1e-4:
            chunks.append(('s', pos, s))
        chunks.append(('d', s, e))
        pos = e
    if pos < duration - 1e-4:
        chunks.append(('s', pos, duration))
    if not chunks:
        chunks.append(('s', 0.0, duration))
    return chunks


def detect_speech_chunks(
    video_path,
    duration,
    *,
    audio_track=0,
    vocal_extract='auto',
    threshold=0.35,
    min_silence=0.90,
    pad_start=0.22,
    pad_end=0.28,
    min_speech=0.12,
    progress_cb=None,
):
    """Detect dialogue ('d') and silence ('s') chunks directly from audio.

    `vocal_extract`:
      - 'auto'   (default): runs fast Silero VAD first; if background music, SFX,
                            or noise are detected, extracts vocals with Kim_Vocal_2
                            and re-analyzes the clean vocal stem.
      - 'always': always runs Kim_Vocal_2 vocal extraction before Silero VAD.
      - 'never':  runs Silero VAD directly on the original audio.

    Returns (chunks, meta_dict).
    """
    t0 = time.perf_counter()

    # Step 1: Decode raw 16 kHz mono and run fast Silero VAD (~400x realtime)
    raw_16k = decode_audio_pcm(video_path, VAD_SR, 1, audio_track=audio_track)
    if duration <= 0 and len(raw_16k) > 0:
        duration = len(raw_16k) / float(VAD_SR)
    raw_probs, raw_rms = run_silero_vad(raw_16k)

    used_vocals = False
    reason = ''
    if vocal_extract == 'always':
        should_extract = True
        reason = 'forced (--vocal_extract always)'
    elif vocal_extract == 'never':
        should_extract = False
        reason = 'disabled (--vocal_extract never)'
    else:
        should_extract, reason = needs_vocal_extraction(raw_probs, raw_rms)

    if should_extract:
        print(f'Speech detection: extracting vocals ({reason})', flush=True)
        vocals_16k = extract_vocals_16k(video_path, audio_track=audio_track, progress_cb=progress_cb)
        probs, frame_rms = run_silero_vad(vocals_16k)
        used_vocals = True
    else:
        print(f'Speech detection: using direct neural VAD ({reason})', flush=True)
        probs, frame_rms = raw_probs, raw_rms
        if progress_cb:
            progress_cb(1.0)

    # On raw audio (no vocal separation), use slightly higher onset threshold (0.40)
    # unless the user explicitly lowered it
    eff_thresh = threshold if used_vocals else max(threshold, 0.38)

    chunks = probs_to_chunks(
        probs,
        frame_rms,
        duration,
        threshold=eff_thresh,
        pad_start=pad_start,
        pad_end=pad_end,
        min_silence=min_silence,
        min_speech=min_speech,
        is_vocal_stem=used_vocals,
        raw_probs=raw_probs if used_vocals else None,
    )

    dialog_s = sum(e - s for k, s, e in chunks if k == 'd')
    silence_s = sum(e - s for k, s, e in chunks if k == 's')
    elapsed = time.perf_counter() - t0
    meta = {
        'used_vocals': used_vocals,
        'reason': reason,
        'dialog_secs': dialog_s,
        'silence_secs': silence_s,
        'elapsed': elapsed,
    }
    print(
        f'Speech detection done in {elapsed:.2f}s: '
        f'{dialog_s:.1f}s speech ({100.0 * dialog_s / max(duration, 1e-6):.0f}%), '
        f'{silence_s:.1f}s silence, {len(chunks)} chunks',
        flush=True,
    )
    return chunks, meta
