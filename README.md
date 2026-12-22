# Smart Fast Forward for Movies and TV shows

This program takes a movie or TV episode and speeds up silent parts (gaps between subtitles) faster than dialogue parts so you watch quickly without missing spoken lines.

## How it works

By default, **lossless zero-reencode mode** runs a native multi-threaded C/libav engine (`fast_speedup.c`, compiled automatically on first run):

- **Video**: Stream-copies the original compressed video bitstream untouched and remaps packet PTS/DTS along the piecewise-linear speed map — **0% video quality loss** (preserves 10-bit, 4K, HDR10/Dolby Vision, and original bitrate). During high-speed silence segments, non-reference B-frames are thinned at the H.264/HEVC NAL level so playback stays smooth (~35–48 fps).
- **Audio**: Decodes, time-stretches (`atempo`, 0-sample cumulative A/V drift), and encodes AAC (`aac_at` on macOS, `aac` elsewhere) in parallel across all CPU cores with MDCT overlap priming for click-free seams, using bounded streaming RAM (~150 MB even on 4K 8-channel movies).
- **Subtitles (`-b`)**: Mathematically re-times subtitles and muxes them as **default + forced soft tracks** (`mov_text`/`tx3g` in MP4, `subrip` or bit-exact `hdmv_pgs_subtitle` in MKV).
- **Pixel burn-in (`--hard_burn`)**: When pixel-rasterized subtitles are strictly needed, uses a 2-stage pipeline (lossless warped intermediate + parallel audio, then a single linear burn-in pass with frame dropping before `libass`/PGS overlay and VideoToolbox hardware encoding on macOS — eliminating the `split=N`/`concat=N` filtergraph bottleneck).

## Requirements

- `ffmpeg` (with libav development headers + `pkg-config` + `clang`/`gcc` for the native engine; falls back to pure `ffmpeg` if unavailable)
- Python 3.8+
- `pysrt` (`pip install pysrt`)

## Install

```sh
uv tool install git+https://github.com/atulpatildbz/smart-speedup-moviesOrTvshows@<commit>
# or: pip install git+https://github.com/atulpatildbz/smart-speedup-moviesOrTvshows@<commit>
```

This installs a `smart-speedup` command that takes the same flags as `splitspeedconcatV2.py`.

## Browser & Phone (Zero Install, 100% Local WebAssembly)

Use it directly in your phone or desktop browser at **https://atulpatildbz.github.io/smart-speedup-moviesOrTvshows/** — no installation, no server, nothing uploaded.

The `web/` directory is a standalone browser-native version of the same C engine (`fast_speedup.c` + minimal FFmpeg compiled to WebAssembly, ~1.25 MB gzipped):

- **Same formats as desktop**: MKV, MP4, MOV, AVI, WebM, MPEG-TS; bit-exact video copy for H.264, HEVC 10-bit, HDR10, Dolby Vision, AV1, VP9; audio decoding for AAC, AC3, EAC3, DTS, Opus, FLAC, Vorbis, TrueHD, MP3, PCM; embedded SRT/ASS/WebVTT/`mov_text` and binary Blu-ray PGS subtitles plus external `.srt`.
- **Same lossless speed & O(1) RAM**: Uses WebAssembly SIMD + pthreads (multi-core via `coi-serviceworker.js` on static HTTPS hosts), streams input via `FileReaderSync` (`File.slice`), and streams output directly to disk via OPFS (`FileSystemSyncAccessHandle`) — handles multi-GB movies right on a phone without uploading anything.
- **Mobile-first UI**: Touch-friendly dialogue timeline, live runtime estimate, inline preview with synced WebVTT subtitles, and Download + native Share (`Save to Files` / open in VLC or Infuse).

Host `web/` on any static host (a GitHub Pages workflow is included at `.github/workflows/pages.yml`), or run it with the built-in backend (adds YouTube URL downloading via `yt-dlp` and CoreML `Kim_Vocal_2` vocal extraction + Silero VAD right in your phone browser):

```sh
smart-speedup-web            # local + Wi-Fi LAN
smart-speedup-web --tunnel   # public HTTPS link via Cloudflare Quick Tunnel (works on 5G/remotely)
# or from a checkout:
python -m speedup_gui --web --tunnel
```

To rebuild the WebAssembly binaries from source (requires Emscripten):

```sh
./scripts/build_wasm.sh
```

## GUI

```sh
uv tool install "smart-speedup[gui] @ git+https://github.com/atulpatildbz/smart-speedup-moviesOrTvshows@<commit>"
smart-speedup-gui [video]

# or from a checkout, with pysrt and pywebview installed:
python -m speedup_gui [video]
```

Drop in (or choose) a video, pick the audio and subtitle tracks, and drag the speed sliders. A dialogue map of the episode shows where the speech is, along with the resulting runtime. Click or drag on the map to pick a stretch, hit **Preview** to render a clip in under a second and watch it in the app, then **Speed up** for the whole file.

## Usage

```sh
# With subtitles (external .srt or embedded MKV SRT/PGS)
python splitspeedconcatV2.py -i <video> -s <subs.srt> -ds <dialog_speed> -ss <silence_speed> [-b]

# Without subtitles — automatic neural speech/silence detection (extracts vocals if music/SFX detected)
python splitspeedconcatV2.py -i <video> -ds 1.5 -ss 3.5

# Directly from a YouTube URL (downloads via yt-dlp, detects speech/silences with vocal extraction, speeds up)
python splitspeedconcatV2.py -i "https://www.youtube.com/watch?v=..." -ds 1.5 -ss 3.5
```

Common invocations:

```sh
# External .srt, lossless zero-reencode + synced default/forced soft subtitles (~1.4s for 22m)
python splitspeedconcatV2.py -i episode.mkv -s episode.srt -ds 1.5 -ss 3.5 -b

# Pull embedded SRT or PGS track from MKV (PGS automatically defaults to .mkv to stay ~100x lossless)
python splitspeedconcatV2.py -i episode.mkv -emkv --subtitle_track 0 -ds 1.5 -ss 3.5 -b

# No subtitles: auto vocal extraction (Kim_Vocal_2 MDX-Net) + Silero VAD v5
python splitspeedconcatV2.py -i lecture_or_movie.mp4 -ds 1.5 -ss 3.5
python splitspeedconcatV2.py -i noisy_action_scene.mp4 -ds 1.5 -ss 3.5 --vocal_extract always

# YouTube URL via yt-dlp (uses neural speech detection by default, or pass --yt_subs for YouTube subtitles)
python splitspeedconcatV2.py -i "https://www.youtube.com/watch?v=..." -ds 1.5 -ss 3.5 --yt_max_height 1080
python splitspeedconcatV2.py -i "https://www.youtube.com/watch?v=..." -ds 1.5 -ss 3.5 --yt_subs -b

# Pixel-burned subtitles (optimized 2-stage hardware pipeline)
python splitspeedconcatV2.py -i episode.mkv -emkv -ds 1.5 -ss 3.5 -b --hard_burn
python splitspeedconcatV2.py -i episode.mkv -emkv -ds 1.5 -ss 3.5 -b --hard_burn --high_quality

# Power-user: dial in explicit libx264 settings for --hard_burn
python splitspeedconcatV2.py -i episode.mkv -s episode.srt -ds 1.5 -ss 3.5 -b --hard_burn --crf 20 --preset veryfast
```

## Flags

| flag | what it does |
|---|---|
| `-i, --input_file` | local input video **or** YouTube / `yt-dlp` URL |
| `--url` | YouTube / `yt-dlp` video URL (alias for passing a URL to `-i`) |
| `-s, --subtitle_file` | external SRT (skip with `-emkv`, or omit both for automatic audio speech detection) |
| `-emkv, --extract_subs_mkv` | extract an embedded SRT or PGS track from the input MKV |
| `--detect_speech` | detect speech vs. silence directly from audio (automatic when no `-s`/`-emkv` given) |
| `--vocal_extract` | `auto` (default: extracts vocals with `Kim_Vocal_2` when music/SFX/noise is detected), `always`, or `never` |
| `--speech_threshold` | neural VAD speech threshold `0..1` (default `0.35`; lower = more sensitive) |
| `--min_silence` | minimum silence gap in seconds to speed up (default `0.90`) |
| `--pad_start` / `--pad_end` | pre/post word safety padding in seconds (default `0.22` / `0.28`) |
| `--yt_subs` | for YouTube URLs, download `.srt` subtitles via `yt-dlp` instead of audio detection |
| `--yt_max_height` | cap downloaded YouTube video height (e.g. `1080`, `720`) |
| `--keep_download` | keep the source video downloaded by `yt-dlp` |
| `--subtitle_track N` | which subtitle stream to extract (0-indexed within subtitle streams, default 0) |
| `--audio_track N` | which audio stream to keep (0-indexed within audio streams, default 0) |
| `-ds, --dialogue_speed` | playback speed during subtitled segments (e.g. `1.5`) |
| `-ss, --silence_speed` | playback speed during gaps (e.g. `3.5`) |
| `-b, --burn_subtitles` | include synced subtitles (default+forced soft subs in lossless mode, or pixel-burned with `--hard_burn`) |
| `--hard_burn` | pixel-burn subtitles into video frames (re-encodes video) |
| `-o, --output` | output path (default `<input>_output.mp4`, or `.mkv` for lossless PGS) |
| `--start SECS` | start this far into the input (for previews) |
| `--duration SECS` | only process this much of the input (for previews) |
| `--no_thin` | keep all non-reference B-frames during fast silence segments |
| `--max_fps FPS` | thin non-reference silence B-frames when effective fps exceeds this (default `48.0`) |
| `--audio_encoder` | `auto` (`aac_at` on macOS / `aac_fast` elsewhere), `aac_at`, `aac_fast`, `aac` |
| `--crf` | explicit libx264 CRF for `--hard_burn` |
| `--preset` | explicit libx264 preset for `--hard_burn` |
| `--high_quality` | near-source quality for `--hard_burn` (lossless mode is already bit-exact) |
| `--no_cleanup` | keep temp workdir for inspection |

## Measured throughput (Apple M4, 10 cores)

### Evolution across eras (identical 5-min 1080p HEVC 10-bit clip, `-ds 1.5 -ss 3.5 -b`)

```mermaid
xychart-beta
    title "5-Min 1080p HEVC 10-Bit Clip Wall Time (seconds, lower is faster)"
    x-axis ["2019-24 Original", "May 2026 Default", "May 2026 HQ", "Current Hard-Burn HQ", "Current Lossless"]
    y-axis "Wall Time (s)" 0 --> 210
    bar [56.47, 23.43, 204.43, 18.15, 0.47]
```

| Version | Wall time | Output size | Speedup vs 2019 | Video & subtitle quality |
|---|---:|---:|---:|---|
| 2019–2024 hand-written (`burn → 10s-offset split → speedup → concat`) | 56.47s | 121.2 MB | 1.0× | Double-encoded 8-bit `libx264 crf 27 ultrafast`, regex-stripped subs |
| May 2026 single-pass (`crf 27 ultrafast`) | 23.43s | 105.6 MB | 2.4× | Single-encoded 8-bit `libx264 crf 27 ultrafast` |
| May 2026 single-pass (`--high_quality`, `crf 18 medium`) | 204.43s | 132.8 MB | 0.28× | Single-encoded 8-bit `libx264 crf 18` |
| **Current `--hard_burn --high_quality`** | **18.15s** | 153.3 MB | **3.1×** *(11.3× vs May 2026 HQ)* | Near-source VideoToolbox HW burn (`q=72`), zero `split=N` blowup |
| **Current Lossless (`-b`, default)** | **0.47s** | **108.8 MB** | **118.9×** *(49.3× vs May 2026 / 430.4× vs HQ)* | **Bit-exact source 10-bit HEVC**, 10-thread `aac_at`, UTF-8 `tx3g` forced subs |

### Full-file end-to-end throughput (`-ds 1.5 -ss 3.5 -b`)

| Source | Previous (default / `--high_quality`) | New Lossless Engine | Speedup |
|---|---|---|---|
| 23m 1080p HEVC 10-bit anime + **PGS** (`Death Note`, 2ch) | ~105s / ~850s | **1.13s** | **~93× / ~750×** |
| 22m 1080p HEVC 10-bit + SRT (`Kim's Convenience`, 6ch) | ~102s / ~847s | **1.49s** | **~68× / ~568×** *(~170× vs 2019)* |
| 37m 1080p H.264 2.5GB + SRT (`Panchayat`, 6ch) | ~140s / ~1,100s | **3.87s** | **~36× / ~284×** |
| 2h 01m **4K HDR10** HEVC 4.1GB (`Guardians of the Galaxy`, 6ch) | ~1,800s+ / ~12,000s+ | **10.34s** | **~170×–1,100×** |
| 2h 11m 1080p HEVC 8ch, 1,320 chunks (`The Housemaid`) | ~700s+ / ~5,000s+ | **12.95s** | **~55×–390×** |
| 60s Preview + WebVTT | ~4.5s / ~39s | **0.41s** | **~11× / ~95×** |
| 120s `--hard_burn --high_quality` (true pixel burn) | 77.25s | **7.13s** | **10.8×** |

### Quality & sync guarantees

- **Bit-exact video**: Stream-copied directly from the source container (`hvc1` for HEVC MP4, `avc1` for H.264), preserving 10-bit depth, 4K resolution, HDR10 (`smpte2084`), film grain, and ~30–40% smaller files than lossy x264 re-encodes.
- **Zero-drift A/V/subtitle sync**: Verified to **0.0 ms video / ±0.4 ms subtitle / 0–19 ms audio** error with zero cumulative drift across 1,320-chunk 2-hour movies and click-free MDCT-primed parallel AAC seams (`1.34×` noise floor on a 440 Hz sine wave).

## Tests

Self-contained regression tests generate synthetic clips (no external media needed) and verify audio seam continuity, millisecond A/V/subtitle sync, H.264/HEVC 10-bit B-frame thinning, UTF-8/overlapping subtitles, binary PGS parsing & MKV warping, `--hard_burn` pixel rendering, and multi-track selection:

```sh
uv run python -m unittest discover -s tests -v
```
