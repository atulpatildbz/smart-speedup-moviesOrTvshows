"""
High-signal regression tests for smart-speedup (native C engine + Python CLI).

Uses self-contained synthetic fixtures (no external media library required) to
verify the invariants that actually break in practice:
  - Click-free parallel AAC seams across thread & 150s streaming-window boundaries
  - Millisecond A/V/subtitle sync and zero cumulative drift (MP4, MKV, previews)
  - Spec-compliant H.264 & HEVC 10-bit non-reference B-frame thinning (0 decode errors)
  - UTF-8 & overlapping subtitle round-trip in MP4 mov_text + WebVTT generation
  - Binary PGS (.sup) timing extraction, lossless MKV PGS warping, and MP4 fallback
  - Pixel-burned subtitles (--hard_burn) genuinely rasterizing text onto frames
  - Multi-track selection (--audio_track / --subtitle_track)
"""

import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import splitspeedconcatV2 as core


CLI = [sys.executable, core.__file__]


def _run(cmd, **kw):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, **kw)
    if p.returncode != 0:
        raise AssertionError(
            f"Command failed ({p.returncode}): {' '.join(cmd)}\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}"
        )
    return p


def _probe(path):
    out = _run([
        "ffprobe", "-v", "error", "-of", "json",
        "-show_entries",
        "format=duration:stream=index,codec_type,codec_name,codec_tag_string,pix_fmt,channels:stream_disposition=default,forced",
        path,
    ]).stdout
    return json.loads(out)


def _assert_zero_decode_errors(test_case, path):
    p = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-v", "error",
            "-i", path, "-fps_mode", "passthrough", "-enc_time_base", "-1",
            "-f", "null", "-",
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    test_case.assertEqual(p.returncode, 0, f"Decode exited {p.returncode}: {p.stderr}")
    test_case.assertEqual(p.stderr.strip(), "", f"Decode warnings/errors on {path}:\n{p.stderr}")


def _build_pgs_segment(seg_type, pts_ms, payload=b""):
    pts_90k = int(round(pts_ms * 90.0))
    return b"PG" + struct.pack(">IIBH", pts_90k, 0, seg_type, len(payload)) + payload


def _build_pcs_payload(num_comps, width=320, height=180):
    # 11-byte PCS header + 8 bytes per composition object
    hdr = struct.pack(">HHBHBBBB", width, height, 0x10, 1, 0x80 if num_comps else 0x00, 0, 0, num_comps)
    objs = b"".join(struct.pack(">HBBHH", i, 0, 0, 10, 140) for i in range(num_comps))
    return hdr + objs


def _write_synthetic_sup(path, cues_ms):
    """Write a valid Blu-ray PGS .sup file with show/clear display sets + dummy ODS."""
    chunks = []
    # Minimal 1x1 palette + RLE object so ffmpeg recognizes valid PGS display sets
    pds_payload = bytes([0, 0, 0, 235, 128, 128, 255])  # palette 0, entry 0 = opaque white
    ods_rle = bytes([0, 1, 0, 0])  # 1 pixel of entry 0, end-of-line
    ods_payload = struct.pack(">HBB", 0, 0, 0xC0) + struct.pack(">I", len(ods_rle) + 4)[1:] + struct.pack(">HH", 1, 1) + ods_rle
    wds_payload = struct.pack(">BBHHHH", 1, 0, 10, 140, 1, 1)

    for s_ms, e_ms in cues_ms:
        # Show cue
        chunks.append(_build_pgs_segment(0x16, s_ms, _build_pcs_payload(1)))
        chunks.append(_build_pgs_segment(0x17, s_ms, wds_payload))
        chunks.append(_build_pgs_segment(0x14, s_ms, pds_payload))
        chunks.append(_build_pgs_segment(0x15, s_ms, ods_payload))
        chunks.append(_build_pgs_segment(0x80, s_ms))
        # Clear cue
        chunks.append(_build_pgs_segment(0x16, e_ms, _build_pcs_payload(0)))
        chunks.append(_build_pgs_segment(0x80, e_ms))

    with open(path, "wb") as f:
        f.write(b"".join(chunks))


class TestSmartSpeedup(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = core.ensure_fast_engine()
        if not cls.engine:
            raise unittest.SkipTest("Native C engine could not be compiled in this environment")

    def test_audio_seams_click_free_across_threads_and_windows(self):
        """Pure 440Hz sine across 170s triggers 2 streaming windows and 10 threads/window.
        Verifies MDCT priming leaves zero clicks or phase jumps at every seam."""
        with tempfile.TemporaryDirectory() as td:
            mkv = os.path.join(td, "sine.mkv")
            srt = os.path.join(td, "sine.srt")
            out = os.path.join(td, "out.mp4")

            _run([
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "lavfi", "-i", "color=c=black:s=160x90:r=24:d=170",
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=170",
                "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-b:a", "192k",
                mkv,
            ])
            with open(srt, "w") as f:
                f.write("1\n00:00:00,000 --> 00:02:50,000\nContinuous\n\n")

            _run(CLI + ["-i", mkv, "-s", srt, "-ds", "1.0", "-ss", "1.0", "-o", out])
            _assert_zero_decode_errors(self, out)

            pcm = subprocess.check_output([
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", out,
                "-map", "0:a:0", "-f", "f32le", "-ac", "1", "-ar", "48000", "-",
            ])
            samples = struct.unpack(f"<{len(pcm) // 4}f", pcm)
            sr = 48000
            self.assertAlmostEqual(len(samples) / sr, 170.0, delta=0.1)

            # Check 2nd-derivative click metric around every thread seam & the 150s window seam
            wf = int((150.0 * sr) // 1024)
            ncpu = max(1, os.cpu_count() or 4)
            fpw = wf // ncpu
            seams = [i * fpw * 1024 for i in range(1, ncpu)] + [wf * 1024]

            interior_d2 = max(
                abs(samples[i] - 2 * samples[i - 1] + samples[i - 2])
                for i in range(10000, 20000)
            )
            worst_seam = 0.0
            for s_idx in seams:
                for j in range(max(2, s_idx - 2048), min(len(samples) - 2, s_idx + 2048)):
                    d2 = abs(samples[j] - 2 * samples[j - 1] + samples[j - 2])
                    if d2 > worst_seam:
                        worst_seam = d2

            self.assertLess(
                worst_seam / max(interior_d2, 1e-9),
                5.0,
                f"Audible seam click detected: interior_d2={interior_d2:.5f}, worst_seam={worst_seam:.5f}",
            )

    def test_av_subtitle_sync_zero_drift(self):
        """Simultaneous white flash + 1kHz beep + MARKER SRT across 180s (20+ chunks).
        Checks MP4, MKV, and --start/--duration preview stay locked with zero drift."""
        with tempfile.TemporaryDirectory() as td:
            markers = [10.0, 55.0, 110.0, 165.0]
            dur = 180.0
            srt = os.path.join(td, "sync.srt")
            cues = []
            t = 2.0
            while t < dur - 5.0:
                cues.append((t, t + 4.0, f"Talk {t:.0f}"))
                t += 8.0
            cues = [(s, e, x) for s, e, x in cues if all(abs(s - m) > 4.5 and abs(e - m) > 1.5 for m in markers)]
            for m in markers:
                cues.append((m, m + 3.0, f"MARKER_{int(m)}"))
            cues.sort()
            with open(srt, "w") as f:
                for i, (s, e, txt) in enumerate(cues, 1):
                    f.write(f"{i}\n{core._fmt_srt_ms(int(s * 1000))} --> {core._fmt_srt_ms(int(e * 1000))}\n{txt}\n\n")

            flash = "+".join(f"between(t,{m - 0.015:.4f},{m + 0.025:.4f})" for m in markers)
            beep = "+".join(f"between(t,{m:.4f},{m + 0.050:.4f})" for m in markers)
            mkv = os.path.join(td, "syn.mkv")
            _run([
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "lavfi", "-i", f"color=c=black:s=240x136:r=24:d={dur},drawbox=c=white:t=fill:enable='{flash}'",
                "-f", "lavfi", "-i", f"aevalsrc='0.8*sin(2*PI*1000*t)*gt({beep},0)':s=48000:c=stereo:d={dur}",
                "-c:v", "libx264", "-preset", "ultrafast", "-g", "48", "-bf", "3",
                "-c:a", "aac", "-b:a", "192k", mkv,
            ])

            chunks, _, _, _ = core.speed_map(mkv, td, srt, 0)
            ds, ss = 1.5, 3.5

            def make_warp(chks):
                cum, acc = [], 0.0
                for k, s, e in chks:
                    sp = ss if k == "s" else ds
                    cum.append((s, e, sp, acc))
                    acc += (e - s) / sp

                def w(x):
                    for s, e, sp, ot in cum:
                        if x <= e:
                            return ot + max(0.0, x - s) / sp
                    return acc
                return w

            def verify_output(out_path, expected_markers, warp_fn, max_av_ms):
                _assert_zero_decode_errors(self, out_path)
                # Detect video flashes
                p = _run([
                    "ffmpeg", "-hide_banner", "-i", out_path,
                    "-vf", "scale=16:16,signalstats,metadata=print:key=lavfi.signalstats.YAVG:file=-",
                    "-an", "-sn", "-f", "null", "-",
                ])
                v_times, cur = [], None
                for line in p.stdout.splitlines():
                    if "pts_time:" in line:
                        cur = float(line.split("pts_time:")[1].split()[0])
                    elif "lavfi.signalstats.YAVG=" in line and cur is not None:
                        if float(line.split("=")[1]) > 100.0 and (not v_times or cur - v_times[-1] > 1.0):
                            v_times.append(cur)

                # Detect audio beeps
                pcm = subprocess.check_output([
                    "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", out_path,
                    "-map", "0:a:0", "-f", "f32le", "-ac", "1", "-ar", "48000", "-",
                ])
                samps = struct.unpack(f"<{len(pcm) // 4}f", pcm)
                a_times, idx = [], 0
                while idx < len(samps):
                    if abs(samps[idx]) > 0.15:
                        a_times.append(idx / 48000.0)
                        idx += 48000
                    else:
                        idx += 1

                # Extract subtitle markers
                ex = os.path.join(td, "ex.srt")
                _run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", out_path, "-map", "0:s:0", ex])
                s_times = {}
                for cs, _ce, txt in core._parse_srt_cues(ex):
                    if "MARKER_" in txt:
                        s_times[int(txt.strip().split("MARKER_")[1].split()[0])] = cs

                self.assertEqual(len(v_times), len(expected_markers))
                self.assertEqual(len(a_times), len(expected_markers))
                av_offsets = []
                for m, vt, at in zip(expected_markers, v_times, a_times):
                    exp = warp_fn(m)
                    st = s_times[int(m)]
                    self.assertLess(abs((vt - exp) * 1000.0), 20.0, f"video offset too large at {m}s")
                    self.assertLess(abs((st - vt) * 1000.0), 10.0, f"subtitle offset too large at {m}s")
                    av_ms = (at - vt) * 1000.0
                    self.assertLess(abs(av_ms), max_av_ms, f"A-V offset {av_ms:.1f}ms at {m}s")
                    av_offsets.append(av_ms)
                # Zero cumulative drift across the entire clip
                self.assertLess(max(av_offsets) - min(av_offsets), 20.0, f"A/V drifted: {av_offsets}")

            # 1. Full Lossless MP4
            out_mp4 = os.path.join(td, "out.mp4")
            _run(CLI + ["-i", mkv, "-s", srt, "-ds", "1.5", "-ss", "3.5", "-b", "-o", out_mp4])
            verify_output(out_mp4, markers, make_warp(chunks), max_av_ms=35.0)

            # 2. Full Lossless MKV
            out_mkv = os.path.join(td, "out.mkv")
            _run(CLI + ["-i", mkv, "-s", srt, "-ds", "1.5", "-ss", "3.5", "-b", "-o", out_mkv])
            verify_output(out_mkv, markers, make_warp(chunks), max_av_ms=45.0)

            # 3. Preview slice (--start 50 --duration 120 covers markers 55, 110, 165)
            out_pv = os.path.join(td, "pv.mp4")
            _run(CLI + ["-i", mkv, "-s", srt, "-ds", "1.5", "-ss", "3.5", "-b", "--start", "50", "--duration", "120", "-o", out_pv])
            pv_chunks = core.clip_chunks(chunks, 50.0, 170.0)
            verify_output(out_pv, [55.0, 110.0, 165.0], make_warp(pv_chunks), max_av_ms=35.0)

    def test_bframe_thinning_h264_and_hevc_10bit(self):
        """Verifies NAL non-reference B-frame thinning drops frames during 3.5x silence
        with ZERO decode errors, preserves HEVC 10-bit + hvc1 tag, and honors --no_thin."""
        with tempfile.TemporaryDirectory() as td:
            srt = os.path.join(td, "s.srt")
            # Short dialogue at start and end, 20s silence in the middle
            with open(srt, "w") as f:
                f.write("1\n00:00:00,500 --> 00:00:02,000\nStart\n\n")
                f.write("2\n00:00:22,000 --> 00:00:24,000\nEnd\n\n")

            for codec_name, v_args, expected_tag, expected_pix in [
                ("h264", ["-c:v", "libx264", "-preset", "fast", "-bf", "3", "-pix_fmt", "yuv420p"], "avc1", "yuv420p"),
                ("hevc", ["-c:v", "libx265", "-preset", "ultrafast", "-x265-params", "log-level=error:bframes=4:b-adapt=0", "-pix_fmt", "yuv420p10le"], "hvc1", "yuv420p10le"),
            ]:
                src = os.path.join(td, f"{codec_name}.mkv")
                _run([
                    "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=24:duration=25",
                    "-f", "lavfi", "-i", "sine=frequency=330:sample_rate=48000:duration=25",
                ] + v_args + ["-c:a", "aac", src])

                out_thin = os.path.join(td, f"{codec_name}_thin.mp4")
                p_thin = _run(CLI + ["-i", src, "-s", srt, "-ds", "1.5", "-ss", "3.5", "-b", "-o", out_thin])
                _assert_zero_decode_errors(self, out_thin)
                self.assertIn("video_dropped=", p_thin.stderr)
                dropped = int(p_thin.stderr.split("video_dropped=")[1].split()[0])
                self.assertGreater(dropped, 50, f"Expected non-ref B-frames to be thinned for {codec_name}")

                info = _probe(out_thin)
                v = [s for s in info["streams"] if s["codec_type"] == "video"][0]
                self.assertEqual(v["codec_name"], codec_name)
                self.assertEqual(v["codec_tag_string"], expected_tag)
                self.assertEqual(v["pix_fmt"], expected_pix)

                # --no_thin must keep 100% of frames
                out_full = os.path.join(td, f"{codec_name}_nothin.mp4")
                p_full = _run(CLI + ["-i", src, "-s", srt, "-ds", "1.5", "-ss", "3.5", "--no_thin", "-o", out_full])
                _assert_zero_decode_errors(self, out_full)
                dropped_full = int(p_full.stderr.split("video_dropped=")[1].split()[0])
                self.assertEqual(dropped_full, 0)

    def test_utf8_overlapping_subtitles_and_vtt(self):
        """Non-ASCII UTF-8 subtitles + punctuation survive MP4 mov_text muxing intact,
        [MUSIC] SDH cues are ignored for chunking, overlapping cues don't break muxing,
        and --write_vtt produces synced WebVTT."""
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "in.mkv")
            _run([
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "lavfi", "-i", "color=c=black:s=160x90:r=24:d=20",
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=20",
                "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", src,
            ])
            srt = os.path.join(td, "utf8.srt")
            with open(srt, "w", encoding="utf-8") as f:
                f.write(
                    "1\n00:00:01,000 --> 00:00:04,000\n[MUSIC PLAYING]\n\n"
                    "2\n00:00:06,000 --> 00:00:10,000\nIt's café time — नमस्ते!\n\n"
                    "3\n00:00:08,000 --> 00:00:12,000\nOverlapping line, \"quoted\"?\n\n"
                )
            out = os.path.join(td, "out.mp4")
            vtt = os.path.join(td, "out.vtt")
            _run(CLI + ["-i", src, "-s", srt, "-ds", "1.5", "-ss", "3.0", "-b", "--write_vtt", vtt, "-o", out])
            _assert_zero_decode_errors(self, out)

            info = _probe(out)
            subs = [s for s in info["streams"] if s["codec_type"] == "subtitle"]
            self.assertEqual(len(subs), 1)
            self.assertEqual(subs[0]["codec_name"], "mov_text")
            self.assertEqual(subs[0]["disposition"]["default"], 1)
            self.assertEqual(subs[0]["disposition"]["forced"], 1)

            back = os.path.join(td, "back.srt")
            _run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", out, "-map", "0:s:0", back])
            with open(back, encoding="utf-8") as f:
                back_txt = f.read()
            self.assertIn("It's café time — नमस्ते!", back_txt)
            self.assertIn('Overlapping line, "quoted"?', back_txt)
            self.assertNotIn("[MUSIC PLAYING]", back_txt)

            with open(vtt, encoding="utf-8") as f:
                vtt_txt = f.read()
            self.assertTrue(vtt_txt.startswith("WEBVTT"))
            self.assertIn("नमस्ते", vtt_txt)

    def test_pgs_binary_parser_lossless_mkv_and_mp4_fallback(self):
        """Binary PGS header scanner extracts exact timings, lossless MKV stream-copies
        warped PGS packets (default+forced), and explicit .mp4 falls back cleanly."""
        with tempfile.TemporaryDirectory() as td:
            sup = os.path.join(td, "test.sup")
            _write_synthetic_sup(sup, [(2000, 5000), (12000, 16000)])
            parsed_srt = os.path.join(td, "parsed.srt")
            n = core.pgs_to_srt(sup, parsed_srt)
            self.assertEqual(n, 2)
            cues = core._parse_srt_cues(parsed_srt)
            self.assertAlmostEqual(cues[0][0], 2.0, delta=0.02)
            self.assertAlmostEqual(cues[0][1], 5.0, delta=0.02)
            self.assertAlmostEqual(cues[1][0], 12.0, delta=0.02)
            self.assertAlmostEqual(cues[1][1], 16.0, delta=0.02)

            # Mux synthetic PGS into MKV (-copyts keeps PGS cue timestamps at 2s & 12s)
            pgs_mkv = os.path.join(td, "anime.mkv")
            _run([
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "lavfi", "-i", "color=c=black:s=320x180:r=24:d=20",
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=20",
                "-copyts", "-i", sup,
                "-map", "0:v", "-map", "1:a", "-map", "2:s",
                "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-c:s", "copy",
                pgs_mkv,
            ])

            # 1. Default output (no -o) auto-chooses .mkv and keeps lossless warped PGS!
            _run(CLI + ["-i", pgs_mkv, "-emkv", "-ds", "1.5", "-ss", "3.0", "-b"])
            auto_mkv = pgs_mkv + "_output.mkv"
            self.assertTrue(os.path.exists(auto_mkv), "PGS lossless mode should default to .mkv")
            _assert_zero_decode_errors(self, auto_mkv)
            info = _probe(auto_mkv)
            subs = [s for s in info["streams"] if s["codec_type"] == "subtitle"]
            self.assertEqual(subs[0]["codec_name"], "hdmv_pgs_subtitle")
            self.assertEqual(subs[0]["disposition"]["default"], 1)
            self.assertEqual(subs[0]["disposition"]["forced"], 1)
            # First PGS packet at 2.0s in 3.0x silence should warp to ~0.667s
            pgs_pts = [
                float(x.strip().rstrip(","))
                for x in _run([
                    "ffprobe", "-v", "error", "-select_streams", "s:0",
                    "-show_entries", "packet=pts_time", "-of", "csv=p=0", auto_mkv,
                ]).stdout.splitlines()
                if x.strip().rstrip(",") not in ("", "N/A")
            ]
            self.assertGreaterEqual(len(pgs_pts), 4)
            self.assertAlmostEqual(pgs_pts[0], 2.0 / 3.0, delta=0.05)

            # 2. Explicit .mp4 output on PGS falls back cleanly to --hard_burn
            out_mp4 = os.path.join(td, "pgs_forced.mp4")
            _run(CLI + ["-i", pgs_mkv, "-emkv", "-ds", "1.5", "-ss", "3.0", "-b", "-o", out_mp4])
            _assert_zero_decode_errors(self, out_mp4)

    def test_hard_burn_actually_draws_pixels(self):
        """Verifies --hard_burn rasterizes subtitles onto black video frames and produces
        a valid stream with no soft subtitle track."""
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "black.mkv")
            _run([
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "lavfi", "-i", "color=c=black:s=640x360:r=24:d=10",
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=10",
                "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", src,
            ])
            srt = os.path.join(td, "sub.srt")
            with open(srt, "w") as f:
                f.write("1\n00:00:02,000 --> 00:00:08,000\nBURNED SUBTITLE TEXT\n\n")

            out = os.path.join(td, "burned.mp4")
            _run(CLI + ["-i", src, "-s", srt, "-ds", "1.5", "-ss", "2.0", "-b", "--hard_burn", "-o", out])
            _assert_zero_decode_errors(self, out)

            info = _probe(out)
            self.assertEqual(len([s for s in info["streams"] if s["codec_type"] == "subtitle"]), 0)
            # Midpoint of dialog (in=5s -> out=2/2 + 3/1.5 = 3.0s) must have bright pixels from text!
            raw = subprocess.check_output([
                "ffmpeg", "-hide_banner", "-loglevel", "error",
                "-ss", "3.0", "-i", out, "-frames:v", "1", "-vf", "format=gray", "-f", "rawvideo", "-",
            ])
            self.assertGreater(max(raw), 180, "Subtitle pixels were not rasterized onto the frame!")

    def test_multi_track_audio_and_subtitle_selection(self):
        """Selects --audio_track 1 and --subtitle_track 1 from a multi-track MKV and
        verifies the selected streams (not track 0) appear in the output."""
        with tempfile.TemporaryDirectory() as td:
            srt0 = os.path.join(td, "s0.srt")
            srt1 = os.path.join(td, "s1.srt")
            with open(srt0, "w") as f:
                f.write("1\n00:00:01,000 --> 00:00:03,000\nWRONG_TRACK_ZERO\n\n")
            with open(srt1, "w") as f:
                f.write("1\n00:00:02,000 --> 00:00:08,000\nRIGHT_TRACK_ONE\n\n")

            src = os.path.join(td, "multi.mkv")
            _run([
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "lavfi", "-i", "color=c=black:s=160x90:r=24:d=12",
                "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo:d=12",       # audio 0: silent
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=12",  # audio 1: tone
                "-i", srt0, "-i", srt1,
                "-map", "0:v", "-map", "1:a", "-map", "2:a", "-map", "3:s", "-map", "4:s",
                "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-c:s", "srt",
                src,
            ])

            out = os.path.join(td, "out.mp4")
            _run(CLI + [
                "-i", src, "-emkv", "--audio_track", "1", "--subtitle_track", "1",
                "-ds", "1.5", "-ss", "3.0", "-b", "-o", out,
            ])
            _assert_zero_decode_errors(self, out)

            # Verify audio is the 440Hz tone (ffmpeg sine default amplitude=0.125 -> rms≈0.088)
            pcm = subprocess.check_output([
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", out,
                "-map", "0:a:0", "-f", "f32le", "-ac", "1", "-ar", "48000", "-",
            ])
            samps = struct.unpack(f"<{len(pcm) // 4}f", pcm)
            rms = math.sqrt(sum(x * x for x in samps) / max(len(samps), 1))
            self.assertGreater(rms, 0.05, f"Selected audio_track 1 appears silent (rms={rms:.4f})")

            # Verify subtitle text came from subtitle_track 1
            back = os.path.join(td, "back.srt")
            _run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", out, "-map", "0:s:0", back])
            with open(back, encoding="utf-8") as f:
                txt = f.read()
            self.assertIn("RIGHT_TRACK_ONE", txt)
            self.assertNotIn("WRONG_TRACK_ZERO", txt)


if __name__ == "__main__":
    unittest.main()
