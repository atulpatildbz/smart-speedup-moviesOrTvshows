"""
Regression tests for no-subtitle speech/silence detection (Silero VAD + Kim_Vocal_2
MDX-Net vocal extraction) and yt-dlp YouTube URL integration.
"""

import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import speech_detect
import splitspeedconcatV2 as core
import yt_downloader


CLI = [sys.executable, core.__file__]


class TestSpeechDetectAndYT(unittest.TestCase):
    def test_probs_to_chunks_word_safety_and_merging(self):
        """Hysteresis, pre/post safety padding, short-word preservation, and
        <min_silence gap merging work as expected with zero clipped words."""
        # 20s audio at 32ms frames -> 625 frames
        n = 625
        probs = np.full(n, 0.02, dtype=np.float32)
        rms = np.full(n, 1e-4, dtype=np.float32)

        # Speech 1: 3.0s..5.0s, brief 0.5s pause (< 0.9s), Speech 2: 5.5s..7.0s -> should merge!
        probs[int(3.0 / 0.032):int(5.0 / 0.032)] = 0.85
        probs[int(5.5 / 0.032):int(7.0 / 0.032)] = 0.85
        # Short 1-word utterance at 12.0s..12.096s (3 frames = 96ms, high confidence) -> MUST NOT be dropped!
        probs[int(12.0 / 0.032):int(12.0 / 0.032) + 3] = 0.80
        # Trailing soft decay after Speech 2 (0.25 prob -> stays active via hysteresis > 0.18)
        probs[int(7.0 / 0.032):int(7.2 / 0.032)] = 0.25

        chunks = speech_detect.probs_to_chunks(
            probs, rms, duration=20.0,
            threshold=0.35, pad_start=0.22, pad_end=0.28, min_silence=0.90,
        )
        d_segs = [(s, e) for k, s, e in chunks if k == 'd']
        self.assertEqual(len(d_segs), 2, f'Expected 2 merged speech segments, got {d_segs}')
        # Segment 1 covers [3.0 - 0.22, ~7.2 + 0.28]
        self.assertLessEqual(d_segs[0][0], 2.80)
        self.assertGreaterEqual(d_segs[0][1], 7.40)
        # Segment 2 preserves the short 96ms word at 12.0s with padding
        self.assertLessEqual(d_segs[1][0], 11.82)
        self.assertGreaterEqual(d_segs[1][1], 12.35)

    def test_needs_vocal_extraction_auto_classifier(self):
        """Clean speech+silence skips vocal extraction; loud music/SFX triggers it."""
        n = 500
        # Clean audio: speech frames loud (-18 dB), non-speech frames quiet (-52 dB)
        probs_clean = np.zeros(n, dtype=np.float32)
        probs_clean[:250] = 0.9
        rms_clean = np.full(n, 10 ** (-52 / 20), dtype=np.float32)
        rms_clean[:250] = 10 ** (-18 / 20)
        should, _ = speech_detect.needs_vocal_extraction(probs_clean, rms_clean)
        self.assertFalse(should, 'Clean audio should not trigger vocal extraction')

        # Music/SFX audio: non-speech frames at -22 dB
        rms_music = np.full(n, 10 ** (-22 / 20), dtype=np.float32)
        should_m, _ = speech_detect.needs_vocal_extraction(probs_clean, rms_music)
        self.assertTrue(should_m, 'Loud background music/SFX must trigger vocal extraction')

    def test_yt_downloader_helpers(self):
        self.assertTrue(yt_downloader.is_url('https://www.youtube.com/watch?v=dQw4w9WgXcQ'))
        self.assertTrue(yt_downloader.is_url('https://youtu.be/dQw4w9WgXcQ'))
        self.assertFalse(yt_downloader.is_url('/tmp/movie.mkv'))
        self.assertFalse(yt_downloader.is_url('episode.mp4'))
        self.assertEqual(yt_downloader.sanitize_filename('A:B/C*D? "E"'), 'A_B_C_D_ _E_')

    def test_cli_no_subtitles_end_to_end(self):
        """CLI runs automatically without -s or -emkv using neural speech detection
        and produces a valid zero-error MP4."""
        with tempfile.TemporaryDirectory() as td:
            inp = os.path.join(td, 'nosub.mp4')
            out = os.path.join(td, 'nosub_out.mp4')
            # 12s clip: silence + synthetic tone (tests full no-sub pipeline end-to-end)
            subprocess.check_call([
                'ffmpeg', '-hide_banner', '-loglevel', 'error', '-y',
                '-f', 'lavfi', '-i', 'testsrc2=size=320x180:rate=24:duration=12',
                '-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=48000:duration=12',
                '-c:v', 'libx264', '-preset', 'ultrafast', '-c:a', 'aac',
                inp,
            ])
            subprocess.check_call(CLI + [
                '-i', inp, '-ds', '1.5', '-ss', '3.0',
                '--vocal_extract', 'never', '-o', out,
            ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self.assertTrue(os.path.exists(out))
            out_dur = core.get_duration(out)
            # Pure 440Hz sine is non-speech -> neural VAD classifies as silence -> ~4.0s
            self.assertAlmostEqual(out_dur, 4.0, delta=0.5)
            p = subprocess.run([
                'ffmpeg', '-hide_banner', '-v', 'error',
                '-i', out, '-fps_mode', 'passthrough', '-enc_time_base', '-1', '-f', 'null', '-',
            ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            self.assertEqual(p.returncode, 0)
            self.assertEqual(p.stderr.strip(), '')


if __name__ == '__main__':
    unittest.main()
