"""
yt_downloader.py — Download YouTube (and other yt-dlp-supported) videos cleanly
for processing with smart-speedup.
"""

import json
import os
import re
import shutil
import subprocess
import sys


URL_RE = re.compile(r'^https?://', re.IGNORECASE)


def is_url(value):
    return bool(value and isinstance(value, str) and URL_RE.match(value.strip()))


def _find_ytdlp():
    try:
        subprocess.run([sys.executable, '-m', 'yt_dlp', '--version'],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        return [sys.executable, '-m', 'yt_dlp']
    except Exception:
        pass
    exe = shutil.which('yt-dlp')
    if exe:
        return [exe]
    raise RuntimeError(
        'yt-dlp is required to download YouTube URLs. '
        'Install it via `pip install yt-dlp` or `brew install yt-dlp`.'
    )


def sanitize_filename(name, max_len=120):
    clean = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', '_', name or 'video').strip(' .')
    return (clean[:max_len].strip(' .')) or 'video'


def _find_js_runtime_args():
    """Detect available JS runtime (deno/node/bun) so modern yt-dlp YouTube
    extraction succeeds without HTTP 403 errors."""
    for name in ('deno', 'node', 'bun'):
        exe = shutil.which(name)
        if exe:
            return ['--js-runtimes', f'{name}:{exe}', '--remote-components', 'ejs:github']
    return []


def download_url(url, dest_dir, *, want_subs=False, sub_lang='en', max_height=None, progress_cb=None):
    """Download video from `url` into `dest_dir` via yt-dlp.

    Prefers MP4/H.264/HEVC + M4A/AAC (or best available merged to mp4/mkv) so
    downstream lossless zero-reencode speedup works at full speed everywhere.

    Returns dict: {
        'video_path': str,
        'subtitle_path': str | None,
        'title': str,
        'id': str,
    }
    """
    ytdlp = _find_ytdlp()
    js_args = _find_js_runtime_args()
    os.makedirs(dest_dir, exist_ok=True)

    # Probe metadata first for clean title / id
    info_cmd = ytdlp + js_args + ['--no-playlist', '--dump-single-json', '--no-warnings', url]
    info_raw = subprocess.check_output(info_cmd, text=True)
    info = json.loads(info_raw)
    title = info.get('title') or 'video'
    vid_id = info.get('id') or 'yt'
    safe_stem = f'{sanitize_filename(title)} [{vid_id}]'

    if max_height:
        fmt = (
            f'bv*[height<={max_height}][ext=mp4]+ba[ext=m4a]/'
            f'bv*[height<={max_height}]+ba/b[height<={max_height}]/b'
        )
    else:
        fmt = 'bv*[ext=mp4]+ba[ext=m4a]/bv*+ba/b'

    out_tmpl = os.path.join(dest_dir, safe_stem + '.%(ext)s')
    cmd = ytdlp + js_args + [
        '--no-playlist',
        '--newline',
        '-f', fmt,
        '--merge-output-format', 'mp4',
        '-o', out_tmpl,
        '--print', 'after_move:FINAL_PATH:%(filepath)s',
    ]

    if want_subs:
        cmd += [
            '--write-subs',
            '--write-auto-subs',
            '--sub-langs', f'{sub_lang}.*,{sub_lang}',
            '--convert-subs', 'srt',
        ]

    cmd.append(url)
    print(f'Downloading with yt-dlp: {title}', flush=True)

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    final_path = None
    lines = []
    pct_re = re.compile(r'\[download\]\s+([\d.]+)%')
    for raw_line in proc.stdout:
        line = raw_line.strip()
        if not line:
            continue
        lines.append(line)
        if line.startswith('FINAL_PATH:'):
            final_path = line[len('FINAL_PATH:'):].strip()
            continue
        m = pct_re.search(line)
        if m and progress_cb:
            try:
                progress_cb(float(m.group(1)) / 100.0, line)
            except Exception:
                pass
        elif line.startswith(('[download]', '[Merger]', '[info]')):
            print(line, flush=True)

    rc = proc.wait()
    if rc != 0:
        tail = '\n'.join(lines[-10:])
        raise RuntimeError(f'yt-dlp failed (exit {rc}):\n{tail}')

    if not final_path or not os.path.exists(final_path):
        # Locate downloaded video file matching safe_stem
        for ext in ('.mp4', '.mkv', '.webm', '.mov', '.m4v'):
            cand = os.path.join(dest_dir, safe_stem + ext)
            if os.path.exists(cand):
                final_path = cand
                break
    if not final_path or not os.path.exists(final_path):
        raise RuntimeError('yt-dlp finished but output video file could not be located.')

    sub_path = None
    if want_subs:
        base = os.path.splitext(final_path)[0]
        # Look for matching .srt (prefer non-auto / exact lang)
        cands = sorted(
            f for f in os.listdir(dest_dir)
            if f.startswith(os.path.basename(base)) and f.lower().endswith('.srt')
        )
        if cands:
            sub_path = os.path.join(dest_dir, cands[0])

    return {
        'video_path': final_path,
        'subtitle_path': sub_path,
        'title': title,
        'id': vid_id,
    }
