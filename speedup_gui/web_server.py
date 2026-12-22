"""
Web server & remote API backend for Smart Speedup (`web/`).

Serves the browser-native WASM app (`web/`) with COOP/COEP headers AND exposes
an isolated, CORS-enabled JSON/streaming API so phones and remote browsers can:
  - Paste any YouTube (or yt-dlp) URL -> download on this machine
  - Run full neural vocal extraction (Kim_Vocal_2 MDX-Net) + Silero VAD v5
  - Run the native C zero-reencode speedup engine (~100x speed)
  - Stream previews & full outputs with HTTP Range seeking + download

Usage:
    smart-speedup-web [--host 0.0.0.0] [--port 8765] [--tunnel] [--no-open]
    python -m speedup_gui --web [--tunnel]
"""

import argparse
import functools
import hmac
import http.cookies
import json
import os
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

# Ensure project root is importable when invoked as `python -m speedup_gui --web`
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


def _find_web_dir():
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(os.path.dirname(here), 'web'),
        os.path.join(here, 'web'),
        os.path.join(sys.prefix, 'share', 'smart-speedup', 'web'),
    ]
    for p in candidates:
        if os.path.isfile(os.path.join(p, 'index.html')):
            return p
    raise FileNotFoundError(
        'Could not locate web/ directory (checked: %s)' % ', '.join(candidates)
    )


def _lan_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(('8.8.8.8', 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return None


def _describe_track(s, is_audio=False):
    tags = s.get('tags', {})
    lang = tags.get('language', 'und')
    bits = [lang.upper() if lang != 'und' else 'Unknown', s.get('codec_name', '?')]
    if is_audio and s.get('channels'):
        bits.append({1: 'mono', 2: 'stereo', 6: '5.1', 8: '7.1'}.get(s['channels'], '%dch' % s['channels']))
    if tags.get('title'):
        bits.append(tags['title'])
    disp = s.get('disposition', {})
    if disp.get('forced'):
        bits.append('forced')
    if disp.get('default'):
        bits.append('default')
    return ' · '.join(bits)


def _pick_default(lst, ok=lambda s: True):
    for i, s in enumerate(lst):
        if s.get('disposition', {}).get('default') and ok(s):
            return i
    for i, s in enumerate(lst):
        if ok(s):
            return i
    return -1


class BackendState:
    """Isolated session/job manager storing all temp media inside `workdir`."""

    MAX_VIDEOS = 3

    def __init__(self, workdir, auth_token=None):
        self.workdir = workdir
        self.auth_token = auth_token or None
        self._lock = threading.Lock()
        self.videos = {}     # video_id -> dict(path, name, info, ...)
        self.video_order = []  # FIFO for bounded disk cleanup
        self.media = {}      # media_id -> (path, ctype, download_name)
        self.jobs = {}       # job_id -> dict(...)
        self.speech_cache = {}  # (video_id, audio_track, vocal_extract) -> (chunks, used_vocals, reason)
        self.sub_cache = {}     # (video_id, sub_track) -> (chunks, is_pgs, cached_srt_path)
        self._caps = self._probe_capabilities()

    def check_token(self, candidate):
        if not self.auth_token:
            return True
        if not candidate or not isinstance(candidate, str):
            return False
        return hmac.compare_digest(candidate, self.auth_token)

    def _evict_old_videos(self):
        while len(self.video_order) > self.MAX_VIDEOS:
            old_vid = self.video_order.pop(0)
            old = self.videos.pop(old_vid, None)
            if old:
                p = old.get('path')
                if p and p.startswith(self.workdir):
                    parent = os.path.dirname(p)
                    if parent != self.workdir and os.path.basename(parent).startswith('yt_'):
                        shutil.rmtree(parent, ignore_errors=True)
                    else:
                        try:
                            os.unlink(p)
                        except OSError:
                            pass
            for k in [k for k in self.speech_cache if k[0] == old_vid]:
                self.speech_cache.pop(k, None)
            for k in [k for k in self.sub_cache if k[0] == old_vid]:
                self.sub_cache.pop(k, None)

    def _probe_capabilities(self):
        has_yt = False
        try:
            import yt_downloader
            yt_downloader._find_ytdlp()
            has_yt = True
        except Exception:
            pass
        has_vad = False
        try:
            import numpy  # noqa: F401
            import onnxruntime  # noqa: F401
            import scipy  # noqa: F401
            has_vad = True
        except Exception:
            pass
        return {
            'backend': True,
            'ytdlp': has_yt,
            'neural_vad': has_vad,
            'vocal_extract': has_vad,
        }

    def capabilities(self):
        return dict(self._caps)

    def register_media(self, path, ctype, download_name=None):
        mid = secrets.token_hex(10)
        with self._lock:
            self.media[mid] = (path, ctype, download_name or os.path.basename(path))
        return mid

    def create_job(self, kind, phase='Starting…'):
        jid = secrets.token_hex(8)
        job = {
            'id': jid,
            'kind': kind,
            'status': 'running',
            'phase': phase,
            'progress': 0.0,
            'elapsed': 0.0,
            'started': time.time(),
            'log': [],
            'result': None,
            'error': None,
            'cancelled': False,
            'proc': None,
        }
        with self._lock:
            self.jobs[jid] = job
        return job

    def get_job_snapshot(self, jid, log_since=0):
        with self._lock:
            j = self.jobs.get(jid)
            if not j:
                return None
            elapsed = (time.time() - j['started']) if j['status'] == 'running' else j['elapsed']
            prog = j['progress']
            eta = (elapsed / prog - elapsed) if (j['status'] == 'running' and prog > 0.03) else None
            return {
                'id': j['id'],
                'kind': j['kind'],
                'status': j['status'],
                'phase': j['phase'],
                'progress': prog,
                'elapsed': elapsed,
                'eta': eta,
                'log': j['log'][log_since:],
                'log_total': len(j['log']),
                'result': j['result'],
                'error': j['error'],
            }

    def cancel_job(self, jid):
        with self._lock:
            j = self.jobs.get(jid)
            if not j or j['status'] != 'running':
                return False
            j['cancelled'] = True
            proc = j.get('proc')
        if proc:
            try:
                os.killpg(proc.pid, signal.SIGINT)
            except Exception:
                try:
                    proc.terminate()
                except Exception:
                    pass
        return True

    def _probe_video(self, path, display_name=None):
        out = subprocess.check_output([
            'ffprobe', '-v', 'error', '-of', 'json',
            '-show_entries',
            'format=duration:stream=codec_type,codec_name,channels,width,height,avg_frame_rate,r_frame_rate'
            ':stream_tags=language,title:stream_disposition=default,forced,attached_pic',
            path,
        ])
        info = json.loads(out)
        streams = info.get('streams', [])
        videos = [s for s in streams if s['codec_type'] == 'video' and not s.get('disposition', {}).get('attached_pic')]
        audios = [s for s in streams if s['codec_type'] == 'audio']
        subs = [s for s in streams if s['codec_type'] == 'subtitle']
        if not videos or not audios:
            raise ValueError('%s has no %s track.' % (os.path.basename(path), 'video' if not videos else 'audio'))

        duration = float(info.get('format', {}).get('duration') or 0)
        rate = videos[0].get('avg_frame_rate') or videos[0].get('r_frame_rate') or '24/1'
        if rate == '0/0':
            rate = videos[0].get('r_frame_rate') or '24/1'
        num, _, den = rate.partition('/')
        try:
            fps = float(num) / float(den or 1) or 24.0
        except (ValueError, ZeroDivisionError):
            fps = 24.0

        vid = secrets.token_hex(8)
        thumb_path = os.path.join(self.workdir, f'thumb_{vid}.jpg')
        subprocess.run([
            'ffmpeg', '-v', 'error', '-y', '-ss', str(duration * 0.1), '-i', path,
            '-frames:v', '1', '-vf', 'scale=480:-2', '-q:v', '4', thumb_path,
        ])
        thumb_url = None
        if os.path.exists(thumb_path):
            tid = self.register_media(thumb_path, 'image/jpeg', 'thumb.jpg')
            thumb_url = f'/api/media/{tid}'

        audio_default = max(_pick_default(audios), 0)
        subs_default = _pick_default(subs, lambda s: not s.get('disposition', {}).get('forced'))
        def_is_pgs = 0 <= subs_default < len(subs) and subs[subs_default].get('codec_name') == 'hdmv_pgs_subtitle'

        meta = {
            'videoId': vid,
            'name': display_name or os.path.basename(path),
            'fileSize': os.path.getsize(path),
            'duration': duration,
            'fps': fps,
            'width': videos[0].get('width', 0),
            'height': videos[0].get('height', 0),
            'size': '%dx%d' % (videos[0].get('width', 0), videos[0].get('height', 0)),
            'videoCodec': videos[0].get('codec_name', 'unknown'),
            'thumbUrl': thumb_url,
            'audio': [
                {
                    'index': i,
                    'codec': s.get('codec_name', '?'),
                    'channels': s.get('channels', 0),
                    'label': _describe_track(s, True),
                }
                for i, s in enumerate(audios)
            ],
            'subs': [
                {
                    'index': i,
                    'codec': s.get('codec_name', '?'),
                    'pgs': s.get('codec_name') == 'hdmv_pgs_subtitle',
                    'label': _describe_track(s, False),
                }
                for i, s in enumerate(subs)
            ],
            'audioDefault': audio_default,
            'subsDefault': subs_default,
            'defIsPgs': def_is_pgs,
        }
        with self._lock:
            self.videos[vid] = {'path': path, 'meta': meta}
            self.video_order.append(vid)
            self._evict_old_videos()
        return meta

    # ── Job starters ────────────────────────────────────────────────────

    def start_yt_fetch(self, url, max_height=1080):
        import yt_downloader
        url = (url or '').strip()
        if not yt_downloader.is_url(url):
            raise ValueError('Please enter a valid http(s) YouTube or video URL.')

        job = self.create_job('fetch', 'Fetching video info…')

        def _worker():
            try:
                dl_dir = os.path.join(self.workdir, f'yt_{job["id"]}')
                os.makedirs(dl_dir, exist_ok=True)

                def _on_prog(frac, line):
                    with self._lock:
                        job['progress'] = min(frac * 0.92, 0.92)
                        job['phase'] = f'Downloading… {int(frac * 100)}%'
                        if line:
                            job['log'].append(line)

                dl = yt_downloader.download_url(
                    url, dl_dir,
                    want_subs=False,
                    max_height=max_height,
                    progress_cb=_on_prog,
                )
                with self._lock:
                    job['progress'] = 0.95
                    job['phase'] = 'Inspecting video tracks…'
                meta = self._probe_video(dl['video_path'], display_name=os.path.basename(dl['video_path']))
                with self._lock:
                    job['progress'] = 1.0
                    job['phase'] = 'Ready'
                    job['result'] = meta
                    job['elapsed'] = time.time() - job['started']
                    job['status'] = 'done'
            except Exception as e:
                with self._lock:
                    job['elapsed'] = time.time() - job['started']
                    job['error'] = str(e)
                    job['status'] = 'cancelled' if job['cancelled'] else 'error'

        threading.Thread(target=_worker, daemon=True).start()
        return job['id']

    def start_analyze(self, video_id, mode='auto', audio_track=0, sub_track=0, vocal_extract='auto', srt_text=None):
        with self._lock:
            v = self.videos.get(video_id)
        if not v:
            raise ValueError('Video session expired or not found. Please reload the video.')

        job = self.create_job(
            'analyze',
            'Analyzing audio & extracting vocals…' if mode == 'auto' else 'Reading subtitles…'
        )

        def _worker():
            work = tempfile.mkdtemp(dir=self.workdir)
            try:
                path = v['path']
                dur = v['meta']['duration']
                if mode == 'auto':
                    ck = (video_id, int(audio_track), vocal_extract)
                    cached = self.speech_cache.get(ck)
                    if cached:
                        chunks, used_vocals, reason = cached
                    else:
                        import speech_detect

                        def _on_prog(frac):
                            with self._lock:
                                job['progress'] = min(frac * 0.95, 0.95)
                                job['phase'] = f'Extracting vocals… {int(frac * 100)}%'

                        chunks, meta = speech_detect.detect_speech_chunks(
                            path, dur,
                            audio_track=int(audio_track),
                            vocal_extract=vocal_extract,
                            progress_cb=_on_prog,
                        )
                        used_vocals = meta['used_vocals']
                        reason = meta['reason']
                        self.speech_cache[ck] = (chunks, used_vocals, reason)

                    res = {
                        'chunks': [[k, round(s, 3), round(e, 3)] for k, s, e in chunks],
                        'dialogSecs': sum(e - s for k, s, e in chunks if k == 'd'),
                        'silenceSecs': sum(e - s for k, s, e in chunks if k == 's'),
                        'pgs': False,
                        'usedVocals': used_vocals,
                        'reason': reason,
                    }
                else:
                    import splitspeedconcatV2 as core
                    srt_path = None
                    if mode == 'ext':
                        if not srt_text:
                            raise ValueError('No subtitle text provided.')
                        srt_path = os.path.join(self.workdir, f'ext_{video_id}_{job["id"]}.srt')
                        with open(srt_path, 'w', encoding='utf-8') as f:
                            f.write(srt_text)
                        chunks, _, is_pgs, _ = core.speed_map(path, work, srt_path, 0)
                        cached_srt = srt_path
                    else:
                        sk = (video_id, int(sub_track))
                        if sk in self.sub_cache:
                            chunks, is_pgs, cached_srt = self.sub_cache[sk]
                        else:
                            chunks, _, is_pgs, _ = core.speed_map(path, work, None, int(sub_track))
                            cached_srt = None
                            if not is_pgs:
                                ex = os.path.join(work, 'subs.srt')
                                if os.path.exists(ex):
                                    cached_srt = os.path.join(self.workdir, f'sub_{video_id}_{sub_track}.srt')
                                    shutil.copy2(ex, cached_srt)
                            self.sub_cache[sk] = (chunks, is_pgs, cached_srt)
                    res = {
                        'chunks': [[k, round(s, 3), round(e, 3)] for k, s, e in chunks],
                        'dialogSecs': sum(e - s for k, s, e in chunks if k == 'd'),
                        'silenceSecs': sum(e - s for k, s, e in chunks if k == 's'),
                        'pgs': is_pgs,
                        'usedVocals': False,
                        'reason': '',
                        'extSrtPath': cached_srt if mode == 'ext' else None,
                    }

                with self._lock:
                    job['progress'] = 1.0
                    job['phase'] = 'Done'
                    job['result'] = res
                    job['elapsed'] = time.time() - job['started']
                    job['status'] = 'done'
            except Exception as e:
                with self._lock:
                    job['elapsed'] = time.time() - job['started']
                    job['error'] = str(e)
                    job['status'] = 'cancelled' if job['cancelled'] else 'error'
            finally:
                shutil.rmtree(work, ignore_errors=True)

        threading.Thread(target=_worker, daemon=True).start()
        return job['id']

    def start_run(self, opts):
        import splitspeedconcatV2 as core
        vid = opts.get('videoId')
        with self._lock:
            v = self.videos.get(vid)
        if not v:
            raise ValueError('Video session expired or not found. Please reload the video.')

        preview = bool(opts.get('preview'))
        container = 'mp4' if preview else ('mkv' if opts.get('container') == 'mkv' else 'mp4')
        stem = os.path.splitext(v['meta']['name'])[0]
        dl_name = f'{stem} (Preview).{container}' if preview else f'{stem} (Sped).{container}'

        job = self.create_job('run', 'Rendering preview…' if preview else 'Speeding up…')
        out_path = os.path.join(self.workdir, f'out_{job["id"]}.{container}')
        vtt_path = os.path.join(self.workdir, f'out_{job["id"]}.vtt')

        args = [
            '-i', v['path'],
            '-ds', str(opts['ds']),
            '-ss', str(opts['ss']),
            '--audio_track', str(opts.get('audioTrack', 0)),
        ]

        mode = opts.get('mode', 'auto')
        burn = bool(opts.get('burn')) and mode != 'auto'
        if mode == 'auto':
            args += ['--detect_speech', '--vocal_extract', opts.get('vocalExtract', 'auto')]
            ck = (vid, int(opts.get('audioTrack', 0)), opts.get('vocalExtract', 'auto'))
            if ck in self.speech_cache:
                chunks, _, _ = self.speech_cache[ck]
                cjson = os.path.join(self.workdir, f'chunks_{job["id"]}.json')
                with open(cjson, 'w', encoding='utf-8') as f:
                    json.dump(chunks, f)
                args += ['--chunks_json', cjson]
        elif mode == 'ext':
            srt_text = opts.get('srtText') or ''
            srt_p = os.path.join(self.workdir, f'run_srt_{job["id"]}.srt')
            with open(srt_p, 'w', encoding='utf-8') as f:
                f.write(srt_text)
            args += ['-s', srt_p]
        else:
            sub_idx = int(opts.get('subTrack', 0))
            cached = self.sub_cache.get((vid, sub_idx))
            if cached and cached[2] and os.path.exists(cached[2]):
                args += ['-s', cached[2]]
            else:
                args += ['-emkv', '--subtitle_track', str(sub_idx)]

        if burn:
            args.append('-b')
            if container == 'mp4':
                args += ['--write_vtt', vtt_path]

        if preview:
            args += ['--start', str(opts.get('start', 0)), '--duration', str(opts.get('length', 60))]
        args += ['-o', out_path]

        fps = float(v['meta'].get('fps') or 24.0)

        def _worker():
            expected_secs = None
            try:
                proc = subprocess.Popen(
                    [sys.executable, '-u', core.__file__] + args,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                with self._lock:
                    job['proc'] = proc

                buf = b''
                while True:
                    chunk = proc.stdout.read1(4096)
                    if not chunk:
                        break
                    *lines, buf = re.split(rb'[\r\n]', buf + chunk)
                    for raw_l in lines:
                        line = raw_l.decode(errors='replace').strip()
                        if not line:
                            continue
                        m_f = re.match(r'frame=\s*(\d+)', line)
                        if m_f:
                            if expected_secs and expected_secs > 0:
                                frac = min(int(m_f.group(1)) / (expected_secs * fps), 0.99)
                                with self._lock:
                                    job['progress'] = frac
                            continue
                        m_e = re.match(r'Expected output duration: ([\d.]+)s', line)
                        if m_e:
                            expected_secs = float(m_e.group(1))
                        with self._lock:
                            job['log'].append(line)

                code = proc.wait()
                with self._lock:
                    job['proc'] = None
                    job['elapsed'] = time.time() - job['started']
                    if job['cancelled']:
                        job['status'] = 'cancelled'
                        return
                    if code != 0 or not os.path.exists(out_path):
                        job['status'] = 'error'
                        job['error'] = f'Processing failed (exit {code}). Check the log.'
                        return

                ctype = 'video/x-matroska' if container == 'mkv' else 'video/mp4'
                mid = self.register_media(out_path, ctype, dl_name)
                vtt_url = None
                if os.path.exists(vtt_path):
                    vid_vtt = self.register_media(vtt_path, 'text/vtt; charset=utf-8', 'subs.vtt')
                    vtt_url = f'/api/media/{vid_vtt}'

                with self._lock:
                    job['progress'] = 1.0
                    job['phase'] = 'Done'
                    job['result'] = {
                        'preview': preview,
                        'url': f'/api/media/{mid}',
                        'downloadUrl': f'/api/media/{mid}?download=1',
                        'vttUrl': vtt_url,
                        'outputName': dl_name,
                        'fileSize': os.path.getsize(out_path),
                        'isMkv': container == 'mkv',
                    }
                    job['status'] = 'done'
            except Exception as e:
                with self._lock:
                    job['proc'] = None
                    job['elapsed'] = time.time() - job['started']
                    job['error'] = str(e)
                    job['status'] = 'cancelled' if job['cancelled'] else 'error'

        threading.Thread(target=_worker, daemon=True).start()
        return job['id']


class SmartSpeedupHandler(SimpleHTTPRequestHandler):
    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        '.wasm': 'application/wasm',
        '.js': 'application/javascript; charset=utf-8',
        '.mjs': 'application/javascript; charset=utf-8',
        '.json': 'application/manifest+json; charset=utf-8',
    }

    def __init__(self, *args, state=None, **kwargs):
        self.state = state
        super().__init__(*args, **kwargs)

    def _cors_headers(self):
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type, X-Filename, Authorization')
        self.send_header('Cross-Origin-Resource-Policy', 'cross-origin')

    def _extract_token(self, parsed_url):
        auth = self.headers.get('Authorization', '')
        if auth.lower().startswith('bearer '):
            return auth[7:].strip()
        qs = urllib.parse.parse_qs(parsed_url.query)
        if 'token' in qs and qs['token']:
            return qs['token'][0]
        raw_cookie = self.headers.get('Cookie', '')
        if raw_cookie:
            c = http.cookies.SimpleCookie()
            try:
                c.load(raw_cookie)
                if 'ss_token' in c:
                    return c['ss_token'].value
            except Exception:
                pass
        return ''

    def _require_auth(self, parsed_url):
        if self.state.check_token(self._extract_token(parsed_url)):
            return True
        self._send_json({'error': 'Unauthorized: valid access token required.', 'auth_required': True}, 401)
        return False

    def end_headers(self):
        if self.path.startswith('/api/'):
            self._cors_headers()
        else:
            self.send_header('Cross-Origin-Opener-Policy', 'same-origin')
            self.send_header('Cross-Origin-Embedder-Policy', 'require-corp')
            self.send_header('Cross-Origin-Resource-Policy', 'same-origin')
            self.send_header('Cache-Control', 'no-cache')
        super().end_headers()

    def _send_json(self, obj, code=200):
        body = json.dumps(obj).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self):
        n = int(self.headers.get('Content-Length') or 0)
        raw = self.rfile.read(n) if n > 0 else b'{}'
        return json.loads(raw.decode('utf-8'))

    def do_OPTIONS(self):
        self.send_response(204)
        self.end_headers()

    def do_GET(self):
        parsed = urllib.parse.urlsplit(self.path)
        p = parsed.path

        if p.startswith('/api/'):
            if not self._require_auth(parsed):
                return

        if p == '/api/capabilities':
            caps = self.state.capabilities()
            caps['auth_enabled'] = bool(self.state.auth_token)
            return self._send_json(caps)

        if p.startswith('/api/jobs/'):
            jid = p[len('/api/jobs/'):].strip('/')
            qs = urllib.parse.parse_qs(parsed.query)
            since = int(qs.get('since', ['0'])[0] or 0)
            snap = self.state.get_job_snapshot(jid, log_since=since)
            if not snap:
                return self._send_json({'error': 'Job not found'}, 404)
            return self._send_json(snap)

        if p.startswith('/api/media/'):
            mid = p[len('/api/media/'):].strip('/')
            qs = urllib.parse.parse_qs(parsed.query)
            as_dl = qs.get('download', ['0'])[0] == '1'
            return self._serve_media(mid, as_dl)

        return super().do_GET()

    def do_POST(self):
        parsed = urllib.parse.urlsplit(self.path)
        p = parsed.path
        if p.startswith('/api/'):
            if not self._require_auth(parsed):
                return
        try:
            if p == '/api/auth':
                # Validated by _require_auth; set HttpOnly session cookie for same-origin media/downloads
                tok = self._extract_token(parsed)
                body = json.dumps({'ok': True}).encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', 'application/json; charset=utf-8')
                self.send_header('Content-Length', str(len(body)))
                self.send_header('Cache-Control', 'no-store')
                if tok:
                    proto = self.headers.get('X-Forwarded-Proto', '')
                    sec = '; Secure' if proto == 'https' else ''
                    self.send_header('Set-Cookie', f'ss_token={tok}; Path=/; HttpOnly; SameSite=Lax{sec}')
                self.end_headers()
                self.wfile.write(body)
                return

            if p == '/api/yt/fetch':
                body = self._read_json()
                jid = self.state.start_yt_fetch(
                    body.get('url', ''),
                    max_height=body.get('maxHeight', 1080),
                )
                return self._send_json({'jobId': jid})

            if p == '/api/upload':
                return self._handle_upload()

            if p == '/api/analyze':
                body = self._read_json()
                jid = self.state.start_analyze(
                    body.get('videoId'),
                    mode=body.get('mode', 'auto'),
                    audio_track=body.get('audioTrack', 0),
                    sub_track=body.get('subTrack', 0),
                    vocal_extract=body.get('vocalExtract', 'auto'),
                    srt_text=body.get('srtText'),
                )
                return self._send_json({'jobId': jid})

            if p == '/api/run':
                body = self._read_json()
                jid = self.state.start_run(body)
                return self._send_json({'jobId': jid})

            if p.startswith('/api/jobs/') and p.endswith('/cancel'):
                jid = p[len('/api/jobs/'):-len('/cancel')].strip('/')
                ok = self.state.cancel_job(jid)
                return self._send_json({'ok': ok})

            return self._send_json({'error': 'Unknown API endpoint'}, 404)
        except Exception as e:
            return self._send_json({'error': str(e)}, 400)

    def _handle_upload(self):
        length = int(self.headers.get('Content-Length') or 0)
        if length <= 0:
            return self._send_json({'error': 'Empty upload'}, 400)
        raw_name = urllib.parse.unquote(self.headers.get('X-Filename') or 'upload.mp4')
        safe_name = re.sub(r'[^A-Za-z0-9._ -]+', '_', os.path.basename(raw_name)) or 'upload.mp4'
        dst = os.path.join(self.state.workdir, f'up_{secrets.token_hex(6)}_{safe_name}')
        left = length
        with open(dst, 'wb') as f:
            while left > 0:
                chunk = self.rfile.read(min(65536, left))
                if not chunk:
                    break
                f.write(chunk)
                left -= len(chunk)
        meta = self.state._probe_video(dst, display_name=safe_name)
        return self._send_json(meta)

    def _serve_media(self, mid, as_download=False):
        with self.state._lock:
            entry = self.state.media.get(mid)
        if not entry:
            return self.send_error(404)
        path, ctype, dl_name = entry
        if not os.path.exists(path):
            return self.send_error(404)

        size = os.path.getsize(path)
        start, end = 0, size - 1
        m = re.match(r'bytes=(\d*)-(\d*)', self.headers.get('Range', ''))
        if m and (m.group(1) or m.group(2)):
            if m.group(1):
                start = int(m.group(1))
                end = min(int(m.group(2)), end) if m.group(2) else end
            else:
                start = max(size - int(m.group(2)), 0)
            if start > end or start >= size:
                self.send_response(416)
                self.send_header('Content-Range', f'bytes */{size}')
                self.end_headers()
                return
            self.send_response(206)
            self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
        else:
            self.send_response(200)

        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(end - start + 1))
        self.send_header('Accept-Ranges', 'bytes')
        self.send_header('Cache-Control', 'no-store')
        if as_download:
            ascii_name = re.sub(r'[^\x20-\x7e]+', '_', dl_name).replace('"', "'")
            utf8_name = urllib.parse.quote(dl_name)
            self.send_header('Content-Disposition', f'attachment; filename="{ascii_name}"; filename*=UTF-8\'\'{utf8_name}')
        self.end_headers()

        try:
            with open(path, 'rb') as f:
                f.seek(start)
                left = end - start + 1
                while left > 0:
                    data = f.read(min(1 << 16, left))
                    if not data:
                        break
                    self.wfile.write(data)
                    left -= len(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, fmt, *args):
        pass


def _start_cloudflared(port):
    exe = shutil.which('cloudflared')
    if not exe:
        raise RuntimeError(
            'cloudflared is required for --tunnel. Install it via `brew install cloudflared`.'
        )
    proc = subprocess.Popen(
        [exe, 'tunnel', '--no-autoupdate', '--url', f'http://127.0.0.1:{port}'],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    url_re = re.compile(r'https://[a-zA-Z0-9-]+\.trycloudflare\.com')
    found = []
    ev = threading.Event()

    def _reader():
        for line in proc.stdout:
            m = url_re.search(line)
            if m and not found:
                found.append(m.group(0))
                ev.set()

    threading.Thread(target=_reader, daemon=True).start()
    if not ev.wait(timeout=20):
        proc.terminate()
        raise RuntimeError('Timed out waiting for cloudflared tunnel URL.')
    return proc, found[0]


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Serve Smart Speedup web app + optional yt-dlp / neural vocal-VAD backend.'
    )
    parser.add_argument('--host', default='127.0.0.1', help='Bind address (default 127.0.0.1; use 0.0.0.0 for LAN)')
    parser.add_argument('--port', type=int, default=8765, help='Port (default 8765)')
    parser.add_argument('--tunnel', action='store_true', help='Expose over a token-protected HTTPS Cloudflare Quick Tunnel for phone/remote access')
    parser.add_argument('--token', default=None, help='Require this secret access token for all /api/* calls (auto-generated when --tunnel is set)')
    parser.add_argument('--no-open', action='store_true', help='Do not auto-open browser')
    args = parser.parse_args(argv)

    auth_token = args.token
    if args.tunnel and not auth_token:
        auth_token = secrets.token_urlsafe(24)

    web_dir = _find_web_dir()
    workdir = tempfile.mkdtemp(prefix='ssweb_')
    state = BackendState(workdir, auth_token=auth_token)
    handler = functools.partial(SmartSpeedupHandler, directory=web_dir, state=state)
    server = ThreadingHTTPServer((args.host, args.port), handler)

    local_url = f'http://localhost:{args.port}/'
    lan_ip = _lan_ip() if args.host in ('0.0.0.0', '::') else None
    caps = state.capabilities()

    print(f'Smart Speedup Web Server ({web_dir})', flush=True)
    print(f'  Features: yt-dlp={caps["ytdlp"]} | neural_vad+vocals={caps["vocal_extract"]} | auth={"REQUIRED" if auth_token else "off (local only)"}', flush=True)
    if auth_token:
        print(f'  Token:    {auth_token}', flush=True)
        print(f'  Local:    {local_url}#token={auth_token}', flush=True)
    else:
        print(f'  Local:    {local_url}', flush=True)
    if lan_ip:
        suffix = f'#token={auth_token}' if auth_token else ''
        print(f'  LAN:      http://{lan_ip}:{args.port}/{suffix}', flush=True)

    tunnel_proc = None
    if args.tunnel:
        tunnel_proc, pub_url = _start_cloudflared(args.port)
        gh_url = f'https://atulpatildbz.github.io/smart-speedup-moviesOrTvshows/?api={urllib.parse.quote(pub_url, safe="")}#token={auth_token}'
        print(f'  Public:   {pub_url}/#token={auth_token}', flush=True)
        print(f'  GH Pages: {gh_url}', flush=True)

    print('Press Ctrl+C to stop.', flush=True)

    if not args.no_open and not args.tunnel:
        try:
            import webbrowser
            webbrowser.open(local_url)
        except Exception:
            pass

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\nStopped.')
    finally:
        if tunnel_proc:
            tunnel_proc.terminate()
            try:
                tunnel_proc.wait(timeout=5)
            except Exception:
                tunnel_proc.kill()
        server.server_close()
        shutil.rmtree(workdir, ignore_errors=True)


if __name__ == '__main__':
    main()
