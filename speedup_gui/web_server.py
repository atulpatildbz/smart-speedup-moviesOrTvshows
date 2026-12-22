"""
Static web server for the browser-native Smart Speedup app (`web/`).

Serves `web/` with Cross-Origin-Opener-Policy and Cross-Origin-Embedder-Policy
headers so multi-threaded WebAssembly (SharedArrayBuffer / pthreads) works
immediately on localhost and HTTPS tunnels. On plain HTTP LAN IPs, the browser
app automatically runs in single-threaded WASM SIMD mode (still zero video
re-encode).

Usage:
    smart-speedup-web [--host 0.0.0.0] [--port 8765] [--no-open]
    python -m speedup_gui.web_server
"""

import argparse
import functools
import os
import socket
import sys
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer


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


class COOPCOEPHandler(SimpleHTTPRequestHandler):
    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        '.wasm': 'application/wasm',
        '.js': 'application/javascript; charset=utf-8',
        '.mjs': 'application/javascript; charset=utf-8',
        '.json': 'application/manifest+json; charset=utf-8',
    }

    def end_headers(self):
        self.send_header('Cross-Origin-Opener-Policy', 'same-origin')
        self.send_header('Cross-Origin-Embedder-Policy', 'require-corp')
        self.send_header('Cross-Origin-Resource-Policy', 'same-origin')
        self.send_header('Cache-Control', 'no-cache')
        super().end_headers()

    def log_message(self, fmt, *args):
        pass


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Serve the browser-native Smart Speedup web app locally or on your LAN.'
    )
    parser.add_argument('--host', default='0.0.0.0', help='Bind address (default 0.0.0.0)')
    parser.add_argument('--port', type=int, default=8765, help='Port (default 8765)')
    parser.add_argument('--no-open', action='store_true', help='Do not auto-open browser')
    args = parser.parse_args(argv)

    web_dir = _find_web_dir()
    handler = functools.partial(COOPCOEPHandler, directory=web_dir)
    server = ThreadingHTTPServer((args.host, args.port), handler)

    local_url = f'http://localhost:{args.port}/'
    lan_ip = _lan_ip() if args.host in ('0.0.0.0', '::') else None
    print(f'Smart Speedup (Browser WASM) serving {web_dir}')
    print(f'  Local:   {local_url}  (multi-threaded WASM)')
    if lan_ip:
        print(f'  Phone:   http://{lan_ip}:{args.port}/  (same Wi-Fi; use HTTPS/GitHub Pages for multi-core WASM on phones)')
    print('Press Ctrl+C to stop.', flush=True)

    if not args.no_open:
        try:
            webbrowser.open(local_url)
        except Exception:
            pass

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\nStopped.')
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
