"""Local Web Dashboard HTTP Server for SHEIN Camoucat Tools (Level B).

Binds strictly to 127.0.0.1 (localhost-only) using Python's standard library
ThreadingHTTPServer. No external web framework dependencies required.
"""
from __future__ import annotations

from contextlib import suppress
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
import threading
from urllib.parse import parse_qs, urlparse
import webbrowser

APP_DIR = Path(__file__).resolve().parent
BUNDLE_DIR = APP_DIR.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from tool_core import (
    JobManager,
    TOOL_META,
    list_input_files,
    list_output_files,
    list_profiles,
    load_crawl_config,
    load_tools_config,
    preview_csv,
    resolve_path,
    save_tools_config,
    system_status,
)

UI_HTML_PATH = APP_DIR / 'web_ui/index.html'
MANAGER = JobManager()


class ToolWebHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def _send_json(self, payload: dict | list, status: int = 200) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(raw)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(raw)

    def _send_html(self, html_bytes: bytes) -> None:
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(html_bytes)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(html_bytes)

    def _read_json_body(self) -> dict:
        length = int(self.headers.get('Content-Length') or 0)
        if length <= 0 or length > 2_000_000:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode('utf-8'))

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        try:
            if path in ('/', '/index.html'):
                self._send_html(UI_HTML_PATH.read_bytes())
                return

            if path == '/api/state':
                self._send_json({
                    'status': system_status(),
                    'tools': TOOL_META,
                    'config': load_tools_config(),
                    'crawl_config': load_crawl_config(),
                    'profiles': list_profiles(),
                    'inputs': list_input_files(),
                    'outputs': list_output_files(),
                    'jobs': MANAGER.list_jobs(),
                })
                return

            if path == '/api/jobs':
                self._send_json({'jobs': MANAGER.list_jobs()})
                return

            if path.startswith('/api/jobs/'):
                job_id = path.split('/api/jobs/', 1)[1].strip('/')
                self._send_json({'job': MANAGER.get_job(job_id, include_logs=True)})
                return

            if path == '/api/outputs':
                self._send_json({'outputs': list_output_files(), 'inputs': list_input_files()})
                return

            if path == '/api/preview':
                rel = (qs.get('path') or [''])[0]
                limit = int((qs.get('limit') or ['25'])[0])
                self._send_json(preview_csv(rel, limit=max(1, min(100, limit))))
                return

            if path == '/api/download':
                rel = (qs.get('path') or [''])[0]
                target = resolve_path(rel, must_stay_inside=True)
                if not target.is_file():
                    self._send_json({'error': 'File not found'}, status=404)
                    return
                data = target.read_bytes()
                self.send_response(200)
                self.send_header('Content-Type', 'application/octet-stream')
                self.send_header('Content-Disposition', f'attachment; filename="{target.name}"')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            self._send_json({'error': 'Not found'}, status=HTTPStatus.NOT_FOUND)
        except KeyError as exc:
            self._send_json({'error': str(exc)}, status=404)
        except Exception as exc:
            self._send_json({'error': f'{type(exc).__name__}: {exc}'}, status=400)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path

        try:
            body = self._read_json_body()

            if path == '/api/jobs/start':
                tool = str(body.get('tool') or '').strip()
                params = body.get('params') or {}
                if body.get('save_defaults') and tool in TOOL_META:
                    cfg = load_tools_config()
                    cfg.setdefault(tool, {}).update({k: v for k, v in params.items() if k != 'url'})
                    save_tools_config(cfg)
                job = MANAGER.start_job(tool, params)
                self._send_json({'ok': True, 'job': job})
                return

            if path == '/api/jobs/stop':
                job_id = str(body.get('job_id') or '').strip()
                job = MANAGER.stop_job(job_id)
                self._send_json({'ok': True, 'job': job})
                return

            if path == '/api/open-folder':
                rel = str(body.get('path') or '').strip()
                target = resolve_path(rel, must_stay_inside=True) if rel else BUNDLE_DIR / 'runs'
                if target.is_file():
                    subprocess.Popen(['explorer.exe', f'/select,{target}'])
                elif target.is_dir():
                    subprocess.Popen(['explorer.exe', str(target)])
                else:
                    subprocess.Popen(['explorer.exe', str(target.parent)])
                self._send_json({'ok': True})
                return

            self._send_json({'error': 'Not found'}, status=HTTPStatus.NOT_FOUND)
        except KeyError as exc:
            self._send_json({'error': str(exc)}, status=404)
        except Exception as exc:
            self._send_json({'error': f'{type(exc).__name__}: {exc}'}, status=400)


def start_web_server(host: str = '127.0.0.1', port: int = 8787, open_browser: bool = True) -> None:
    server = ThreadingHTTPServer((host, port), ToolWebHandler)
    url = f'http://{host}:{port}/'
    print(f'============================================================', flush=True)
    print(f'  SHEIN CAMOUCAT TOOLBOX — WEB DASHBOARD', flush=True)
    print(f'  URL: {url}', flush=True)
    print(f'  Nhan Ctrl+C trong cua so nay de tat server.', flush=True)
    print(f'============================================================', flush=True)
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\nDang tat Web Dashboard...', flush=True)
    finally:
        with suppress(Exception):
            server.server_close()


if __name__ == '__main__':
    start_web_server()
