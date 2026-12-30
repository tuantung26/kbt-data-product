"""Authenticated loopback image inference for the SHEIN browser extension.

This process never opens browsers, navigates pages, or changes browser identity.
One shared model set serves a bounded queue. Challenge images stay in RAM only.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
from collections import deque
from concurrent.futures import TimeoutError as FutureTimeout
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
import os
from pathlib import Path
import secrets
import threading
import time
from urllib.parse import urlparse
import uuid


ROOT = Path(__file__).resolve().parent
MAX_BODY = 12 * 1024 * 1024
KINDS = {'ordered_icons', 'reference_grid', 'text_grid'}


class SnapshotNotRendered(ValueError):
    pass


def existing_service(config):
    from http.client import HTTPConnection
    connection = HTTPConnection('127.0.0.1', config['port'], timeout=2)
    try:
        connection.request('GET', '/health', headers={'Authorization': 'Bearer ' + config['token']})
        response = connection.getresponse()
        body = json.loads(response.read(65536))
        return body if response.status == 200 and body.get('ok') and body.get('max_inference') == 1 else None
    except (OSError, ValueError):
        return None
    finally:
        connection.close()


def configuration(path):
    path = Path(path)
    if path.exists():
        config = json.loads(path.read_text(encoding='utf-8'))
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        config = {'token': secrets.token_urlsafe(32), 'port': 8765}
        with path.open('x', encoding='utf-8') as stream:
            json.dump(config, stream, indent=2)
    if not isinstance(config.get('token'), str) or len(config['token']) < 32:
        raise ValueError('Invalid local service token')
    port = config.get('port', 8765)
    if isinstance(port, bool) or not isinstance(port, int) or not 1024 <= port <= 65535:
        raise ValueError('Invalid local port')
    return config


def extension_origin(origin):
    parsed = urlparse(origin or '')
    return (parsed.scheme in {'chrome-extension', 'moz-extension'}
            and bool(parsed.netloc) and parsed.path in ('', '/')
            and not parsed.query and not parsed.fragment and not parsed.username)


def validate_snapshot(payload):
    from PIL import Image, ImageStat
    state = payload.get('state', {})
    if not isinstance(state, dict) or state.get('kind') not in KINDS:
        raise ValueError('Unsupported challenge')
    viewport = payload.get('viewport', {})
    width, height = viewport.get('width'), viewport.get('height')
    if any(isinstance(n, bool) or not isinstance(n, (int, float)) or not math.isfinite(n)
           for n in (width, height)):
        raise ValueError('Invalid viewport')
    width, height = round(width), round(height)
    if not 200 <= width <= 8192 or not 200 <= height <= 8192 or width * height > 16_000_000:
        raise ValueError('Viewport exceeds limits')
    boxes = state.get('boxes', [])
    if not isinstance(boxes, list) or not 2 <= len(boxes) <= 10:
        raise ValueError('Invalid challenge boxes')
    def check_box(box):
        if not isinstance(box, dict):
            raise ValueError('Invalid image box')
        values = [box.get(k) for k in ('x', 'y', 'width', 'height')]
        if any(isinstance(n, bool) or not isinstance(n, (int, float)) or not math.isfinite(n) for n in values):
            raise ValueError('Invalid image coordinates')
        x, y, w, h = values
        if x < 0 or y < 0 or w < 1 or h < 1 or x + w > width + 1 or y + h > height + 1:
            raise ValueError('Image box is outside the viewport')
    for box in boxes:
        check_box(box)
    if state['kind'] == 'ordered_icons':
        check_box(state.get('image'))
        check_box(state.get('hint'))
    else:
        if len(state.get('tiles', [])) != 9:
            raise ValueError('Expected nine tiles')
        for box in state['tiles']:
            check_box(box)
        if state['kind'] == 'reference_grid':
            check_box(state.get('reference'))
    encoded = payload.get('png', '')
    if not isinstance(encoded, str) or len(encoded) > MAX_BODY:
        raise ValueError('Invalid screenshot payload')
    original = base64.b64decode(encoded, validate=True)
    if len(original) > MAX_BODY:
        raise ValueError('Screenshot exceeds limits')
    with Image.open(io.BytesIO(original)) as image:
        if image.format != 'PNG' or image.width * image.height > 40_000_000:
            raise ValueError('Expected a bounded PNG screenshot')
        image.load()
        # CDP images can be device pixels. Models receive CSS-sized pixels.
        sx, sy = image.width / width, image.height / height
        if abs(sx - sy) > .02 or not .5 <= sx <= 4:
            raise ValueError('Screenshot and viewport aspect ratios differ')
        normalized = image.convert('RGB')
        if normalized.size != (width, height):
            normalized = normalized.resize((width, height), Image.Resampling.LANCZOS)
        for box in boxes:
            crop = normalized.crop((box['x'], box['y'], box['x'] + box['width'], box['y'] + box['height']))
            if max(ImageStat.Stat(crop).stddev) < 7:
                raise SnapshotNotRendered('A challenge region is blank or has not rendered')
        buffer = io.BytesIO()
        normalized.save(buffer, format='PNG')
    return {'state': state, 'raw': buffer.getvalue(), 'decoded_image': normalized}, original


def answer_points(prediction, state):
    points = prediction.get('points') or []
    picks = prediction.get('picks') or []
    if state['kind'] == 'ordered_icons':
        # The site can request three, four, or five icons. Do not reject a valid
        # three-icon answer solely because an older dataset used four icons.
        if not 2 <= len(points) <= 5:
            return []
        from shein_click_geometry import screenshot_pixel_to_css
        mapped = [screenshot_pixel_to_css(p, prediction['body_size'], state['image']) for p in points]
        return [{**p, 'target': i} for i, p in enumerate(mapped)]
    if len(picks) != 3 or len(set(picks)) != 3 or any(type(p) is not int or not 1 <= p <= 9 for p in picks):
        return []
    return [{'x': state['tiles'][p - 1]['x'] + state['tiles'][p - 1]['width'] / 2,
             'y': state['tiles'][p - 1]['y'] + state['tiles'][p - 1]['height'] / 2,
             'tile': p} for p in picks]


class ModelWorker:
    def __init__(self, warm_start=False):
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()
        self.models = None
        self.recent = deque(maxlen=20)
        self.metrics_lock = threading.Lock()
        self.preprocessing_slots = threading.BoundedSemaphore(2)
        self.startup = asyncio.run_coroutine_threadsafe(self.warm(), self.loop) if warm_start else None

    @property
    def ready(self):
        return self.startup is None or (self.startup.done() and self.startup.exception() is None)

    async def initialize(self):
        if self.models is None:
            from shein_inline_captcha import SharedCaptchaModels
            self.models = SharedCaptchaModels()
            self.models.slots = asyncio.Semaphore(1)
            await self.models.load()

    async def warm(self):
        await self.initialize()
        # Warm both frequently used visual routes before reporting MODEL_READY.
        # Previously the first ordered puzzle still loaded two DINO encoders
        # while its answer timer was running.
        def forward(engine):
            from PIL import Image
            import torch
            with torch.inference_mode():
                engines = [getattr(engine, name) for name in ('base', 'adapted') if hasattr(engine, name)] or [engine]
                for encoder in engines:
                    encoder.encode(encoder.transform(Image.new('RGB', (256, 256), 'white')).unsqueeze(0))
        for route in ('reference', 'ordered'):
            engine = await self.models.ensure(route)
            await asyncio.to_thread(forward, engine)
            print('MODEL_ROUTE_READY ' + route, flush=True)
        print('MODEL_READY: local inference is ready; no challenge image was saved.', flush=True)

    async def infer(self, snapshot):
        await self.initialize()
        prediction = await self.models.infer(snapshot)
        return prediction

    def process(self, payload):
        started = time.perf_counter()
        # Many browser profiles share one GPU, while screenshot decoding stays
        # bounded separately so twenty requests do not all compete on the CPU.
        with self.preprocessing_slots:
            snapshot, _ = validate_snapshot(payload)
        decoded = time.perf_counter()
        job = uuid.uuid4().hex
        future = asyncio.run_coroutine_threadsafe(self.infer(snapshot), self.loop)
        try:
            prediction = future.result(timeout=100)
        except FutureTimeout:
            future.cancel()
            raise TimeoutError('MODEL_TIMEOUT') from None
        points = answer_points(prediction, snapshot['state'])
        result = {'job': job, 'model': prediction.get('model'), 'points': points,
                'kind': snapshot['state']['kind'], 'status': 'answer' if points else 'needs_review',
                'timing': prediction.get('inference_timing', {}),
                'pipeline_timing': {'decode_seconds': decoded - started,
                                    'inference_roundtrip_seconds': time.perf_counter() - decoded,
                                    'total_seconds': time.perf_counter() - started},
                'image_saved': False, 'fingerprint_changed': False}
        with self.metrics_lock:
            self.recent.append({k: result[k] for k in ('kind', 'model', 'status', 'timing', 'pipeline_timing')})
        return result

    def telemetry(self):
        with self.metrics_lock:
            recent = list(self.recent)
        return {'recent': recent, 'route_devices': getattr(self.models, 'device_reports', {})}


class AssistantServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 16

    def __init__(self, config, worker, max_pending=24):
        if type(max_pending) is not int or not 1 <= max_pending <= 32:
            raise ValueError('max_pending must be 1..32')
        self.config = config
        self.worker = worker
        self.max_pending = max_pending
        self.capacity = threading.BoundedSemaphore(max_pending)
        super().__init__(('127.0.0.1', config['port']), Handler)


class Handler(BaseHTTPRequestHandler):
    server_version = 'SHEINLocalAssistant/0.1'

    def log_message(self, *_):
        pass  # Never log request bodies, local tokens, or signed challenge URLs.

    def origin_allowed(self):
        origin = self.headers.get('Origin')
        host = self.headers.get('Host', '')
        return host == f'127.0.0.1:{self.server.server_address[1]}' and (not origin or extension_origin(origin))

    def authorized(self):
        expected = 'Bearer ' + self.server.config['token']
        return hmac.compare_digest(self.headers.get('Authorization', ''), expected)

    def reply(self, status, body):
        data = json.dumps(body).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        if extension_origin(self.headers.get('Origin')) and self.origin_allowed():
            self.send_header('Access-Control-Allow-Origin', self.headers['Origin'])
            self.send_header('Vary', 'Origin')
        if status == 429:
            self.send_header('Retry-After', '3')
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self):
        if not self.origin_allowed():
            self.reply(403, {'error': 'ORIGIN_DENIED'})
            return
        self.send_response(204)
        self.send_header('Access-Control-Allow-Origin', self.headers['Origin'])
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Authorization, Content-Type')
        self.send_header('Access-Control-Allow-Private-Network', 'true')
        self.send_header('Content-Length', '0')
        self.end_headers()

    def do_GET(self):
        if not self.origin_allowed() or not self.authorized():
            self.reply(403, {'error': 'ACCESS_DENIED'})
        elif self.path == '/health':
            self.reply(200, {'ok': True, 'version': '0.3.2', 'max_inference': 1,
                             'max_pending': self.server.max_pending,
                             'ready': getattr(self.server.worker, 'ready', True),
                             'metrics': self.server.worker.telemetry() if hasattr(self.server.worker, 'telemetry') else {},
                             'fingerprint_rotation_supported': False})
        else:
            self.reply(404, {'error': 'NOT_FOUND'})

    def do_POST(self):
        if not self.origin_allowed() or not self.authorized():
            self.reply(403, {'error': 'ACCESS_DENIED'})
            return
        if self.path != '/infer':
            self.reply(404, {'error': 'NOT_FOUND'})
            return
        if not getattr(self.server.worker, 'ready', True):
            self.reply(503, {'error': 'MODEL_STARTING'})
            return
        if not self.server.capacity.acquire(blocking=False):
            self.reply(429, {'error': 'INFERENCE_QUEUE_FULL'})
            return
        try:
            self.connection.settimeout(15)
            length = int(self.headers.get('Content-Length', '-1'))
            if not 0 < length <= MAX_BODY:
                self.reply(413, {'error': 'PAYLOAD_TOO_LARGE'})
                return
            if self.headers.get('Content-Type', '').split(';')[0] != 'application/json':
                self.reply(415, {'error': 'EXPECTED_JSON'})
                return
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError('Expected a JSON object')
            result = self.server.worker.process(payload)
            self.reply(200, result)
        except SnapshotNotRendered:
            self.reply(425, {'error': 'SNAPSHOT_NOT_RENDERED'})
        except (ValueError, KeyError, TypeError) as error:
            self.reply(400, {'error': 'INVALID_SNAPSHOT', 'detail': str(error)[:160]})
        except TimeoutError:
            self.reply(504, {'error': 'MODEL_TIMEOUT'})
        except Exception:
            self.reply(500, {'error': 'LOCAL_INFERENCE_FAILED'})
        finally:
            self.server.capacity.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(ROOT / '.assistant.local.json'))
    parser.add_argument('--max-pending', type=int, default=24)
    args = parser.parse_args()
    os.chdir(ROOT)
    os.environ.setdefault('HF_HUB_CACHE', str(ROOT / 'models/hf_hub'))
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('SHEIN_ORDERED_ADAPTER', str(ROOT / 'models/ordered_adapter'))
    config = configuration(args.config)
    existing = existing_service(config)
    if existing:
        print('MODEL_READY: existing local service is ready.' if existing.get('ready') else 'Existing local service is warming its models.', flush=True)
        return
    # Refuse an occupied port before allocating another copy of CUDA models.
    server = AssistantServer(config, None, max_pending=args.max_pending)
    server.worker = ModelWorker(warm_start=True)
    print(f"Local service listening on 127.0.0.1:{config['port']}; models are warming up once.", flush=True)
    print('Uses installed models; no third-party CAPTCHA service. Ctrl+C to stop.', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
