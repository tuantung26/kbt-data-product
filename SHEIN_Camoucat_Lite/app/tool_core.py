"""Unified Core Engine for SHEIN Camoucat Tools (shared by CLI and Local Web UI).

Orchestrates the 4 standalone tools without modifying original MANIFEST.json files:
  1. listing : Fast category / search listing crawler (shein_crawl_infer.py)
  2. detail  : Single-worker or multi-worker ID/CSV detail crawler
               (shein_crawl_by_ids.py / shein_crawl_by_ids_parallel.py)
  3. stock   : Real-time size & stock crawler (shein_crawl_stock.py)
  4. visual  : Local DINOv3 visual embedding enricher (enrich_product_visual_ai.py)
"""
from __future__ import annotations

from collections import deque
from contextlib import suppress
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import uuid

APP_DIR = Path(__file__).resolve().parent
BUNDLE_DIR = APP_DIR.parent
TOOLS_CONFIG_PATH = BUNDLE_DIR / 'config/tools.json'
CRAWL_CONFIG_PATH = BUNDLE_DIR / 'config/crawl_config.json'
JOBS_LOG_DIR = BUNDLE_DIR / 'runs/tool_jobs'
PROXY_CONFIG_PATH = BUNDLE_DIR / 'private/proxies.json'
PROFILE_ROOT = BUNDLE_DIR / 'profiles'

TOOL_META = {
    'listing': {
        'id': 'listing',
        'title': 'Cào Danh Mục / Tìm Kiếm',
        'short': 'Listing',
        'description': 'Cào nhanh tên, giá, giá gốc, rating, ảnh ngoài và link từ URL danh mục hoặc tìm kiếm SHEIN.',
    },
    'detail': {
        'id': 'detail',
        'title': 'Cào Chi Tiết Theo ID',
        'short': 'Detail ID',
        'description': 'Cào đầy đủ 24 cột (mô tả, màu, size, ảnh gallery, SKU...) từ danh sách ID hoặc enrich trực tiếp vào master CSV (1 hoặc nhiều worker song song).',
    },
    'stock': {
        'id': 'stock',
        'title': 'Cào Tồn Kho (Stock)',
        'short': 'Stock',
        'description': 'Đọc tồn kho thực tế theo từng size, tổng tồn kho và trạng thái hết hàng (F12 Network + SSR + DOM).',
    },
    'visual': {
        'id': 'visual',
        'title': 'Visual AI (DINOv3 Local)',
        'short': 'Visual AI',
        'description': 'Tải ảnh sản phẩm và trích xuất vector đặc trưng hình ảnh bằng model DINOv3 chạy offline trên GPU/CPU.',
    },
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def local_stamp() -> str:
    return datetime.now().strftime('%Y%m%d_%H%M%S')


def safe_slug(name: str, fallback: str = 'output') -> str:
    slug = re.sub(r'[^a-zA-Z0-9_-]+', '_', (name or '').strip()).strip('_')
    return slug or fallback


def python_executable() -> str:
    venv_py = BUNDLE_DIR / '.venv/Scripts/python.exe'
    return str(venv_py) if venv_py.is_file() else sys.executable


def resolve_path(raw: str | Path, must_stay_inside: bool = False) -> Path:
    p = Path(str(raw).strip())
    if not p.is_absolute():
        p = (BUNDLE_DIR / p).resolve()
    else:
        p = p.resolve()
    if must_stay_inside and not p.is_relative_to(BUNDLE_DIR):
        raise ValueError(f'Path must stay inside workspace: {raw}')
    return p


def load_tools_config() -> dict:
    if TOOLS_CONFIG_PATH.is_file():
        return json.loads(TOOLS_CONFIG_PATH.read_text(encoding='utf-8-sig'))
    return {
        'domain': 'us.shein.com',
        'proxy_config': 'private/proxies.json',
        'profile_root': 'profiles',
        'listing': {},
        'detail': {},
        'stock': {},
        'visual': {},
    }


def save_tools_config(cfg: dict) -> None:
    TOOLS_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = TOOLS_CONFIG_PATH.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(TOOLS_CONFIG_PATH)


def load_crawl_config() -> dict:
    if CRAWL_CONFIG_PATH.is_file():
        return json.loads(CRAWL_CONFIG_PATH.read_text(encoding='utf-8-sig'))
    return {}


def proxy_count() -> int:
    if not PROXY_CONFIG_PATH.is_file():
        return 0
    with suppress(Exception):
        data = json.loads(PROXY_CONFIG_PATH.read_text(encoding='utf-8-sig'))
        return len(data.get('proxies', []))
    return 0


def list_profiles() -> list[dict]:
    total_proxies = proxy_count()
    items = []
    for i in range(1, max(20, total_proxies) + 1):
        pdir = PROFILE_ROOT / f'profile_{i:02}'
        ff = pdir / 'firefox'
        fp = pdir / 'camoucat_fingerprint.json'
        last_mod = ''
        if ff.is_dir():
            with suppress(OSError):
                last_mod = datetime.fromtimestamp(ff.stat().st_mtime).strftime('%Y-%m-%d %H:%M')
        items.append({
            'profile': i,
            'has_proxy': i <= total_proxies,
            'initialized': ff.is_dir(),
            'has_fingerprint': fp.is_file(),
            'last_used': last_mod,
        })
    return items


def list_input_files() -> list[dict]:
    """List candidate CSV/TXT/JSON input files across workspace."""
    candidates: list[Path] = []
    for folder in (
        BUNDLE_DIR,
        BUNDLE_DIR / 'config',
        BUNDLE_DIR / 'runs/crawl_results',
        BUNDLE_DIR / 'runs/crawl_by_ids',
        BUNDLE_DIR / 'runs/crawl_stock',
    ):
        if not folder.is_dir():
            continue
        for f in folder.iterdir():
            if not f.is_file():
                continue
            if f.suffix.lower() not in ('.csv', '.txt', '.json'):
                continue
            if f.name.lower() in ('manifest.json', 'source_build.json', 'check_result.json', 'fingerprint_test.json', 'tools.json', 'captcha_lab.json'):
                continue
            if f.name.endswith('.tmp'):
                continue
            candidates.append(f)

    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    result = []
    for f in candidates[:80]:
        rel = str(f.relative_to(BUNDLE_DIR)).replace('\\', '/')
        st = f.stat()
        result.append({
            'path': rel,
            'name': f.name,
            'size_bytes': st.st_size,
            'modified': datetime.fromtimestamp(st.st_mtime).strftime('%Y-%m-%d %H:%M:%S'),
        })
    return result


def list_output_files() -> list[dict]:
    """List generated CSV and NPZ output files."""
    candidates: list[Path] = []
    master = BUNDLE_DIR / 'data_crawl.csv'
    if master.is_file():
        candidates.append(master)
    runs_dir = BUNDLE_DIR / 'runs'
    if runs_dir.is_dir():
        for ext in ('*.csv', '*.npz'):
            for f in runs_dir.rglob(ext):
                if f.is_file() and 'snapshots' not in f.parts:
                    candidates.append(f)

    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    items = []
    for f in candidates[:80]:
        rel = str(f.relative_to(BUNDLE_DIR)).replace('\\', '/')
        st = f.stat()
        items.append({
            'path': rel,
            'name': f.name,
            'folder': str(f.parent.relative_to(BUNDLE_DIR)).replace('\\', '/'),
            'size_bytes': st.st_size,
            'modified': datetime.fromtimestamp(st.st_mtime).strftime('%Y-%m-%d %H:%M:%S'),
            'ext': f.suffix.lower(),
        })
    return items


def preview_csv(rel_path: str, limit: int = 25) -> dict:
    target = resolve_path(rel_path, must_stay_inside=True)
    if not target.is_file() or target.suffix.lower() != '.csv':
        raise FileNotFoundError(f'CSV file not found: {rel_path}')
    rows: list[dict] = []
    columns: list[str] = []
    total_rows = 0
    with target.open('r', encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        columns = list(reader.fieldnames or [])
        for row in reader:
            total_rows += 1
            if len(rows) < limit:
                rows.append({k: (v[:160] + '…' if isinstance(v, str) and len(v) > 160 else v) for k, v in row.items()})
    return {
        'path': str(target.relative_to(BUNDLE_DIR)).replace('\\', '/'),
        'columns': columns,
        'rows': rows,
        'total_rows': total_rows,
        'showing': len(rows),
    }


def build_command(tool_name: str, params: dict) -> tuple[list[str], dict[str, str], str]:
    """Validate parameters and return (argv, env_overrides, expected_output_path)."""
    cfg = load_tools_config()
    py = python_executable()
    domain = str(params.get('domain') or cfg.get('domain') or 'us.shein.com').strip()
    proxy_cfg = str(resolve_path(cfg.get('proxy_config', 'private/proxies.json')))
    profile_root = str(resolve_path(cfg.get('profile_root', 'profiles')))
    env: dict[str, str] = {
        'PYTHONUTF8': '1',
        'PYTHONUNBUFFERED': '1',
    }

    if tool_name == 'listing':
        url = str(params.get('url') or '').strip()
        name = safe_slug(str(params.get('name') or 'listing'), 'listing')
        profile = int(params.get('profile') or 2)
        max_pages = int(params.get('max_pages') or 20)
        delay = float(params.get('delay') if params.get('delay') not in (None, '') else 2.5)
        timeout = int(params.get('timeout') or 300)
        scroll_steps = int(params.get('scroll_steps') or 8)
        output_dir = resolve_path(params.get('output_dir') or 'runs/crawl_results')
        output_file = str(params.get('output_file') or '').strip()
        timestamp_output = bool(params.get('timestamp_output', True))
        if not output_file:
            output_file = f'{name}_{local_stamp()}.csv' if timestamp_output else f'{name}.csv'
        elif not output_file.lower().endswith('.csv'):
            output_file += '.csv'
        elif timestamp_output and not re.search(r'_\d{8}_\d{6}\.csv$', output_file):
            stem = Path(output_file).stem
            output_file = f'{stem}_{local_stamp()}.csv'

        cmd = [
            py, '-I', '-X', 'utf8',
            str(APP_DIR / 'tools/shein_crawl_infer.py'),
            '--profile', str(profile),
            '--max-pages', str(max_pages),
            '--delay', str(delay),
            '--timeout', str(timeout),
            '--scroll-steps', str(scroll_steps),
            '--output', str(output_dir),
            '--output-file', output_file,
            '--proxy-config', proxy_cfg,
            '--profile-root', profile_root,
        ]
        if url:
            cmd.extend(['--url', url, '--name', name])
        else:
            cmd.extend(['--config', str(CRAWL_CONFIG_PATH)])
        if params.get('with_details'):
            cmd.append('--with-details')
        expected = str((output_dir / output_file).relative_to(BUNDLE_DIR)).replace('\\', '/') if (output_dir / output_file).is_relative_to(BUNDLE_DIR) else str(output_dir / output_file)
        return cmd, env, expected

    if tool_name == 'detail':
        mode = str(params.get('mode') or 'input').strip().lower()
        workers = max(1, min(20, int(params.get('workers') or 1)))
        start_profile = max(1, min(20, int(params.get('start_profile') or 1)))
        delay = float(params.get('delay') if params.get('delay') not in (None, '') else 2.5)
        timeout = int(params.get('timeout') or 300)
        output_dir = resolve_path(params.get('output_dir') or 'runs/crawl_by_ids')
        output_file = str(params.get('output_file') or '').strip()
        refresh_after_days = int(params.get('refresh_after_days') or 0)
        limit = int(params.get('limit') or 0)

        if workers > 1 or mode == 'enrich':
            # Multi-worker parallel crawler (also handles atomic enrich-csv cleanly even with 1 worker)
            cmd = [
                py, '-I', '-X', 'utf8',
                str(APP_DIR / 'tools/shein_crawl_by_ids_parallel.py'),
                '--workers', str(workers),
                '--start-profile', str(start_profile),
                '--delay', str(delay),
                '--timeout', str(timeout),
                '--domain', domain,
                '--proxy-config', proxy_cfg,
                '--profile-root', profile_root,
                '--output', str(output_dir),
                '--refresh-after-days', str(refresh_after_days),
            ]
            if mode == 'enrich':
                enrich_csv = resolve_path(params.get('enrich_csv') or 'data_crawl.csv')
                if not enrich_csv.is_file():
                    raise FileNotFoundError(f'Khong tim thay master CSV: {enrich_csv}')
                cmd.extend(['--enrich-csv', str(enrich_csv)])
                expected = str(enrich_csv.relative_to(BUNDLE_DIR)).replace('\\', '/') if enrich_csv.is_relative_to(BUNDLE_DIR) else str(enrich_csv)
            else:
                input_file = resolve_path(params.get('input') or 'config/product_ids.txt')
                if not input_file.is_file():
                    raise FileNotFoundError(f'Khong tim thay file input: {input_file}')
                base_name = safe_slug(output_file or f'ids_{local_stamp()}', 'ids_output')
                cmd.extend(['--input', str(input_file), '--output-file', base_name])
                expected_p = output_dir / f'{base_name}.csv'
                expected = str(expected_p.relative_to(BUNDLE_DIR)).replace('\\', '/') if expected_p.is_relative_to(BUNDLE_DIR) else str(expected_p)
            return cmd, env, expected

        # Single-worker direct ID crawler
        input_file = resolve_path(params.get('input') or 'config/product_ids.txt')
        if not input_file.is_file():
            raise FileNotFoundError(f'Khong tim thay file input: {input_file}')
        cmd = [
            py, '-I', '-X', 'utf8',
            str(APP_DIR / 'tools/shein_crawl_by_ids.py'),
            '--input', str(input_file),
            '--profile', str(start_profile),
            '--delay', str(delay),
            '--timeout', str(timeout),
            '--domain', domain,
            '--proxy-config', proxy_cfg,
            '--profile-root', profile_root,
            '--output', str(output_dir),
        ]
        if limit > 0:
            cmd.extend(['--limit', str(limit)])
        if output_file:
            base_name = safe_slug(Path(output_file).stem, 'ids_output')
            cmd.extend(['--output-file', base_name])
            expected_p = output_dir / f'{base_name}.csv'
            expected = str(expected_p.relative_to(BUNDLE_DIR)).replace('\\', '/') if expected_p.is_relative_to(BUNDLE_DIR) else str(expected_p)
        else:
            expected = str(output_dir.relative_to(BUNDLE_DIR)).replace('\\', '/') if output_dir.is_relative_to(BUNDLE_DIR) else str(output_dir)
        return cmd, env, expected

    if tool_name == 'stock':
        single_id = str(params.get('single_id') or '').strip()
        profile = max(1, min(20, int(params.get('profile') or 6)))
        delay = float(params.get('delay') if params.get('delay') not in (None, '') else 3.5)
        timeout = int(params.get('timeout') or 300)
        limit = int(params.get('limit') or 0)
        output_dir = resolve_path(params.get('output_dir') or 'runs/crawl_stock')
        output_file = safe_slug(str(params.get('output_file') or f'stock_{local_stamp()}'), 'shein_stock_live')

        cmd = [
            py, '-I', '-X', 'utf8',
            str(APP_DIR / 'tools/shein_crawl_stock.py'),
            '--profile', str(profile),
            '--delay', str(delay),
            '--timeout', str(timeout),
            '--domain', domain,
            '--proxy-config', proxy_cfg,
            '--profile-root', profile_root,
            '--output', str(output_dir),
            '--output-file', output_file,
        ]
        if single_id:
            cmd.extend(['--id', single_id])
        else:
            input_file = resolve_path(params.get('input') or 'kbt_bridge_top3000_ids.csv')
            if not input_file.is_file():
                raise FileNotFoundError(f'Khong tim thay file input: {input_file}')
            cmd.extend(['--input', str(input_file)])
        if limit > 0:
            cmd.extend(['--limit', str(limit)])
        expected_p = output_dir / f'{output_file}.csv'
        expected = str(expected_p.relative_to(BUNDLE_DIR)).replace('\\', '/') if expected_p.is_relative_to(BUNDLE_DIR) else str(expected_p)
        return cmd, env, expected

    if tool_name == 'visual':
        csv_file = resolve_path(params.get('csv') or 'data_crawl.csv')
        if not csv_file.is_file():
            raise FileNotFoundError(f'Khong tim thay file CSV: {csv_file}')
        output_dir = resolve_path(params.get('output_dir') or 'runs/visual_ai')
        workers = max(1, min(32, int(params.get('workers') or 8)))
        batch_size = max(1, min(128, int(params.get('batch_size') or 16)))
        timeout = int(params.get('timeout') or 20)
        device = str(params.get('device') or 'auto').strip().lower()
        if device not in ('auto', 'cuda', 'cpu'):
            device = 'auto'

        env.update({
            'HF_HUB_CACHE': str(BUNDLE_DIR / 'models/hf_hub'),
            'HF_HOME': str(BUNDLE_DIR / 'data/huggingface'),
            'HF_HUB_OFFLINE': '1',
            'TRANSFORMERS_OFFLINE': '1',
            'SHEIN_INFERENCE_DEVICE': device,
        })
        cmd = [
            py, '-I', '-X', 'utf8',
            str(APP_DIR / 'tools/enrich_product_visual_ai.py'),
            '--csv', str(csv_file),
            '--output', str(output_dir),
            '--workers', str(workers),
            '--batch-size', str(batch_size),
            '--timeout', str(timeout),
        ]
        if params.get('force'):
            cmd.append('--force')
        expected_p = output_dir / 'dinov3_embeddings.npz'
        expected = str(expected_p.relative_to(BUNDLE_DIR)).replace('\\', '/') if expected_p.is_relative_to(BUNDLE_DIR) else str(expected_p)
        return cmd, env, expected

    raise ValueError(f'Unknown tool: {tool_name}')


@dataclass
class JobRecord:
    job_id: str
    tool: str
    params: dict
    command: list[str]
    expected_output: str
    log_file: str
    status: str = 'running'  # running | waiting_verification | completed | failed | stopped
    started_at: str = field(default_factory=utc_now)
    finished_at: str = ''
    exit_code: int | None = None
    pid: int | None = None
    stats: dict = field(default_factory=lambda: {'ok': 0, 'failed': 0, 'pages': 0, 'total': 0, 'last_event': ''})
    logs: deque = field(default_factory=lambda: deque(maxlen=500))
    _process: subprocess.Popen | None = field(default=None, repr=False)

    def to_dict(self, include_logs: bool = False) -> dict:
        data = {
            'job_id': self.job_id,
            'tool': self.tool,
            'tool_title': TOOL_META.get(self.tool, {}).get('title', self.tool),
            'params': self.params,
            'expected_output': self.expected_output,
            'log_file': self.log_file,
            'status': self.status,
            'started_at': self.started_at,
            'finished_at': self.finished_at,
            'exit_code': self.exit_code,
            'pid': self.pid,
            'stats': dict(self.stats),
        }
        if include_logs:
            data['logs'] = list(self.logs)
        return data


class JobManager:
    def __init__(self):
        self._lock = threading.Lock()
        self._jobs: dict[str, JobRecord] = {}
        JOBS_LOG_DIR.mkdir(parents=True, exist_ok=True)

    def start_job(self, tool_name: str, params: dict) -> dict:
        cmd, env_overrides, expected_output = build_command(tool_name, params)
        job_id = f'{tool_name}_{local_stamp()}_{uuid.uuid4().hex[:6]}'
        log_path = JOBS_LOG_DIR / f'{job_id}.log'

        full_env = os.environ.copy()
        full_env.update(env_overrides)
        creationflags = getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0)

        proc = subprocess.Popen(
            cmd,
            cwd=str(BUNDLE_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding='utf-8',
            errors='replace',
            bufsize=1,
            env=full_env,
            creationflags=creationflags,
        )

        record = JobRecord(
            job_id=job_id,
            tool=tool_name,
            params=params,
            command=cmd,
            expected_output=expected_output,
            log_file=str(log_path.relative_to(BUNDLE_DIR)).replace('\\', '/'),
            pid=proc.pid,
            _process=proc,
        )
        with self._lock:
            self._jobs[job_id] = record

        thread = threading.Thread(target=self._pump_output, args=(record, log_path), daemon=True)
        thread.start()
        return record.to_dict(include_logs=True)

    def _update_stats_from_line(self, record: JobRecord, line: str) -> None:
        stripped = line.strip()
        if not stripped.startswith('{'):
            return
        with suppress(Exception):
            payload = json.loads(stripped)
            ev = str(payload.get('event') or '')
            if not ev:
                return
            record.stats['last_event'] = ev
            if ev == 'WAITING_FOR_HUMAN_VERIFICATION':
                record.status = 'waiting_verification'
            elif record.status == 'waiting_verification' and ev in ('PAGE_COLLECTED', 'ID_OK', 'STOCK_OK', 'DETAIL_OK'):
                record.status = 'running'

            if ev == 'PAGE_COLLECTED':
                record.stats['pages'] = int(payload.get('page') or record.stats['pages'] + 1)
                record.stats['ok'] = int(payload.get('total_products') or payload.get('total_unique_links') or record.stats['ok'])
            elif ev in ('ID_OK', 'STOCK_OK', 'DETAIL_OK'):
                record.stats['ok'] += 1
                if payload.get('total'):
                    record.stats['total'] = int(payload['total'])
            elif ev in ('ID_FAILED', 'ID_ERROR', 'STOCK_FAILED', 'STOCK_ERROR', 'DETAIL_FAILED', 'DETAIL_ERROR'):
                record.stats['failed'] += 1
            elif ev in ('ID_CRAWL_START', 'STOCK_CRAWL_START'):
                if payload.get('total_ids'):
                    record.stats['total'] = int(payload['total_ids'])
            elif ev in ('INFER_CRAWL_DONE', 'ID_CRAWL_DONE', 'STOCK_CRAWL_DONE'):
                if payload.get('csv'):
                    p = Path(payload['csv'])
                    if p.is_relative_to(BUNDLE_DIR):
                        record.expected_output = str(p.relative_to(BUNDLE_DIR)).replace('\\', '/')

    def _pump_output(self, record: JobRecord, log_path: Path) -> None:
        proc = record._process
        try:
            with log_path.open('w', encoding='utf-8') as stream:
                if proc and proc.stdout:
                    for raw_line in proc.stdout:
                        line = raw_line.rstrip('\r\n')
                        stream.write(line + '\n')
                        stream.flush()
                        with self._lock:
                            record.logs.append(line)
                            self._update_stats_from_line(record, line)
        finally:
            code = proc.wait() if proc else -1
            with self._lock:
                record.exit_code = code
                record.finished_at = utc_now()
                if record.status != 'stopped':
                    record.status = 'completed' if code == 0 else 'failed'

    def stop_job(self, job_id: str) -> dict:
        with self._lock:
            record = self._jobs.get(job_id)
            if not record:
                raise KeyError(f'Job not found: {job_id}')
            proc = record._process
            if record.status in ('completed', 'failed', 'stopped'):
                return record.to_dict(include_logs=False)
            record.status = 'stopped'
            record.logs.append('[TOOL] Dang dung job va cac tien trinh con...')

        if proc and proc.poll() is None:
            try:
                import psutil
                parent = psutil.Process(proc.pid)
                children = parent.children(recursive=True)
                for child in children:
                    with suppress(Exception):
                        child.terminate()
                with suppress(Exception):
                    parent.terminate()
                _, alive = psutil.wait_procs(children + [parent], timeout=5)
                for p in alive:
                    with suppress(Exception):
                        p.kill()
            except Exception:
                with suppress(Exception):
                    proc.terminate()
        return record.to_dict(include_logs=False)

    def list_jobs(self) -> list[dict]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda j: j.started_at, reverse=True)
            return [j.to_dict(include_logs=False) for j in jobs]

    def get_job(self, job_id: str, include_logs: bool = True) -> dict:
        with self._lock:
            record = self._jobs.get(job_id)
            if not record:
                raise KeyError(f'Job not found: {job_id}')
            return record.to_dict(include_logs=include_logs)


def system_status() -> dict:
    gpu_name = ''
    cuda_ok = False
    check_path = BUNDLE_DIR / 'CHECK_RESULT.json'
    if check_path.is_file():
        with suppress(Exception):
            chk = json.loads(check_path.read_text(encoding='utf-8'))
            gpu_name = chk.get('gpu', '')
            cuda_ok = bool(chk.get('cuda_available'))
    profiles = list_profiles()
    return {
        'workspace': str(BUNDLE_DIR),
        'python': sys.version.split()[0],
        'proxy_slots': proxy_count(),
        'profiles_initialized': sum(1 for p in profiles if p['initialized']),
        'profiles_total': len(profiles),
        'gpu': gpu_name,
        'cuda_available': cuda_ok,
        'master_csv_exists': (BUNDLE_DIR / 'data_crawl.csv').is_file(),
        'master_csv_mb': round((BUNDLE_DIR / 'data_crawl.csv').stat().st_size / (1024 * 1024), 2) if (BUNDLE_DIR / 'data_crawl.csv').is_file() else 0,
    }
