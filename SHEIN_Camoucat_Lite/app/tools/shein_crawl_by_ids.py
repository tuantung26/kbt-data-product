"""Crawl SHEIN product details (title, price, rating, images, etc.) from a list of goods_ids.

Standalone feature script that does not modify or interfere with existing category
or URL-based crawlers.

Accepts:
  - .txt file (one goods_id per line; blank lines and # comments ignored)
  - .csv file (columns goods_id / id / product_id, or first numeric column)
  - .json file (list of IDs or list of objects with goods_id)

Every run creates a NEW timestamped output file in runs/crawl_by_ids/:
  ids_YYYYMMDD_HHMMSS.csv  (UTF-8 BOM for Excel)
  ids_YYYYMMDD_HHMMSS.jsonl

If a human verification / CAPTCHA screen (/risk/) appears, this script pauses
and waits for the user to complete verification manually in the visible browser
window (it does not automate or bypass CAPTCHAs).
"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import suppress
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import re
import sys
import time
from urllib.parse import urlparse

APP_DIR = Path(__file__).resolve().parents[1]
BUNDLE_DIR = APP_DIR.parent
sys.path.insert(0, str(APP_DIR))

from playwright.async_api import async_playwright
from shein_browser_backend import launch_context, ui_evaluate
from shein_product_extractor import (
    EXTRACT_JS,
    PRODUCT_READY_JS,
    append_jsonl,
    export_csv_from_jsonl,
    product_data_quality_warnings,
    utc_now,
)

DEFAULT_IDS_FILE = BUNDLE_DIR / 'config/product_ids.txt'
GOODS_ID_RE = re.compile(r'(\d{5,})')


def local_timestamp() -> str:
    return datetime.now().strftime('%Y%m%d_%H%M%S')


def parse_proxy(entry: str) -> dict:
    host, port, user, password = entry.strip().split(':', 3)
    return {'server': f'http://{host}:{port}', 'username': user, 'password': password}


def extract_id_token(raw: str) -> str:
    text = (raw or '').strip()
    if not text or text.startswith('#'):
        return ''
    match = re.search(r'-p-(\d+)\.html', text, re.IGNORECASE)
    if match:
        return match.group(1)
    if text.isdigit():
        return text
    match = GOODS_ID_RE.search(text)
    return match.group(1) if match else ''


def load_ids(source_path: str | Path) -> list[str]:
    """Load deduplicated goods_ids from .txt, .csv, or .json."""
    path = Path(source_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f'Khong tim thay file danh sach ID: {path}')

    raw_ids: list[str] = []
    suffix = path.suffix.lower()
    if suffix == '.txt':
        for line in path.read_text(encoding='utf-8-sig').splitlines():
            gid = extract_id_token(line)
            if gid:
                raw_ids.append(gid)
    elif suffix == '.csv':
        with path.open('r', encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            fields = [f for f in (reader.fieldnames or []) if f]
            id_col = next((f for f in fields if f.strip().lower() in ('goods_id', 'id', 'product_id')), None)
            for row in reader:
                val = row.get(id_col, '') if id_col else (next(iter(row.values()), '') if row else '')
                gid = extract_id_token(str(val))
                if gid:
                    raw_ids.append(gid)
    elif suffix == '.json':
        data = json.loads(path.read_text(encoding='utf-8-sig'))
        entries = data if isinstance(data, list) else (data.get('ids') or data.get('products') or [])
        for entry in entries:
            if isinstance(entry, dict):
                val = str(entry.get('goods_id') or entry.get('id') or entry.get('url') or '')
            else:
                val = str(entry)
            gid = extract_id_token(val)
            if gid:
                raw_ids.append(gid)
    else:
        raise ValueError(f'Dinh dang file khong ho tro: {suffix} (dung .txt, .csv hoac .json)')

    seen: set[str] = set()
    unique: list[str] = []
    for gid in raw_ids:
        if gid not in seen:
            seen.add(gid)
            unique.append(gid)
    return unique


def _parse_num_str(val) -> str:
    if val in (None, ''):
        return ''
    m = re.search(r'(\d+(?:\.\d+)?)', str(val).replace(',', ''))
    return str(round(float(m.group(1)), 2)) if m else ''


def _parse_int_str(val) -> str:
    if val in (None, ''):
        return ''
    m = re.search(r'(\d+)', str(val).replace(',', ''))
    return str(int(m.group(1))) if m else ''


def _join_pipe(val) -> str:
    if isinstance(val, list):
        return '|'.join(str(x).strip() for x in val if str(x).strip())
    return str(val or '').strip()


def _count_pipe_str(pipe_s: str) -> str:
    if not pipe_s:
        return ''
    parts = [x.strip() for x in pipe_s.split('|') if x.strip()]
    return str(len(parts)) if parts else ''


class IdProductCrawler:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.output_dir = Path(args.output)
        if not self.output_dir.is_absolute():
            self.output_dir = (BUNDLE_DIR / self.output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.enrich_csv_path: Path | None = None
        self.enrich_fieldnames: list[str] = []
        self.enrich_rows: list[dict[str, str]] = []
        self.enrich_index_by_gid: dict[str, int] = {}

        if getattr(args, 'enrich_csv', ''):
            ep = Path(str(args.enrich_csv).strip())
            if not ep.is_absolute():
                ep = (BUNDLE_DIR / ep).resolve()
            if not ep.is_file():
                raise FileNotFoundError(f'Khong tim thay file --enrich-csv: {ep}')
            self.enrich_csv_path = ep
            stem = getattr(args, 'output_file', '') or f'{ep.stem}_log'
            self.jsonl_path = self.output_dir / f'{Path(stem).stem}.jsonl'
            self.csv_path = ep
            with ep.open('r', encoding='utf-8-sig', newline='') as f:
                reader = csv.DictReader(f)
                self.enrich_fieldnames = list(reader.fieldnames or [])
                for idx_r, row in enumerate(reader):
                    self.enrich_rows.append(row)
                    gid_r = str(row.get('goods_id') or '').strip()
                    if gid_r:
                        self.enrich_index_by_gid[gid_r] = idx_r
            self.skip_404_path = self.output_dir / f'{ep.stem}_404.txt'
            known_404: set[str] = set()
            if self.skip_404_path.is_file():
                known_404 = {
                    line.strip()
                    for line in self.skip_404_path.read_text(encoding='utf-8', errors='ignore').splitlines()
                    if line.strip().isdigit()
                }
            pending: list[tuple[int, str]] = []
            already_clean = 0
            skipped_404 = 0
            for row in self.enrich_rows:
                gid_r = str(row.get('goods_id') or '').strip()
                if not gid_r.isdigit():
                    continue
                is_enriched = str(row.get('has_shein_enrich') or '').strip() in ('1', '1.0', 'True', 'true')
                has_img = bool(str(row.get('shein_main_image') or '').strip())
                if is_enriched and has_img:
                    already_clean += 1
                    continue
                if gid_r in known_404:
                    skipped_404 += 1
                    continue
                try:
                    ord_n = int(float(row.get('orders') or 0))
                except Exception:
                    ord_n = 0
                pending.append((ord_n, gid_r))
            pending.sort(key=lambda x: -x[0])
            self.ids = [g for _, g in pending]
            self.log(
                'ENRICH_CSV_LOADED',
                csv=str(ep),
                total_rows=len(self.enrich_rows),
                already_enriched=already_clean,
                skipped_known_404=skipped_404,
                remaining_to_crawl=len(self.ids),
            )
        else:
            if getattr(args, 'output_file', ''):
                stem = Path(str(args.output_file).strip()).stem
            else:
                stamp = local_timestamp()
                stem = f'ids_{stamp}'
            self.jsonl_path = self.output_dir / f'{stem}.jsonl'
            self.csv_path = self.output_dir / f'{stem}.csv'
            all_ids = load_ids(args.input)
            done_ids: set[str] = set()
            if self.jsonl_path.is_file():
                for line in self.jsonl_path.read_text(encoding='utf-8', errors='ignore').splitlines():
                    if not line.strip():
                        continue
                    try:
                        rec = json.loads(line)
                        if rec.get('goods_id') and str(rec.get('status') or '').upper() == 'OK':
                            done_ids.add(str(rec['goods_id']).strip())
                    except Exception:
                        continue
            self.ids = [g for g in all_ids if g not in done_ids]
            if done_ids:
                self.log('RESUME_SKIPPED', skipped=len(done_ids), remaining=len(self.ids), jsonl=str(self.jsonl_path))

        self.profile_root = Path(args.profile_root).resolve()
        proxies_data = json.loads(Path(args.proxy_config).read_text(encoding='utf-8-sig'))
        proxies: list[str] = proxies_data.get('proxies', [])
        if not 1 <= args.profile <= len(proxies):
            raise ValueError(f'--profile must be between 1 and {len(proxies)}')
        self.proxy = parse_proxy(proxies[args.profile - 1])
        self.domain = args.domain.strip().strip('/')

    def _apply_record_to_enrich_row(self, gid: str, record: dict) -> bool:
        """Map SHEIN crawled fields strictly into `shein_*` columns (never touch KBT Bridge columns)."""
        idx = self.enrich_index_by_gid.get(gid)
        if idx is None:
            return False
        row = self.enrich_rows[idx]
        colors_s = _join_pipe(record.get('colors'))
        sizes_s = _join_pipe(record.get('sizes'))
        imgs_s = _join_pipe(record.get('images'))
        sp_s = _parse_num_str(record.get('price'))
        orig_s = _parse_num_str(record.get('original_price'))
        rt_s = _parse_num_str(record.get('rating'))
        rv_s = _parse_int_str(record.get('review_count'))

        updates = {
            'has_shein_enrich': '1',
            'shein_source': f'data_crawl_p{self.args.profile}',
            'shein_title': str(record.get('title') or '').strip(),
            'shein_price': sp_s,
            'shein_original_price': orig_s,
            'shein_currency': str(record.get('currency') or 'USD').strip() or 'USD',
            'shein_brand': str(record.get('brand') or '').strip(),
            'shein_sku': str(record.get('sku') or '').strip(),
            'shein_rating': rt_s,
            'shein_review_count': rv_s,
            'shein_availability': str(record.get('availability') or '').strip(),
            'shein_category': str(record.get('category') or '').strip(),
            'shein_colors': colors_s,
            'shein_sizes': sizes_s,
            'shein_n_colors': _count_pipe_str(colors_s),
            'shein_n_sizes': _count_pipe_str(sizes_s),
            'shein_main_image': str(record.get('main_image') or '').strip(),
            'shein_images': imgs_s,
            'shein_n_gallery_imgs': _count_pipe_str(imgs_s),
            'shein_description': str(record.get('description') or '').strip(),
            'shein_url': str(record.get('final_url') or record.get('url') or '').strip(),
            'shein_crawled_at': str(record.get('crawled_at') or utc_now()),
        }
        if sp_s:
            updates['ref_price_usd'] = sp_s

        for col, val in updates.items():
            if col in self.enrich_fieldnames:
                row[col] = val
        return True

    def _flush_enrich_csv_atomic(self) -> None:
        if not self.enrich_csv_path:
            return
        tmp = self.enrich_csv_path.with_suffix('.csv.tmp')
        with tmp.open('w', encoding='utf-8-sig', newline='') as f:
            w = csv.DictWriter(f, fieldnames=self.enrich_fieldnames, extrasaction='ignore')
            w.writeheader()
            w.writerows(self.enrich_rows)
        os.replace(tmp, self.enrich_csv_path)

    def log(self, event: str, **fields) -> None:
        print(json.dumps({'at': utc_now(), 'event': event, **fields}, ensure_ascii=False), flush=True)

    async def wait_until_product_ready(self, page, goods_id: str) -> tuple[bool, str]:
        deadline = time.monotonic() + self.args.timeout
        warned_verify = False
        while time.monotonic() < deadline:
            if page.is_closed():
                return False, 'BROWSER_CLOSED'
            path = (urlparse(page.url).path or '').lower()
            if path.rstrip('/') == '/user/auth/login':
                return False, 'LOGIN_REQUIRED'
            if '/risk/' in path:
                if not warned_verify:
                    warned_verify = True
                    self.log(
                        'WAITING_FOR_HUMAN_VERIFICATION',
                        profile=self.args.profile,
                        goods_id=goods_id,
                        message='Vui long hoan tat xac minh thu cong tren cua so trinh duyet.',
                    )
                await asyncio.sleep(1.0)
                continue
            try:
                if await ui_evaluate(page, PRODUCT_READY_JS):
                    return True, 'OK'
            except Exception:
                pass
            await asyncio.sleep(0.5)
        return False, 'TIMEOUT_WAITING_FOR_PRODUCT'

    async def run(self) -> None:
        self.log(
            'ID_CRAWL_START',
            input=str(Path(self.args.input).resolve()),
            total_ids=len(self.ids),
            profile=self.args.profile,
            output_csv=str(self.csv_path),
        )
        if not self.ids:
            self.log('ID_CRAWL_EMPTY', message='Khong tim thay ID nao trong file dau vao.')
            return

        ok_count = 0
        fail_count = 0
        profile_dir = self.profile_root / f'profile_{self.args.profile:02}' / 'firefox'
        context = None
        async with async_playwright() as playwright:
            try:
                context = await launch_context(playwright, 'camoucat', profile_dir, self.proxy, headless=False)
                page = context.pages[0] if context.pages else await context.new_page()
                page._shein_browser_backend = 'camoucat'

                for idx, gid in enumerate(self.ids, start=1):
                    if page.is_closed():
                        self.log('BROWSER_CLOSED', index=idx, goods_id=gid)
                        break

                    url = f'https://{self.domain}/product-p-{gid}.html'
                    self.log('ID_OPEN', index=idx, total=len(self.ids), goods_id=gid, url=url)
                    try:
                        response = None
                        try:
                            response = await page.goto(url, wait_until='domcontentloaded', timeout=45000)
                        except Exception as nav_err:
                            if 'Timeout' not in type(nav_err).__name__:
                                raise

                        http_status = response.status if response else None
                        if http_status in (403, 404, 429):
                            fail_count += 1
                            if http_status == 404 and getattr(self, 'skip_404_path', None):
                                with self.skip_404_path.open('a', encoding='utf-8') as f404:
                                    f404.write(f'{gid}\n')
                            self.log('ID_SKIPPED_NOT_SAVED', goods_id=gid, reason=f'HTTP_{http_status}')
                            continue

                        ready, reason = await self.wait_until_product_ready(page, gid)
                        if not ready:
                            fail_count += 1
                            self.log('ID_SKIPPED_NOT_SAVED', goods_id=gid, reason=reason)
                            if reason == 'BROWSER_CLOSED':
                                break
                            continue

                        await asyncio.sleep(1.0)
                        extracted = await ui_evaluate(page, EXTRACT_JS)
                        if not str(extracted.get('title') or '').strip():
                            fail_count += 1
                            self.log('ID_SKIPPED_NOT_SAVED', goods_id=gid, reason='EMPTY_TITLE')
                            continue
                        record = {
                            'goods_id': gid,
                            'status': 'OK',
                            **extracted,
                            'url': url,
                            'profile': self.args.profile,
                            'crawled_at': utc_now(),
                            'error': '',
                        }
                        quality_warnings = product_data_quality_warnings(gid, record)
                        record['quality_warnings'] = quality_warnings
                        if quality_warnings:
                            self.log(
                                'ID_DATA_QUALITY_WARNINGS',
                                profile=self.args.profile,
                                goods_id=gid,
                                warnings=quality_warnings,
                            )
                        append_jsonl(self.jsonl_path, record)
                        if self.enrich_csv_path:
                            self._apply_record_to_enrich_row(gid, record)
                            ok_count += 1
                            save_every = 1 if (getattr(self.args, 'limit', 0) and self.args.limit <= 10) else max(1, int(getattr(self.args, 'save_every', 10)))
                            if ok_count % save_every == 0:
                                self._flush_enrich_csv_atomic()
                        else:
                            export_csv_from_jsonl(self.jsonl_path, self.csv_path)
                            ok_count += 1
                        self.log(
                            'ID_OK',
                            index=idx,
                            total=len(self.ids),
                            goods_id=gid,
                            price=record.get('price'),
                            rating=record.get('rating'),
                            title=(record.get('title') or '')[:60],
                        )
                        if getattr(self.args, 'limit', 0) > 0 and ok_count >= self.args.limit:
                            self.log('LIMIT_REACHED', ok=ok_count, limit=self.args.limit)
                            break
                    except Exception as exc:
                        fail_count += 1
                        self.log('ID_ERROR_NOT_SAVED', goods_id=gid, error=f'{type(exc).__name__}: {str(exc)[:160]}')

                    if idx < len(self.ids) and self.args.delay > 0:
                        await asyncio.sleep(self.args.delay)
            finally:
                if self.enrich_csv_path and ok_count > 0:
                    self._flush_enrich_csv_atomic()
                if context is not None:
                    with suppress(Exception):
                        await context.close()

        if self.enrich_csv_path:
            total_rows = len(self.enrich_rows)
        else:
            total_rows = export_csv_from_jsonl(self.jsonl_path, self.csv_path)
        self.log('ID_CRAWL_DONE', ok=ok_count, failed=fail_count, total_rows=total_rows, csv=str(self.csv_path))
        print(f'\n=== HOAN TAT CAO THEO ID ===\nThanh cong: {ok_count} | Loi/Timeout: {fail_count}\nFile CSV: {self.csv_path}', flush=True)


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8')

    parser = argparse.ArgumentParser(description='Crawl SHEIN product details from a list of goods_ids')
    parser.add_argument('--input', default=str(DEFAULT_IDS_FILE), help='Path to .txt, .csv, or .json containing goods_ids')
    parser.add_argument('--profile', type=int, default=1, help='Camoucat profile number to use (default: 1)')
    parser.add_argument('--domain', default='us.shein.com', help='SHEIN storefront domain (default: us.shein.com)')
    parser.add_argument('--output', default='runs/crawl_by_ids', help='Output directory for CSV/JSONL')
    parser.add_argument('--output-file', default='', help='Optional fixed output file name (e.g. crawl_by_ids_new -> crawl_by_ids_new.csv/jsonl with auto-resume)')
    parser.add_argument('--enrich-csv', default='', help='Target master-copy CSV (e.g. data_crawl.csv) to enrich in-place ONLY on shein_* columns')
    parser.add_argument('--limit', type=int, default=0, help='Stop cleanly after N successful OK rows (0 = unlimited)')
    parser.add_argument('--save-every', type=int, default=10, help='Flush atomic CSV write every N OK rows in --enrich-csv mode')
    parser.add_argument('--proxy-config', default=str(BUNDLE_DIR / 'private/proxies.json'), help='Path to proxies.json')
    parser.add_argument('--profile-root', default=str(BUNDLE_DIR / 'profiles'), help='Directory for persistent Camoucat profiles')
    parser.add_argument('--timeout', type=int, default=120, help='Seconds to wait per product (including manual verification)')
    parser.add_argument('--delay', type=float, default=2.0, help='Delay in seconds between products')
    args = parser.parse_args()

    asyncio.run(IdProductCrawler(args).run())


if __name__ == '__main__':
    main()
