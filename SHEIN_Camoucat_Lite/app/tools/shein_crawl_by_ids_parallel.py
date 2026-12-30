"""Collision-free multi-profile parallel SHEIN ID crawler (auto-shard + auto-merge + auto-resume).

Guarantees ZERO collisions:
  1. Disjoint IDs: round-robin sharding (`idx % workers`) -> no 2 workers ever crawl the same goods_id.
  2. Disjoint Profiles & Proxies: worker k uses dedicated `profile_0k` + `proxies[k-1]`.
  3. Disjoint File Writes: worker k writes ONLY to `<output_file>_p{k}.jsonl/.csv`.
  4. Atomic Live Merge: parent process periodically merges all shards into `<output_file>.jsonl`
     and `<output_file>.csv` via temp file + `os.replace` (safe to read anytime, auto-resumes on restart).
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta, timezone
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
BUNDLE_DIR = APP_DIR.parent
sys.path.insert(0, str(APP_DIR))

from shein_product_extractor import export_csv_from_jsonl
from tools.shein_crawl_by_ids import (
    _count_pipe_str,
    _join_pipe,
    _parse_int_str,
    _parse_num_str,
    load_ids,
)


def _is_recent_success(record: dict, refresh_after_days: int) -> bool:
    if refresh_after_days <= 0:
        return True
    crawled_at = str(record.get('crawled_at') or '').strip()
    if not crawled_at:
        return False
    try:
        timestamp = datetime.fromisoformat(crawled_at.replace('Z', '+00:00'))
    except ValueError:
        return False
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    return timestamp >= datetime.now(timezone.utc) - timedelta(days=refresh_after_days)


def _collect_done_ids(paths: list[Path], refresh_after_days: int = 0) -> set[str]:
    done: set[str] = set()
    for p in paths:
        if not p.is_file():
            continue
        for line in p.read_text(encoding='utf-8', errors='ignore').splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                if (
                    rec.get('goods_id')
                    and str(rec.get('status') or '').upper() == 'OK'
                    and _is_recent_success(rec, refresh_after_days)
                ):
                    done.add(str(rec['goods_id']).strip())
            except Exception:
                continue
    return done


def merge_shards_atomic(shard_jsonls: list[Path], merged_jsonl: Path, merged_csv: Path) -> tuple[int, int]:
    """Deduplicate all shard JSONLs + existing merged JSONL and write atomically."""
    by_id: dict[str, dict] = {}
    sources = ([merged_jsonl] if merged_jsonl.is_file() else []) + [p for p in shard_jsonls if p.is_file()]
    for src in sources:
        for line in src.read_text(encoding='utf-8', errors='ignore').splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            gid = str(rec.get('goods_id') or '').strip()
            if not gid or str(rec.get('status') or '').upper() != 'OK':
                continue
            by_id[gid] = rec

    if not by_id:
        return 0, 0

    tmp_jsonl = merged_jsonl.with_suffix('.jsonl.tmp')
    with tmp_jsonl.open('w', encoding='utf-8') as f:
        for rec in by_id.values():
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
    os.replace(tmp_jsonl, merged_jsonl)

    tmp_csv = merged_csv.with_suffix('.csv.tmp')
    export_csv_from_jsonl(merged_jsonl, tmp_csv)
    os.replace(tmp_csv, merged_csv)

    ok_cnt = sum(1 for r in by_id.values() if str(r.get('status') or '').upper() == 'OK')
    return len(by_id), ok_cnt


def merge_shards_into_enrich_csv_atomic(
    enrich_csv: Path,
    shard_jsonls: list[Path],
    merged_jsonl: Path,
) -> tuple[int, int]:
    """Merge all OK records from shard JSONLs strictly into `shein_*` columns of enrich_csv atomically."""
    by_id: dict[str, dict] = {}
    sources = ([merged_jsonl] if merged_jsonl.is_file() else []) + [p for p in shard_jsonls if p.is_file()]
    for src in sources:
        for line in src.read_text(encoding='utf-8', errors='ignore').splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            gid = str(rec.get('goods_id') or '').strip()
            if not gid or str(rec.get('status') or '').upper() != 'OK':
                continue
            if not str(rec.get('title') or '').strip():
                continue
            by_id[gid] = rec

    if not by_id:
        return 0, 0

    tmp_jsonl = merged_jsonl.with_suffix('.jsonl.tmp')
    with tmp_jsonl.open('w', encoding='utf-8') as f:
        for rec in by_id.values():
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
    os.replace(tmp_jsonl, merged_jsonl)

    with enrich_csv.open('r', encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    if not rows or not fieldnames:
        print(f'[WARN] Refusing to overwrite {enrich_csv.name}: read 0 rows (file temporarily locked/empty).', flush=True)
        return 0, 0

    updated_now = 0
    total_enriched = 0
    for row in rows:
        gid = str(row.get('goods_id') or '').strip()
        rec = by_id.get(gid)
        if rec:
            colors_s = _join_pipe(rec.get('colors'))
            sizes_s = _join_pipe(rec.get('sizes'))
            imgs_s = _join_pipe(rec.get('images'))
            sp_s = _parse_num_str(rec.get('price'))
            orig_s = _parse_num_str(rec.get('original_price'))
            rt_s = _parse_num_str(rec.get('rating'))
            rv_s = _parse_int_str(rec.get('review_count'))
            updates = {
                'has_shein_enrich': '1',
                'shein_source': f"data_crawl_p{rec.get('profile', '')}",
                'shein_title': str(rec.get('title') or '').strip(),
                'shein_price': sp_s,
                'shein_original_price': orig_s,
                'shein_currency': str(rec.get('currency') or 'USD').strip() or 'USD',
                'shein_brand': str(rec.get('brand') or '').strip(),
                'shein_sku': str(rec.get('sku') or '').strip(),
                'shein_rating': rt_s,
                'shein_review_count': rv_s,
                'shein_availability': str(rec.get('availability') or '').strip(),
                'shein_category': str(rec.get('category') or '').strip(),
                'shein_colors': colors_s,
                'shein_sizes': sizes_s,
                'shein_n_colors': _count_pipe_str(colors_s),
                'shein_n_sizes': _count_pipe_str(sizes_s),
                'shein_main_image': str(rec.get('main_image') or '').strip(),
                'shein_images': imgs_s,
                'shein_n_gallery_imgs': _count_pipe_str(imgs_s),
                'shein_description': str(rec.get('description') or '').strip(),
                'shein_url': str(rec.get('final_url') or rec.get('url') or '').strip(),
                'shein_crawled_at': str(rec.get('crawled_at') or ''),
            }
            if sp_s:
                updates['ref_price_usd'] = sp_s
            for col, val in updates.items():
                if col in fieldnames:
                    row[col] = val
            updated_now += 1
        if str(row.get('has_shein_enrich') or '').strip() in ('1', '1.0', 'True', 'true') and str(row.get('shein_main_image') or '').strip():
            total_enriched += 1

    tmp_csv = enrich_csv.with_suffix(f'.{os.getpid()}.csv.tmp')
    with tmp_csv.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    for attempt in range(6):
        try:
            os.replace(tmp_csv, enrich_csv)
            break
        except PermissionError:
            if attempt == 5:
                print(f'[WARN] Could not replace {enrich_csv.name} (locked by another app). Data is safe in {merged_jsonl.name}.', flush=True)
                try:
                    tmp_csv.unlink(missing_ok=True)
                except Exception:
                    pass
                break
            time.sleep(0.6)
    return total_enriched, updated_now


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8')

    ap = argparse.ArgumentParser(description='Collision-free multi-profile parallel SHEIN ID crawler')
    ap.add_argument('--input', default='', help='Input CSV/TXT/JSON of goods_ids (optional when --enrich-csv is set)')
    ap.add_argument('--enrich-csv', default='', help='Target master-copy CSV (e.g. data_crawl.csv) to enrich atomically across workers')
    ap.add_argument('--workers', type=int, default=5, help='Number of parallel Camoucat profiles (default: 5)')
    ap.add_argument('--start-profile', type=int, default=1, help='Starting profile index (default: 1)')
    ap.add_argument('--output', default='runs/crawl_by_ids', help='Output directory')
    ap.add_argument('--output-file', default='crawl_by_ids_new', help='Base output filename (default: crawl_by_ids_new)')
    ap.add_argument('--delay', type=float, default=2.0, help='Delay seconds per worker between requests')
    ap.add_argument('--timeout', type=int, default=120, help='Timeout seconds per product')
    ap.add_argument('--merge-interval', type=int, default=20, help='Seconds between live atomic merges')
    ap.add_argument(
        '--refresh-after-days',
        type=int,
        default=0,
        help='Recrawl enriched products older than this many days (0 disables automatic refresh)',
    )
    ap.add_argument('--domain', default='us.shein.com', help='SHEIN storefront domain forwarded to each worker')
    ap.add_argument('--proxy-config', default=str(BUNDLE_DIR / 'private/proxies.json'), help='Real proxy configuration forwarded to each worker')
    ap.add_argument('--profile-root', default=str(BUNDLE_DIR / 'profiles'), help='Real Camoucat profile root forwarded to each worker')
    args = ap.parse_args()
    if args.refresh_after_days < 0:
        ap.error('--refresh-after-days must be 0 or greater')

    out_dir = Path(args.output)
    if not out_dir.is_absolute():
        out_dir = (BUNDLE_DIR / out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_dir = out_dir / '_shards'
    shard_dir.mkdir(parents=True, exist_ok=True)

    enrich_csv_path: Path | None = None
    if args.enrich_csv:
        ep = Path(args.enrich_csv.strip())
        if not ep.is_absolute():
            ep = (BUNDLE_DIR / ep).resolve()
        if not ep.is_file():
            raise FileNotFoundError(f'Khong tim thay file --enrich-csv: {ep}')
        enrich_csv_path = ep
        stem = Path(args.output_file.strip()).stem if args.output_file != 'crawl_by_ids_new' else f'{ep.stem}_parallel'
    else:
        if not args.input:
            raise ValueError('Phai truyen --input hoac --enrich-csv')
        stem = Path(args.output_file.strip()).stem

    merged_jsonl = out_dir / f'{stem}.jsonl'
    merged_csv = enrich_csv_path if enrich_csv_path else (out_dir / f'{stem}.csv')

    proxies_data = json.loads((BUNDLE_DIR / 'private/proxies.json').read_text(encoding='utf-8-sig'))
    n_proxies = len(proxies_data.get('proxies', []))
    max_profile = args.start_profile + args.workers - 1
    if max_profile > n_proxies:
        raise ValueError(f'Requested profiles {args.start_profile}..{max_profile}, but proxies.json only has {n_proxies} proxies.')

    profile_ids = [args.start_profile + i for i in range(args.workers)]
    shard_jsonls = [out_dir / f'{stem}_p{p}.jsonl' for p in profile_ids]

    if enrich_csv_path:
        skip_404_path = out_dir / f'{enrich_csv_path.stem}_404.txt'
        known_404: set[str] = set()
        if skip_404_path.is_file():
            known_404 = {l.strip() for l in skip_404_path.read_text(encoding='utf-8', errors='ignore').splitlines() if l.strip().isdigit()}
        done_ids = _collect_done_ids(
            [merged_jsonl] + shard_jsonls,
            refresh_after_days=args.refresh_after_days,
        )
        pending: list[tuple[int, str]] = []
        total_rows_csv = 0
        with enrich_csv_path.open('r', encoding='utf-8-sig', newline='') as f:
            for row in csv.DictReader(f):
                total_rows_csv += 1
                g = str(row.get('goods_id') or '').strip()
                if not g.isdigit():
                    continue
                is_enr = str(row.get('has_shein_enrich') or '').strip() in ('1', '1.0', 'True', 'true')
                has_img = bool(str(row.get('shein_main_image') or '').strip())
                crawled_at = str(row.get('shein_crawled_at') or '')
                is_fresh = _is_recent_success({'crawled_at': crawled_at}, args.refresh_after_days)
                if (is_enr and has_img and is_fresh) or g in done_ids or g in known_404:
                    continue
                try:
                    ord_n = int(float(row.get('orders') or 0))
                except Exception:
                    ord_n = 0
                pending.append((ord_n, g))
        pending.sort(key=lambda x: -x[0])
        remaining = [g for _, g in pending]
        all_ids_count = total_rows_csv
        print(
            f'[Parallel-Enrich] Target={enrich_csv_path.name} ({total_rows_csv:,} rows) | Already done/404={total_rows_csv - len(remaining):,} | Remaining={len(remaining):,} | Workers={args.workers} (profiles {profile_ids})',
            flush=True,
        )
    else:
        all_ids = load_ids(args.input)
        done_ids = _collect_done_ids(
            [merged_jsonl] + shard_jsonls,
            refresh_after_days=args.refresh_after_days,
        )
        remaining = [g for g in all_ids if g not in done_ids]
        all_ids_count = len(all_ids)
        print(
            f'[Parallel-ID] Input={len(all_ids):,} | Already done={len(done_ids):,} | Remaining={len(remaining):,} | Workers={args.workers} (profiles {profile_ids})',
            flush=True,
        )

    if not remaining:
        if enrich_csv_path:
            tot_e, upd = merge_shards_into_enrich_csv_atomic(enrich_csv_path, shard_jsonls, merged_jsonl)
            print(f'[Parallel-Enrich] All done! Total enriched={tot_e:,} (updated={upd:,}) -> {enrich_csv_path}', flush=True)
        else:
            total, ok_cnt = merge_shards_atomic(shard_jsonls, merged_jsonl, merged_csv)
            print(f'[Parallel-ID] All IDs already completed! Merged={total:,} (ok={ok_cnt:,}) -> {merged_csv}', flush=True)
        return

    if enrich_csv_path:
        snapshot_dir = out_dir / 'snapshots'
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
        snapshot_path = snapshot_dir / f'{enrich_csv_path.stem}_{stamp}.csv'
        shutil.copy2(enrich_csv_path, snapshot_path)
        print(f'[Parallel-Enrich] Master CSV snapshot: {snapshot_path}', flush=True)

    # Round-robin sharding -> 100% disjoint IDs + top-order SKUs balanced across all workers
    buckets: list[list[str]] = [[] for _ in range(args.workers)]
    for idx, gid in enumerate(remaining):
        buckets[idx % args.workers].append(gid)

    worker_script = APP_DIR / 'tools' / 'shein_crawl_by_ids.py'
    procs: list[tuple[int, subprocess.Popen]] = []

    try:
        for i, p_num in enumerate(profile_ids):
            shard_in = shard_dir / f'{stem}_p{p_num}_input.csv'
            with shard_in.open('w', encoding='utf-8-sig', newline='') as f:
                w = csv.writer(f)
                w.writerow(['goods_id'])
                for gid in buckets[i]:
                    w.writerow([gid])

            cmd = [
                sys.executable, '-I', '-X', 'utf8', str(worker_script),
                '--input', str(shard_in),
                '--profile', str(p_num),
                '--output', str(out_dir),
                '--output-file', f'{stem}_p{p_num}',
                '--delay', str(args.delay),
                '--timeout', str(args.timeout),
                '--domain', args.domain,
                '--proxy-config', str(Path(args.proxy_config).resolve()),
                '--profile-root', str(Path(args.profile_root).resolve()),
            ]
            print(f'  -> Launching Worker profile={p_num} ({len(buckets[i]):,} IDs) -> {stem}_p{p_num}.jsonl', flush=True)
            proc = subprocess.Popen(cmd, cwd=str(BUNDLE_DIR))
            procs.append((p_num, proc))
            time.sleep(2.5)

        last_merge = time.monotonic()
        while True:
            alive = [(p, pr) for p, pr in procs if pr.poll() is None]
            now = time.monotonic()
            if now - last_merge >= args.merge_interval:
                if enrich_csv_path:
                    tot_e, upd = merge_shards_into_enrich_csv_atomic(enrich_csv_path, shard_jsonls, merged_jsonl)
                    print(
                        f'[Parallel-Enrich] Progress: enriched={tot_e:,}/{all_ids_count:,} (new_session={upd:,}) | active_workers={len(alive)}/{args.workers} -> {enrich_csv_path.name}',
                        flush=True,
                    )
                else:
                    total, ok_cnt = merge_shards_atomic(shard_jsonls, merged_jsonl, merged_csv)
                    print(
                        f'[Parallel-ID] Progress: merged={total:,}/{all_ids_count:,} (ok={ok_cnt:,}) | active_workers={len(alive)}/{args.workers} -> {merged_csv.name}',
                        flush=True,
                    )
                last_merge = now
            if not alive:
                break
            time.sleep(2.0)
    except KeyboardInterrupt:
        print('\n[Parallel-ID] Ctrl+C detected -> stopping workers gracefully and merging all progress...', flush=True)
        for _, pr in procs:
            if pr.poll() is None:
                pr.terminate()
        for _, pr in procs:
            try:
                pr.wait(timeout=8)
            except Exception:
                pr.kill()
    finally:
        if enrich_csv_path:
            tot_e, upd = merge_shards_into_enrich_csv_atomic(enrich_csv_path, shard_jsonls, merged_jsonl)
            print(f'\n=== HOAN TAT ENRICH DA LUONG ===\nTong da co SHEIN: {tot_e:,}/{all_ids_count:,} (phien nay +{upd:,})\nFile CSV: {enrich_csv_path}\nLog JSONL: {merged_jsonl}', flush=True)
        else:
            total, ok_cnt = merge_shards_atomic(shard_jsonls, merged_jsonl, merged_csv)
            print(f'\n=== HOAN TAT MERGE DA LUONG ===\nTong da luu: {total:,} (ok={ok_cnt:,})\nFile CSV: {merged_csv}\nFile JSONL: {merged_jsonl}', flush=True)


if __name__ == '__main__':
    main()
