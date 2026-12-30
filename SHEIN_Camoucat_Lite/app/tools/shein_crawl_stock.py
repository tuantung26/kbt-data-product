"""Standalone SHEIN Stock Crawler (F12 Network JSON + SSR Window + DOM fallback).

Doc ton kho thuc te (total_stock + stock_by_size + sold-out sizes) cho danh sach goods_id
ma KHONG anh huong den cac tool crawl hien co.

Accepts:
  - --input: .txt, .csv (goods_id / id / product_id), or .json
  - --id: single goods_id de test nhanh 1 san pham (vi du: --id 529222900)

Outputs:
  - runs/crawl_stock/<output_file>.jsonl (chi ghi mau OK)
  - runs/crawl_stock/<output_file>.csv (UTF-8-SIG cho Excel, tu dong resume)

If a human verification / CAPTCHA screen (/risk/) appears, this script pauses
and waits for manual verification in the visible browser window (no CAPTCHA bypass).
"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import suppress
import csv
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any
from urllib.parse import urlparse

APP_DIR = Path(__file__).resolve().parents[1]
BUNDLE_DIR = APP_DIR.parent
sys.path.insert(0, str(APP_DIR))

from playwright.async_api import async_playwright
from shein_browser_backend import launch_context, ui_evaluate
from shein_product_extractor import PRODUCT_READY_JS, append_jsonl, utc_now
from tools.shein_crawl_by_ids import load_ids, local_timestamp, parse_proxy

STOCK_CSV_COLUMNS = [
    'goods_id',
    'status',
    'title',
    'price',
    'is_sold_out',
    'total_stock',
    'n_sizes_total',
    'n_sizes_in_stock',
    'in_stock_sizes',
    'out_of_stock_sizes',
    'stock_by_size_json',
    'low_stock_alert',
    'rating',
    'review_count',
    'stock_source',
    'url',
    'profile',
    'crawled_at',
]

EXTRACT_STOCK_SSR_DOM_JS = r'''() => {
  const clean = (v) => (v == null ? '' : String(v)).replace(/\s+/g, ' ').trim();
  const stockBySize = {};
  let totalStock = null;
  let stockSource = '';
  let title = clean(document.querySelector('h1.product-intro__head-name, h1[class*="head-name"], h1')?.textContent);
  let price = clean(document.querySelector('#productMainPriceId, [class*="product-intro__head-mainprice"]')?.textContent);
  let rating = '';
  let reviewCount = '';
  let isSoldOut = false;

  // 1. Direct exact read from window.gbRawData (SHEIN SSR F12 payload — zero extra API needed!)
  try {
    const raw = window.gbRawData || {};
    const intro = raw.modules?.productIntroData || raw.productIntroData || window.productIntroData || {};
    const detail = intro.detail || {};

    if (!title && detail.goods_name) title = clean(detail.goods_name);
    if (!price && detail.salePrice?.amountWithSymbol) price = clean(detail.salePrice.amountWithSymbol);
    if (!rating && detail.comment_rank_average) rating = clean(detail.comment_rank_average);
    if (!reviewCount && (detail.comment_num || detail.comment_num_show)) reviewCount = clean(detail.comment_num || detail.comment_num_show);
    if (String(detail.is_on_sale ?? '') === '0') isSoldOut = true;

    // 1a. Map attr_value_id -> human size label (S, M, L, XL...)
    const idToSize = {};
    const mainAttrs = intro.attrSizeList?.sale_attr_list || intro.saleAttr?.mainSaleAttribute?.info || [];
    const attrArr = Array.isArray(mainAttrs) ? mainAttrs : Object.values(mainAttrs || {});
    for (const a of attrArr) {
      const vals = a?.attr_value_list || a?.sale_attr_list || (Array.isArray(a) ? a : [a]);
      for (const v of (Array.isArray(vals) ? vals : [])) {
        if (!v || typeof v !== 'object') continue;
        const vid = clean(v.attr_value_id);
        const vname = clean(v.attr_value_name_en || v.attr_value_name || v.attr_value);
        if (vid && vname) idToSize[vid] = vname;
      }
    }

    // 1b. Read exact per-SKU stock from skuList / attrSizeList.sale_attr_list[gid].sku_list
    const skuLists = [];
    if (Array.isArray(intro.attrSizeList?.sale_attr_list)) skuLists.push(...intro.attrSizeList.sale_attr_list);
    else if (intro.attrSizeList?.sale_attr_list && typeof intro.attrSizeList.sale_attr_list === 'object') {
      for (const v of Object.values(intro.attrSizeList.sale_attr_list)) {
        if (Array.isArray(v?.sku_list)) skuLists.push(...v.sku_list);
      }
    }
    if (Array.isArray(intro.skuList)) skuLists.push(...intro.skuList);
    if (Array.isArray(detail.sku_list)) skuLists.push(...detail.sku_list);

    for (const sku of skuLists) {
      if (!sku || typeof sku !== 'object') continue;
      const st = Number(sku.stock ?? sku.mall_stock?.[0]?.stock);
      if (!Number.isFinite(st) || st < 0) continue;
      let szLabel = '';
      const saleAttrs = sku.sku_sale_attr || [];
      for (const sa of (Array.isArray(saleAttrs) ? saleAttrs : [])) {
        const name = clean(sa?.attr_value_name_en || sa?.attr_value_name || idToSize[clean(sa?.attr_value_id)] || '');
        if (name) { szLabel = name; break; }
      }
      if (!szLabel) szLabel = clean(sku.sku_code || sku.attr_value_name || '');
      if (szLabel) {
        stockBySize[szLabel] = Math.round(st);
        stockSource = 'gbRawData_sku_list';
      }
    }

    // 1c. Fallback: multiLevelSaleAttribute.comboStock.dataMap (e.g. {"Size__754,": 20})
    const comboMap = intro.multiLevelSaleAttribute?.comboStock?.dataMap || {};
    if (Object.keys(stockBySize).length === 0 && comboMap && typeof comboMap === 'object') {
      for (const [k, v] of Object.entries(comboMap)) {
        const st = Number(v);
        if (!Number.isFinite(st) || st < 0) continue;
        const m = k.match(/__(\d+)/);
        const szLabel = (m && idToSize[m[1]]) ? idToSize[m[1]] : clean(k.replace(/,+$/, ''));
        if (szLabel) {
          stockBySize[szLabel] = Math.round(st);
          stockSource = 'gbRawData_comboStock';
        }
      }
    }

    // 1d. Detail-level total stock fallback
    const dStock = Number(detail.stock ?? intro.mallInfo?.mallInfoList?.[0]?.stock);
    if (Number.isFinite(dStock) && dStock >= 0) {
      totalStock = Math.round(dStock);
      if (!stockSource) stockSource = 'gbRawData_detail_stock';
    }
  } catch (_) {}

  // 1e. Direct HTML SSR JSON extraction (exact F12 Elements/Sources data — works even when window.gbRawData hides keys!)
  try {
    if (Object.keys(stockBySize).length === 0 || totalStock === null) {
      const html = document.documentElement.innerHTML || '';
      const id2name = {};
      const rxAttr = /"attr_value_id"\s*:\s*"?(\d+)"?[^\{\}]{0,200}?"attr_value_name(?:_en)?"\s*:\s*"([^"]{1,24})"/g;
      let ma;
      while ((ma = rxAttr.exec(html)) !== null) {
        if (!id2name[ma[1]]) id2name[ma[1]] = clean(ma[2]);
      }
      const rxAttrRev = /"attr_value_name(?:_en)?"\s*:\s*"([^"]{1,24})"[^\{\}]{0,200}?"attr_value_id"\s*:\s*"?(\d+)"?/g;
      while ((ma = rxAttrRev.exec(html)) !== null) {
        if (!id2name[ma[2]]) id2name[ma[2]] = clean(ma[1]);
      }

      // Extract comboStock.dataMap (e.g. {"Size__754,":20,"Size__568,":20,...})
      const mCombo = html.match(/"comboStock"\s*:\s*\{[^{}]*"dataMap"\s*:\s*(\{[^{}]+\})/);
      if (mCombo) {
        try {
          const dm = JSON.parse(mCombo[1]);
          for (const [k, v] of Object.entries(dm)) {
            if (!k.includes('__')) continue;
            const st = Number(v);
            if (!Number.isFinite(st) || st < 0) continue;
            const mid = k.match(/__(\d+)/);
            const sz = (mid && id2name[mid[1]]) ? id2name[mid[1]] : clean(k.replace(/,+$/, ''));
            if (sz) {
              stockBySize[sz] = Math.round(st);
              stockSource = 'f12_html_comboStock';
            }
          }
        } catch (_) {}
      }

      // Fallback: per-SKU stock entries ("sku_code":"...","stock":"20")
      if (Object.keys(stockBySize).length === 0) {
        const rxSku = /"sku_code"\s*:\s*"([^"]+)"\s*,\s*"stock"\s*:\s*"?(\d{1,7})"?/g;
        let ms;
        let idxSku = 0;
        while ((ms = rxSku.exec(html)) !== null && idxSku < 30) {
          stockBySize[ms[1]] = Number(ms[2]);
          stockSource = 'f12_html_sku_stock';
          idxSku++;
        }
      }

      // Fallback: top-level product stock ("is_on_sale":"1","stock":"20")
      if (totalStock === null) {
        const mTot = html.match(/"is_on_sale"\s*:\s*"?([01])"?\s*,\s*"stock"\s*:\s*"?(\d{1,7})"?/);
        if (mTot) {
          if (mTot[1] === '0') isSoldOut = true;
          totalStock = Number(mTot[2]);
          if (!stockSource) stockSource = 'f12_html_detail_stock';
        }
      }
    }
  } catch (_) {}

  // 2. DOM size radio fallback (detects available vs sold-out sizes on screen)
  const domInStock = [];
  const domOutStock = [];
  for (const el of document.querySelectorAll('.product-intro__size-radio, [class*="size-radio"]')) {
    const label = clean(el.getAttribute('aria-label') || el.getAttribute('title') || el.textContent);
    if (!label || label.length > 24) continue;
    const cls = String(el.className || '').toLowerCase();
    const disabled = el.hasAttribute('disabled') || el.getAttribute('aria-disabled') === 'true' ||
      /soldout|sold-out|disabled|out-of-stock|no-stock/.test(cls);
    if (disabled) {
      if (!domOutStock.includes(label)) domOutStock.push(label);
    } else {
      if (!domInStock.includes(label)) domInStock.push(label);
    }
  }

  const soldOutBanner = document.querySelector('[class*="sold-out"], [class*="soldout"], .product-intro__add-btn--soldout');
  if (soldOutBanner && /sold\s*out/i.test(soldOutBanner.textContent || '')) {
    isSoldOut = true;
  }

  if (!stockSource && (domInStock.length > 0 || domOutStock.length > 0)) {
    stockSource = 'dom_size_status';
  }

  return {
    title,
    price,
    rating,
    review_count: reviewCount,
    total_stock: totalStock,
    stock_by_size: stockBySize,
    dom_in_stock: domInStock,
    dom_out_stock: domOutStock,
    is_sold_out: isSoldOut,
    stock_source: stockSource,
  };
}'''


def extract_stock_from_network_json(obj: Any, out_by_size: dict[str, int], totals: list[int], meta: dict[str, str], depth: int = 0) -> None:
    """Recursively harvest SHEIN stock numbers & size availability from F12 Network JSON payloads."""
    if obj is None or depth > 9:
        return
    if isinstance(obj, list):
        for item in obj[:120]:
            extract_stock_from_network_json(item, out_by_size, totals, meta, depth + 1)
        return
    if not isinstance(obj, dict):
        return

    # Capture SKU/size level stock
    raw_st = None
    for k in ('stock', 'mall_stock', 'stock_num', 'inventory', 'available_stock'):
        if k in obj and not isinstance(obj[k], (dict, list)):
            raw_st = obj[k]
            break
    if raw_st is not None:
        try:
            st_int = int(float(str(raw_st).strip()))
            if 0 <= st_int < 10_000_000:
                sz = ''
                for sk in ('attr_value_name_en', 'attr_value_name', 'attr_value', 'size', 'sku_size', 'sale_attr_value_name'):
                    if obj.get(sk):
                        sz = str(obj[sk]).strip()
                        break
                if sz and len(sz) <= 24:
                    out_by_size[sz] = max(out_by_size.get(sz, 0), st_int)
                elif any(k in obj for k in ('goods_id', 'goods_sn', 'sku_code', 'is_on_sale')):
                    totals.append(st_int)
        except Exception:
            pass

    # Capture rating/review/title if present in API response
    if not meta.get('rating') and obj.get('comment_rank_average'):
        meta['rating'] = str(obj['comment_rank_average']).strip()
    if not meta.get('review_count') and (obj.get('comment_num') or obj.get('comment_num_show')):
        meta['review_count'] = str(obj.get('comment_num') or obj.get('comment_num_show')).strip()
    if not meta.get('title') and isinstance(obj.get('goods_name'), str) and len(obj['goods_name']) > 3:
        meta['title'] = obj['goods_name'].strip()

    for k, v in obj.items():
        if isinstance(v, (dict, list)):
            if depth < 2 or re.search(r'stock|sku|detail|attr|goods|product|info|mall|sale|comment|data', str(k), re.I):
                extract_stock_from_network_json(v, out_by_size, totals, meta, depth + 1)


def export_stock_csv(jsonl_path: Path, csv_path: Path) -> int:
    latest: dict[str, dict] = {}
    if jsonl_path.is_file():
        for line in jsonl_path.read_text(encoding='utf-8', errors='ignore').splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            gid = str(rec.get('goods_id') or '').strip()
            if gid and str(rec.get('status') or '').upper() == 'OK':
                latest[gid] = rec
    tmp = csv_path.with_suffix('.csv.tmp')
    with tmp.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=STOCK_CSV_COLUMNS, extrasaction='ignore')
        w.writeheader()
        for r in latest.values():
            w.writerow(r)
    os.replace(tmp, csv_path)
    return len(latest)


class SheinStockCrawler:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.output_dir = Path(args.output)
        if not self.output_dir.is_absolute():
            self.output_dir = (BUNDLE_DIR / self.output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)

        stem = Path(args.output_file.strip()).stem if args.output_file else f'stock_{local_timestamp()}'
        self.jsonl_path = self.output_dir / f'{stem}.jsonl'
        self.csv_path = self.output_dir / f'{stem}.csv'
        self.skip_404_path = self.output_dir / f'{stem}_404.txt'
        self.profile_root = Path(args.profile_root).resolve()

        proxies_data = json.loads(Path(args.proxy_config).read_text(encoding='utf-8-sig'))
        proxies: list[str] = proxies_data.get('proxies', [])
        if not 1 <= args.profile <= len(proxies):
            raise ValueError(f'--profile must be between 1 and {len(proxies)}')
        self.proxy = parse_proxy(proxies[args.profile - 1])
        self.domain = args.domain.strip().strip('/')

        if args.id:
            all_ids = [re.sub(r'\D+', '', str(args.id))]
        else:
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
        known_404: set[str] = set()
        if self.skip_404_path.is_file():
            known_404 = {l.strip() for l in self.skip_404_path.read_text(encoding='utf-8', errors='ignore').splitlines() if l.strip().isdigit()}

        self.ids = [g for g in all_ids if g and g not in done_ids and g not in known_404]
        if done_ids or known_404:
            self.log('STOCK_RESUME', skipped_ok=len(done_ids), skipped_404=len(known_404), remaining=len(self.ids))

    def log(self, event: str, **fields) -> None:
        print(json.dumps({'at': utc_now(), 'event': event, **fields}, ensure_ascii=False), flush=True)

    async def wait_ready(self, page, gid: str) -> tuple[bool, str]:
        deadline = time.monotonic() + self.args.timeout
        warned = False
        while time.monotonic() < deadline:
            if page.is_closed():
                return False, 'BROWSER_CLOSED'
            path = (urlparse(page.url).path or '').lower()
            if path.rstrip('/') == '/user/auth/login':
                return False, 'LOGIN_REQUIRED'
            if '/risk/' in path:
                if not warned:
                    warned = True
                    self.log('WAITING_FOR_HUMAN_VERIFICATION', profile=self.args.profile, goods_id=gid)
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
        if not self.ids:
            print('Khong con goods_id nao can cao stock.', flush=True)
            return

        self.log('STOCK_CRAWL_START', total_ids=len(self.ids), profile=self.args.profile, csv=str(self.csv_path))
        ok_count = 0
        fail_count = 0
        consecutive_login = 0

        profile_dir = self.profile_root / f'profile_{self.args.profile:02d}' / 'firefox'
        async with async_playwright() as p:
            context = None
            try:
                context = await launch_context(p, 'camoucat', profile_dir, self.proxy, headless=False)
                page = context.pages[0] if context.pages else await context.new_page()
                page._shein_browser_backend = 'camoucat'

                net_by_size: dict[str, int] = {}
                net_totals: list[int] = []
                net_meta: dict[str, str] = {}

                async def on_response(resp) -> None:
                    try:
                        u = resp.url.lower()
                        if 'shein.com' not in u:
                            return
                        if not any(k in u for k in ('product', 'goods', 'detail', 'stock', 'sku', 'bff', 'intro')):
                            return
                        ct = (resp.headers.get('content-type') or '').lower()
                        if 'json' not in ct and 'text/plain' not in ct:
                            return
                        body = await resp.text()
                        if not body or ('stock' not in body.lower() and 'sku' not in body.lower()):
                            return
                        data = json.loads(body)
                        extract_stock_from_network_json(data, net_by_size, net_totals, net_meta)
                    except Exception:
                        pass

                page.on('response', lambda r: asyncio.create_task(on_response(r)))

                for idx, gid in enumerate(self.ids, start=1):
                    url = f'https://{self.domain}/product-p-{gid}.html'
                    net_by_size.clear()
                    net_totals.clear()
                    net_meta.clear()
                    self.log('STOCK_OPEN', index=idx, total=len(self.ids), goods_id=gid, url=url)
                    try:
                        response = await page.goto(url, wait_until='domcontentloaded', timeout=45000)
                        http_status = response.status if response else None
                        if http_status in (403, 404, 429):
                            fail_count += 1
                            if http_status == 404:
                                with self.skip_404_path.open('a', encoding='utf-8') as f404:
                                    f404.write(f'{gid}\n')
                            self.log('STOCK_SKIPPED', goods_id=gid, reason=f'HTTP_{http_status}')
                            continue

                        ready, reason = await self.wait_ready(page, gid)
                        if not ready:
                            fail_count += 1
                            self.log('STOCK_SKIPPED', goods_id=gid, reason=reason)
                            if reason == 'BROWSER_CLOSED':
                                break
                            continue

                        await asyncio.sleep(1.5)  # Allow async F12 stock XHR responses to settle
                        ssr = await ui_evaluate(page, EXTRACT_STOCK_SSR_DOM_JS)

                        # Merge F12 Network + SSR + DOM
                        merged_by_size: dict[str, int] = dict(ssr.get('stock_by_size') or {})
                        for k_sz, v_st in net_by_size.items():
                            merged_by_size[k_sz] = max(merged_by_size.get(k_sz, 0), int(v_st))

                        if net_by_size or net_totals:
                            source = 'f12_network_api'
                        else:
                            source = str(ssr.get('stock_source') or 'unknown')

                        if merged_by_size:
                            total_stock = sum(merged_by_size.values())
                            in_sizes = [k for k, v in merged_by_size.items() if v > 0]
                            out_sizes = [k for k, v in merged_by_size.items() if v <= 0]
                        else:
                            total_stock = max(net_totals) if net_totals else ssr.get('total_stock')
                            in_sizes = list(ssr.get('dom_in_stock') or [])
                            out_sizes = list(ssr.get('dom_out_stock') or [])

                        n_tot_sz = len(in_sizes) + len(out_sizes)
                        is_sold_out = bool(ssr.get('is_sold_out')) or (total_stock == 0) or (n_tot_sz > 0 and len(in_sizes) == 0)
                        low_alert = (total_stock is not None and total_stock <= 20) or (n_tot_sz > 0 and len(out_sizes) / max(1, n_tot_sz) >= 0.5)

                        record = {
                            'goods_id': gid,
                            'status': 'OK',
                            'title': str(ssr.get('title') or net_meta.get('title') or ''),
                            'price': str(ssr.get('price') or ''),
                            'is_sold_out': is_sold_out,
                            'total_stock': '' if total_stock is None else int(total_stock),
                            'n_sizes_total': n_tot_sz,
                            'n_sizes_in_stock': len(in_sizes),
                            'in_stock_sizes': ' | '.join(in_sizes),
                            'out_of_stock_sizes': ' | '.join(out_sizes),
                            'stock_by_size_json': json.dumps(merged_by_size, ensure_ascii=False) if merged_by_size else '',
                            'low_stock_alert': low_alert,
                            'rating': str(net_meta.get('rating') or ssr.get('rating') or ''),
                            'review_count': str(net_meta.get('review_count') or ssr.get('review_count') or ''),
                            'stock_source': source,
                            'url': url,
                            'profile': self.args.profile,
                            'crawled_at': utc_now(),
                        }
                        append_jsonl(self.jsonl_path, record)
                        export_stock_csv(self.jsonl_path, self.csv_path)
                        ok_count += 1
                        self.log(
                            'STOCK_OK',
                            index=idx,
                            goods_id=gid,
                            total_stock=record['total_stock'],
                            in_sizes=len(in_sizes),
                            out_sizes=len(out_sizes),
                            source=source,
                        )
                        if self.args.limit > 0 and ok_count >= self.args.limit:
                            self.log('STOCK_LIMIT_REACHED', ok=ok_count)
                            break
                    except Exception as exc:
                        fail_count += 1
                        self.log('STOCK_ERROR', goods_id=gid, error=f'{type(exc).__name__}: {str(exc)[:160]}')

                    if idx < len(self.ids) and self.args.delay > 0:
                        await asyncio.sleep(self.args.delay)
            finally:
                if context is not None:
                    with suppress(Exception):
                        await context.close()

        total_rows = export_stock_csv(self.jsonl_path, self.csv_path)
        print(f'\n=== HOAN TAT DOC STOCK ===\nThanh cong: {ok_count} | Bo qua/Loi: {fail_count} | Tong luu: {total_rows}\nFile CSV: {self.csv_path}', flush=True)


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8')

    ap = argparse.ArgumentParser(description='Standalone SHEIN Stock Crawler (F12 Network + SSR + DOM)')
    ap.add_argument('--input', default=str(BUNDLE_DIR / 'kbt_bridge_top3000_ids.csv'), help='Path to .txt, .csv, or .json of goods_ids')
    ap.add_argument('--id', default='', help='Single goods_id to test quickly (overrides --input)')
    ap.add_argument('--profile', type=int, default=6, help='Camoucat profile number (default: 6)')
    ap.add_argument('--domain', default='us.shein.com', help='SHEIN storefront domain')
    ap.add_argument('--output', default='runs/crawl_stock', help='Output directory')
    ap.add_argument('--output-file', default='shein_stock_live', help='Fixed output filename (auto-resumes)')
    ap.add_argument('--proxy-config', default=str(BUNDLE_DIR / 'private/proxies.json'), help='Path to proxies.json')
    ap.add_argument('--profile-root', default=str(BUNDLE_DIR / 'profiles'), help='Persistent Camoucat profiles directory')
    ap.add_argument('--timeout', type=int, default=120, help='Seconds to wait per product')
    ap.add_argument('--delay', type=float, default=3.5, help='Delay seconds between products')
    ap.add_argument('--limit', type=int, default=0, help='Stop after N OK products (0 = unlimited)')
    args = ap.parse_args()
    asyncio.run(SheinStockCrawler(args).run())


if __name__ == '__main__':
    main()
