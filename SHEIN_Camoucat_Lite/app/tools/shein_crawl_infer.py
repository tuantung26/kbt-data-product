"""Fast SHEIN search/category crawler outputting data_infer.csv in the exact 24-column schema.

By default (listing-only mode), this script crawls ONLY the search/category pages
(no clicking into individual product pages!), collecting title, price, currency,
original_price, brand, sku (when present in listing JSON), rating, review_count,
main_image, images, url, etc. in ~3 minutes for 24 pages.

Writes incrementally to runs/crawl_results/data_infer.csv (and data_infer.jsonl)
using the exact 24 columns matching ids_YYYYMMDD_HHMMSS.csv:
  goods_id,status,title,price,currency,original_price,brand,sku,rating,
  review_count,availability,category,colors,sizes,main_image,images,
  description,url,final_url,group,keyword,profile,crawled_at,error

Pass --with-details only if you also want to open every individual product page
to fetch full gallery images, sizes, colors, and descriptions.

If a human verification / CAPTCHA screen (/risk/) appears, this script pauses
and waits for the user to complete verification manually in the visible browser
window (it does not automate or bypass CAPTCHAs).
"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import suppress
import json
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
    load_completed_keys,
    utc_now,
)
from tools.shein_category_links import (
    CLICK_NEXT_PAGE_JS,
    DEFAULT_CONFIG_PATH,
    EXTRACT_LINKS_JS,
    EXTRACT_SSR_GOODS_JS,
    clean_product_url,
    extract_goods_from_json_obj,
    parse_proxy,
    resolve_run_plan,
    with_page_param,
)


def strip_currency(price_str: str) -> tuple[str, str]:
    text = (price_str or '').strip()
    if not text:
        return '', ''
    # Detect actual currency symbol accurately (never blindly label non-USD as USD)
    sym_map = [
        ('CA$', 'CAD'), ('A$', 'AUD'), ('MX$', 'MXN'), ('R$', 'BRL'), ('S$', 'SGD'),
        ('HK$', 'HKD'), ('NT$', 'TWD'), ('US$', 'USD'), ('USD', 'USD'),
        ('zł', 'PLN'), ('PLN', 'PLN'), ('RM', 'MYR'), ('MYR', 'MYR'),
        ('SAR', 'SAR'), ('AED', 'AED'), ('€', 'EUR'), ('£', 'GBP'), ('¥', 'JPY'), ('₫', 'VND'),
    ]
    currency = ''
    for sym, code in sym_map:
        if sym in text:
            currency = code
            break
    if not currency and '$' in text:
        currency = 'USD'
    cleaned = re.sub(r'[^0-9.,]', '', text)
    return cleaned, currency


def extract_extra_listing_meta(obj, out: dict[str, dict]) -> None:
    """Capture extra fields (sku, brand, category) from SHEIN listing JSON when present."""
    if isinstance(obj, list):
        for item in obj:
            extract_extra_listing_meta(item, out)
        return
    if not isinstance(obj, dict):
        return

    gid = obj.get('goods_id') or obj.get('goodsId')
    if gid is not None and str(gid).isdigit():
        gid_str = str(gid)
        sku = str(obj.get('goods_sn') or obj.get('goodsSn') or obj.get('sku') or '').strip()
        brand = str(obj.get('brand') or obj.get('brand_name') or obj.get('store_title') or '').strip()
        cat_name = str(obj.get('cat_name') or obj.get('cate_name') or '').strip()
        if any((sku, brand, cat_name)):
            existing = out.setdefault(gid_str, {})
            if sku and not existing.get('sku'):
                existing['sku'] = sku
            if brand and not existing.get('brand'):
                existing['brand'] = brand
            if cat_name and not existing.get('category'):
                existing['category'] = cat_name

    for val in obj.values():
        if isinstance(val, (dict, list)):
            extract_extra_listing_meta(val, out)


class FastInferCrawler:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.plan = resolve_run_plan(args)
        self.output_dir: Path = self.plan['output_dir']
        self.output_dir.mkdir(parents=True, exist_ok=True)

        cfg = json.loads(Path(self.plan['config_path']).read_text(encoding='utf-8-sig')) if Path(self.plan['config_path']).is_file() else {}
        out_name = args.output_file or cfg.get('output_file') or 'data_infer.csv'
        if not out_name.lower().endswith('.csv'):
            out_name += '.csv'
        self.csv_path = self.output_dir / out_name
        self.jsonl_path = self.csv_path.with_suffix('.jsonl')

        self.profile_root = Path(args.profile_root).resolve()
        proxies_data = json.loads(Path(args.proxy_config).read_text(encoding='utf-8-sig'))
        proxies: list[str] = proxies_data.get('proxies', [])
        if not 1 <= self.plan['profile'] <= len(proxies):
            raise ValueError(f'profile must be between 1 and {len(proxies)}')
        self.proxy = parse_proxy(proxies[self.plan['profile'] - 1])
        self.api_goods_meta: dict[str, dict] = {}
        self.api_extra_meta: dict[str, dict] = {}

    def log(self, event: str, **fields) -> None:
        print(json.dumps({'at': utc_now(), 'event': event, **fields}, ensure_ascii=False), flush=True)

    async def wait_for_listing_ready(self, page, cat_name: str, page_num: int) -> bool:
        deadline = time.monotonic() + self.plan['timeout']
        warned_verify = False
        while time.monotonic() < deadline:
            if page.is_closed():
                return False
            path = (urlparse(page.url).path or '').lower()
            if '/risk/' in path:
                if not warned_verify:
                    warned_verify = True
                    self.log(
                        'WAITING_FOR_HUMAN_VERIFICATION',
                        stage='listing',
                        profile=self.plan['profile'],
                        category=cat_name,
                        page=page_num,
                        message='Vui long hoan tat xac minh thu cong tren cua so trinh duyet.',
                    )
                await asyncio.sleep(1.0)
                continue
            try:
                count = await ui_evaluate(
                    page,
                    '() => document.querySelectorAll(\'a[href*="-p-"][href*=".html"]\').length',
                )
                if isinstance(count, int) and count >= 1:
                    return True
            except Exception:
                pass
            await asyncio.sleep(0.5)
        return False

    async def wait_until_product_ready(self, page, goods_id: str) -> tuple[bool, str]:
        deadline = time.monotonic() + self.plan['timeout']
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
                        stage='detail',
                        profile=self.plan['profile'],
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

    async def scroll_page(self, page) -> None:
        steps = self.plan['scroll_steps']
        for step in range(1, steps + 1):
            if page.is_closed():
                return
            frac = step / steps
            with suppress(Exception):
                await ui_evaluate(
                    page,
                    f'() => window.scrollTo({{ top: Math.floor(document.body.scrollHeight * {frac:.3f}), behavior: "instant" }})',
                )
            await asyncio.sleep(0.6)

    async def current_page_ids(self, page) -> set[str]:
        with suppress(Exception):
            ids = await ui_evaluate(
                page,
                r'''() => [...new Set([...document.querySelectorAll('a[href*="-p-"][href*=".html"]')]
                    .map(a => (a.getAttribute('href') || '').match(/-p-(\d+)\.html/i)?.[1])
                    .filter(Boolean))]''',
            )
            if isinstance(ids, list):
                return set(ids)
        return set()

    async def click_page_or_next(self, page, page_num: int) -> str:
        """Click the exact page number button or the Next pagination button."""
        js = f'''() => {{
          const clickEl = (el) => {{
            el.scrollIntoView({{ block: 'center' }});
            el.click();
            return true;
          }};
          // 1. Try Next button first
          const nextSelectors = [
            '.sui-pagination__next:not(.sui-pagination__next-disabled):not([aria-disabled="true"])',
            'span.sui-pagination__next:not(.disabled)',
            'a[aria-label="Next page"]:not([aria-disabled="true"])',
            'button[aria-label="Next page"]:not([disabled])',
            '[class*="pagination__next"]:not([class*="disabled"])',
          ];
          for (const sel of nextSelectors) {{
            const el = document.querySelector(sel);
            if (!el) continue;
            const r = el.getBoundingClientRect();
            if (r.width > 0 && r.height > 0) {{
              clickEl(el);
              return 'next';
            }}
          }}
          // 2. Try clicking exact page number inside pagination container
          const targetText = String({page_num});
          const pag = document.querySelector('[class*="pagination"], nav[aria-label*="pagination" i]');
          if (pag) {{
            for (const el of pag.querySelectorAll('a, button, span, li')) {{
              if ((el.textContent || '').trim() === targetText) {{
                const r = el.getBoundingClientRect();
                if (r.width > 0 && r.height > 0) {{
                  clickEl(el);
                  return 'page_num';
                }}
              }}
            }}
          }}
          // 3. Try "View More" / "Load More" button if infinite-scroll
          for (const el of document.querySelectorAll('button, a, span')) {{
            const txt = (el.textContent || '').trim().toLowerCase();
            if (txt === 'view more' || txt === 'load more' || txt === 'show more') {{
              const r = el.getBoundingClientRect();
              if (r.width > 0 && r.height > 0) {{
                clickEl(el);
                return 'load_more';
              }}
            }}
          }}
          return '';
        }}'''
        with suppress(Exception):
            return str(await ui_evaluate(page, js) or '')
        return ''

    async def wait_for_page_change(self, page, prev_url: str, prev_ids: set[str], wait_seconds: float = 12.0) -> bool:
        """Wait for either URL or rendered product IDs to change after clicking Next."""
        deadline = time.monotonic() + wait_seconds
        while time.monotonic() < deadline:
            if page.is_closed():
                return False
            if page.url != prev_url:
                await asyncio.sleep(1.0)
                return True
            cur_ids = await self.current_page_ids(page)
            if cur_ids and cur_ids != prev_ids and len(cur_ids - prev_ids) >= 5:
                return True
            await asyncio.sleep(0.5)
        return False

    def save_records(self, records: dict[str, dict]) -> None:
        tmp = self.jsonl_path.with_suffix('.jsonl.tmp')
        with tmp.open('w', encoding='utf-8') as stream:
            for row in records.values():
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        tmp.replace(self.jsonl_path)
        export_csv_from_jsonl(self.jsonl_path, self.csv_path)

    async def run(self) -> None:
        self.log(
            'INFER_CRAWL_START',
            mode='with_details' if self.args.with_details else 'fast_listing_only',
            config=str(self.plan['config_path']),
            profile=self.plan['profile'],
            output_csv=str(self.csv_path),
        )

        # Fresh run for listing-only mode so data_infer.csv always reflects the current crawl cleanly.
        records: dict[str, dict] = {}
        profile_dir = self.profile_root / f'profile_{self.plan["profile"]:02}' / 'firefox'
        context = None
        pending_tasks: set[asyncio.Task] = set()

        async with async_playwright() as playwright:
            try:
                context = await launch_context(playwright, 'camoucat', profile_dir, self.proxy, headless=False)
                page = context.pages[0] if context.pages else await context.new_page()
                page._shein_browser_backend = 'camoucat'

                async def inspect_response(response) -> None:
                    with suppress(Exception):
                        ctype = (response.headers.get('content-type') or '').lower()
                        if 'json' not in ctype:
                            return
                        url_low = response.url.lower()
                        if not any(k in url_low for k in ('product', 'goods', 'list', 'search', 'category', 'bff', 'recommend', 'picking', 'selection')):
                            return
                        body = await response.body()
                        if len(body) > 4_000_000:
                            return
                        data = json.loads(body)
                        extract_goods_from_json_obj(data, self.api_goods_meta)
                        extract_extra_listing_meta(data, self.api_extra_meta)

                def on_response(response) -> None:
                    task = asyncio.create_task(inspect_response(response))
                    pending_tasks.add(task)
                    task.add_done_callback(pending_tasks.discard)

                page.on('response', on_response)

                for category in self.plan['categories']:
                    cat_name = category['name']
                    cat_url = category['url']
                    max_pages = category['max_pages']
                    self.log('CATEGORY_START', category=cat_name, max_pages=max_pages)
                    prev_page_ids: set[str] = set()
                    consecutive_empty_pages = 0

                    for page_num in range(1, max_pages + 1):
                        if page.is_closed():
                            self.log('BROWSER_CLOSED', category=cat_name, page=page_num)
                            break

                        if page_num == 1:
                            target_url = with_page_param(cat_url, 1)
                            self.log('PAGE_OPEN', category=cat_name, page=page_num)
                            with suppress(Exception):
                                await page.goto(target_url, wait_until='domcontentloaded', timeout=45000)
                        else:
                            prev_url = page.url
                            click_kind = await self.click_page_or_next(page, page_num)
                            changed = False
                            if click_kind:
                                self.log('PAGE_NEXT_CLICKED', category=cat_name, page=page_num, via=click_kind)
                                changed = await self.wait_for_page_change(page, prev_url, prev_page_ids, wait_seconds=12.0)
                            if not changed:
                                # Fall back to direct ?page=N navigation only if clicking did not update DOM or URL.
                                target_url = with_page_param(cat_url, page_num)
                                self.log('PAGE_FALLBACK_GOTO', category=cat_name, page=page_num, url=target_url)
                                with suppress(Exception):
                                    await page.goto(target_url, wait_until='domcontentloaded', timeout=45000)

                        ready = await self.wait_for_listing_ready(page, cat_name, page_num)
                        if not ready:
                            self.log('PAGE_TIMEOUT', category=cat_name, page=page_num)
                            break

                        await self.scroll_page(page)
                        prev_page_ids = await self.current_page_ids(page)
                        with suppress(Exception):
                            ssr_goods = await ui_evaluate(page, EXTRACT_SSR_GOODS_JS)
                            if ssr_goods:
                                extract_goods_from_json_obj(ssr_goods, self.api_goods_meta)
                                extract_extra_listing_meta(ssr_goods, self.api_extra_meta)

                        raw_links = await ui_evaluate(page, EXTRACT_LINKS_JS) or []
                        # Fallback to API/SSR JSON meta if DOM anchors were missing or cleared
                        if not raw_links and self.api_goods_meta:
                            raw_links = [
                                {
                                    'href': f'https://us.shein.com/product-p-{gid}.html',
                                    'title': meta.get('title', ''),
                                    'price': meta.get('price', ''),
                                    'original_price': meta.get('original_price', ''),
                                    'rating': meta.get('rating', ''),
                                    'review_count': meta.get('review_count', ''),
                                    'image': meta.get('image', ''),
                                }
                                for gid, meta in self.api_goods_meta.items()
                                if str(gid).isdigit()
                            ]
                        added = 0
                        now = utc_now()
                        for item in raw_links:
                            gid, canonical_url = clean_product_url(item.get('href', ''), page.url)
                            if not gid or not canonical_url:
                                continue
                            api_meta = self.api_goods_meta.get(gid, {})
                            extra_meta = self.api_extra_meta.get(gid, {})

                            raw_price = api_meta.get('price') or item.get('price', '')
                            price_num, currency = strip_currency(raw_price)
                            raw_orig = api_meta.get('original_price') or item.get('original_price', '')
                            orig_num, _ = strip_currency(raw_orig)
                            img = api_meta.get('image') or item.get('image', '')

                            if gid not in records:
                                records[gid] = {
                                    'goods_id': gid,
                                    'status': 'OK',
                                    'title': api_meta.get('title') or item.get('title', ''),
                                    'price': price_num or raw_price,
                                    'currency': currency or 'UNKNOWN',
                                    'original_price': orig_num or raw_orig,
                                    'brand': extra_meta.get('brand', ''),
                                    'sku': extra_meta.get('sku', ''),
                                    'rating': api_meta.get('rating') or item.get('rating', ''),
                                    'review_count': api_meta.get('review_count') or item.get('review_count', ''),
                                    'availability': '',
                                    'category': extra_meta.get('category', ''),
                                    'colors': [],
                                    'sizes': [],
                                    'main_image': img,
                                    'images': [img] if img else [],
                                    'description': '',
                                    'url': canonical_url,
                                    'final_url': canonical_url,
                                    'group': cat_name,
                                    'keyword': cat_name,
                                    'profile': self.plan['profile'],
                                    'crawled_at': now,
                                    'error': '',
                                }
                                added += 1

                        self.save_records(records)
                        self.log(
                            'PAGE_COLLECTED',
                            category=cat_name,
                            page=page_num,
                            final_url=page.url[:180],
                            raw_links=len(raw_links),
                            api_meta=len(self.api_goods_meta),
                            newly_added=added,
                            total_products=len(records),
                            with_price=sum(1 for r in records.values() if r.get('price')),
                            with_rating=sum(1 for r in records.values() if r.get('rating')),
                            with_image=sum(1 for r in records.values() if r.get('main_image')),
                        )

                        if added == 0 and page_num > 1:
                            consecutive_empty_pages += 1
                            if consecutive_empty_pages >= 2:
                                self.log('NO_NEW_LINKS_STOPPING', page=page_num)
                                break
                        else:
                            consecutive_empty_pages = 0
                        if page_num < max_pages and self.plan['delay'] > 0:
                            await asyncio.sleep(self.plan['delay'])

                # Optional Stage 2 only when explicitly requested via --with-details.
                if self.args.with_details and records:
                    self.log('STAGE2_DETAILS_START', total=len(records))
                    for idx, (gid, rec) in enumerate(records.items(), start=1):
                        if page.is_closed():
                            break
                        try:
                            with suppress(Exception):
                                await page.goto(rec['url'], wait_until='domcontentloaded', timeout=45000)
                            ready, reason = await self.wait_until_product_ready(page, gid)
                            if ready:
                                await asyncio.sleep(1.0)
                                extracted = await ui_evaluate(page, EXTRACT_JS)
                                for k, v in extracted.items():
                                    if v:
                                        rec[k] = v
                                rec['crawled_at'] = utc_now()
                                self.save_records(records)
                                self.log('DETAIL_OK', index=idx, total=len(records), goods_id=gid)
                        except Exception as exc:
                            self.log('DETAIL_ERROR', goods_id=gid, error=type(exc).__name__)
                        if idx < len(records) and self.plan['delay'] > 0:
                            await asyncio.sleep(self.plan['delay'])
            finally:
                if pending_tasks:
                    with suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(asyncio.gather(*pending_tasks, return_exceptions=True), timeout=2)
                if context is not None:
                    with suppress(Exception):
                        await context.close()

        self.save_records(records)
        self.log('INFER_CRAWL_DONE', total_products=len(records), csv=str(self.csv_path))
        print(f'\n=== HOAN TAT ===\nTong san pham: {len(records)}\nFile output: {self.csv_path}', flush=True)


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8')

    parser = argparse.ArgumentParser(description='Fast SHEIN search/category crawler outputting data_infer.csv')
    parser.add_argument('--config', default=str(DEFAULT_CONFIG_PATH), help='Path to crawl_config.json')
    parser.add_argument('--output-file', default=None, help='Output CSV filename (default from config: data_infer.csv)')
    parser.add_argument('--url', default=None, help='Optional single URL override')
    parser.add_argument('--name', default=None, help='Optional category name when using --url')
    parser.add_argument('--profile', type=int, default=None, help='Override profile number from config')
    parser.add_argument('--max-pages', type=int, default=None, help='Override max_pages from config')
    parser.add_argument('--output', default=None, help='Override output directory from config')
    parser.add_argument('--proxy-config', default=str(BUNDLE_DIR / 'private/proxies.json'), help='Path to proxies.json')
    parser.add_argument('--profile-root', default=str(BUNDLE_DIR / 'profiles'), help='Directory for persistent Camoucat profiles')
    parser.add_argument('--timeout', type=int, default=None, help='Override timeout seconds')
    parser.add_argument('--delay', type=float, default=None, help='Override delay seconds')
    parser.add_argument('--scroll-steps', type=int, default=None, help='Override scroll steps')
    parser.add_argument('--with-details', action='store_true', help='Also open each product page for full gallery/sizes/description')
    args = parser.parse_args()

    asyncio.run(FastInferCrawler(args).run())


if __name__ == '__main__':
    main()
