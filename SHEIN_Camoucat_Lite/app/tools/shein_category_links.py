"""Collect SHEIN product links + price, rating, review count, and image from category URLs.

Reads settings and category URLs from config/crawl_config.json (or a single --url).
Uses an existing persistent Camoucat profile (default: profile 1 + proxy slot 1),
scrolls each page to load lazy product cards, extracts deduplicated product data
from both SHEIN's own JSON listing responses/SSR state and the rendered DOM cards,
and steps through up to max_pages pages per enabled category.

Every run creates a NEW timestamped CSV (and JSONL) file per category:
    runs/crawl_results/<category_name>_YYYYMMDD_HHMMSS.csv
so previous crawl results are never overwritten.

If a human verification / CAPTCHA screen (/risk/) appears, this script pauses
and waits for the user to complete verification manually in the visible browser
window (it does not automate or bypass CAPTCHAs).
"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import suppress
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import time
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse

APP_DIR = Path(__file__).resolve().parents[1]
BUNDLE_DIR = APP_DIR.parent
sys.path.insert(0, str(APP_DIR))

from playwright.async_api import async_playwright
from shein_browser_backend import launch_context, ui_evaluate

DEFAULT_CONFIG_PATH = BUNDLE_DIR / 'config/crawl_config.json'

CSV_COLUMNS = [
    'goods_id',
    'title',
    'price',
    'original_price',
    'rating',
    'review_count',
    'image',
    'url',
    'page',
    'category_name',
    'source_url',
    'collected_at',
]
GOODS_ID_RE = re.compile(r'-p-(\d+)\.html', re.IGNORECASE)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def local_timestamp() -> str:
    return datetime.now().strftime('%Y%m%d_%H%M%S')


def safe_slug(name: str) -> str:
    slug = re.sub(r'[^a-zA-Z0-9_-]+', '_', (name or 'category').strip()).strip('_')
    return slug or 'category'


def parse_proxy(entry: str) -> dict:
    host, port, user, password = entry.strip().split(':', 3)
    return {'server': f'http://{host}:{port}', 'username': user, 'password': password}


def with_page_param(url: str, page_num: int) -> str:
    parsed = urlparse(url)
    params = [(k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=True) if k.lower() != 'page']
    if page_num > 1:
        params.append(('page', str(page_num)))
    return urlunparse(parsed._replace(query=urlencode(params)))


def normalize_image_url(src: str) -> str:
    src = (src or '').strip()
    if not src or src.startswith('data:'):
        return ''
    if src.startswith('//'):
        return 'https:' + src
    return src


def clean_product_url(raw_href: str, base_url: str) -> tuple[str, str]:
    full = urljoin(base_url, raw_href)
    parsed = urlparse(full)
    match = GOODS_ID_RE.search(parsed.path or '')
    if not match:
        return '', ''
    goods_id = match.group(1)
    canonical = urlunparse((parsed.scheme or 'https', parsed.netloc, parsed.path, '', '', ''))
    return goods_id, canonical


def extract_goods_from_json_obj(obj, out: dict[str, dict]) -> None:
    """Recursively collect product metadata dicts from SHEIN listing JSON responses."""
    if isinstance(obj, list):
        for item in obj:
            extract_goods_from_json_obj(item, out)
        return
    if not isinstance(obj, dict):
        return

    gid = obj.get('goods_id') or obj.get('goodsId')
    if gid is not None and str(gid).isdigit():
        gid_str = str(gid)
        sale_price = obj.get('salePrice') or obj.get('sale_price') or {}
        retail_price = obj.get('retailPrice') or obj.get('retail_price') or {}

        def fmt_price(val) -> str:
            if isinstance(val, dict):
                # Strictly prefer USD fields from SHEIN API JSON to avoid proxy-IP local-currency drift
                usd_v = val.get('usdAmountWithSymbol') or val.get('usdAmount')
                if usd_v not in (None, ''):
                    s = str(usd_v).strip()
                    return s if '$' in s else f'US${s}'
                return str(val.get('amountWithSymbol') or val.get('amount') or '').strip()
            return str(val or '').strip()

        price = fmt_price(sale_price)
        orig_price = fmt_price(retail_price)
        if orig_price == price:
            orig_price = ''

        rating = obj.get('comment_rank_average') or obj.get('commentRankAverage') or obj.get('rating') or ''
        reviews = obj.get('comment_num') or obj.get('commentNum') or obj.get('comment_num_show') or ''
        image = normalize_image_url(str(obj.get('goods_img') or obj.get('goodsImg') or obj.get('goods_thumb') or ''))
        title = str(obj.get('goods_name') or obj.get('goodsName') or '').strip()

        if any((price, rating, image, title)):
            existing = out.setdefault(gid_str, {})
            if title and not existing.get('title'):
                existing['title'] = title
            if price and not existing.get('price'):
                existing['price'] = price
            if orig_price and not existing.get('original_price'):
                existing['original_price'] = orig_price
            if str(rating).strip() and str(rating).strip() not in ('0', '0.0', '0.00') and not existing.get('rating'):
                existing['rating'] = str(rating).strip()
            if str(reviews).strip() and str(reviews).strip() != '0' and not existing.get('review_count'):
                existing['review_count'] = str(reviews).strip()
            if image and not existing.get('image'):
                existing['image'] = image

    for val in obj.values():
        if isinstance(val, (dict, list)):
            extract_goods_from_json_obj(val, out)


EXTRACT_LINKS_JS = r'''() => {
  const clean = (v) => (v == null ? '' : String(v)).replace(/\s+/g, ' ').trim();
  const normImg = (src) => {
    src = clean(src);
    if (!src || src.startsWith('data:')) return '';
    if (src.startsWith('//')) return 'https:' + src;
    return src;
  };
  const findCard = (a) => {
    let node = a;
    let best = a.parentElement || a;
    for (let depth = 0; depth < 8 && node && node.parentElement; depth++) {
      node = node.parentElement;
      if (node === document.body) break;
      const distinctIds = new Set(
        [...node.querySelectorAll('a[href*="-p-"][href*=".html"]')]
          .map(x => (x.getAttribute('href') || '').match(/-p-(\d+)\.html/i)?.[1])
          .filter(Boolean)
      );
      if (distinctIds.size > 1) break;
      best = node;
      if (node.matches('section, article, li, [class*="product-card"], [class*="S-product-item"], [data-id], [data-goods-id]')) {
        if (node.querySelector('img') && /\$[\d,.]+/.test(node.textContent || '')) {
          return node;
        }
      }
    }
    return best;
  };

  const byId = new Map();
  const anchors = document.querySelectorAll('a[href*="-p-"][href*=".html"]');
  for (const a of anchors) {
    const href = a.getAttribute('href') || '';
    const match = href.match(/-p-(\d+)\.html/i);
    if (!match) continue;
    const id = match[1];
    const card = findCard(a);

    const titleEl = card?.querySelector('a.goods-title-link, [class*="goods-title"], [class*="product-card__goods-title"]');
    const title = clean(
      a.getAttribute('title')
      || a.getAttribute('aria-label')
      || titleEl?.textContent
      || a.textContent
    );

    let price = clean(
      card?.getAttribute('data-us-price')
      || card?.getAttribute('data-price')
      || card?.querySelector('[class*="normal-price"], [class*="sale-price"], [class*="discount-price"], [class*="price-ctn"] [class*="price"]')?.textContent
    );
    if (price && /^\d+(\.\d+)?$/.test(price)) price = '$' + price;
    const priceMatches = (card?.textContent || '').match(/\$\s*\d+(?:,\d{3})*(?:\.\d{1,2})?/g) || [];
    if (!price && priceMatches.length) price = clean(priceMatches[0]).replace(/\s+/g, '');

    let originalPrice = clean(
      card?.querySelector('del, [class*="retail-price"], [class*="origin-price"]')?.textContent
    );
    if (!originalPrice && priceMatches.length >= 2) {
      const p2 = clean(priceMatches[1]).replace(/\s+/g, '');
      if (p2 !== price) originalPrice = p2;
    }

    let rating = '';
    let reviewCount = '';
    const rateEl = card?.querySelector('[class*="rate-num"], [class*="star-num"], [class*="rating"], [aria-label*="star" i], [aria-label*="rating" i]');
    if (rateEl) {
      const txt = clean(rateEl.getAttribute('aria-label') || rateEl.textContent);
      const rm = txt.match(/\b([1-5](?:\.\d{1,2})?)\b/);
      if (rm) rating = rm[1];
    }
    const revEl = card?.querySelector('[class*="comment"], [class*="review"], [class*="rate-count"]');
    if (revEl) {
      const txt = clean(revEl.textContent);
      const cm = txt.match(/\(?\s*([\d.,]+[kKmM]?\+?)\s*\)?/);
      if (cm) reviewCount = cm[1];
    }

    let image = '';
    const imgs = [...(card?.querySelectorAll('img') || [])];
    for (const img of imgs) {
      const src = normImg(
        img.getAttribute('data-src')
        || img.getAttribute('data-before-crop-src')
        || img.getAttribute('src')
      );
      if (!src) continue;
      if (/\/(?:icon|badge|tag|logo|label|star|sprite)\b/i.test(src)) continue;
      const w = img.naturalWidth || img.width || 0;
      const h = img.naturalHeight || img.height || 0;
      if ((w && w < 40) || (h && h < 40)) continue;
      image = src;
      break;
    }

    const existing = byId.get(id);
    if (!existing) {
      byId.set(id, { goods_id: id, href, title, price, original_price: originalPrice, rating, review_count: reviewCount, image });
    } else {
      if (!existing.title && title) existing.title = title;
      if (!existing.price && price) existing.price = price;
      if (!existing.original_price && originalPrice) existing.original_price = originalPrice;
      if (!existing.rating && rating) existing.rating = rating;
      if (!existing.review_count && reviewCount) existing.review_count = reviewCount;
      if (!existing.image && image) existing.image = image;
    }
  }
  return [...byId.values()];
}'''


EXTRACT_SSR_GOODS_JS = r'''() => {
  const out = [];
  const pushFrom = (arr) => {
    if (!Array.isArray(arr)) return;
    for (const g of arr) {
      if (g && (g.goods_id || g.goodsId)) out.push(g);
    }
  };
  try {
    if (window.gbRawData?.results?.goods) pushFrom(window.gbRawData.results.goods);
    if (window.gbRawData?.goods) pushFrom(window.gbRawData.goods);
    if (window.__INITIAL_STATE__?.goods) pushFrom(window.__INITIAL_STATE__.goods);
  } catch (_) {}
  return out;
}'''


CLICK_NEXT_PAGE_JS = r'''() => {
  const selectors = [
    '.sui-pagination__next:not(.sui-pagination__next-disabled):not([aria-disabled="true"])',
    'span.sui-pagination__next:not(.disabled)',
    'a[aria-label="Next page"]:not([aria-disabled="true"])',
    'button[aria-label="Next page"]:not([disabled])',
    '[class*="pagination__next"]:not([class*="disabled"])',
  ];
  for (const sel of selectors) {
    const el = document.querySelector(sel);
    if (!el) continue;
    const rect = el.getBoundingClientRect();
    if (rect.width > 0 && rect.height > 0) {
      el.scrollIntoView({ block: 'center' });
      el.click();
      return true;
    }
  }
  return false;
}'''


def save_outputs(records: dict[str, dict], jsonl_path: Path, csv_path: Path) -> None:
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_jsonl = jsonl_path.with_suffix('.jsonl.tmp')
    with tmp_jsonl.open('w', encoding='utf-8') as stream:
        for row in records.values():
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    tmp_jsonl.replace(jsonl_path)

    tmp_csv = csv_path.with_suffix('.csv.tmp')
    with tmp_csv.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_COLUMNS, extrasaction='ignore')
        writer.writeheader()
        for row in records.values():
            writer.writerow(row)
    tmp_csv.replace(csv_path)


def resolve_run_plan(args: argparse.Namespace) -> dict:
    """Merge config/crawl_config.json with any explicit CLI overrides."""
    cfg = {}
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = (BUNDLE_DIR / config_path).resolve()
    if config_path.is_file():
        cfg = json.loads(config_path.read_text(encoding='utf-8-sig'))

    profile = args.profile if args.profile is not None else int(cfg.get('profile', 1))
    delay = args.delay if args.delay is not None else float(cfg.get('delay_seconds', 2.0))
    timeout = args.timeout if args.timeout is not None else int(cfg.get('timeout_seconds', 120))
    scroll_steps = args.scroll_steps if args.scroll_steps is not None else int(cfg.get('scroll_steps', 8))
    output_dir_raw = args.output or cfg.get('output_dir') or 'runs/crawl_results'
    output_dir = Path(output_dir_raw)
    if not output_dir.is_absolute():
        output_dir = (BUNDLE_DIR / output_dir).resolve()

    if args.url:
        categories = [{
            'name': safe_slug(args.name or 'custom'),
            'url': args.url.strip(),
            'max_pages': args.max_pages if args.max_pages is not None else 20,
        }]
    else:
        raw_cats = cfg.get('categories', [])
        categories = []
        for entry in raw_cats:
            if not entry.get('enabled', True):
                continue
            url = (entry.get('url') or '').strip()
            if not url:
                continue
            categories.append({
                'name': safe_slug(entry.get('name') or 'category'),
                'url': url,
                'max_pages': args.max_pages if args.max_pages is not None else int(entry.get('max_pages', 20)),
            })

    if not categories:
        raise ValueError(
            f'Khong co danh muc nao duoc bat (enabled: true) trong {config_path}. '
            'Hay kiem tra config/crawl_config.json hoac truyen --url.'
        )

    return {
        'config_path': config_path,
        'profile': profile,
        'delay': delay,
        'timeout': timeout,
        'scroll_steps': scroll_steps,
        'output_dir': output_dir,
        'categories': categories,
    }


class CategoryLinkCollector:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.plan = resolve_run_plan(args)
        self.output_dir: Path = self.plan['output_dir']
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.profile_root = Path(args.profile_root).resolve()

        proxies_data = json.loads(Path(args.proxy_config).read_text(encoding='utf-8-sig'))
        proxies: list[str] = proxies_data.get('proxies', [])
        if not 1 <= self.plan['profile'] <= len(proxies):
            raise ValueError(f'profile must be between 1 and {len(proxies)}')
        self.proxy = parse_proxy(proxies[self.plan['profile'] - 1])
        self.api_goods_meta: dict[str, dict] = {}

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

    async def collect_category(self, page, category: dict) -> dict:
        cat_name = category['name']
        cat_url = category['url']
        max_pages = category['max_pages']
        stamp = local_timestamp()
        stem = f'{cat_name}_{stamp}'
        csv_path = self.output_dir / f'{stem}.csv'
        jsonl_path = self.output_dir / f'{stem}.jsonl'
        records: dict[str, dict] = {}

        self.log(
            'CATEGORY_START',
            category=cat_name,
            max_pages=max_pages,
            output_csv=str(csv_path),
        )

        for page_num in range(1, max_pages + 1):
            if page.is_closed():
                self.log('BROWSER_CLOSED', category=cat_name, page=page_num)
                break

            if page_num == 1:
                target_url = with_page_param(cat_url, 1)
                self.log('PAGE_OPEN', category=cat_name, page=page_num, url=target_url)
                with suppress(Exception):
                    await page.goto(target_url, wait_until='domcontentloaded', timeout=45000)
            else:
                prev_url = page.url
                clicked = False
                with suppress(Exception):
                    clicked = bool(await ui_evaluate(page, CLICK_NEXT_PAGE_JS))
                if clicked:
                    self.log('PAGE_NEXT_CLICKED', category=cat_name, page=page_num)
                    await asyncio.sleep(2.5)
                    if page.url == prev_url and f'page={page_num}' not in page.url:
                        target_url = with_page_param(cat_url, page_num)
                        self.log('PAGE_FALLBACK_GOTO', category=cat_name, page=page_num, url=target_url)
                        with suppress(Exception):
                            await page.goto(target_url, wait_until='domcontentloaded', timeout=45000)
                else:
                    target_url = with_page_param(cat_url, page_num)
                    self.log('PAGE_GOTO', category=cat_name, page=page_num, url=target_url)
                    with suppress(Exception):
                        await page.goto(target_url, wait_until='domcontentloaded', timeout=45000)

            ready = await self.wait_for_listing_ready(page, cat_name, page_num)
            if not ready:
                self.log('PAGE_TIMEOUT', category=cat_name, page=page_num, current_url=page.url)
                break

            await self.scroll_page(page)

            with suppress(Exception):
                ssr_goods = await ui_evaluate(page, EXTRACT_SSR_GOODS_JS)
                if ssr_goods:
                    extract_goods_from_json_obj(ssr_goods, self.api_goods_meta)

            raw_links = await ui_evaluate(page, EXTRACT_LINKS_JS) or []

            added_on_page = 0
            now = utc_now()
            for item in raw_links:
                gid, canonical_url = clean_product_url(item.get('href', ''), page.url)
                if not gid or not canonical_url:
                    continue
                api_meta = self.api_goods_meta.get(gid, {})
                merged_fields = {
                    'title': api_meta.get('title') or item.get('title', ''),
                    'price': api_meta.get('price') or item.get('price', ''),
                    'original_price': api_meta.get('original_price') or item.get('original_price', ''),
                    'rating': api_meta.get('rating') or item.get('rating', ''),
                    'review_count': api_meta.get('review_count') or item.get('review_count', ''),
                    'image': api_meta.get('image') or item.get('image', ''),
                }
                if gid not in records:
                    records[gid] = {
                        'goods_id': gid,
                        **merged_fields,
                        'url': canonical_url,
                        'page': page_num,
                        'category_name': cat_name,
                        'source_url': cat_url,
                        'collected_at': now,
                    }
                    added_on_page += 1
                else:
                    for field, val in merged_fields.items():
                        if val and not records[gid].get(field):
                            records[gid][field] = val

            save_outputs(records, jsonl_path, csv_path)
            self.log(
                'PAGE_COLLECTED',
                category=cat_name,
                page=page_num,
                found_on_page=len(raw_links),
                newly_added=added_on_page,
                total_unique_links=len(records),
                with_price=sum(1 for r in records.values() if r.get('price')),
                with_rating=sum(1 for r in records.values() if r.get('rating')),
                with_image=sum(1 for r in records.values() if r.get('image')),
            )

            if added_on_page == 0 and page_num > 1:
                self.log('NO_NEW_LINKS_STOPPING', category=cat_name, page=page_num)
                break

            if page_num < max_pages and self.plan['delay'] > 0:
                await asyncio.sleep(self.plan['delay'])

        save_outputs(records, jsonl_path, csv_path)
        return {
            'category': cat_name,
            'total_products': len(records),
            'csv': str(csv_path),
            'jsonl': str(jsonl_path),
        }

    async def run(self) -> None:
        profile_dir = self.profile_root / f'profile_{self.plan["profile"]:02}' / 'firefox'
        self.log(
            'BATCH_CRAWL_START',
            config=str(self.plan['config_path']),
            profile=self.plan['profile'],
            categories=[c['name'] for c in self.plan['categories']],
            output_dir=str(self.output_dir),
        )
        summaries: list[dict] = []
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
                        if not any(k in url_low for k in ('product', 'goods', 'list', 'search', 'category', 'bff')):
                            return
                        body = await response.body()
                        if len(body) > 4_000_000:
                            return
                        data = json.loads(body)
                        extract_goods_from_json_obj(data, self.api_goods_meta)

                def on_response(response) -> None:
                    task = asyncio.create_task(inspect_response(response))
                    pending_tasks.add(task)
                    task.add_done_callback(pending_tasks.discard)

                page.on('response', on_response)

                for category in self.plan['categories']:
                    if page.is_closed():
                        break
                    summary = await self.collect_category(page, category)
                    summaries.append(summary)
            finally:
                if pending_tasks:
                    with suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(asyncio.gather(*pending_tasks, return_exceptions=True), timeout=2)
                if context is not None:
                    with suppress(Exception):
                        await context.close()

        self.log('BATCH_CRAWL_DONE', results=summaries)
        print('\n=== KET QUA CAO DU LIEU ===', flush=True)
        for item in summaries:
            print(f"- {item['category']}: {item['total_products']} san pham -> {item['csv']}", flush=True)


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8')

    parser = argparse.ArgumentParser(description='Collect SHEIN product links, price, rating, and image from config/crawl_config.json')
    parser.add_argument('--config', default=str(DEFAULT_CONFIG_PATH), help='Path to crawl_config.json')
    parser.add_argument('--url', default=None, help='Optional single category URL override')
    parser.add_argument('--name', default=None, help='Optional output name prefix when using --url')
    parser.add_argument('--profile', type=int, default=None, help='Override profile number from config')
    parser.add_argument('--max-pages', type=int, default=None, help='Override max_pages from config')
    parser.add_argument('--output', default=None, help='Override output directory from config')
    parser.add_argument('--proxy-config', default=str(BUNDLE_DIR / 'private/proxies.json'), help='Path to proxies.json')
    parser.add_argument('--profile-root', default=str(BUNDLE_DIR / 'profiles'), help='Directory for persistent Camoucat profiles')
    parser.add_argument('--timeout', type=int, default=None, help='Override timeout seconds per page')
    parser.add_argument('--delay', type=float, default=None, help='Override delay seconds between pages')
    parser.add_argument('--scroll-steps', type=int, default=None, help='Override scroll steps per page')
    args = parser.parse_args()

    asyncio.run(CategoryLinkCollector(args).run())


if __name__ == '__main__':
    main()
