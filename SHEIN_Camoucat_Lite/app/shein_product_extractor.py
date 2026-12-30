"""Product data loader, DOM/JSON-LD extractor, and JSONL/CSV checkpoint writer."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from urllib.parse import urlparse


CSV_COLUMNS = [
    'goods_id',
    'status',
    'title',
    'price',
    'currency',
    'original_price',
    'brand',
    'sku',
    'rating',
    'review_count',
    'availability',
    'category',
    'colors',
    'sizes',
    'main_image',
    'images',
    'description',
    'url',
    'final_url',
    'group',
    'keyword',
    'profile',
    'crawled_at',
    'error',
]

GOODS_ID_RE = re.compile(r'-p-(\d+)\.html', re.IGNORECASE)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def extract_goods_id(url: str, fallback: str = '') -> str:
    if fallback:
        return str(fallback).strip()
    match = GOODS_ID_RE.search(urlparse(url).path or '')
    return match.group(1) if match else ''


def product_data_quality_warnings(goods_id: str, record: dict) -> list[str]:
    """Return non-blocking quality warnings for a successfully extracted product."""
    warnings: list[str] = []
    price = str(record.get('price') or '').strip()
    if not price:
        warnings.append('MISSING_PRICE')
    elif not re.search(r'\d+(?:[.,]\d+)?', price):
        warnings.append('INVALID_PRICE')

    image = str(record.get('main_image') or '').strip()
    if not image:
        warnings.append('MISSING_MAIN_IMAGE')
    elif urlparse(image).scheme not in ('http', 'https'):
        warnings.append('INVALID_MAIN_IMAGE_URL')

    gallery = record.get('images')
    if not isinstance(gallery, list) or not gallery:
        warnings.append('MISSING_GALLERY')

    final_url = str(record.get('final_url') or '').strip()
    final_goods_id = extract_goods_id(final_url)
    if final_goods_id and final_goods_id != str(goods_id).strip():
        warnings.append('PRODUCT_ID_MISMATCH')
    return warnings


def load_input_items(source_path: str | Path) -> list[dict]:
    """Load product URLs from either a JSON file (e.g. config/selection.json) or a CSV file."""
    path = Path(source_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f'Input file not found: {path}')

    raw_items: list[dict] = []
    if path.suffix.lower() == '.json':
        data = json.loads(path.read_text(encoding='utf-8-sig'))
        if isinstance(data, list):
            raw_items = data
        elif isinstance(data, dict):
            # Prefer `products` (richer metadata like group/keyword), fall back to `profile_plan`.
            raw_items = data.get('products') or data.get('profile_plan') or []
    elif path.suffix.lower() == '.csv':
        with path.open('r', encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            raw_items = list(reader)
    else:
        raise ValueError(f'Unsupported input format: {path.suffix} (use .csv or .json)')

    seen: set[str] = set()
    items: list[dict] = []
    for row in raw_items:
        url = (row.get('url') or row.get('product_url') or row.get('link') or '').strip()
        if not url:
            continue
        goods_id = extract_goods_id(url, str(row.get('goods_id') or row.get('product_id') or '').strip())
        dedup_key = goods_id or url
        if dedup_key in seen:
            continue
        seen.add(dedup_key)
        items.append({
            'goods_id': goods_id,
            'url': url,
            'group': str(row.get('group') or '').strip(),
            'keyword': str(row.get('keyword') or '').strip(),
            'title_hint': str(row.get('title') or '').strip(),
        })
    return items


def load_completed_keys(jsonl_path: Path) -> set[str]:
    """Return goods_id/url keys already successfully crawled in products.jsonl."""
    completed: set[str] = set()
    if not jsonl_path.is_file():
        return completed
    with jsonl_path.open('r', encoding='utf-8') as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get('status') == 'OK':
                key = str(row.get('goods_id') or row.get('url') or '').strip()
                if key:
                    completed.add(key)
    return completed


def append_jsonl(jsonl_path: Path, record: dict) -> None:
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + '\n')


def export_csv_from_jsonl(jsonl_path: Path, csv_path: Path) -> int:
    """Rebuild UTF-8-SIG CSV from products.jsonl, keeping the latest record per goods_id/url."""
    latest: dict[str, dict] = {}
    if jsonl_path.is_file():
        with jsonl_path.open('r', encoding='utf-8') as stream:
            for line in stream:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                key = str(row.get('goods_id') or row.get('url') or '')
                if not key:
                    continue
                # Do not overwrite an OK record with a later failed record.
                if key in latest and latest[key].get('status') == 'OK' and row.get('status') != 'OK':
                    continue
                latest[key] = row

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = csv_path.with_suffix('.csv.tmp')
    with tmp_path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_COLUMNS, extrasaction='ignore')
        writer.writeheader()
        for row in latest.values():
            flat = dict(row)
            for list_field in ('colors', 'sizes', 'images'):
                value = flat.get(list_field)
                if isinstance(value, list):
                    flat[list_field] = ' | '.join(str(v) for v in value if v)
            writer.writerow(flat)
    tmp_path.replace(csv_path)
    return len(latest)


EXTRACT_JS = r'''() => {
  const clean = (v) => (v == null ? '' : String(v)).replace(/\s+/g, ' ').trim();
  const uniq = (arr) => [...new Set(arr.map(clean).filter(Boolean))];

  // 1. Parse JSON-LD Product / ProductGroup blocks
  let ldProduct = null;
  for (const script of document.querySelectorAll('script[type="application/ld+json"]')) {
    try {
      const parsed = JSON.parse(script.textContent || '');
      const nodes = Array.isArray(parsed) ? parsed : (parsed && Array.isArray(parsed['@graph']) ? parsed['@graph'] : [parsed]);
      for (const node of nodes) {
        if (!node || typeof node !== 'object') continue;
        const t = Array.isArray(node['@type']) ? node['@type'].join(',') : String(node['@type'] || '');
        if (/Product(?:Group)?/i.test(t)) {
          ldProduct = node;
          break;
        }
      }
      if (ldProduct) break;
    } catch (_) {}
  }

  let offer = null;
  if (ldProduct) {
    if (Array.isArray(ldProduct.offers)) offer = ldProduct.offers[0] || null;
    else if (ldProduct.offers && typeof ldProduct.offers === 'object') offer = ldProduct.offers;
    else if (Array.isArray(ldProduct.hasVariant) && ldProduct.hasVariant[0]?.offers) {
      const vOffer = ldProduct.hasVariant[0].offers;
      offer = Array.isArray(vOffer) ? vOffer[0] : vOffer;
    }
  }

  // 2. DOM fallbacks
  const domTitle = clean(
    document.querySelector('h1.product-intro__head-name, h1[class*="head-name"], h1')?.textContent
  );
  const domPrice = clean(
    document.querySelector('#productMainPriceId, [class*="product-intro__head-mainprice"]')?.textContent
  );
  const domOriginalPrice = clean(
    document.querySelector('[class*="head-mainprice"] del, .product-intro__head-price del, del[class*="retail"]')?.textContent
  );
  const domSku = clean(
    document.querySelector('.product-intro__head-sku, [class*="head-sku"]')?.textContent
  ).replace(/^SKU:\s*/i, '');

  const breadcrumbs = uniq(
    [...document.querySelectorAll('.bread-crumb__item a, nav[aria-label*="breadcrumb" i] a, [class*="breadcrumb"] a')]
      .map(el => el.textContent)
  );

  const colors = uniq(
    [...document.querySelectorAll('.product-intro__color-radio, [class*="color-radio"], [class*="color-block"]')]
      .map(el => el.getAttribute('aria-label') || el.getAttribute('title') || el.textContent)
  );

  const sizes = uniq(
    [...document.querySelectorAll('.product-intro__size-radio, [class*="size-radio"]')]
      .map(el => el.getAttribute('aria-label') || el.getAttribute('title') || el.textContent)
  );

  let ldImages = [];
  if (ldProduct && ldProduct.image) {
    ldImages = Array.isArray(ldProduct.image) ? ldProduct.image : [ldProduct.image];
    ldImages = ldImages.map(img => (typeof img === 'string' ? img : img?.url || '')).filter(Boolean);
  }
  const domImages = [...document.querySelectorAll('.product-intro__thumbs-item img, .crop-image-container img, [class*="main-img"] img')]
    .map(img => img.getAttribute('data-src') || img.getAttribute('src') || '')
    .filter(src => /^https?:|^\/\//.test(src))
    .map(src => (src.startsWith('//') ? 'https:' + src : src));

  const images = uniq([...ldImages, ...domImages]).slice(0, 20);
  const ratingObj = ldProduct?.aggregateRating || {};

  return {
    title: clean(ldProduct?.name) || domTitle || clean(document.title),
    price: clean(offer?.price ?? offer?.lowPrice) || domPrice,
    currency: clean(offer?.priceCurrency) || (/US\$|^\$/.test(domPrice) ? 'USD' : 'UNKNOWN'),
    original_price: domOriginalPrice,
    brand: clean(typeof ldProduct?.brand === 'string' ? ldProduct.brand : ldProduct?.brand?.name),
    sku: clean(ldProduct?.sku) || domSku,
    rating: clean(ratingObj.ratingValue),
    review_count: clean(ratingObj.reviewCount ?? ratingObj.ratingCount),
    availability: clean(offer?.availability).replace(/^https?:\/\/schema\.org\//i, ''),
    category: breadcrumbs.join(' > ') || clean(ldProduct?.category),
    colors,
    sizes,
    main_image: images[0] || '',
    images,
    description: clean(ldProduct?.description),
    final_url: location.href,
  };
}'''


PRODUCT_READY_JS = r'''() => {
  const p = document.querySelector('#productMainPriceId');
  const hasPrice = !!p && !!p.getClientRects().length;
  const hasLd = [...document.querySelectorAll('script[type="application/ld+json"]')]
    .some(e => /"@type"\s*:\s*"Product(?:Group)?"/.test(e.textContent || ''));
  return hasPrice || hasLd;
}'''
