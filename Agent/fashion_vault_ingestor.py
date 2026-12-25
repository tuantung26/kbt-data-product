"""
Fashion-Vault Ingestor (`data_crawl/` -> KBT-TrendPulse v3.0):
  1. Đọc file chuẩn hóa mới nhất `C:\dataproduct\data_crawl\normalized\products_*.json`
     (400 dòng -> ~354 mã SHEIN US duy nhất, có `sold_7d`, `sold_30d`, `price_usd`, `image`, `rating`).
  2. Trích danh mục & thuộc tính bằng CHÍNH bộ Regex của V2 (`detect_category` / `MULTI`, 0 đồng, đồng nhất schema).
  3. Tính gia tốc bán 7 ngày vs 30 ngày (`accel_7d_vs_30d`) và lọc Safe Mask (`price_usd >= $15`, loại non-apparel)
     -> lưu `Agent/cache/fashion_vault_hot_shein.json` làm nguồn tín hiệu thị trường nóng US (`Hot SHEIN US Velocity`).
  4. Tải ảnh thật từ URL `image` (incremental, đa luồng, bỏ qua ảnh đã tải):
     - Toàn bộ ảnh Hot SHEIN US -> `C:\dataproduct\data\hot_shein_images\<code>.jpg`
     - Các mã trùng với tập 983 mẫu KBT -> copy vào `C:\dataproduct\data\product_images\<code>.jpg`
       và cập nhật `C:\dataproduct\data\product_images\manifest.csv`.
"""

from __future__ import annotations

import concurrent.futures
import csv
import json
import math
import re
import shutil
import sys
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT = Path(r"C:\dataproduct")
AGENT_DIR = ROOT / "Agent"
DATA_CRAWL_DIR = ROOT / "data_crawl"
NORM_DIR = DATA_CRAWL_DIR / "normalized"
HOT_IMAGES_DIR = ROOT / "data" / "hot_shein_images"
PRODUCT_IMAGES_DIR = ROOT / "data" / "product_images"
MANIFEST_CSV = PRODUCT_IMAGES_DIR / "manifest.csv"
CACHE_DIR = AGENT_DIR / "cache"
FV_CACHE_JSON = CACHE_DIR / "fashion_vault_hot_shein.json"

if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

from visual_feature_extractor import build_visual_feature_table, compute_file_sha256

NON_APPAREL_PAT = re.compile(
    r"\b(sticker|balloon|banner|wrapping|gift bag|keychain|phone case|wig\b|mask\b|candle|mug|pillow|curtain|rug\b|nail|earring|necklace|bracelet|ring\b|sunglasses|handbag|backpack)\b",
    re.IGNORECASE,
)


def _load_kbt_design_ids() -> Set[str]:
    eng_path = ROOT / "prototype_results" / "engine_data.js"
    if not eng_path.exists():
        return set()
    try:
        txt = eng_path.read_text(encoding="utf-8")
        payload = json.loads(txt.split("=", 1)[1].strip().rstrip(";"))
        return {str(r.get("id") or "").strip() for r in (payload.get("coldstart") or []) if r.get("id")}
    except Exception:
        return set()


def _parse_crawled_date(crawled_at: str) -> str:
    s = str(crawled_at or "").strip()
    if len(s) >= 8 and s[:8].isdigit():
        return f"{s[:4]}-{s[4:6]}-{s[6:8]}"
    return datetime.now().strftime("%Y-%m-%d")


def find_latest_normalized_crawl() -> Optional[Path]:
    if not NORM_DIR.exists():
        return None
    files = sorted(NORM_DIR.glob("products_*.json"))
    return files[-1] if files else None


def ingest_fashion_vault_products(
    crawl_path: Optional[Path] = None,
    download_images: bool = True,
    max_workers: int = 12,
    timeout_sec: int = 12,
) -> Dict[str, Any]:
    from live_infer_engine import MULTI, detect_category

    src = crawl_path or find_latest_normalized_crawl()
    if src is None or not src.exists():
        raise FileNotFoundError(f"Không tìm thấy file products_*.json trong {NORM_DIR}")

    raw = json.loads(src.read_text(encoding="utf-8-sig"))
    rows = raw.get("products") or []
    crawled_at = str(raw.get("crawled_at") or "")
    as_of = _parse_crawled_date(crawled_at)

    # Deduplicate by SHEIN code (keep highest sold_7d if duplicated across keywords)
    by_code: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        d = r.get("data") or {}
        code = str(d.get("code") or "").strip()
        if not code:
            continue
        kw = str(r.get("keyword") or "").strip()
        s7 = int(d.get("sold_7d") or 0)
        s30 = int(d.get("sold_30d") or 0)
        prev = by_code.get(code)
        if prev is None or s7 > prev["sold_7d"]:
            title = str(d.get("title") or "").strip()
            low = title.lower()
            cat = detect_category(title)
            attrs: List[str] = []
            for grp, mp in MULTI.items():
                for lab, pat in mp.items():
                    if re.search(pat, low):
                        attrs.append(f"{grp}::{lab}")
            price = float(d.get("price_usd") or 0.0)
            accel = round((s7 / max(1.0, s30 / 4.28)) - 1.0, 4) if s30 > 0 else 0.0
            is_safe = bool(price >= 15.0 and cat != "Trang trí / quà" and not NON_APPAREL_PAT.search(title))
            by_code[code] = {
                "code": code,
                "title": title,
                "category": cat,
                "price_usd": round(price, 2),
                "sold_7d": s7,
                "sold_30d": s30,
                "accel_7d_vs_30d": accel,
                "rating": float(d["rating"]) if d.get("rating") is not None else None,
                "image_url": str(d.get("image") or "").strip(),
                "product_url": str(d.get("url") or "").strip(),
                "matched_keywords": [kw] if kw else [],
                "attributes": attrs,
                "is_safe_anchor": is_safe,
            }
        else:
            if kw and kw not in prev["matched_keywords"]:
                prev["matched_keywords"].append(kw)

    all_items = sorted(by_code.values(), key=lambda x: (-x["sold_7d"], -x["sold_30d"]))
    safe_items = [x for x in all_items if x["is_safe_anchor"]]
    kbt_ids = _load_kbt_design_ids()
    overlap_codes = sorted(set(by_code.keys()) & kbt_ids)

    img_stats = {
        "requested": 0,
        "downloaded_new": 0,
        "already_cached": 0,
        "failed": 0,
        "kbt_overlap_copied": 0,
    }

    if download_images:
        HOT_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
        PRODUCT_IMAGES_DIR.mkdir(parents=True, exist_ok=True)

        def _fetch_one(item: Dict[str, Any]) -> Tuple[str, str, Optional[Path]]:
            code = item["code"]
            url = item.get("image_url") or ""
            dst = HOT_IMAGES_DIR / f"{code}.jpg"
            if dst.exists() and dst.stat().st_size > 500:
                return code, "cached", dst
            if not url:
                return code, "failed", None
            try:
                req = urllib.request.Request(
                    url,
                    headers={
                        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126.0.0.0 Safari/537.36",
                        "Referer": "https://us.shein.com/",
                    },
                )
                with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                    blob = resp.read()
                if len(blob) < 500:
                    return code, "failed", None
                dst.write_bytes(blob)
                return code, "downloaded", dst
            except Exception:
                return code, "failed", None

        img_stats["requested"] = len(all_items)
        fetched_paths: Dict[str, Path] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
            for code, status, path_obj in ex.map(_fetch_one, all_items):
                if status == "downloaded":
                    img_stats["downloaded_new"] += 1
                    if path_obj:
                        fetched_paths[code] = path_obj
                elif status == "cached":
                    img_stats["already_cached"] += 1
                    if path_obj:
                        fetched_paths[code] = path_obj
                else:
                    img_stats["failed"] += 1

        # Copy overlapping KBT design images into data/product_images/ and update manifest.csv
        existing_manifest: Dict[str, Dict[str, str]] = {}
        if MANIFEST_CSV.exists():
            with MANIFEST_CSV.open("r", encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    if row.get("ma_shein"):
                        existing_manifest[row["ma_shein"]] = row

        now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        for code in overlap_codes:
            src_img = fetched_paths.get(code)
            if src_img and src_img.exists():
                dst_kbt = PRODUCT_IMAGES_DIR / f"{code}.jpg"
                if not dst_kbt.exists() or dst_kbt.stat().st_size == 0:
                    shutil.copy2(src_img, dst_kbt)
                img_stats["kbt_overlap_copied"] += 1
                existing_manifest[code] = {
                    "ma_shein": code,
                    "file_name": dst_kbt.name,
                    "sha256": compute_file_sha256(dst_kbt),
                    "source": "fashion_vault_shein_us",
                    "fetched_at": now_iso,
                    "image_url": by_code[code].get("image_url") or "",
                }

        with MANIFEST_CSV.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=["ma_shein", "file_name", "sha256", "source", "fetched_at", "image_url"]
            )
            writer.writeheader()
            for code in sorted(existing_manifest.keys()):
                writer.writerow(existing_manifest[code])

        # Refresh visual_embeddings.parquet for all KBT product_images
        if overlap_codes:
            build_visual_feature_table(overlap_codes, use_clip=False, persist_cache=True)

    payload = {
        "available": True,
        "source": str(raw.get("source") or "fashion-vault.search_shein_us"),
        "source_file": src.name,
        "crawled_at": crawled_at,
        "as_of": as_of,
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "keyword_count": int(raw.get("keyword_count") or len(raw.get("keywords") or [])),
        "total_unique_products": len(all_items),
        "safe_products_count": len(safe_items),
        "coverage": round(min(1.0, len(safe_items) / 50.0), 3),
        "kbt_overlap_codes": overlap_codes,
        "image_download_stats": img_stats,
        "safe_shein_products": safe_items,
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    FV_CACHE_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def load_fashion_vault_cache() -> Optional[Dict[str, Any]]:
    if FV_CACHE_JSON.exists():
        try:
            return json.loads(FV_CACHE_JSON.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


if __name__ == "__main__":
    rep = ingest_fashion_vault_products(download_images=True)
    st = rep["image_download_stats"]
    print(
        f"[FashionVaultIngestor] source={rep['source_file']} | unique={rep['total_unique_products']} | "
        f"safe(>=$15)={rep['safe_products_count']} | kbt_overlap={len(rep['kbt_overlap_codes'])} | "
        f"images: new={st['downloaded_new']}, cached={st['already_cached']}, failed={st['failed']}, "
        f"copied_to_product_images={st['kbt_overlap_copied']}"
    )
