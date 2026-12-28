r"""
Ingestor kết nối đầu ra của `C:\SHEIN_Camoucat_Lite` (`runs/crawl_by_ids/ids_*.csv` hoặc `runs/crawl_output/products.csv`)
vào hệ thống KBT-TrendPulse:
  1. Đọc tất cả dòng `status == OK` (lấy `goods_id`, `title`, `price`, `rating`, `review_count`,
     `availability`, `category`, `sizes`, `colors`, `main_image`, `images`, `crawled_at`).
  2. Tải ảnh thật `main_image` (900px webp/jpg) về `C:\dataproduct\data\product_images\<goods_id>.jpg`
     (tự convert sang JPEG chuẩn nếu là WebP), cập nhật `manifest.csv` (`sha256`) và
     `Agent/cache/visual_embeddings.parquet`.
  3. Hợp nhất metadata vào `Agent/cache/crawlora_kbt_catalog.json` (chung schema `by_id` mà
     `dossier_builder.py` đang đọc: `usd_price`, `comment_avg`, `comment_count`, `sold_out`, `category_name`, `sizes`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import io
import json
import sys
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

ROOT = Path(r"C:\dataproduct")
AGENT_DIR = ROOT / "Agent"
CAMOUCAT_ROOT = Path(r"C:\SHEIN_Camoucat_Lite")
PRODUCT_IMAGES_DIR = ROOT / "data" / "product_images"
MANIFEST_CSV = PRODUCT_IMAGES_DIR / "manifest.csv"
CATALOG_JSON = AGENT_DIR / "cache" / "crawlora_kbt_catalog.json"

if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

from visual_feature_extractor import build_visual_feature_table, compute_file_sha256


def _to_float(val: Any) -> Optional[float]:
    if val in (None, "", "None", "nan"):
        return None
    try:
        return round(float(str(val).replace("$", "").replace(",", "").strip()), 2)
    except Exception:
        return None


def _to_int(val: Any) -> Optional[int]:
    if val in (None, "", "None", "nan"):
        return None
    try:
        return int(float(str(val).replace("+", "").replace(",", "").strip()))
    except Exception:
        return None


def _download_and_save_jpg(goods_id: str, url: str, timeout_sec: int = 15) -> Tuple[str, Optional[Path], str]:
    PRODUCT_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    dst = PRODUCT_IMAGES_DIR / f"{goods_id}.jpg"
    if dst.exists() and dst.stat().st_size > 500:
        return goods_id, dst, "cached"
    if not url:
        return goods_id, None, "no_url"
    try:
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126.0.0.0 Safari/537.36",
                "Referer": "https://us.shein.com/",
            },
        )
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw = resp.read()
        if len(raw) < 500:
            return goods_id, None, "too_small"
        with Image.open(io.BytesIO(raw)) as im:
            im.convert("RGB").save(dst, format="JPEG", quality=90)
        return goods_id, dst, "downloaded"
    except Exception:
        return goods_id, None, "failed"


def find_latest_camoucat_csv() -> Optional[Path]:
    by_ids = CAMOUCAT_ROOT / "runs" / "crawl_by_ids"
    if by_ids.exists():
        cands = sorted(by_ids.glob("ids_*.csv"))
        if cands:
            return cands[-1]
    out_p = CAMOUCAT_ROOT / "runs" / "crawl_output" / "products.csv"
    return out_p if out_p.exists() else None


def ingest_camoucat_csv(csv_path: Optional[Path] = None, download_images: bool = True) -> Dict[str, Any]:
    src = csv_path or find_latest_camoucat_csv()
    if src is None or not src.exists():
        raise FileNotFoundError(f"Không tìm thấy CSV đầu ra của SHEIN_Camoucat_Lite ({src})")

    # Load existing unified catalog
    existing_payload: Dict[str, Any] = {"by_id": {}}
    if CATALOG_JSON.exists():
        try:
            existing_payload = json.loads(CATALOG_JSON.read_text(encoding="utf-8"))
        except Exception:
            existing_payload = {"by_id": {}}
    by_id: Dict[str, Dict[str, Any]] = dict(existing_payload.get("by_id") or {})

    ok_rows: List[Dict[str, str]] = []
    total_rows = 0
    with src.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            total_rows += 1
            if str(row.get("status") or "").strip().upper() == "OK" and str(row.get("goods_id") or "").strip():
                ok_rows.append(row)

    img_tasks: List[Tuple[str, str]] = []
    updated_ids: List[str] = []
    for r in ok_rows:
        gid = str(r["goods_id"]).strip()
        avail = str(r.get("availability") or "").strip().lower()
        sold_out = True if "outofstock" in avail else (False if "instock" in avail else None)
        imgs_list = [x.strip() for x in str(r.get("images") or "").split("|") if x.strip()]
        main_img = str(r.get("main_image") or (imgs_list[0] if imgs_list else "")).strip()

        by_id[gid] = {
            "goods_id": gid,
            "status": "found",
            "source": "shein_camoucat_lite",
            "fetched_at": str(r.get("crawled_at") or datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
            "country": "US",
            "sku": r.get("sku") or None,
            "goods_name": r.get("title") or None,
            "brand": r.get("brand") or None,
            "category_name": r.get("category") or None,
            "usd_price": _to_float(r.get("price")),
            "original_price_usd": _to_float(r.get("original_price")),
            "comment_avg": _to_float(r.get("rating")),
            "comment_count": _to_int(r.get("review_count")),
            "availability": r.get("availability") or None,
            "sold_out": sold_out,
            "sizes": [s.strip() for s in str(r.get("sizes") or "").split("|") if s.strip()],
            "colors": [c.strip() for c in str(r.get("colors") or "").split("|") if c.strip()],
            "goods_img": main_img or None,
            "detail_images_count": len(imgs_list),
            "url": r.get("url") or None,
        }
        updated_ids.append(gid)
        if main_img:
            img_tasks.append((gid, main_img))

    img_stats = {"downloaded": 0, "cached": 0, "failed": 0}
    if download_images and img_tasks:
        existing_manifest: Dict[str, Dict[str, str]] = {}
        if MANIFEST_CSV.exists():
            with MANIFEST_CSV.open("r", encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    if row.get("ma_shein"):
                        existing_manifest[row["ma_shein"]] = row

        now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        url_by_id = dict(img_tasks)
        refreshed_ids: List[str] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
            for gid, dst, st in ex.map(lambda t: _download_and_save_jpg(t[0], t[1]), img_tasks):
                if st in ("downloaded", "cached") and dst is not None:
                    img_stats[st] += 1
                    refreshed_ids.append(gid)
                    existing_manifest[gid] = {
                        "ma_shein": gid,
                        "file_name": dst.name,
                        "sha256": compute_file_sha256(dst),
                        "source": "shein_camoucat_lite",
                        "fetched_at": now_iso,
                        "image_url": url_by_id.get(gid, ""),
                    }
                else:
                    img_stats["failed"] += 1

        with MANIFEST_CSV.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=["ma_shein", "file_name", "sha256", "source", "fetched_at", "image_url"]
            )
            writer.writeheader()
            for k in sorted(existing_manifest.keys()):
                writer.writerow(existing_manifest[k])

        if refreshed_ids:
            build_visual_feature_table(refreshed_ids, use_clip=False, persist_cache=True)

    CATALOG_JSON.parent.mkdir(parents=True, exist_ok=True)
    out_payload = {
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source": "unified_crawlora_and_camoucat",
        "last_camoucat_csv": str(src),
        "total_found": len(by_id),
        "by_id": by_id,
    }
    CATALOG_JSON.write_text(json.dumps(out_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "source_csv": str(src),
        "total_rows_in_csv": total_rows,
        "ok_rows_ingested": len(ok_rows),
        "catalog_total_found": len(by_id),
        "images": img_stats,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Ingest SHEIN_Camoucat_Lite CSV output into KBT-TrendPulse")
    ap.add_argument("--input", default=None, help="Đường dẫn tới file CSV của SHEIN_Camoucat_Lite")
    ap.add_argument("--no-images", action="store_true")
    args = ap.parse_args()
    rep = ingest_camoucat_csv(Path(args.input) if args.input else None, download_images=not args.no_images)
    print(f"[CamoucatIngestor] {json.dumps(rep, ensure_ascii=False)}")
