r"""
Crawlora SHEIN US Backfill & Image Fetcher (`Agent/crawlora_backfill.py`).

Lấp khoảng trống dữ liệu cho tập 983 mẫu KBT (và danh sách mã tùy chọn) bằng API Crawlora:
  - Truyền trực tiếp `goods_id` vào `POST /api/v1/shein/products/search?keyword=<id>&country=US`
  - Lấy: `goods_img`, `detail_images`, `usd_price`, `comment_avg`, `comment_count`,
    `sold_out`, `on_sale`, `category_name`, `store_code`, `brand_code`.
  - Tải ảnh đại diện vào `C:\dataproduct\data\product_images\<goods_id>.jpg`,
    cập nhật `manifest.csv` (có `sha256`) và `Agent/cache/visual_embeddings.parquet`.
  - Checkpoint & Resume theo từng mã (`Agent/cache/crawlora_kbt_catalog.jsonl` + `.json`),
    tự dừng gọn và lưu tiến độ ngay khi gặp `HTTP 429` (SHEIN rate limit).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import requests

ROOT = Path(r"C:\dataproduct")
AGENT_DIR = ROOT / "Agent"
CACHE_DIR = AGENT_DIR / "cache"
CHECKPOINT_JSONL = CACHE_DIR / "crawlora_kbt_catalog.jsonl"
CATALOG_JSON = CACHE_DIR / "crawlora_kbt_catalog.json"
PRODUCT_IMAGES_DIR = ROOT / "data" / "product_images"
MANIFEST_CSV = PRODUCT_IMAGES_DIR / "manifest.csv"

if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

from visual_feature_extractor import build_visual_feature_table, compute_file_sha256


def load_shein_env(env_path: Path = ROOT / ".env") -> Dict[str, str]:
    """Đọc .env chịu được khoảng trắng thừa quanh dấu '=' và tự tách base URL."""
    out: Dict[str, str] = {}
    if not env_path.exists():
        return out
    for line in env_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    if out.get("SHEIN_URL"):
        out["SHEIN_BASE_URL"] = out["SHEIN_URL"].split("?", 1)[0].strip()
    return out


def parse_usd_price(raw: Any) -> Optional[float]:
    if raw is None:
        return None
    m = re.search(r"(\d+(?:\.\d+)?)", str(raw).replace(",", ""))
    return round(float(m.group(1)), 2) if m else None


def load_checkpoint_map(jsonl_path: Path = CHECKPOINT_JSONL) -> Dict[str, Dict[str, Any]]:
    records: Dict[str, Dict[str, Any]] = {}
    if not jsonl_path.exists():
        return records
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            gid = str(obj.get("goods_id") or "").strip()
            if gid:
                records[gid] = obj
        except Exception:
            continue
    return records


def rebuild_catalog_index(records: Dict[str, Dict[str, Any]], out_path: Path = CATALOG_JSON) -> Dict[str, Any]:
    found_map = {k: v for k, v in records.items() if v.get("status") == "found"}
    payload = {
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source": "crawlora_shein_products_search",
        "total_attempted": len(records),
        "total_found": len(found_map),
        "total_not_found": sum(1 for v in records.values() if v.get("status") == "not_found"),
        "by_id": found_map,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def load_crawlora_catalog(catalog_path: Path = CATALOG_JSON) -> Dict[str, Dict[str, Any]]:
    """Helper nhẹ cho dossier_builder.py & live_infer_engine.py."""
    if not catalog_path.exists():
        return {}
    try:
        data = json.loads(catalog_path.read_text(encoding="utf-8"))
        return data.get("by_id") or {}
    except Exception:
        return {}


def _download_product_image(goods_id: str, url: str, timeout_sec: int = 15) -> Optional[Path]:
    if not url:
        return None
    PRODUCT_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    dst = PRODUCT_IMAGES_DIR / f"{goods_id}.jpg"
    if dst.exists() and dst.stat().st_size > 500:
        return dst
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
            return None
        dst.write_bytes(blob)
        return dst
    except Exception:
        return None


def _upsert_manifest(goods_id: str, img_path: Path, image_url: str) -> None:
    existing: Dict[str, Dict[str, str]] = {}
    if MANIFEST_CSV.exists():
        with MANIFEST_CSV.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if row.get("ma_shein"):
                    existing[row["ma_shein"]] = row
    existing[goods_id] = {
        "ma_shein": goods_id,
        "file_name": img_path.name,
        "sha256": compute_file_sha256(img_path),
        "source": "crawlora_shein_us",
        "fetched_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "image_url": image_url,
    }
    PRODUCT_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    with MANIFEST_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["ma_shein", "file_name", "sha256", "source", "fetched_at", "image_url"]
        )
        writer.writeheader()
        for k in sorted(existing.keys()):
            writer.writerow(existing[k])


def load_kbt_priority_ids(mode: str = "test") -> List[str]:
    """Lấy danh sách mã SHEIN từ engine_data.js theo mức độ ưu tiên: test -> train -> all."""
    eng_path = ROOT / "prototype_results" / "engine_data.js"
    if not eng_path.exists():
        return []
    txt = eng_path.read_text(encoding="utf-8")
    payload = json.loads(txt.split("=", 1)[1].strip().rstrip(";"))
    rows = payload.get("coldstart") or []

    test_rows = [r for r in rows if bool(r.get("is_test"))]
    train_rows = [r for r in rows if not bool(r.get("is_test"))]
    # Ưu tiên xếp theo điểm V2 giảm dần để lấp ảnh cho nhóm ứng viên quan trọng trước
    test_rows.sort(key=lambda r: -float(r.get("lgb_score") or 0.0))
    train_rows.sort(key=lambda r: (-int(r.get("y_net_winner") or 0), -float(r.get("lgb_score") or 0.0)))

    if mode == "test":
        chosen = test_rows
    elif mode == "train":
        chosen = train_rows
    else:
        chosen = test_rows + train_rows

    seen: Set[str] = set()
    out: List[str] = []
    for r in chosen:
        gid = str(r.get("id") or "").strip()
        if gid and gid not in seen:
            seen.add(gid)
            out.append(gid)
    return out


def fetch_single_goods_id(
    goods_id: str,
    api_key: str,
    base_url: str,
    country: str = "US",
    timeout_sec: int = 25,
) -> Dict[str, Any]:
    """Gọi Crawlora /products/search với keyword=<goods_id> và lọc exact goods_id match."""
    resp = requests.post(
        base_url,
        params={"keyword": goods_id, "country": country, "page": 1},
        headers={"x-api-key": api_key, "Content-Type": "application/json"},
        json={},
        timeout=timeout_sec,
    )
    if resp.status_code == 429:
        return {"status": "rate_limited", "http_status": 429, "msg": resp.text[:250]}
    resp.raise_for_status()
    j = resp.json()
    if int(j.get("code") or 0) == 429:
        return {"status": "rate_limited", "http_status": 429, "msg": str(j.get("data") or j.get("msg") or "")}
    prods = (j.get("data") or {}).get("products") or []
    exact = [p for p in prods if str(p.get("goods_id") or "").strip() == str(goods_id).strip()]
    if not exact:
        return {
            "goods_id": goods_id,
            "status": "not_found",
            "fetched_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "returned_count": len(prods),
        }
    p = exact[0]
    det_imgs = p.get("detail_images") or []
    return {
        "goods_id": str(p.get("goods_id") or goods_id),
        "status": "found",
        "fetched_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "country": country,
        "spu": p.get("spu"),
        "goods_sn": p.get("goods_sn"),
        "goods_name": p.get("goods_name"),
        "category_id": p.get("category_id"),
        "category_name": p.get("category_name"),
        "brand_code": p.get("brand_code"),
        "store_code": p.get("store_code"),
        "usd_price": parse_usd_price(p.get("usd_price")),
        "sale_price_raw": p.get("sale_price"),
        "retail_price_raw": p.get("retail_price"),
        "comment_avg": float(p["comment_avg"]) if p.get("comment_avg") not in (None, "") else None,
        "comment_count": int(p["comment_count"]) if p.get("comment_count") not in (None, "") else None,
        "on_sale": bool(p.get("on_sale")) if p.get("on_sale") is not None else None,
        "sold_out": bool(p.get("sold_out")) if p.get("sold_out") is not None else None,
        "goods_img": p.get("goods_img"),
        "detail_images_count": len(det_imgs),
    }


def run_backfill(
    target_ids: List[str],
    limit: int = 50,
    delay_sec: float = 8.0,
    country: str = "US",
    download_images: bool = True,
    wait_on_429_sec: int = 300,
    max_429_retries: int = 24,
) -> Dict[str, Any]:
    env = load_shein_env()
    api_key = env.get("SHEIN_API_KEY") or ""
    base_url = env.get("SHEIN_BASE_URL") or "https://api.crawlora.net/api/v1/shein/products/search"
    if not api_key:
        raise RuntimeError("Thiếu SHEIN_API_KEY trong C:\\dataproduct\\.env")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    records = load_checkpoint_map()
    pending = [gid for gid in target_ids if gid not in records][: max(0, int(limit))]

    stats = {
        "total_target_pool": len(target_ids),
        "already_checkpointed": len(target_ids) - len([g for g in target_ids if g not in records]),
        "attempted_this_run": 0,
        "found_this_run": 0,
        "not_found_this_run": 0,
        "images_downloaded": 0,
        "rate_limit_waits": 0,
        "stopped_by_429": False,
        "rate_limit_msg": None,
    }
    downloaded_ids: List[str] = []

    with CHECKPOINT_JSONL.open("a", encoding="utf-8") as ck_f:
        for idx, gid in enumerate(pending):
            retries_429 = 0
            res: Optional[Dict[str, Any]] = None
            while True:
                try:
                    res = fetch_single_goods_id(gid, api_key=api_key, base_url=base_url, country=country)
                except Exception as exc:
                    print(f"  [ERR] {gid}: {exc}", flush=True)
                    res = None
                    break

                if res.get("status") != "rate_limited":
                    break

                stats["rate_limit_msg"] = res.get("msg")
                if wait_on_429_sec <= 0 or retries_429 >= max_429_retries:
                    stats["stopped_by_429"] = True
                    print(f"  [429 STOP] Đạt giới hạn retry tại #{gid} (đã lưu checkpoint).", flush=True)
                    res = None
                    break

                retries_429 += 1
                stats["rate_limit_waits"] += 1
                now_s = datetime.now().strftime("%H:%M:%S")
                print(
                    f"  [429 WAIT #{retries_429}/{max_429_retries} @ {now_s}] "
                    f"SHEIN rate limit tại #{gid} -> tự chờ {wait_on_429_sec}s rồi thử lại...",
                    flush=True,
                )
                rebuild_catalog_index(records)
                time.sleep(wait_on_429_sec)

            if stats["stopped_by_429"]:
                break
            if res is None:
                continue

            stats["attempted_this_run"] += 1
            records[gid] = res
            ck_f.write(json.dumps(res, ensure_ascii=False) + "\n")
            ck_f.flush()

            if res.get("status") == "found":
                stats["found_this_run"] += 1
                img_u = str(res.get("goods_img") or "").strip()
                if download_images and img_u:
                    img_p = _download_product_image(gid, img_u)
                    if img_p is not None:
                        _upsert_manifest(gid, img_p, img_u)
                        downloaded_ids.append(gid)
                        stats["images_downloaded"] += 1
                rebuild_catalog_index(records)
                print(
                    f"  [OK {idx + 1}/{len(pending)}] #{gid} | ${res.get('usd_price')} | "
                    f"rating={res.get('comment_avg')} ({res.get('comment_count')} rev) | sold_out={res.get('sold_out')}",
                    flush=True,
                )
            else:
                stats["not_found_this_run"] += 1
                print(f"  [MISS {idx + 1}/{len(pending)}] #{gid} (không tìm thấy trên SHEIN {country})", flush=True)

            if idx + 1 < len(pending) and delay_sec > 0:
                time.sleep(delay_sec)

    if downloaded_ids:
        build_visual_feature_table(downloaded_ids, use_clip=False, persist_cache=True)

    cat_summary = rebuild_catalog_index(records)
    stats["catalog_total_found"] = cat_summary["total_found"]
    stats["catalog_total_attempted"] = cat_summary["total_attempted"]
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Crawlora SHEIN US Backfill (Checkpoint + Auto-429 Wait + Image Fetcher)")
    ap.add_argument("--mode", choices=["test", "train", "all"], default="test", help="Ưu tiên nhóm mã KBT cần backfill")
    ap.add_argument("--ids", default=None, help="Danh sách goods_id cụ thể, cách nhau bởi dấu phẩy")
    ap.add_argument("--limit", type=int, default=50, help="Số mã tối đa gọi trong 1 phiên")
    ap.add_argument("--delay-sec", type=float, default=8.0, help="Giãn cách giữa các request (giây) để tránh 429")
    ap.add_argument("--country", default="US")
    ap.add_argument("--no-images", action="store_true")
    ap.add_argument("--wait-on-429-sec", type=int, default=300, help="Số giây tự chờ mỗi lần gặp 429 (mặc định 300s = 5 phút; 0 = dừng ngay)")
    ap.add_argument("--max-429-retries", type=int, default=24, help="Số lần tự chờ 429 tối đa cho mỗi mã (24 × 5p = 2 giờ)")
    args = ap.parse_args()

    if args.ids:
        ids = [x.strip() for x in args.ids.split(",") if x.strip()]
    else:
        ids = load_kbt_priority_ids(mode=args.mode)

    print(
        f"[CrawloraBackfill] mode={args.mode} | pool={len(ids)} | limit={args.limit} | "
        f"delay={args.delay_sec}s | wait_on_429={args.wait_on_429_sec}s",
        flush=True,
    )
    st = run_backfill(
        target_ids=ids,
        limit=args.limit,
        delay_sec=args.delay_sec,
        country=args.country,
        download_images=not args.no_images,
        wait_on_429_sec=args.wait_on_429_sec,
        max_429_retries=args.max_429_retries,
    )
    print(f"[CrawloraBackfill] Summary: {json.dumps(st, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
