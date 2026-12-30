r"""Build the Master Unified Dataset (`kbt_master_31k.parquet` & `.csv`).

Giữ nguyên vẹn 100% toàn bộ 31.027 mẫu & 17 cột của KBT Bridge (`sku_performance_all.csv`),
LEFT JOIN bổ sung toàn bộ các cột tiền bán hàng từ tất cả các nguồn SHEIN đã cào được
(không bỏ bất kỳ cột nào, Missingness-Safe với NaN khi chưa cào tới):
  1. `C:\SHEIN_Camoucat_Lite\runs\crawl_by_ids\crawl_by_ids_new.jsonl` (6.309 OK)
  2. `C:\SHEIN_Camoucat_Lite\runs\crawl_by_ids\crawl_by_ids_batch2.jsonl` (68 OK)
  3. `C:\dataproduct\data\camoucat_crawl\data_infer.csv` (5.149 SKUs)
  4. `C:\dataproduct\Agent\cache\crawlora_kbt_catalog.json` (945 SKUs)
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

ROOT = Path(r"C:\dataproduct")
BRIDGE_JSON = ROOT / "data" / "kbt_bridge" / "sku_performance_all.json"
ORDER_TIMING_CSV = ROOT / "data" / "kbt_bridge" / "kbt_31k_goods_ids_thoi_gian_ra_don.csv"
ORDER_DETAIL_CSV = ROOT / "data" / "kbt_bridge" / "kbt_31k_goods_ids_chi_tiet_don.csv"
CAM_RUNS = Path(r"C:\SHEIN_Camoucat_Lite\runs\crawl_by_ids")
DATA_CRAWL_CSV = Path(r"C:\SHEIN_Camoucat_Lite\data_crawl.csv")
DATA_INFER_CSV = ROOT / "data" / "camoucat_crawl" / "data_infer.csv"
CRAWLORA_JSON = ROOT / "Agent" / "cache" / "crawlora_kbt_catalog.json"
OUT_DIR = ROOT / "data" / "master"


def _to_float(v: Any) -> Optional[float]:
    if v in (None, "", "nan", "None"):
        return None
    m = re.search(r"(\d+(?:\.\d+)?)", str(v).replace(",", ""))
    return round(float(m.group(1)), 2) if m else None


def _to_int(v: Any) -> Optional[int]:
    if v in (None, "", "nan", "None"):
        return None
    m = re.search(r"(\d+)", str(v).replace(",", ""))
    return int(m.group(1)) if m else None


def _join_pipe(v: Any) -> str:
    if isinstance(v, list):
        return "|".join(str(x).strip() for x in v if str(x).strip())
    if v in (None, "", "nan", "None"):
        return ""
    return str(v).strip()


def _count_pipe(s: str) -> Optional[int]:
    if not s:
        return None
    parts = [x.strip() for x in s.split("|") if x.strip()]
    return len(parts) if parts else None


def load_time_window_maps() -> tuple[Dict[int, Dict[str, Dict[str, Any]]], Dict[str, Any]]:
    """Load 7d, 30d, 90d KBT Bridge snapshots if available."""
    maps: Dict[int, Dict[str, Dict[str, Any]]] = {}
    meta: Dict[str, Any] = {}
    for d in (7, 30, 90):
        p = ROOT / "data" / "kbt_bridge" / f"sku_performance_{d}d.json"
        if not p.is_file():
            maps[d] = {}
            continue
        raw = json.loads(p.read_text(encoding="utf-8"))
        rows = raw.get("rows") or []
        by_id: Dict[str, Dict[str, Any]] = {}
        for r in rows:
            gid = str(r.get("goods_id") or "").strip()
            if gid:
                by_id[gid] = r
        maps[d] = by_id
        meta[f"{d}d"] = {
            "count": len(by_id),
            "window": raw.get("window"),
            "prev_window": raw.get("prev_window"),
            "generated_at": raw.get("generated_at"),
        }
    return maps, meta


def classify_trend_status(o7: int, p7: int, o30: int, p30: int, o90: int) -> str:
    if o30 >= 3 and p30 == 0:
        return "NEW_WAVE"
    if o30 >= 5 and (o30 >= p30 * 1.2 or (o7 >= 3 and o7 > p7)):
        return "RISING_HOT"
    if p30 >= 5 and o30 <= p30 * 0.6:
        return "COOLING"
    if o30 >= 3:
        return "STEADY"
    if o90 >= 1:
        return "ACTIVE_LOW"
    return "DORMANT"


def load_order_timing_features() -> tuple[Optional[pd.DataFrame], Dict[str, Any]]:
    """Load & aggregate `thoi_gian_ra_don.csv` + `chi_tiet_don.csv` into 1-row-per-goods_id features."""
    meta: Dict[str, Any] = {}
    if not ORDER_TIMING_CSV.is_file() and not ORDER_DETAIL_CSV.is_file():
        return None, meta

    df_t: Optional[pd.DataFrame] = None
    if ORDER_TIMING_CSV.is_file():
        df_t = pd.read_csv(ORDER_TIMING_CSV, dtype=str)
        df_t["goods_id"] = df_t["goods_id"].astype(str).str.strip()
        df_t = df_t.drop_duplicates(subset=["goods_id"], keep="first").copy()
        df_t["so_don_db"] = pd.to_numeric(df_t["so_don"], errors="coerce").fillna(0).astype(int)
        dt_first = pd.to_datetime(df_t["don_dau_gmt7"], errors="coerce")
        dt_last = pd.to_datetime(df_t["don_cuoi_gmt7"], errors="coerce")
        ref_dt = dt_last.max()
        df_t["first_order_month"] = dt_first.dt.strftime("%Y-%m").fillna("")
        df_t["last_order_month"] = dt_last.dt.strftime("%Y-%m").fillna("")
        df_t["active_span_days"] = ((dt_last - dt_first).dt.total_seconds() / 86400.0).apply(
            lambda x: int(round(x)) + 1 if pd.notna(x) and x >= 0 else None
        )
        df_t["days_since_last_order"] = ((ref_dt - dt_last).dt.total_seconds() / 86400.0).apply(
            lambda x: int(round(x)) if pd.notna(x) and x >= 0 else None
        )
        df_t = df_t[[
            "goods_id", "so_don_db", "don_dau_gmt7", "don_cuoi_gmt7",
            "first_order_month", "last_order_month", "active_span_days", "days_since_last_order",
        ]]
        meta["timing_rows"] = int(len(df_t))
        meta["min_don_dau_gmt7"] = str(dt_first.min()) if dt_first.notna().any() else ""
        meta["max_don_cuoi_gmt7"] = str(ref_dt) if pd.notna(ref_dt) else ""

    df_d_agg: Optional[pd.DataFrame] = None
    if ORDER_DETAIL_CSV.is_file():
        od = pd.read_csv(ORDER_DETAIL_CSV, dtype=str)
        od["goods_id"] = od["goods_id"].astype(str).str.strip()
        od["ts"] = pd.to_datetime(od["order_time_gmt7"], errors="coerce")
        od = od[od["ts"].notna()].copy()
        od["day"] = od["ts"].dt.strftime("%Y-%m-%d")
        od["month"] = od["ts"].dt.strftime("%Y-%m")
        od["shop_clean"] = od["shop"].fillna("").astype(str).str.strip()

        # Platform-wide monthly rollup
        monthly_global = (
            od.groupby("month")
            .agg(orders=("order_id", "count"), unique_skus=("goods_id", "nunique"), unique_shops=("shop_clean", "nunique"))
            .reset_index()
            .sort_values("month")
        )
        meta["detail_orders_total"] = int(len(od))
        meta["detail_unique_skus"] = int(od["goods_id"].nunique())
        meta["detail_unique_shops"] = int(od.loc[od["shop_clean"] != "", "shop_clean"].nunique())
        meta["monthly_orders_global"] = monthly_global.to_dict("records")

        # Per-goods_id first timestamp & launch velocity (first 7d & 30d from first order)
        first_ts = od.groupby("goods_id")["ts"].transform("min")
        delta_days = (od["ts"] - first_ts).dt.total_seconds() / 86400.0
        od["in_first_7d"] = (delta_days <= 7.0).astype(int)
        od["in_first_30d"] = (delta_days <= 30.0).astype(int)

        base_agg = od.groupby("goods_id").agg(
            active_order_days=("day", "nunique"),
            orders_first_7d=("in_first_7d", "sum"),
            orders_first_30d=("in_first_30d", "sum"),
        )
        shop_valid = od[od["shop_clean"] != ""]
        db_n_shops = shop_valid.groupby("goods_id")["shop_clean"].nunique().rename("db_n_shops")

        # Peak day per goods_id
        day_cnt = od.groupby(["goods_id", "day"]).size().reset_index(name="c")
        peak_day = (
            day_cnt.sort_values(["goods_id", "c", "day"], ascending=[True, False, True])
            .drop_duplicates("goods_id")
            .set_index("goods_id")
            .rename(columns={"day": "peak_day", "c": "peak_day_orders"})
        )

        # Peak month & monthly_orders_json per goods_id (fast dict loop: <0.2s)
        mon_cnt = od.groupby(["goods_id", "month"]).size().reset_index(name="c")
        peak_mon = (
            mon_cnt.sort_values(["goods_id", "c", "month"], ascending=[True, False, True])
            .drop_duplicates("goods_id")
            .set_index("goods_id")
            .rename(columns={"month": "peak_month", "c": "peak_month_orders"})
        )
        mon_tot = mon_cnt.groupby("goods_id")["c"].sum()
        peak_mon["peak_month_share_pct"] = (peak_mon["peak_month_orders"] / mon_tot * 100.0).round(1)

        mon_sorted = mon_cnt.sort_values(["goods_id", "month"])
        mon_dict: Dict[str, Dict[str, int]] = {}
        for g_id, m_str, cnt in zip(mon_sorted["goods_id"], mon_sorted["month"], mon_sorted["c"]):
            d_m = mon_dict.get(g_id)
            if d_m is None:
                mon_dict[g_id] = {m_str: int(cnt)}
            else:
                d_m[m_str] = int(cnt)
        mon_json = pd.Series(
            {k: json.dumps(v, ensure_ascii=False) for k, v in mon_dict.items()},
            name="monthly_orders_json",
        )

        # Top shop per goods_id
        shop_cnt = shop_valid.groupby(["goods_id", "shop_clean"]).size().reset_index(name="c")
        top_shop = (
            shop_cnt.sort_values(["goods_id", "c", "shop_clean"], ascending=[True, False, True])
            .drop_duplicates("goods_id")
            .set_index("goods_id")["shop_clean"]
            .rename("top_shop_db")
        )

        df_d_agg = pd.concat([base_agg, db_n_shops, peak_day, peak_mon, top_shop, mon_json], axis=1)
        df_d_agg.index.name = "goods_id"
        df_d_agg = df_d_agg.reset_index()
        df_d_agg["db_n_shops"] = df_d_agg["db_n_shops"].fillna(0).astype(int)

    if df_t is not None and df_d_agg is not None:
        merged = df_t.merge(df_d_agg, on="goods_id", how="outer")
    elif df_t is not None:
        merged = df_t
    else:
        merged = df_d_agg
    return merged, meta


def load_shein_enrichment_map() -> Dict[str, Dict[str, Any]]:
    """Load and merge all SHEIN sources by priority (lowest -> highest so freshest overwrites)."""
    by_id: Dict[str, Dict[str, Any]] = {}

    # Priority 1 (lowest): crawlora_kbt_catalog.json (945 SKUs)
    if CRAWLORA_JSON.is_file():
        cat = json.loads(CRAWLORA_JSON.read_text(encoding="utf-8")).get("by_id") or {}
        for gid, r in cat.items():
            if r.get("status") != "found":
                continue
            gid_s = str(gid).strip()
            sizes_s = _join_pipe(r.get("sizes"))
            colors_s = _join_pipe(r.get("colors"))
            n_imgs = r.get("detail_images_count")
            by_id[gid_s] = {
                "shein_title": str(r.get("goods_name") or "").strip(),
                "shein_price": _to_float(r.get("usd_price") or r.get("sale_price_raw")),
                "shein_original_price": _to_float(r.get("retail_price_raw")),
                "shein_currency": "USD",
                "shein_brand": str(r.get("brand_code") or "").strip(),
                "shein_sku": str(r.get("goods_sn") or "").strip(),
                "shein_rating": _to_float(r.get("comment_avg")),
                "shein_review_count": _to_int(r.get("comment_count")),
                "shein_availability": "OutOfStock" if r.get("sold_out") is True else ("InStock" if r.get("sold_out") is False else ""),
                "shein_category": str(r.get("category_name") or "").strip(),
                "shein_colors": colors_s,
                "shein_sizes": sizes_s,
                "shein_n_colors": _count_pipe(colors_s),
                "shein_n_sizes": _count_pipe(sizes_s),
                "shein_main_image": str(r.get("goods_img") or "").strip(),
                "shein_images": "",
                "shein_n_gallery_imgs": int(n_imgs) if n_imgs is not None else None,
                "shein_description": "",
                "shein_url": f"https://us.shein.com/product-p-{gid_s}.html",
                "shein_crawled_at": str(r.get("fetched_at") or ""),
                "shein_source": "crawlora_catalog",
            }

    # Priority 2: data_infer.csv (5,149 SKUs)
    if DATA_INFER_CSV.is_file():
        df_inf = pd.read_csv(DATA_INFER_CSV, dtype=str)
        for _, r in df_inf.iterrows():
            gid_s = str(r.get("goods_id") or "").strip()
            if not gid_s or gid_s == "nan":
                continue
            imgs_s = _join_pipe(r.get("images"))
            sizes_s = _join_pipe(r.get("sizes"))
            colors_s = _join_pipe(r.get("colors"))
            prev = by_id.get(gid_s, {})
            rec = {
                "shein_title": str(r.get("title") or "").strip() or prev.get("shein_title", ""),
                "shein_price": _to_float(r.get("price")) or prev.get("shein_price"),
                "shein_original_price": _to_float(r.get("original_price")) or prev.get("shein_original_price"),
                "shein_currency": str(r.get("currency") or "").strip() or prev.get("shein_currency", "USD"),
                "shein_brand": str(r.get("brand") or "").strip() or prev.get("shein_brand", ""),
                "shein_sku": str(r.get("sku") or "").strip() or prev.get("shein_sku", ""),
                "shein_rating": _to_float(r.get("rating")) if _to_float(r.get("rating")) is not None else prev.get("shein_rating"),
                "shein_review_count": _to_int(r.get("review_count")) if _to_int(r.get("review_count")) is not None else prev.get("shein_review_count"),
                "shein_availability": str(r.get("availability") or "").strip() or prev.get("shein_availability", ""),
                "shein_category": str(r.get("category") or "").strip() or prev.get("shein_category", ""),
                "shein_colors": colors_s or prev.get("shein_colors", ""),
                "shein_sizes": sizes_s or prev.get("shein_sizes", ""),
                "shein_n_colors": _count_pipe(colors_s) or prev.get("shein_n_colors"),
                "shein_n_sizes": _count_pipe(sizes_s) or prev.get("shein_n_sizes"),
                "shein_main_image": str(r.get("main_image") or "").strip() or prev.get("shein_main_image", ""),
                "shein_images": imgs_s or prev.get("shein_images", ""),
                "shein_n_gallery_imgs": _count_pipe(imgs_s) or prev.get("shein_n_gallery_imgs"),
                "shein_description": str(r.get("description") or "").strip() or prev.get("shein_description", ""),
                "shein_url": str(r.get("url") or "").strip() or prev.get("shein_url", ""),
                "shein_crawled_at": str(r.get("crawled_at") or "").strip() or prev.get("shein_crawled_at", ""),
                "shein_source": "data_infer_listing",
            }
            by_id[gid_s] = rec

    # Priority 3 (highest): fresh full-detail crawl_by_ids_batch2.jsonl & crawl_by_ids_new.jsonl
    for fname in ("crawl_by_ids_batch2.jsonl", "crawl_by_ids_new.jsonl"):
        p = CAM_RUNS / fname
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            if str(r.get("status") or "").upper() != "OK":
                continue
            gid_s = str(r.get("goods_id") or "").strip()
            if not gid_s:
                continue
            imgs_s = _join_pipe(r.get("images"))
            sizes_s = _join_pipe(r.get("sizes"))
            colors_s = _join_pipe(r.get("colors"))
            prev = by_id.get(gid_s, {})
            by_id[gid_s] = {
                "shein_title": str(r.get("title") or "").strip() or prev.get("shein_title", ""),
                "shein_price": _to_float(r.get("price")) or prev.get("shein_price"),
                "shein_original_price": _to_float(r.get("original_price")) or prev.get("shein_original_price"),
                "shein_currency": str(r.get("currency") or "").strip() or prev.get("shein_currency", "USD"),
                "shein_brand": str(r.get("brand") or "").strip() or prev.get("shein_brand", ""),
                "shein_sku": str(r.get("sku") or "").strip() or prev.get("shein_sku", ""),
                "shein_rating": _to_float(r.get("rating")) if _to_float(r.get("rating")) is not None else prev.get("shein_rating"),
                "shein_review_count": _to_int(r.get("review_count")) if _to_int(r.get("review_count")) is not None else prev.get("shein_review_count"),
                "shein_availability": str(r.get("availability") or "").strip() or prev.get("shein_availability", ""),
                "shein_category": str(r.get("category") or "").strip() or prev.get("shein_category", ""),
                "shein_colors": colors_s or prev.get("shein_colors", ""),
                "shein_sizes": sizes_s or prev.get("shein_sizes", ""),
                "shein_n_colors": _count_pipe(colors_s) or prev.get("shein_n_colors"),
                "shein_n_sizes": _count_pipe(sizes_s) or prev.get("shein_n_sizes"),
                "shein_main_image": str(r.get("main_image") or "").strip() or prev.get("shein_main_image", ""),
                "shein_images": imgs_s or prev.get("shein_images", ""),
                "shein_n_gallery_imgs": _count_pipe(imgs_s) or prev.get("shein_n_gallery_imgs"),
                "shein_description": str(r.get("description") or "").strip() or prev.get("shein_description", ""),
                "shein_url": str(r.get("final_url") or r.get("url") or "").strip() or prev.get("shein_url", ""),
                "shein_crawled_at": str(r.get("crawled_at") or "").strip() or prev.get("shein_crawled_at", ""),
                "shein_source": fname.replace(".jsonl", ""),
            }

    def _clean_str(v: Any) -> str:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return ""
        s = str(v).strip()
        return "" if s.lower() == "nan" else s


    # Priority 4 (highest): C:\SHEIN_Camoucat_Lite\data_crawl.csv (latest full enrich ~96.6%)
    if DATA_CRAWL_CSV.is_file() and DATA_CRAWL_CSV.stat().st_size > 1_000_000:
        df_dc = pd.read_csv(DATA_CRAWL_CSV, dtype=str)
        for _, r in df_dc.iterrows():
            has_e = _clean_str(r.get("has_shein_enrich")).lower() in ("1", "1.0", "true")
            main_img = _clean_str(r.get("shein_main_image"))
            if not has_e and not main_img:
                continue
            gid_s = _clean_str(r.get("goods_id"))
            if not gid_s:
                continue
            prev = by_id.get(gid_s, {})
            new_ts = _clean_str(r.get("shein_crawled_at"))
            old_ts = _clean_str(prev.get("shein_crawled_at"))
            # Keep fresher record when both exist and have timestamps
            if prev and old_ts and new_ts and old_ts > new_ts:
                continue
            imgs_s = _join_pipe(_clean_str(r.get("shein_images")))
            sizes_s = _join_pipe(_clean_str(r.get("shein_sizes")))
            colors_s = _join_pipe(_clean_str(r.get("shein_colors")))
            p_val = _to_float(r.get("shein_price"))
            op_val = _to_float(r.get("shein_original_price"))
            rt_val = _to_float(r.get("shein_rating"))
            rc_val = _to_int(r.get("shein_review_count"))
            by_id[gid_s] = {
                "shein_title": _clean_str(r.get("shein_title")) or prev.get("shein_title", ""),
                "shein_price": p_val if p_val is not None else prev.get("shein_price"),
                "shein_original_price": op_val if op_val is not None else prev.get("shein_original_price"),
                "shein_currency": _clean_str(r.get("shein_currency")) or prev.get("shein_currency", "USD"),
                "shein_brand": _clean_str(r.get("shein_brand")) or prev.get("shein_brand", ""),
                "shein_sku": _clean_str(r.get("shein_sku")) or prev.get("shein_sku", ""),
                "shein_rating": rt_val if rt_val is not None else prev.get("shein_rating"),
                "shein_review_count": rc_val if rc_val is not None else prev.get("shein_review_count"),
                "shein_availability": _clean_str(r.get("shein_availability")) or prev.get("shein_availability", ""),
                "shein_category": _clean_str(r.get("shein_category")) or prev.get("shein_category", ""),
                "shein_colors": colors_s or prev.get("shein_colors", ""),
                "shein_sizes": sizes_s or prev.get("shein_sizes", ""),
                "shein_n_colors": _count_pipe(colors_s) or prev.get("shein_n_colors"),
                "shein_n_sizes": _count_pipe(sizes_s) or prev.get("shein_n_sizes"),
                "shein_main_image": main_img or prev.get("shein_main_image", ""),
                "shein_images": imgs_s or prev.get("shein_images", ""),
                "shein_n_gallery_imgs": _count_pipe(imgs_s) or prev.get("shein_n_gallery_imgs"),
                "shein_description": _clean_str(r.get("shein_description")) or prev.get("shein_description", ""),
                "shein_url": _clean_str(r.get("shein_url")) or prev.get("shein_url", ""),
                "shein_crawled_at": new_ts or old_ts,
                "shein_source": _clean_str(r.get("shein_source")) or "data_crawl_csv",
            }

    return by_id


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw = json.loads(BRIDGE_JSON.read_text(encoding="utf-8"))
    df = pd.DataFrame(raw["rows"])
    df["goods_id"] = df["goods_id"].astype(str).str.strip()
    df["n_shops"] = df["shops"].apply(lambda x: len(x) if isinstance(x, list) else 0)
    df["shops_str"] = df["shops"].apply(lambda x: "|".join(str(s) for s in x) if isinstance(x, list) else str(x or ""))
    df = df.drop(columns=["shops"]).rename(columns={"shops_str": "shops"})

    # Standard derived business targets (for training & analytics; NOT input features)
    df["net_orders"] = np.maximum(0, df["orders"] - df["refund_count"])
    df["net_profit_total_usd"] = (df["net_orders"] * df["margin_usd"]).round(2)
    df["y_net_winner"] = ((df["orders"] >= 3) & (df["net_orders"] >= 2) & (df["effective_refund_rate_pct"] < 28.0)).astype(int)
    df["y_return_trap"] = ((df["orders"] >= 3) & (df["y_net_winner"] == 0)).astype(int)

    shein_map = load_shein_enrichment_map()
    shein_cols = [
        "has_shein_enrich", "shein_source", "shein_title", "shein_price", "shein_original_price",
        "shein_currency", "shein_brand", "shein_sku", "shein_rating", "shein_review_count",
        "shein_availability", "shein_category", "shein_colors", "shein_sizes",
        "shein_n_colors", "shein_n_sizes", "shein_main_image", "shein_images",
        "shein_n_gallery_imgs", "shein_description", "shein_url", "shein_crawled_at",
    ]

    enrich_rows: List[Dict[str, Any]] = []
    for gid in df["goods_id"].tolist():
        rec = shein_map.get(gid)
        if rec:
            row = {"has_shein_enrich": 1, **rec}
        else:
            row = {c: (0 if c == "has_shein_enrich" else None) for c in shein_cols}
        enrich_rows.append(row)

    df_enr = pd.DataFrame(enrich_rows, columns=shein_cols)
    master = pd.concat([df.reset_index(drop=True), df_enr.reset_index(drop=True)], axis=1)

    # LEFT JOIN 7d / 30d / 90d time-window snapshots
    tw_maps, tw_meta = load_time_window_maps()
    tw_rows: List[Dict[str, Any]] = []
    for gid in master["goods_id"].tolist():
        rec: Dict[str, Any] = {}
        vals: Dict[int, tuple[int, int]] = {}
        for d in (7, 30, 90):
            r = tw_maps.get(d, {}).get(gid)
            o = int(r.get("orders") or 0) if r else 0
            p = int(r.get("orders_prev_window") or 0) if r else 0
            ref_c = int(r.get("refund_count") or 0) if r else 0
            ref_r = round(float(r.get("effective_refund_rate_pct")), 2) if (r and r.get("effective_refund_rate_pct") is not None) else None
            delta = o - p
            if p > 0:
                g_pct = round((o - p) / p * 100.0, 1)
            elif o > 0:
                g_pct = 100.0
            else:
                g_pct = 0.0
            rec[f"orders_{d}d"] = o
            rec[f"orders_prev_{d}d"] = p
            rec[f"delta_{d}d"] = delta
            rec[f"growth_{d}d_pct"] = g_pct
            rec[f"refund_{d}d"] = ref_c
            rec[f"refund_rate_{d}d"] = ref_r
            vals[d] = (o, p)
        rec["trend_status"] = classify_trend_status(vals[7][0], vals[7][1], vals[30][0], vals[30][1], vals[90][0])
        tw_rows.append(rec)
    df_tw = pd.DataFrame(tw_rows)
    master = pd.concat([master.reset_index(drop=True), df_tw.reset_index(drop=True)], axis=1)

    # LEFT JOIN exact DB order timing & aggregated detail features (thoi_gian_ra_don + chi_tiet_don)
    df_ot, ot_meta = load_order_timing_features()
    if df_ot is not None:
        master = master.merge(df_ot, on="goods_id", how="left")

    # Unified pre-sale reference price (shein_price when crawled, fallback to fulfill_price)
    master["ref_price_usd"] = master["shein_price"].where(master["shein_price"].notna(), master["fulfill_price"])

    parquet_path = OUT_DIR / "kbt_master_31k.parquet"
    csv_path = OUT_DIR / "kbt_master_31k.csv"
    summary_path = OUT_DIR / "kbt_master_31k_summary.json"

    master.to_parquet(parquet_path, index=False)
    master.to_csv(csv_path, index=False, encoding="utf-8-sig")

    ord3 = master[master["orders"] >= 3]
    summary = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "total_rows": int(len(master)),
        "total_columns": int(len(master.columns)),
        "columns": list(master.columns),
        "time_windows": tw_meta,
        "order_timing": ot_meta,
        "order_timing_matched": int(master["don_dau_gmt7"].notna().sum()) if "don_dau_gmt7" in master.columns else 0,
        "trend_status_counts": master["trend_status"].value_counts().to_dict(),
        "time_window_overlap": {
            f"{d}d_in_master": int((master[f"orders_{d}d"] > 0).sum()) for d in (7, 30, 90)
        },
        "shein_enriched_total": int(master["has_shein_enrich"].sum()),
        "shein_enriched_pct": round(float(master["has_shein_enrich"].mean()) * 100.0, 2),
        "shein_enriched_orders_ge3": int(ord3["has_shein_enrich"].sum()),
        "orders_ge3_total": int(len(ord3)),
        "shein_enriched_orders_ge3_pct": round(float(ord3["has_shein_enrich"].mean()) * 100.0, 2),
        "by_shein_source": master["shein_source"].value_counts(dropna=False).to_dict(),
        "coverage_counts": {
            "shein_main_image": int((master["shein_main_image"].fillna("") != "").sum()),
            "shein_description": int((master["shein_description"].fillna("") != "").sum()),
            "shein_category": int((master["shein_category"].fillna("") != "").sum()),
            "shein_brand": int((master["shein_brand"].fillna("") != "").sum()),
            "shein_sizes": int((master["shein_sizes"].fillna("") != "").sum()),
            "shein_colors": int((master["shein_colors"].fillna("") != "").sum()),
            "shein_price": int(master["shein_price"].notna().sum()),
            "shein_rating": int(master["shein_rating"].notna().sum()),
            "ref_price_usd": int(master["ref_price_usd"].notna().sum()),
        },
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[Master-31k] Saved {len(master):,} rows x {len(master.columns)} cols -> {parquet_path.name} & {csv_path.name}")
    print(f"[Master-31k] SHEIN enriched: {summary['shein_enriched_total']:,}/{len(master):,} ({summary['shein_enriched_pct']}%)")
    print(f"[Master-31k] Coverage on orders>=3 (Net Winners & Traps): {summary['shein_enriched_orders_ge3']:,}/{summary['orders_ge3_total']:,} ({summary['shein_enriched_orders_ge3_pct']}%)")
    print(f"[Master-31k] By source: {summary['by_shein_source']}")
    print(f"[Master-31k] Field coverage: {summary['coverage_counts']}")


if __name__ == "__main__":
    main()
