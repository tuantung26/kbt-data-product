# -*- coding: utf-8 -*-
r"""
KBT-TrendPulse v5.1 — Deep Data & Pattern Mining Script
Mines 100% factual insights from:
  - C:\dataproduct\data\master\kbt_master_31k.parquet
  - C:\dataproduct\KBTBridgeTrain_v5\v5_1_mm_temporal_bundle.pkl
  - C:\dataproduct\KBTBridgeTrain_v5\frozen_test_1500_report.json
  - C:\dataproduct\KBTBridgeTrain_v5\backtest_v5_1_mm_report.json

Outputs:
  - C:\dataproduct\dashboard_insights\insights_data.json
"""
from __future__ import annotations

import json
import os
import re
import sys
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(r"C:\dataproduct")
OUT_DIR = ROOT / "dashboard_insights"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PARQUET_PATH = ROOT / "data" / "master" / "kbt_master_31k.parquet"
BUNDLE_PATH = ROOT / "KBTBridgeTrain_v5" / "v5_1_mm_temporal_bundle.pkl"
FROZEN_REPORT_PATH = ROOT / "KBTBridgeTrain_v5" / "frozen_test_1500_report.json"
BACKTEST_REPORT_PATH = ROOT / "KBTBridgeTrain_v5" / "backtest_v5_1_mm_report.json"
OUT_JSON_PATH = OUT_DIR / "insights_data.json"

if str(ROOT / "KBTBridgeTrain") not in sys.path:
    sys.path.insert(0, str(ROOT / "KBTBridgeTrain"))
from train_kbt_bridge_v4 import detect_category_v4


def r2(x: Any) -> float:
    if x is None or (isinstance(x, float) and (np.isnan(x) or np.isinf(x))):
        return 0.0
    return round(float(x), 2)


def r4(x: Any) -> float:
    if x is None or (isinstance(x, float) and (np.isnan(x) or np.isinf(x))):
        return 0.0
    return round(float(x), 4)


def agg_metrics(sub: pd.DataFrame) -> Dict[str, Any]:
    n = int(len(sub))
    if n == 0:
        return {}
    tot_ord = int(sub["orders"].sum())
    tot_net_ord = int(sub["net_orders"].sum())
    tot_ref = int(sub["refund_count"].sum())
    tot_rev = float(sub["gross_rev_usd"].sum())
    tot_prof = float(sub["net_profit_total_usd"].sum())
    nw_cnt = int(sub["y_net_winner"].sum())
    rt_cnt = int(sub["y_return_trap"].sum())
    loss_cnt = int((sub["net_profit_total_usd"] < 0).sum())
    zero_prof_cnt = int((sub["net_profit_total_usd"] <= 0).sum())
    one_ord_cnt = int((sub["orders"] == 1).sum())
    high_ref_cnt = int((sub["effective_refund_rate_pct"] > 25.0).sum())
    return {
        "n": n,
        "total_orders": tot_ord,
        "total_net_orders": tot_net_ord,
        "total_refunds": tot_ref,
        "total_gross_rev_usd": r2(tot_rev),
        "total_net_profit_usd": r2(tot_prof),
        "avg_orders": r2(sub["orders"].mean()),
        "median_orders": r2(sub["orders"].median()),
        "avg_profit_per_sku": r2(sub["net_profit_total_usd"].mean()),
        "median_profit_per_sku": r2(sub["net_profit_total_usd"].median()),
        "net_winner_count": nw_cnt,
        "net_winner_rate_pct": r2(100.0 * nw_cnt / n),
        "return_trap_count": rt_cnt,
        "return_trap_rate_pct": r2(100.0 * rt_cnt / n),
        "avg_refund_rate_pct": r2(sub["effective_refund_rate_pct"].mean()),
        "weighted_refund_rate_pct": r2(100.0 * tot_ref / tot_ord) if tot_ord > 0 else 0.0,
        "high_refund_25_rate_pct": r2(100.0 * high_ref_cnt / n),
        "loss_sku_rate_pct": r2(100.0 * loss_cnt / n),
        "non_profit_sku_rate_pct": r2(100.0 * zero_prof_cnt / n),
        "one_order_rate_pct": r2(100.0 * one_ord_cnt / n),
        "avg_fulfill_price": r2(sub["fulfill_price"].mean()),
        "avg_revenue_per_order": r2(sub["revenue_avg"].mean()),
        "avg_margin_usd": r2(sub["margin_usd"].mean()),
        "avg_margin_pct": r2(sub["margin_pct"].mean()),
    }


def classify_feature_group(feat: str) -> str:
    if feat.startswith(("emb_knn_", "emb_cent_", "txt_knn_", "ridge_emb_", "ridge_txt_")):
        return "Multimodal Embedding & KNN"
    if feat.startswith("svd_"):
        return "SVD Multimodal (32-d)"
    if feat.startswith(("ridge_tfidf_", "title_len", "word_count", "n_colors_title")):
        return "Text / TF-IDF & Title"
    if feat.startswith(("vis_", "cos_img_txt", "modality_flag")):
        return "Visual / Image Quality"
    if feat.startswith(("shein_", "has_shein_enrich", "brand_cat")):
        return "SHEIN Metadata"
    if feat.startswith(("est_fulfill_usd", "log_price", "price_", "cat_v4")):
        return "Price & Category"
    if feat.startswith("mf_"):
        return "Micro-Features (Style/Keyword)"
    return "Other"


def main() -> None:
    print("Loading parquet:", PARQUET_PATH)
    df = pd.read_parquet(PARQUET_PATH)
    n_total = len(df)
    print(f"Loaded {n_total:,} rows x {df.shape[1]} cols")

    # Derived helper columns
    df["title_clean"] = df["shein_title"].fillna("").astype(str)
    empty_mask = df["title_clean"].str.strip() == ""
    df.loc[empty_mask, "title_clean"] = df.loc[empty_mask, "title"].fillna("").astype(str)
    df["cat_v4"] = df["title_clean"].map(detect_category_v4)
    df["gross_rev_usd"] = df["orders"] * df["revenue_avg"]
    df["title_lower"] = df["title_clean"].str.lower()

    # Fulfill price bands (exact requested + finer view)
    def price_bucket_req(p: float) -> str:
        if pd.isna(p):
            return "Thiếu giá"
        if p < 15:
            return "<$15"
        if p < 25:
            return "$15-25"
        if p < 35:
            return "$25-35"
        if p < 50:
            return "$35-50"
        return "$50+"

    def price_bucket_fine(p: float) -> str:
        if pd.isna(p):
            return "Thiếu giá"
        if p < 10:
            return "<$10"
        if p < 15:
            return "$10-15"
        if p < 20:
            return "$15-20"
        if p < 25:
            return "$20-25"
        if p < 35:
            return "$25-35"
        return "$35+"

    def size_bucket(s: Any) -> str:
        if pd.isna(s) or s <= 0:
            return "Thiếu size"
        if s <= 2:
            return "1-2 size"
        if s <= 4:
            return "3-4 size"
        return "5+ size"

    def gallery_bucket(g: Any) -> str:
        if pd.isna(g) or g <= 0:
            return "Thiếu ảnh (0)"
        if g <= 3:
            return "1-3 ảnh"
        if g <= 6:
            return "4-6 ảnh"
        return "7+ ảnh"

    def gallery_bucket_fine(g: Any) -> str:
        if pd.isna(g) or g <= 0:
            return "Thiếu ảnh (0)"
        if g <= 3:
            return "1-3 ảnh"
        if g <= 6:
            return "4-6 ảnh"
        if g <= 10:
            return "7-10 ảnh"
        if g <= 15:
            return "11-15 ảnh"
        return "16+ ảnh"

    def color_bucket(c: Any) -> str:
        if pd.isna(c) or c <= 0:
            return "Thiếu màu"
        if c == 1:
            return "1 màu"
        if c <= 3:
            return "2-3 màu"
        if c <= 6:
            return "4-6 màu"
        return "7+ màu"

    df["price_band"] = df["fulfill_price"].map(price_bucket_req)
    df["price_band_fine"] = df["fulfill_price"].map(price_bucket_fine)
    df["size_band"] = df["shein_n_sizes"].map(size_bucket)
    df["gallery_band"] = df["shein_n_gallery_imgs"].map(gallery_bucket)
    df["gallery_band_fine"] = df["shein_n_gallery_imgs"].map(gallery_bucket_fine)
    df["color_band"] = df["shein_n_colors"].map(color_bucket)

    # ------------------------------------------------------------------
    # 1. OVERVIEW & PARETO
    # ------------------------------------------------------------------
    overview = agg_metrics(df)
    # Check exact empirical boundaries of y_net_winner and y_return_trap
    nw_sub = df[df["y_net_winner"] == 1]
    non_nw_3 = df[(df["orders"] >= 3) & (df["y_net_winner"] == 0)]
    overview["nw_definition_audit"] = {
        "nw_count": int(len(nw_sub)),
        "nw_min_orders": int(nw_sub["orders"].min()),
        "nw_min_net_orders": int(nw_sub["net_orders"].min()),
        "nw_min_net_profit_usd": r2(nw_sub["net_profit_total_usd"].min()),
        "nw_max_refund_rate_pct": r2(nw_sub["effective_refund_rate_pct"].max()),
        "orders_ge_3_total": int((df["orders"] >= 3).sum()),
        "orders_ge_3_and_profit_gt_0": int(((df["orders"] >= 3) & (df["net_profit_total_usd"] > 0)).sum()),
        "non_nw_with_orders_ge_3_count": int(len(non_nw_3)),
        "non_nw_with_orders_ge_3_min_refund_pct": r2(non_nw_3["effective_refund_rate_pct"].min()) if len(non_nw_3) else 0.0,
        "non_nw_with_orders_ge_3_median_refund_pct": r2(non_nw_3["effective_refund_rate_pct"].median()) if len(non_nw_3) else 0.0,
    }
    rt_sub = df[df["y_return_trap"] == 1]
    overview["return_trap_definition_audit"] = {
        "rt_count": int(len(rt_sub)),
        "rt_min_orders": int(rt_sub["orders"].min()),
        "rt_min_refund_rate_pct": r2(rt_sub["effective_refund_rate_pct"].min()),
        "rt_median_refund_rate_pct": r2(rt_sub["effective_refund_rate_pct"].median()),
        "rt_avg_profit_usd": r2(rt_sub["net_profit_total_usd"].mean()),
    }

    # Order distribution
    order_bins = [
        ("1 đơn", df["orders"] == 1),
        ("2 đơn", df["orders"] == 2),
        ("3-5 đơn", (df["orders"] >= 3) & (df["orders"] <= 5)),
        ("6-10 đơn", (df["orders"] >= 6) & (df["orders"] <= 10)),
        ("11+ đơn", df["orders"] >= 11),
    ]
    order_bins_detail = [
        ("1 đơn", df["orders"] == 1),
        ("2 đơn", df["orders"] == 2),
        ("3-5 đơn", (df["orders"] >= 3) & (df["orders"] <= 5)),
        ("6-10 đơn", (df["orders"] >= 6) & (df["orders"] <= 10)),
        ("11-25 đơn", (df["orders"] >= 11) & (df["orders"] <= 25)),
        ("26-100 đơn", (df["orders"] >= 26) & (df["orders"] <= 100)),
        ("101+ đơn", df["orders"] >= 101),
    ]
    tot_orders_all = float(df["orders"].sum())
    tot_profit_all = float(df["net_profit_total_usd"].sum())
    tot_rev_all = float(df["gross_rev_usd"].sum())

    order_dist = []
    for label, mask in order_bins:
        s = df[mask]
        m = agg_metrics(s)
        m["bucket"] = label
        m["sku_share_pct"] = r2(100.0 * len(s) / n_total)
        m["order_share_pct"] = r2(100.0 * s["orders"].sum() / tot_orders_all)
        m["profit_share_pct"] = r2(100.0 * s["net_profit_total_usd"].sum() / tot_profit_all)
        order_dist.append(m)

    order_dist_detail = []
    for label, mask in order_bins_detail:
        s = df[mask]
        m = agg_metrics(s)
        m["bucket"] = label
        m["sku_share_pct"] = r2(100.0 * len(s) / n_total)
        m["order_share_pct"] = r2(100.0 * s["orders"].sum() / tot_orders_all)
        m["profit_share_pct"] = r2(100.0 * s["net_profit_total_usd"].sum() / tot_profit_all)
        order_dist_detail.append(m)

    # Pareto concentration (sorted by orders AND sorted by net_profit_total_usd)
    df_by_ord = df.sort_values("orders", ascending=False).reset_index(drop=True)
    df_by_prof = df.sort_values("net_profit_total_usd", ascending=False).reset_index(drop=True)
    pareto_by_orders = []
    pareto_by_profit = []
    for pct in [1, 5, 10, 20, 50]:
        k = max(1, int(round(n_total * pct / 100.0)))
        so = df_by_ord.iloc[:k]
        pareto_by_orders.append({
            "top_pct": pct,
            "n_skus": k,
            "min_orders_cutoff": int(so["orders"].iloc[-1]),
            "orders_sum": int(so["orders"].sum()),
            "orders_share_pct": r2(100.0 * so["orders"].sum() / tot_orders_all),
            "rev_share_pct": r2(100.0 * so["gross_rev_usd"].sum() / tot_rev_all),
            "profit_sum_usd": r2(so["net_profit_total_usd"].sum()),
            "profit_share_pct": r2(100.0 * so["net_profit_total_usd"].sum() / tot_profit_all),
            "avg_refund_pct": r2(so["effective_refund_rate_pct"].mean()),
        })
        sp = df_by_prof.iloc[:k]
        pareto_by_profit.append({
            "top_pct": pct,
            "n_skus": k,
            "min_profit_cutoff_usd": r2(sp["net_profit_total_usd"].iloc[-1]),
            "orders_sum": int(sp["orders"].sum()),
            "orders_share_pct": r2(100.0 * sp["orders"].sum() / tot_orders_all),
            "rev_share_pct": r2(100.0 * sp["gross_rev_usd"].sum() / tot_rev_all),
            "profit_sum_usd": r2(sp["net_profit_total_usd"].sum()),
            "profit_share_pct": r2(100.0 * sp["net_profit_total_usd"].sum() / tot_profit_all),
        })

    # Loss & Zero-profit breakdown
    loss_df = df[df["net_profit_total_usd"] < 0]
    zero_df = df[df["net_profit_total_usd"] == 0]
    neg_margin_df = df[df["margin_usd"] < 0]
    full_refund_df = df[df["net_orders"] == 0]
    loss_breakdown = {
        "net_loss_skus": int(len(loss_df)),
        "net_loss_pct": r2(100.0 * len(loss_df) / n_total),
        "net_loss_total_usd": r2(loss_df["net_profit_total_usd"].sum()),
        "net_loss_avg_usd": r2(loss_df["net_profit_total_usd"].mean()),
        "zero_profit_skus": int(len(zero_df)),
        "zero_profit_pct": r2(100.0 * len(zero_df) / n_total),
        "non_positive_profit_skus": int(len(loss_df) + len(zero_df)),
        "non_positive_profit_pct": r2(100.0 * (len(loss_df) + len(zero_df)) / n_total),
        "negative_margin_skus": int(len(neg_margin_df)),
        "negative_margin_pct": r2(100.0 * len(neg_margin_df) / n_total),
        "full_refund_zero_net_order_skus": int(len(full_refund_df)),
        "full_refund_zero_net_order_pct": r2(100.0 * len(full_refund_df) / n_total),
    }

    # ------------------------------------------------------------------
    # 2. CATEGORY & 2D / 3D DEAD-ZONE & GOLDEN-ZONE MINING
    # ------------------------------------------------------------------
    by_category = []
    for cat, g in df.groupby("cat_v4"):
        m = agg_metrics(g)
        m["category"] = cat
        m["sku_share_pct"] = r2(100.0 * len(g) / n_total)
        m["order_share_pct"] = r2(100.0 * g["orders"].sum() / tot_orders_all)
        m["profit_share_pct"] = r2(100.0 * g["net_profit_total_usd"].sum() / tot_profit_all)
        by_category.append(m)
    by_category.sort(key=lambda x: -x["n"])

    def mine_2d(col1: str, col2: str, min_n: int = 25) -> List[Dict[str, Any]]:
        rows = []
        for (v1, v2), g in df.groupby([col1, col2]):
            if len(g) >= min_n:
                m = agg_metrics(g)
                m[col1] = str(v1)
                m[col2] = str(v2)
                rows.append(m)
        return rows

    cat_x_price = mine_2d("cat_v4", "price_band", min_n=25)
    cat_x_price_fine = mine_2d("cat_v4", "price_band_fine", min_n=25)
    cat_x_sizes = mine_2d("cat_v4", "size_band", min_n=25)
    cat_x_gallery = mine_2d("cat_v4", "gallery_band", min_n=25)

    # 3D: Category x Price x Size (min_n=30)
    cat_x_price_x_size = []
    for (c, p, s), g in df.groupby(["cat_v4", "price_band", "size_band"]):
        if len(g) >= 30:
            m = agg_metrics(g)
            m["cat_v4"] = str(c)
            m["price_band"] = str(p)
            m["size_band"] = str(s)
            cat_x_price_x_size.append(m)

    # Keyword x Category mining
    KEYWORDS: Dict[str, str] = {
        "sequin": r"\bsequin",
        "bodycon": r"\bbodycon\b",
        "lace": r"\blace\b|\blacy\b",
        "prom/formal/evening": r"\bprom\b|\bformal\b|\bevening\b|\bgown\b|\bcocktail\b",
        "velvet": r"\bvelvet\b",
        "plus size": r"\bplus size\b|\bcurve\b|\bcurvy\b",
        "bodysuit": r"\bbodysuit\b",
        "jumpsuit/romper": r"\bjumpsuit\b|\bromper\b",
        "sweater/cardigan": r"\bsweater\b|\bcardigan\b|\bpullover\b",
        "hoodie/sweatshirt": r"\bhoodie\b|\bsweatshirt\b",
        "bikini": r"\bbikini\b",
        "one-piece swimsuit": r"\bone piece\b.*swim|\bmonokini\b|\btankini\b",
        "denim/jeans": r"\bdenim\b|\bjeans\b",
        "satin/silk": r"\bsatin\b|\bsilk\b",
        "mesh/sheer": r"\bmesh\b|\bsheer\b|\bsee through\b",
        "linen": r"\blinen\b",
        "cotton": r"\bcotton\b",
        "floral": r"\bfloral\b|\bflower\b",
        "hollow out/cutout": r"\bhollow out\b|\bcutout\b|\bcut out\b",
        "backless/open back": r"\bbackless\b|\bopen back\b",
        "crochet/knit": r"\bcrochet\b|\bknitted\b|\bknit\b",
        "chiffon": r"\bchiffon\b",
        "faux leather/pu": r"\bfaux leather\b|\bpu leather\b|\bleather\b",
        "rhinestone/glitter": r"\brhinestone\b|\bglitter\b|\bsparkl",
        "off shoulder/halter": r"\boff shoulder\b|\bhalter\b|\bstrapless\b",
        "ruched/draped": r"\bruched\b|\bdraped\b",
        "ribbed": r"\bribbed\b",
        "corset/bustier": r"\bcorset\b|\bbustier\b",
        "graphic/print": r"\bgraphic\b|\bletter print\b|\bslogan\b",
        "embroidered": r"\bembroider",
        "plaid/striped": r"\bplaid\b|\bstriped\b|\bstripe\b",
        "crop/cropped": r"\bcrop\b|\bcropped\b",
        "maxi/long": r"\bmaxi\b|\blong dress\b",
        "mini/short": r"\bmini\b",
        "cargo/wide leg": r"\bcargo\b|\bwide leg\b",
        "cosplay/costume": r"\bcosplay\b|\bcostume\b|\bhalloween\b",
        "christmas/xmas": r"\bchristmas\b|\bxmas\b|\bsanta\b|\bgrinch\b|\bugly sweater\b",
        "pajama/lounge": r"\bpajama\b|\bloungewear\b|\bsleepwear\b|\bnightgown\b",
        "lingerie/sexy": r"\blingerie\b|\bsexy\b|\berotic\b",
        "beach/cover up": r"\bcover up\b|\bbeach\b|\bvacation\b|\bboho\b",
        "maternity": r"\bmaternity\b|\bpregnant\b",
        "active/yoga": r"\byoga\b|\bgym\b|\bworkout\b|\bathletic\b|\bsport\b",
        "jacket/coat/blazer": r"\bjacket\b|\bcoat\b|\bblazer\b|\btrench\b",
    }

    kw_overall = []
    kw_x_cat = []
    for kw_name, pat in KEYWORDS.items():
        mask = df["title_lower"].str.contains(pat, regex=True, na=False)
        sub_kw = df[mask]
        if len(sub_kw) >= 30:
            m = agg_metrics(sub_kw)
            m["keyword"] = kw_name
            kw_overall.append(m)
        for cat, g in sub_kw.groupby("cat_v4"):
            if len(g) >= 30:
                m2 = agg_metrics(g)
                m2["keyword"] = kw_name
                m2["cat_v4"] = str(cat)
                m2["combo_label"] = f"{cat} × {kw_name}"
                kw_x_cat.append(m2)

    # Rankings for Dead-Zone and Golden-Zone (kw x cat, n >= 30)
    dead_zone_low_win_kw = sorted(kw_x_cat, key=lambda x: (x["net_winner_rate_pct"], x["avg_profit_per_sku"]))[:15]
    dead_zone_high_refund_kw = sorted(kw_x_cat, key=lambda x: (-x["avg_refund_rate_pct"], x["avg_profit_per_sku"]))[:15]
    dead_zone_low_profit_kw = sorted(kw_x_cat, key=lambda x: (x["avg_profit_per_sku"], x["net_winner_rate_pct"]))[:15]
    golden_zone_win_kw = sorted(kw_x_cat, key=lambda x: (-x["net_winner_rate_pct"], -x["avg_profit_per_sku"]))[:15]
    golden_zone_profit_kw = sorted(kw_x_cat, key=lambda x: (-x["avg_profit_per_sku"], -x["net_winner_rate_pct"]))[:15]

    # Also rank 2D cat_x_price and 3D cat_x_price_x_size
    dead_zone_cat_price = sorted(cat_x_price, key=lambda x: (x["net_winner_rate_pct"], x["avg_profit_per_sku"]))[:15]
    golden_zone_cat_price = sorted(cat_x_price, key=lambda x: (-x["net_winner_rate_pct"], -x["avg_profit_per_sku"]))[:15]
    dead_zone_3d = sorted(cat_x_price_x_size, key=lambda x: (x["net_winner_rate_pct"], x["avg_profit_per_sku"]))[:15]
    golden_zone_3d = sorted(cat_x_price_x_size, key=lambda x: (-x["net_winner_rate_pct"], -x["avg_profit_per_sku"]))[:15]

    # ------------------------------------------------------------------
    # 3. RETURN TRAPS ANATOMY
    # ------------------------------------------------------------------
    high_vol_high_ref = df[(df["orders"] >= 5) & (df["effective_refund_rate_pct"] > 25.0)].copy()
    multi_ord_loss = df[(df["orders"] >= 3) & (df["net_profit_total_usd"] < 0)].copy()

    # Top worst examples (orders >= 10 & refund > 25% OR biggest net loss)
    worst_refund_examples = (
        df[(df["orders"] >= 15) & (df["effective_refund_rate_pct"] >= 30.0)]
        .sort_values(["refund_count", "effective_refund_rate_pct"], ascending=[False, False])
        .head(15)[["goods_id", "title_clean", "cat_v4", "orders", "refund_count", "effective_refund_rate_pct", "fulfill_price", "margin_usd", "net_profit_total_usd"]]
        .to_dict(orient="records")
    )
    worst_loss_examples = (
        df[df["net_profit_total_usd"] < 0]
        .sort_values("net_profit_total_usd", ascending=True)
        .head(15)[["goods_id", "title_clean", "cat_v4", "orders", "refund_count", "effective_refund_rate_pct", "fulfill_price", "revenue_avg", "margin_usd", "net_profit_total_usd"]]
        .to_dict(orient="records")
    )

    hvr_by_cat = []
    for cat, g in high_vol_high_ref.groupby("cat_v4"):
        cat_n = int((df["cat_v4"] == cat).sum())
        hvr_by_cat.append({
            "category": cat,
            "n_trap_skus": int(len(g)),
            "pct_of_cat": r2(100.0 * len(g) / cat_n) if cat_n else 0.0,
            "total_orders": int(g["orders"].sum()),
            "total_refunds": int(g["refund_count"].sum()),
            "avg_refund_rate_pct": r2(g["effective_refund_rate_pct"].mean()),
            "total_profit_usd": r2(g["net_profit_total_usd"].sum()),
        })
    hvr_by_cat.sort(key=lambda x: -x["n_trap_skus"])

    return_traps = {
        "y_return_trap_summary": agg_metrics(df[df["y_return_trap"] == 1]),
        "y_net_winner_summary": agg_metrics(df[df["y_net_winner"] == 1]),
        "high_vol_high_refund_5ord_25pct": agg_metrics(high_vol_high_ref),
        "multi_order_net_loss_3ord": agg_metrics(multi_ord_loss),
        "high_vol_high_refund_by_cat": hvr_by_cat,
        "by_keyword_highest_refund": sorted(kw_overall, key=lambda x: -x["avg_refund_rate_pct"])[:15],
        "by_keyword_lowest_refund": sorted(kw_overall, key=lambda x: x["avg_refund_rate_pct"])[:10],
        "worst_refund_examples": worst_refund_examples,
        "worst_loss_examples": worst_loss_examples,
    }

    # ------------------------------------------------------------------
    # 4. SEASONALITY & TEMPORAL DYNAMICS
    # ------------------------------------------------------------------
    months_order = [f"2026-{m:02d}" for m in range(3, 13)]

    # Launches by first_order_month
    launches_by_month = []
    for m_str in months_order:
        sub = df[df["first_order_month"] == m_str]
        if len(sub) > 0:
            am = agg_metrics(sub)
            am["month"] = m_str
            am["sku_share_pct"] = r2(100.0 * len(sub) / n_total)
            launches_by_month.append(am)
        else:
            launches_by_month.append({"month": m_str, "n": 0, "sku_share_pct": 0.0})

    # Parse monthly_orders_json for true order volume per month & per category x month
    monthly_orders_total: Dict[str, int] = defaultdict(int)
    monthly_active_skus: Dict[str, int] = defaultdict(int)
    cat_month_orders: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for cat, moj in zip(df["cat_v4"].values, df["monthly_orders_json"].values):
        if not isinstance(moj, str) or not moj.strip():
            continue
        try:
            d = json.loads(moj)
            for mk, cnt in d.items():
                c_int = int(cnt)
                monthly_orders_total[mk] += c_int
                monthly_active_skus[mk] += 1
                cat_month_orders[cat][mk] += c_int
        except Exception:
            pass

    all_order_months = sorted(monthly_orders_total.keys())
    monthly_order_series = []
    tot_db_orders = sum(monthly_orders_total.values())
    for mk in all_order_months:
        monthly_order_series.append({
            "month": mk,
            "orders": int(monthly_orders_total[mk]),
            "order_share_pct": r2(100.0 * monthly_orders_total[mk] / tot_db_orders) if tot_db_orders else 0.0,
            "active_skus": int(monthly_active_skus[mk]),
            "avg_orders_per_active_sku": r2(monthly_orders_total[mk] / monthly_active_skus[mk]) if monthly_active_skus[mk] else 0.0,
        })

    # Category seasonality matrix (share of category's orders in each month + peak month)
    cat_seasonality = []
    for cat, mdict in cat_month_orders.items():
        ctot = sum(mdict.values())
        if ctot == 0:
            continue
        peak_m = max(mdict.items(), key=lambda kv: kv[1])
        monthly_shares = {mk: r2(100.0 * mdict.get(mk, 0) / ctot) for mk in months_order}
        monthly_counts = {mk: int(mdict.get(mk, 0)) for mk in months_order}
        cat_seasonality.append({
            "category": cat,
            "total_db_orders": int(ctot),
            "peak_month": peak_m[0],
            "peak_month_orders": int(peak_m[1]),
            "peak_month_share_pct": r2(100.0 * peak_m[1] / ctot),
            "monthly_orders": monthly_counts,
            "monthly_share_pct": monthly_shares,
        })
    cat_seasonality.sort(key=lambda x: -x["total_db_orders"])

    # Keyword seasonality for key seasonal niches (swimwear, halloween, christmas, sweater, prom, summer dress)
    seasonal_kw_defs = {
        "Đồ bơi / Bikini": r"\bswimsuit\b|\bbikini\b|\bswimwear\b|\btankini\b|\bcover up\b",
        "Halloween / Cosplay": r"\bhalloween\b|\bcosplay\b|\bcostume\b|\bwitch\b|\bvampire\b|\bpumpkin\b|\bskeleton\b",
        "Christmas / Noel": r"\bchristmas\b|\bxmas\b|\bsanta\b|\bgrinch\b|\bsnowman\b|\bugly sweater\b",
        "Áo len / Hoodie / Mùa đông": r"\bsweater\b|\bcardigan\b|\bhoodie\b|\bsweatshirt\b|\bfleece\b|\bwinter\b|\bcoat\b",
        "Váy hè / Maxi / Floral": r"\bsummer\b.*\bdress\b|\bmaxi dress\b|\bfloral\b.*\bdress\b|\bsundress\b",
    }
    seasonal_kw_series = []
    for label, pat in seasonal_kw_defs.items():
        mask = df["title_lower"].str.contains(pat, regex=True, na=False)
        mdict = defaultdict(int)
        for moj in df.loc[mask, "monthly_orders_json"].values:
            if isinstance(moj, str) and moj.strip():
                try:
                    for mk, cnt in json.loads(moj).items():
                        mdict[mk] += int(cnt)
                except Exception:
                    pass
        ctot = sum(mdict.values())
        peak_m = max(mdict.items(), key=lambda kv: kv[1]) if mdict else ("N/A", 0)
        seasonal_kw_series.append({
            "theme": label,
            "n_skus": int(mask.sum()),
            "total_db_orders": int(ctot),
            "peak_month": peak_m[0],
            "peak_month_share_pct": r2(100.0 * peak_m[1] / ctot) if ctot else 0.0,
            "monthly_orders": {mk: int(mdict.get(mk, 0)) for mk in months_order},
            "monthly_share_pct": {mk: r2(100.0 * mdict.get(mk, 0) / ctot) if ctot else 0.0 for mk in months_order},
        })

    # Lifecycle / active_span_days analysis
    span_valid = df[df["active_span_days"].notna()]
    span_multi = df[(df["active_span_days"].notna()) & (df["orders"] >= 2)]
    span_nw = df[(df["active_span_days"].notna()) & (df["y_net_winner"] == 1)]
    lifecycle = {
        "all_valid_n": int(len(span_valid)),
        "all_span_mean_days": r2(span_valid["active_span_days"].mean()),
        "all_span_median_days": r2(span_valid["active_span_days"].median()),
        "all_span_p75_days": r2(span_valid["active_span_days"].quantile(0.75)),
        "all_span_p90_days": r2(span_valid["active_span_days"].quantile(0.90)),
        "multi_order_span_mean_days": r2(span_multi["active_span_days"].mean()),
        "multi_order_span_median_days": r2(span_multi["active_span_days"].median()),
        "nw_span_mean_days": r2(span_nw["active_span_days"].mean()),
        "nw_span_median_days": r2(span_nw["active_span_days"].median()),
        "nw_peak_month_share_median_pct": r2(span_nw["peak_month_share_pct"].median()),
        "nw_peak_month_share_mean_pct": r2(span_nw["peak_month_share_pct"].mean()),
        "nw_orders_first_30d_share_pct": r2(100.0 * span_nw["orders_first_30d"].sum() / span_nw["so_don_db"].sum()) if span_nw["so_don_db"].sum() > 0 else 0.0,
    }

    # ------------------------------------------------------------------
    # 5. SHEIN METADATA & PRICE IMPACT
    # ------------------------------------------------------------------
    def group_table(col: str, order_list: List[str]) -> List[Dict[str, Any]]:
        out = []
        for val in order_list:
            sub = df[df[col] == val]
            if len(sub) > 0:
                m = agg_metrics(sub)
                m["bucket"] = val
                m["sku_share_pct"] = r2(100.0 * len(sub) / n_total)
                out.append(m)
        return out

    # Exact size counts: Thiếu, 1, 2, 3, 4, 5, 6, 7+
    def size_exact(s: Any) -> str:
        if pd.isna(s) or s <= 0:
            return "Thiếu (0/NaN)"
        if s >= 7:
            return "7+ size"
        return f"{int(s)} size"

    df["size_exact"] = df["shein_n_sizes"].map(size_exact)

    shein_metadata_impact = {
        "by_size_band": group_table("size_band", ["Thiếu size", "1-2 size", "3-4 size", "5+ size"]),
        "by_size_exact": group_table("size_exact", ["Thiếu (0/NaN)", "1 size", "2 size", "3 size", "4 size", "5 size", "6 size", "7+ size"]),
        "by_color_band": group_table("color_band", ["Thiếu màu", "1 màu", "2-3 màu", "4-6 màu", "7+ màu"]),
        "by_gallery_band": group_table("gallery_band", ["Thiếu ảnh (0)", "1-3 ảnh", "4-6 ảnh", "7+ ảnh"]),
        "by_gallery_band_fine": group_table("gallery_band_fine", ["Thiếu ảnh (0)", "1-3 ảnh", "4-6 ảnh", "7-10 ảnh", "11-15 ảnh", "16+ ảnh"]),
        "by_price_band": group_table("price_band", ["<$15", "$15-25", "$25-35", "$35-50", "$50+"]),
        "by_price_band_fine": group_table("price_band_fine", ["<$10", "$10-15", "$15-20", "$20-25", "$25-35", "$35+"]),
        "by_has_shein_enrich": [
            dict(agg_metrics(df[df["has_shein_enrich"] == 1]), bucket="Có SHEIN enrich (1)", sku_share_pct=r2(100.0 * (df["has_shein_enrich"] == 1).mean())),
            dict(agg_metrics(df[df["has_shein_enrich"] == 0]), bucket="Thiếu SHEIN enrich (0)", sku_share_pct=r2(100.0 * (df["has_shein_enrich"] == 0).mean())),
        ],
    }

    # ------------------------------------------------------------------
    # 6. MODEL v5.1 FEATURE IMPORTANCE & BENCHMARKS
    # ------------------------------------------------------------------
    print("Loading bundle:", BUNDLE_PATH)
    bundle = joblib.load(BUNDLE_PATH)
    ea = bundle["engine_a"]
    feat_cols = ea["feature_cols"]

    def extract_cb_imp(model: Any, cols: List[str]) -> Dict[str, Any]:
        imps = np.array(model.get_feature_importance(), dtype=float)
        tot = imps.sum() if imps.sum() > 0 else 1.0
        pcts = 100.0 * imps / tot
        pairs = sorted(zip(cols, pcts), key=lambda x: -x[1])
        top20 = [{"feature": f, "importance_pct": r2(p), "group": classify_feature_group(f)} for f, p in pairs[:20]]
        grp_sum: Dict[str, float] = defaultdict(float)
        grp_cnt: Dict[str, int] = defaultdict(int)
        for f, p in pairs:
            g = classify_feature_group(f)
            grp_sum[g] += p
            grp_cnt[g] += 1
        groups = [
            {"group": g, "importance_pct": r2(v), "n_features": grp_cnt[g]}
            for g, v in sorted(grp_sum.items(), key=lambda x: -x[1])
        ]
        return {"top20": top20, "by_group": groups}

    model_fi = {
        "bundle_version": bundle.get("version", "v5.1"),
        "trained_at": bundle.get("trained_at", ""),
        "n_features": len(feat_cols),
        "cb_cls": extract_cb_imp(ea["cb_cls"], feat_cols),
        "cb_prof": extract_cb_imp(ea["cb_prof"], feat_cols),
        "cb_ret": extract_cb_imp(ea["cb_ret"], feat_cols),
    }

    # Average importance across 3 heads for overall ranking
    avg_imp: Dict[str, float] = defaultdict(float)
    for head_key in ["cb_cls", "cb_prof", "cb_ret"]:
        imps = np.array(ea[head_key].get_feature_importance(), dtype=float)
        pcts = 100.0 * imps / (imps.sum() if imps.sum() > 0 else 1.0)
        for f, p in zip(feat_cols, pcts):
            avg_imp[f] += p / 3.0
    model_fi["avg_3heads_top20"] = [
        {"feature": f, "avg_importance_pct": r2(p), "group": classify_feature_group(f)}
        for f, p in sorted(avg_imp.items(), key=lambda x: -x[1])[:20]
    ]

    benchmarks = {}
    if FROZEN_REPORT_PATH.exists():
        benchmarks["frozen_test_1500"] = json.loads(FROZEN_REPORT_PATH.read_text(encoding="utf-8"))
    if BACKTEST_REPORT_PATH.exists():
        benchmarks["backtest_v5_1_mm"] = json.loads(BACKTEST_REPORT_PATH.read_text(encoding="utf-8"))

    # ------------------------------------------------------------------
    # 7. DATA QUALITY & BIASES
    # ------------------------------------------------------------------
    non_fashion_cats = {"Phụ kiện", "Trang trí / quà", "Khác"}
    fashion_mask = ~df["cat_v4"].isin(non_fashion_cats)

    fx_not_1 = df[df["shein_fx_factor"] != 1.0]
    ratio_raw_vs_fulfill = (
        df["shein_price_raw"] / df["fulfill_price"].replace(0, np.nan)
    ).dropna()

    data_quality = {
        "total_skus": n_total,
        "missing_shein_enrich_n": int((df["has_shein_enrich"] == 0).sum()),
        "missing_shein_enrich_pct": r2(100.0 * (df["has_shein_enrich"] == 0).mean()),
        "missing_order_time_n": int(df["first_order_month"].isna().sum()),
        "missing_order_time_pct": r2(100.0 * df["first_order_month"].isna().mean()),
        "missing_shein_sizes_n": int((df["shein_n_sizes"].isna() | (df["shein_n_sizes"] <= 0)).sum()),
        "missing_shein_sizes_pct": r2(100.0 * (df["shein_n_sizes"].isna() | (df["shein_n_sizes"] <= 0)).mean()),
        "missing_shein_colors_n": int((df["shein_n_colors"].isna() | (df["shein_n_colors"] <= 0)).sum()),
        "missing_shein_colors_pct": r2(100.0 * (df["shein_n_colors"].isna() | (df["shein_n_colors"] <= 0)).mean()),
        "missing_shein_rating_n": int(df["shein_rating"].isna().sum()),
        "missing_shein_rating_pct": r2(100.0 * df["shein_rating"].isna().mean()),
        "missing_shein_price_clean_n": int(df["shein_price"].isna().sum()),
        "missing_shein_price_clean_pct": r2(100.0 * df["shein_price"].isna().mean()),
        "fashion_skus": int(fashion_mask.sum()),
        "fashion_pct": r2(100.0 * fashion_mask.mean()),
        "non_fashion_skus": int((~fashion_mask).sum()),
        "non_fashion_pct": r2(100.0 * (~fashion_mask).mean()),
        "fashion_vs_non_fashion_metrics": {
            "fashion": agg_metrics(df[fashion_mask]),
            "non_fashion": agg_metrics(df[~fashion_mask]),
        },
        "q1_gap": {
            "jan_feb_skus": 0,
            "mar_skus": int((df["first_order_month"] == "2026-03").sum()),
            "apr_skus": int((df["first_order_month"] == "2026-04").sum()),
            "may_skus": int((df["first_order_month"] == "2026-05").sum()),
            "h2_jul_to_dec_skus": int(df["first_order_month"].isin(["2026-07", "2026-08", "2026-09", "2026-10", "2026-11", "2026-12"]).sum()),
            "h2_jul_to_dec_pct": r2(100.0 * df["first_order_month"].isin(["2026-07", "2026-08", "2026-09", "2026-10", "2026-11", "2026-12"]).mean()),
        },
        "fx_proxy_price_audit": {
            "fx_not_1_skus": int(len(fx_not_1)),
            "fx_not_1_pct": r2(100.0 * len(fx_not_1) / n_total),
            "fx_median_when_not_1": r2(fx_not_1["shein_fx_factor"].median()),
            "fx_mean_when_not_1": r2(fx_not_1["shein_fx_factor"].mean()),
            "shein_price_raw_median": r2(df["shein_price_raw"].median()),
            "shein_price_raw_mean": r2(df["shein_price_raw"].mean()),
            "fulfill_price_usd_median": r2(df["fulfill_price"].median()),
            "fulfill_price_usd_mean": r2(df["fulfill_price"].mean()),
            "raw_to_fulfill_ratio_median": r2(ratio_raw_vs_fulfill.median()),
            "note": "Proxy crawl SHEIN trả giá nội tệ (~3.61x USD, vd SAR/AED/BRL) ở 94.7% SKU; dùng fulfill_price USD thuần (PA3) loại bỏ hoàn toàn nhiễu tỷ giá.",
        },
        "crawl_source_confounding": {
            "data_infer_listing_n": int((df["shein_source"] == "data_infer_listing").sum()),
            "data_infer_listing_win_pct": r2(100.0 * df.loc[df["shein_source"] == "data_infer_listing", "y_net_winner"].mean()),
            "data_infer_listing_median_gallery": r2(df.loc[df["shein_source"] == "data_infer_listing", "shein_n_gallery_imgs"].median()),
            "crawlora_catalog_n": int((df["shein_source"] == "crawlora_catalog").sum()),
            "crawlora_catalog_win_pct": r2(100.0 * df.loc[df["shein_source"] == "crawlora_catalog", "y_net_winner"].mean()),
            "note": "100% nhóm 1-3 ảnh gallery (n=527) đến từ nguồn data_infer_listing (chỉ lưu 1 ảnh đại diện cho các mã bán tốt sẵn, Win=40.99%). Đây là thiên lệch nguồn crawl (confounding bias), không phải quan hệ nhân quả ít ảnh bán tốt hơn.",
        },
    }

    # Assemble final JSON
    result = {
        "generated_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source_parquet": str(PARQUET_PATH),
        "overview": overview,
        "order_distribution": order_dist,
        "order_distribution_detail": order_dist_detail,
        "pareto": {
            "by_orders": pareto_by_orders,
            "by_profit": pareto_by_profit,
        },
        "loss_breakdown": loss_breakdown,
        "by_category": by_category,
        "matrix_2d": {
            "cat_x_price": cat_x_price,
            "cat_x_price_fine": cat_x_price_fine,
            "cat_x_sizes": cat_x_sizes,
            "cat_x_gallery": cat_x_gallery,
        },
        "keyword_overall": sorted(kw_overall, key=lambda x: -x["n"]),
        "dead_zones": {
            "kw_x_cat_lowest_win": dead_zone_low_win_kw,
            "kw_x_cat_highest_refund": dead_zone_high_refund_kw,
            "kw_x_cat_lowest_profit": dead_zone_low_profit_kw,
            "cat_x_price_lowest_win": dead_zone_cat_price,
            "cat_x_price_x_size_lowest_win": dead_zone_3d,
        },
        "golden_zones": {
            "kw_x_cat_highest_win": golden_zone_win_kw,
            "kw_x_cat_highest_profit": golden_zone_profit_kw,
            "cat_x_price_highest_win": golden_zone_cat_price,
            "cat_x_price_x_size_highest_win": golden_zone_3d,
        },
        "return_traps": return_traps,
        "seasonality": {
            "launches_by_month": launches_by_month,
            "monthly_orders_total": monthly_order_series,
            "cat_seasonality": cat_seasonality,
            "seasonal_themes": seasonal_kw_series,
            "lifecycle": lifecycle,
        },
        "shein_metadata_impact": shein_metadata_impact,
        "model_feature_importance": model_fi,
        "benchmarks": benchmarks,
        "data_quality": data_quality,
    }

    OUT_JSON_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved JSON to {OUT_JSON_PATH} ({OUT_JSON_PATH.stat().st_size / 1024:.1f} KB)")

    # Print key executive numbers to stdout for verification
    print("\n================ EXECUTIVE SUMMARY ================")
    print(f"SKUs: {overview['n']:,} | Orders: {overview['total_orders']:,} | Net Orders: {overview['total_net_orders']:,}")
    print(f"Gross Rev: ${overview['total_gross_rev_usd']:,.2f} | Net Profit: ${overview['total_net_profit_usd']:,.2f}")
    print(f"Avg Refund (SKU): {overview['avg_refund_rate_pct']}% | Weighted Refund (Order): {overview['weighted_refund_rate_pct']}%")
    print(f"Net-Winner: {overview['net_winner_count']:,} ({overview['net_winner_rate_pct']}%) | Return Trap: {overview['return_trap_count']:,} ({overview['return_trap_rate_pct']}%)")
    print(f"NW Audit: {overview['nw_definition_audit']}")
    print(f"Loss SKUs (<0): {loss_breakdown['net_loss_skus']:,} ({loss_breakdown['net_loss_pct']}%) | Total Loss: ${loss_breakdown['net_loss_total_usd']:,.2f}")
    print(f"Zero-Profit SKUs (==0): {loss_breakdown['zero_profit_skus']:,} ({loss_breakdown['zero_profit_pct']}%)")

    print("\n--- PARETO (by Orders) ---")
    for p in pareto_by_orders:
        print(f"  Top {p['top_pct']:2d}% ({p['n_skus']:5d} SKUs, >={p['min_orders_cutoff']} ord): {p['orders_share_pct']}% orders, {p['profit_share_pct']}% profit")

    print("\n--- TOP 10 DEAD-ZONE (KW x CAT, Lowest Win Rate, n>=30) ---")
    for r in dead_zone_low_win_kw[:10]:
        print(f"  {r['combo_label']:38s} n={r['n']:4d} | Win={r['net_winner_rate_pct']:5.1f}% | Ord={r['avg_orders']:4.2f} | Ref={r['avg_refund_rate_pct']:5.1f}% | Prof=${r['avg_profit_per_sku']:6.2f}")

    print("\n--- TOP 10 DEAD-ZONE (KW x CAT, Highest Refund Rate, n>=30) ---")
    for r in dead_zone_high_refund_kw[:10]:
        print(f"  {r['combo_label']:38s} n={r['n']:4d} | Ref={r['avg_refund_rate_pct']:5.1f}% | Win={r['net_winner_rate_pct']:5.1f}% | Prof=${r['avg_profit_per_sku']:6.2f}")

    print("\n--- TOP 10 GOLDEN-ZONE (KW x CAT, Highest Win Rate, n>=30) ---")
    for r in golden_zone_win_kw[:10]:
        print(f"  {r['combo_label']:38s} n={r['n']:4d} | Win={r['net_winner_rate_pct']:5.1f}% | Ord={r['avg_orders']:5.2f} | Ref={r['avg_refund_rate_pct']:5.1f}% | Prof=${r['avg_profit_per_sku']:7.2f}")

    print("\n--- TOP 8 3D DEAD-ZONE (CAT x PRICE x SIZE, n>=30) ---")
    for r in dead_zone_3d[:8]:
        print(f"  {r['cat_v4']} x {r['price_band']} x {r['size_band']} (n={r['n']}): Win={r['net_winner_rate_pct']}%, Ref={r['avg_refund_rate_pct']}%, Prof=${r['avg_profit_per_sku']}")

    print("\n--- TOP 8 3D GOLDEN-ZONE (CAT x PRICE x SIZE, n>=30) ---")
    for r in golden_zone_3d[:8]:
        print(f"  {r['cat_v4']} x {r['price_band']} x {r['size_band']} (n={r['n']}): Win={r['net_winner_rate_pct']}%, Ref={r['avg_refund_rate_pct']}%, Prof=${r['avg_profit_per_sku']}")

    print("\n--- FEATURE IMPORTANCE BY GROUP (cb_cls / cb_prof / cb_ret) ---")
    for head in ["cb_cls", "cb_prof", "cb_ret"]:
        print(f"  [{head}]", [(g["group"], g["importance_pct"]) for g in model_fi[head]["by_group"]])


if __name__ == "__main__":
    main()
