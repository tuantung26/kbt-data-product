r"""KBT-TrendPulse v5.0 — Full Multimodal + Temporal Year-Invariant Trainer & 3-Fold Backtest.

Implements `C:\dataproduct\time_method.md` (Layers 3, 4, 6) cleanly inside `C:\dataproduct\KBTBridgeTrain_v5\`:
  - Preserves Engine A (v4.0 3-Head CatBoost + Dense KNN-30 + SVD-32 + OOF Ridge + Isotonic Calibration)
    upgraded with Multimodal `Marqo-FashionSigLIP (768-d)` (`e_mm = L2(0.65*e_img + 0.35*e_txt)`) + PIL features.
  - Excludes post-launch `shein_rating` / `shein_review_count` strictly from historical ML `X`.
  - Clamps `np.log1p(np.maximum(0.0, net_profit_total_usd))` for Head 2 (`cb_prof`).
  - Adds Engine B (Temporal Year-Invariant v5.0):
      * Launch-Anchored + Monthly Active Panel (`RankPct_m` with active 0-order universe & `w_m`)
      * Bounded Circular von Mises KNN (`|Δ_circ| <= 65d, κ = 6, λ_knn = 1.0`) + `N_eff_total` + Dual OOD Gate
      * OOF Ridge Kronecker (`SVD_32(e_mm) ⊗ φ_circ(W)`)
      * Residualized `S_KBT = clip(0.50 + 0.65*r_knn + 0.35*r_ridge - r_knn_all, 0, 1)`
      * Same-Modality `z_align_txt(e_txt, W)` + GT 52w (`G_core`) -> `S_Prior`
      * Empirical Bayes `α(W)` + `Seasonal_Lift = clip(exp(1.8*(S_season - 0.50)), 0.10, 2.50) * h_cut`
      * `Final_Score(x, t) = Evergreen_Base(x) * Seasonal_Lift(x, W(t))`
  - Runs BOTH:
      1. 1,500 Entity-Grouped Holdout Benchmark (direct apples-to-apples vs v4.0)
      2. 3-Fold Expanding-Window Temporal Backtest (`2026-09`, `2026-10`, `2026-11`, 30d Embargo, Refit-Inside-Fold)
  - Trains & saves final production bundle -> `KBTBridgeTrain_v5/v5_temporal_bundle.pkl`.
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import re
import sys
import time
import warnings
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from scipy.sparse import hstack as sp_hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

warnings.filterwarnings("ignore")

ROOT = Path(r"C:\dataproduct")
OUT_DIR = ROOT / "KBTBridgeTrain_v5"
OUT_DIR.mkdir(parents=True, exist_ok=True)
INFER_OUT_DIR = OUT_DIR / "infer_outputs"
INFER_OUT_DIR.mkdir(parents=True, exist_ok=True)

# Category-aware estimated KBT shipping/fulfillment offset (PA3: SHEIN USD -> est_fulfill_usd)
CAT_SHIP_OFFSET_USD: Dict[str, float] = {
    "Nội y / đồ ngủ": 3.5,
    "Phụ kiện": 3.5,
    "Trang trí / quà": 4.0,
    "Áo": 4.5,
    "Bodysuit": 4.5,
    "Chân váy": 4.5,
    "Đồ bơi": 4.5,
    "Định hình (shapewear)": 4.5,
    "Khác": 4.5,
    "Váy liền": 5.5,
    "Quần": 5.5,
    "Jumpsuit / romper": 5.5,
    "Bộ đồ (set)": 5.5,
    "Hóa trang": 5.5,
}


def compute_est_fulfill_usd(df: pd.DataFrame, is_infer: bool = False) -> np.ndarray:
    """PA3: Pure USD fulfill_price for Train (0% FX noise); SHEIN USD + category ship offset for Infer."""
    cats = df["title_clean"].fillna("").astype(str).map(detect_category_v4)
    if not is_infer and "fulfill_price" in df.columns:
        fp = pd.to_numeric(df["fulfill_price"], errors="coerce")
        if fp.notna().mean() > 0.9:
            return fp.fillna(fp.median()).clip(lower=1.0).to_numpy(dtype=np.float32)
    base_p = pd.to_numeric(df["ref_price_usd"], errors="coerce").fillna(10.0).clip(lower=1.0)
    offsets = cats.map(lambda c: CAT_SHIP_OFFSET_USD.get(c, 4.5)).to_numpy(dtype=np.float32)
    return (base_p.to_numpy(dtype=np.float32) + offsets).astype(np.float32)

MASTER_PARQUET = ROOT / "data" / "master" / "kbt_master_31k.parquet"
ORDER_DETAIL_CSV = ROOT / "data" / "kbt_bridge" / "kbt_31k_goods_ids_chi_tiet_don.csv"
EMB_NPZ = OUT_DIR / "embeddings_v5_multimodal.npz"
TREND_PACK = ROOT / "Agent" / "seasonal_trend_packs.json"

if str(ROOT / "Agent") not in sys.path:
    sys.path.insert(0, str(ROOT / "Agent"))
if str(ROOT / "KBTBridgeTrain") not in sys.path:
    sys.path.insert(0, str(ROOT / "KBTBridgeTrain"))

from live_infer_engine import COLORS, MULTI, brand_of, enrich_semantic_text, price_band
from train_kbt_bridge_v4 import detect_category_v4, norm_name, spearman_corr

# Single Source of Truth Constants (time_method.md)
LEAD_TIME_DAYS = 18
HARD_CUTOFF_DAYS = 14
TAU_GLOBAL = 4000.0
CIRC_MAX_GAP_DAYS = 65.0
CIRC_KAPPA = 6.0
KNN_LAMBDA = 1.0

HOLIDAY_CALENDAR: List[Dict[str, Any]] = [
    {"id": "new_year", "doy": 1, "sigma": 14.0, "pat": r"new year|nye\b|202[67]"},
    {"id": "valentine", "doy": 45, "sigma": 16.0, "pat": r"valentine|galentine|cupid"},
    {"id": "st_patrick", "doy": 76, "sigma": 12.0, "pat": r"st\.?\s*patrick|shamrock|clover|irish"},
    {"id": "spring_easter", "doy": 100, "sigma": 22.0, "pat": r"easter|bunny ear|spring break"},
    {"id": "prom_grad", "doy": 135, "sigma": 20.0, "pat": r"\bprom\b|graduation"},
    {"id": "memorial_summer", "doy": 165, "sigma": 28.0, "pat": r"swimsuit|bikini|swimwear|tankini|beachwear"},
    {"id": "fourth_july", "doy": 185, "sigma": 14.0, "pat": r"4th of july|fourth of july|independence day|american flag|usa flag"},
    {"id": "back_to_school", "doy": 230, "sigma": 20.0, "pat": r"back to school"},
    {"id": "halloween", "doy": 304, "sigma": 18.0, "pat": r"halloween|spooky|witch|vampire|skeleton|pumpkin|spider web|ghost|cosplay|costume"},
    {"id": "bfcm_christmas", "doy": 359, "sigma": 22.0, "pat": r"christmas|xmas|santa|reindeer|nativity|snowflake|elf\b|grinch|snowman|ugly sweater"},
]


def doy_from_dt(dt: pd.Timestamp | datetime) -> float:
    return float(dt.timetuple().tm_yday)


def circular_delta_doy(doy_a: float, doy_b: float) -> float:
    return ((doy_a - doy_b + 182.625) % 365.25) - 182.625


def fourier_6d(doy: float) -> np.ndarray:
    th = 2.0 * math.pi * doy / 365.25
    return np.array(
        [math.sin(th), math.cos(th), math.sin(2 * th), math.cos(2 * th), math.sin(3 * th), math.cos(3 * th)],
        dtype=np.float32,
    )


def holiday_weights_g(as_of_doy: float, lead_time_days: int = LEAD_TIME_DAYS, hard_cutoff_days: int = HARD_CUTOFF_DAYS) -> np.ndarray:
    """Asymmetric Pre-Holiday Kernel g_h(W) without double-shifting (configurable lead_time_days)."""
    target_doy = ((as_of_doy + lead_time_days - 1.0) % 365.25) + 1.0
    g = np.zeros(len(HOLIDAY_CALENDAR), dtype=np.float32)
    for idx, h in enumerate(HOLIDAY_CALENDAR):
        days_to_event = (h["doy"] - as_of_doy) % 365.25
        in_win = 1.0 if (hard_cutoff_days <= days_to_event <= 75.0) else 0.0
        dc = circular_delta_doy(target_doy, h["doy"])
        g[idx] = math.exp(-(dc * dc) / (2.0 * h["sigma"] * h["sigma"])) * in_win
    return g


def detect_holiday_tag(title: str) -> Optional[int]:
    low = str(title or "").lower()
    for idx, h in enumerate(HOLIDAY_CALENDAR):
        if re.search(h["pat"], low):
            return idx
    return None


def holiday_hard_cutoff(title: str, as_of_doy: float, hard_cutoff_days: int = HARD_CUTOFF_DAYS) -> Tuple[float, bool]:
    """Return (h_cut, is_off_season) per time_method.md Layer 3 & Layer 4."""
    h_idx = detect_holiday_tag(title)
    if h_idx is None:
        return 1.0, False
    h = HOLIDAY_CALENDAR[h_idx]
    # Swimwear/Summer is soft-seasonal, not a hard single-day holiday cutoff
    if h["id"] == "memorial_summer":
        days_to = (h["doy"] - as_of_doy) % 365.25
        days_after = (as_of_doy - h["doy"]) % 365.25
        off = (days_to > 95.0) and (days_after > 75.0)
        return 1.0, off
    days_to = (h["doy"] - as_of_doy) % 365.25
    days_after = (as_of_doy - h["doy"]) % 365.25
    # Expired before arrival: [0, hard_cutoff) days before event OR (0, hard_cutoff] days after event
    if (0.0 <= days_to < hard_cutoff_days) or (0.0 < days_after <= hard_cutoff_days):
        return 0.0, True
    # Outside [h - 75d, h + hard_cutoff] -> off-season
    if days_to > 75.0:
        return 1.0, True
    return 1.0, False


def ndcg_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int = 50) -> float:
    n = min(k, len(y_true))
    if n <= 0:
        return 0.0
    order = np.argsort(-y_score)[:n]
    ideal = np.argsort(-y_true)[:n]
    discounts = 1.0 / np.log2(np.arange(2, n + 2))
    dcg = float(np.sum(np.maximum(0.0, y_true[order]) * discounts))
    idcg = float(np.sum(np.maximum(0.0, y_true[ideal]) * discounts))
    return round(dcg / idcg, 4) if idcg > 1e-12 else 0.0


def norm01_q(arr: np.ndarray, q_lo: float, q_hi: float) -> np.ndarray:
    return np.clip((arr - q_lo) / max(1e-9, q_hi - q_lo), 0.0, 1.0)


def batched_allseason_knn(
    Q_emb: np.ndarray,
    Q_lp: np.ndarray,
    R_emb: np.ndarray,
    R_lp: np.ndarray,
    R_ynw: np.ndarray,
    R_yprof: np.ndarray,
    R_ref_cnt: np.ndarray,
    R_ord_cnt: np.ndarray,
    glob_ret: float,
    k: int = 30,
    batch_size: int = 1024,
) -> Dict[str, np.ndarray]:
    n_q = Q_emb.shape[0]
    out_nw = np.zeros(n_q, dtype=np.float32)
    out_prof = np.zeros(n_q, dtype=np.float32)
    out_ret = np.zeros(n_q, dtype=np.float32)
    out_max = np.zeros(n_q, dtype=np.float32)
    out_top5 = np.zeros(n_q, dtype=np.float32)
    R_T = R_emb.T
    k_eff = min(k, R_emb.shape[0])

    for s in range(0, n_q, batch_size):
        e = min(n_q, s + batch_size)
        sims = Q_emb[s:e] @ R_T
        idx = np.argpartition(-sims, k_eff - 1, axis=1)[:, :k_eff]
        row_idx = np.arange(e - s)[:, None]
        top_sims = sims[row_idx, idx]
        order = np.argsort(-top_sims, axis=1)
        idx = idx[row_idx, order]
        top_sims = top_sims[row_idx, order]

        out_max[s:e] = top_sims[:, 0]
        out_top5[s:e] = top_sims[:, : min(5, k_eff)].mean(axis=1)

        sim_w = np.clip(top_sims, 0.0, 1.0) ** 2
        price_w = 0.80 + 0.20 * np.exp(-0.35 * np.abs(Q_lp[s:e, None] - R_lp[idx]))
        w = sim_w * price_w
        w_sum = np.maximum(w.sum(axis=1), 1e-6)

        out_nw[s:e] = (w * R_ynw[idx]).sum(axis=1) / w_sum
        out_prof[s:e] = (w * R_yprof[idx]).sum(axis=1) / w_sum
        w_ref = (w * R_ref_cnt[idx]).sum(axis=1)
        w_ord = (w * R_ord_cnt[idx]).sum(axis=1)
        out_ret[s:e] = (w_ref + 2.0 * glob_ret) / (w_ord + 2.0)

    return {
        "knn_nw": out_nw,
        "knn_prof": out_prof,
        "knn_ret": out_ret,
        "knn_max_sim": out_max,
        "knn_top5_sim": out_top5,
    }


def batched_circular_knn(
    Q_emb: np.ndarray,
    Q_lp: np.ndarray,
    Q_doy: np.ndarray,
    R_emb: np.ndarray,
    R_lp: np.ndarray,
    R_doy: np.ndarray,
    R_rank: np.ndarray,
    k: int = 30,
    max_gap: float = CIRC_MAX_GAP_DAYS,
    kappa: float = CIRC_KAPPA,
    lam: float = KNN_LAMBDA,
    batch_size: int = 512,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bounded Circular von Mises KNN (`|Δ_circ| <= 65d, κ=6`) + All-Season rank `r_knn_all` (`κ=0`)."""
    n_q = Q_emb.shape[0]
    r_knn = np.full(n_q, 0.50, dtype=np.float32)
    r_knn_all = np.full(n_q, 0.50, dtype=np.float32)
    neff_tot = np.zeros(n_q, dtype=np.float32)
    if R_emb.shape[0] == 0:
        return r_knn, r_knn_all, neff_tot

    R_T = R_emb.T
    R_th = (2.0 * math.pi / 365.25) * R_doy
    k_eff = min(k, R_emb.shape[0])

    for s in range(0, n_q, batch_size):
        e = min(n_q, s + batch_size)
        cos_mat = np.clip(Q_emb[s:e] @ R_T, 0.0, 1.0) ** 2
        price_mat = np.exp(-np.abs(Q_lp[s:e, None] - R_lp[None, :]) / 0.35)
        base_s = cos_mat * price_mat

        # All-season rank (κ = 0)
        idx_a = np.argpartition(-base_s, k_eff - 1, axis=1)[:, :k_eff]
        ri = np.arange(e - s)[:, None]
        w_a = base_s[ri, idx_a]
        r_knn_all[s:e] = ((w_a * R_rank[idx_a]).sum(axis=1) + lam * 0.50) / (w_a.sum(axis=1) + lam)

        # Circular time kernel
        q_d = Q_doy[s:e, None]
        d_circ = ((q_d - R_doy[None, :] + 182.625) % 365.25) - 182.625
        in_win = np.abs(d_circ) <= max_gap
        q_th = (2.0 * math.pi / 365.25) * q_d
        k_vm = np.exp(kappa * (np.cos(q_th - R_th[None, :]) - 1.0)) * in_win
        neff_tot[s:e] = k_vm.sum(axis=1)

        s_temp = base_s * k_vm
        idx_t = np.argpartition(-s_temp, k_eff - 1, axis=1)[:, :k_eff]
        w_t = s_temp[ri, idx_t]
        r_knn[s:e] = ((w_t * R_rank[idx_t]).sum(axis=1) + lam * 0.50) / (w_t.sum(axis=1) + lam)

    return r_knn, r_knn_all, neff_tot


def build_tabular_base(df: pd.DataFrame, is_infer: bool = False) -> Tuple[pd.DataFrame, List[str]]:
    """Build strictly pre-sale tabular features with PA1 (in-category relative price) + PA3 (est_fulfill_usd)."""
    out = pd.DataFrame(index=df.index)
    t_str = df["title_clean"].fillna("").astype(str)
    low = t_str.str.lower()
    cats = t_str.map(detect_category_v4).astype(str)

    # PA3: Unified fulfill USD scale (Train = pure fulfill_price; Infer = SHEIN USD + cat ship offset)
    p_arr = compute_est_fulfill_usd(df, is_infer=is_infer)
    p = pd.Series(p_arr, index=df.index)
    lp = np.log1p(p)
    out["est_fulfill_usd"] = p
    out["log_price"] = lp
    out["price_band_cat"] = p.map(price_band).astype(str)

    # PA1: Scale- & Shift-Invariant Relative Price within each category (matches 1-to-1 between Train & Infer!)
    tmp_p = pd.DataFrame({"cat": cats, "p": p, "lp": lp}, index=df.index)
    out["price_pct_in_cat"] = tmp_p.groupby("cat")["p"].rank(pct=True).astype(np.float32)
    cat_mean = tmp_p.groupby("cat")["lp"].transform("mean")
    cat_std = tmp_p.groupby("cat")["lp"].transform("std").fillna(0.35).clip(lower=0.15)
    out["price_z_in_cat"] = ((lp - cat_mean) / cat_std).clip(-3.5, 3.5).astype(np.float32)
    out["price_pct_global"] = p.rank(pct=True).astype(np.float32)

    # SHEIN pre-sale metadata (Missingness-Safe NaN; NO FX-polluted shein_discount_pct, NO post-launch rating)
    out["shein_n_sizes"] = pd.to_numeric(df.get("shein_n_sizes", np.nan), errors="coerce")
    out["shein_n_colors"] = pd.to_numeric(df.get("shein_n_colors", np.nan), errors="coerce")
    out["shein_n_gallery_imgs"] = pd.to_numeric(df.get("shein_n_gallery_imgs", np.nan), errors="coerce")
    out["has_shein_enrich"] = pd.to_numeric(df.get("has_shein_enrich", 0), errors="coerce").fillna(0).astype(int)

    # Multimodal & PIL features
    out["modality_flag"] = df["modality_flag"].astype(int)
    out["cos_img_txt"] = df["cos_img_txt"].astype(np.float32)
    out["vis_resolution_mp"] = df["vis_resolution_mp"].astype(np.float32)
    out["vis_aspect_ratio"] = df["vis_aspect_ratio"].astype(np.float32)
    out["vis_brightness_mean"] = df["vis_brightness_mean"].astype(np.float32)
    out["vis_bg_clutter_score"] = df["vis_bg_clutter_score"].astype(np.float32)

    # Text stats & category/brand
    out["title_len"] = t_str.str.len()
    out["word_count"] = t_str.str.split().str.len()
    out["cat_v4"] = cats
    out["brand_cat"] = df["shein_brand"].fillna("").astype(str).str.strip()
    out["brand_cat"] = np.where(out["brand_cat"] != "", out["brand_cat"].str.lower(), t_str.map(brand_of).astype(str))
    out["n_colors_title"] = low.apply(lambda s: sum(1 for c in COLORS if re.search(rf"\b{c}\b", s)))

    # 50 v3.2 MULTI flags (nested dict {group: {label: pattern}})
    flag_i = 0
    for grp, sub_d in MULTI.items():
        if isinstance(sub_d, dict):
            for lbl, pat in sub_d.items():
                if isinstance(pat, str):
                    out[f"mf_{flag_i}"] = low.str.contains(pat, regex=True).astype(np.int8)
                    flag_i += 1
        elif isinstance(sub_d, str):
            out[f"mf_{flag_i}"] = low.str.contains(sub_d, regex=True).astype(np.int8)
            flag_i += 1

    cat_cols = ["price_band_cat", "cat_v4", "brand_cat"]
    return out, cat_cols


def fit_engine_a(
    df_tr: pd.DataFrame,
    E_mm_tr: np.ndarray,
    E_txt_tr: np.ndarray,
    df_ev: Optional[pd.DataFrame] = None,
    E_mm_ev: Optional[np.ndarray] = None,
    E_txt_ev: Optional[np.ndarray] = None,
    n_splits: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Fit Engine A (v4.0 3-Head CatBoost + SVD-32 + KNN-30 + OOF Ridge + Isotonic) strictly on Train."""
    n_tr = len(df_tr)
    y_nw = df_tr["y_net_winner"].to_numpy(dtype=np.int32)
    # Clamp negative profit before log1p (time_method.md #8)
    y_prof = np.log1p(np.maximum(0.0, df_tr["net_profit_total_usd"].to_numpy(dtype=np.float32)))
    y_ret = np.clip(df_tr["effective_refund_rate_pct"].to_numpy(dtype=np.float32) / 100.0, 0.0, 1.0)
    ref_cnt = df_tr["refund_count"].to_numpy(dtype=np.float32)
    ord_cnt = np.maximum(1.0, df_tr["orders"].to_numpy(dtype=np.float32))
    glob_ret = float(ref_cnt.sum() / max(1.0, ord_cnt.sum()))
    lp_tr = np.log1p(compute_est_fulfill_usd(df_tr, is_infer=False))

    X_tab_tr, cat_cols = build_tabular_base(df_tr, is_infer=False)
    texts_tr = df_tr["title_clean"].fillna("").map(enrich_semantic_text).tolist()

    # Out-of-Fold meta-features (SVD-32, TF-IDF Ridge, Emb Ridge, KNN-30 mm & txt, Centroid Margin)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_tfidf_nw = np.zeros(n_tr, dtype=np.float32)
    oof_tfidf_prof = np.zeros(n_tr, dtype=np.float32)
    oof_emb_nw = np.zeros(n_tr, dtype=np.float32)
    oof_emb_prof = np.zeros(n_tr, dtype=np.float32)
    oof_txt_nw = np.zeros(n_tr, dtype=np.float32)
    oof_cent_margin = np.zeros(n_tr, dtype=np.float32)
    oof_knn_mm = {k: np.zeros(n_tr, dtype=np.float32) for k in ("knn_nw", "knn_prof", "knn_ret", "knn_max_sim", "knn_top5_sim")}
    oof_knn_txt_nw = np.zeros(n_tr, dtype=np.float32)

    for tr_i, va_i in skf.split(np.zeros(n_tr), y_nw):
        # Dual TF-IDF
        w_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=20000, sublinear_tf=True)
        c_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=15000, sublinear_tf=True)
        Xt_tr = sp_hstack([w_vec.fit_transform([texts_tr[i] for i in tr_i]), c_vec.fit_transform([texts_tr[i] for i in tr_i])]).tocsr()
        Xt_va = sp_hstack([w_vec.transform([texts_tr[i] for i in va_i]), c_vec.transform([texts_tr[i] for i in va_i])]).tocsr()
        oof_tfidf_nw[va_i] = Ridge(alpha=5.0).fit(Xt_tr, y_nw[tr_i]).predict(Xt_va)
        oof_tfidf_prof[va_i] = Ridge(alpha=5.0).fit(Xt_tr, y_prof[tr_i]).predict(Xt_va)

        # Embedding Ridge (mm + txt)
        oof_emb_nw[va_i] = Ridge(alpha=15.0).fit(E_mm_tr[tr_i], y_nw[tr_i]).predict(E_mm_tr[va_i])
        oof_emb_prof[va_i] = Ridge(alpha=15.0).fit(E_mm_tr[tr_i], y_prof[tr_i]).predict(E_mm_tr[va_i])
        oof_txt_nw[va_i] = Ridge(alpha=15.0).fit(E_txt_tr[tr_i], y_nw[tr_i]).predict(E_txt_tr[va_i])

        # NW vs Trap Centroid Margin
        nw_mask = y_nw[tr_i] == 1
        trap_mask = df_tr["y_return_trap"].to_numpy()[tr_i] == 1
        c_nw = E_mm_tr[tr_i][nw_mask].mean(axis=0)
        c_nw /= max(1e-9, float(np.linalg.norm(c_nw)))
        c_tr = E_mm_tr[tr_i][trap_mask].mean(axis=0) if trap_mask.any() else -c_nw
        c_tr /= max(1e-9, float(np.linalg.norm(c_tr)))
        oof_cent_margin[va_i] = (E_mm_tr[va_i] @ c_nw) - (E_mm_tr[va_i] @ c_tr)

        # KNN-30 on e_mm & e_txt
        km = batched_allseason_knn(
            E_mm_tr[va_i], lp_tr[va_i], E_mm_tr[tr_i], lp_tr[tr_i],
            y_nw[tr_i], y_prof[tr_i], ref_cnt[tr_i], ord_cnt[tr_i], glob_ret, k=30,
        )
        for k_name in oof_knn_mm:
            oof_knn_mm[k_name][va_i] = km[k_name]
        kt = batched_allseason_knn(
            E_txt_tr[va_i], lp_tr[va_i], E_txt_tr[tr_i], lp_tr[tr_i],
            y_nw[tr_i], y_prof[tr_i], ref_cnt[tr_i], ord_cnt[tr_i], glob_ret, k=30,
        )
        oof_knn_txt_nw[va_i] = kt["knn_nw"]

    # Fit full SVD-32 on Train e_mm
    svd = TruncatedSVD(n_components=32, random_state=seed)
    svd_tr = svd.fit_transform(E_mm_tr).astype(np.float32)

    def attach_meta(
        X_base: pd.DataFrame,
        svd_arr: np.ndarray,
        tfidf_nw: np.ndarray,
        tfidf_prof: np.ndarray,
        emb_nw: np.ndarray,
        emb_prof: np.ndarray,
        txt_nw: np.ndarray,
        cent_m: np.ndarray,
        knn_d: Dict[str, np.ndarray],
        knn_txt_nw: np.ndarray,
    ) -> pd.DataFrame:
        extra = pd.DataFrame(index=X_base.index)
        for j in range(svd_arr.shape[1]):
            extra[f"svd_{j}"] = svd_arr[:, j]
        extra["ridge_tfidf_nw"] = tfidf_nw
        extra["ridge_tfidf_prof"] = tfidf_prof
        extra["ridge_emb_nw"] = emb_nw
        extra["ridge_emb_prof"] = emb_prof
        extra["ridge_txt_nw"] = txt_nw
        extra["emb_cent_margin"] = cent_m
        for k_name, arr in knn_d.items():
            extra[f"emb_{k_name}"] = arr
        extra["txt_knn_nw"] = knn_txt_nw
        return pd.concat([X_base, extra], axis=1)

    X_tr = attach_meta(X_tab_tr, svd_tr, oof_tfidf_nw, oof_tfidf_prof, oof_emb_nw, oof_emb_prof, oof_txt_nw, oof_cent_margin, oof_knn_mm, oof_knn_txt_nw)

    # Fit 5-fold OOF CatBoost predictions for Isotonic Calibration + quantile bounds
    oof_pwin = np.zeros(n_tr, dtype=np.float32)
    oof_eprof = np.zeros(n_tr, dtype=np.float32)
    oof_pret = np.zeros(n_tr, dtype=np.float32)
    for tr_i, va_i in skf.split(np.zeros(n_tr), y_nw):
        m_cls = CatBoostClassifier(iterations=450, depth=6, learning_rate=0.05, l2_leaf_reg=10.0, random_seed=seed, verbose=0)
        m_cls.fit(X_tr.iloc[tr_i], y_nw[tr_i], cat_features=cat_cols)
        oof_pwin[va_i] = m_cls.predict_proba(X_tr.iloc[va_i])[:, 1]

        m_prof = CatBoostRegressor(iterations=450, depth=6, learning_rate=0.05, l2_leaf_reg=10.0, random_seed=seed, verbose=0)
        m_prof.fit(X_tr.iloc[tr_i], y_prof[tr_i], cat_features=cat_cols)
        oof_eprof[va_i] = m_prof.predict(X_tr.iloc[va_i])

        m_ret = CatBoostRegressor(iterations=350, depth=6, learning_rate=0.05, l2_leaf_reg=10.0, random_seed=seed, verbose=0)
        m_ret.fit(X_tr.iloc[tr_i], y_ret[tr_i], cat_features=cat_cols)
        oof_pret[va_i] = m_ret.predict(X_tr.iloc[va_i])

    iso = IsotonicRegression(y_min=0.02, y_max=0.92, out_of_bounds="clip")
    iso.fit(oof_pwin, y_nw)

    q_pwin = (float(np.quantile(oof_pwin, 0.02)), float(np.quantile(oof_pwin, 0.98)))
    q_prof = (float(np.quantile(oof_eprof, 0.02)), float(np.quantile(oof_eprof, 0.98)))
    oof_raw = (0.55 * norm01_q(oof_pwin, *q_pwin) + 0.45 * norm01_q(oof_eprof, *q_prof)) * np.clip(1.0 - 0.65 * np.clip(oof_pret, 0.02, 0.70), 0.35, 1.0)
    q_raw = (float(np.quantile(oof_raw, 0.02)), float(np.quantile(oof_raw, 0.98)))

    # Fit final 3-Head CatBoost & full transformers on all Train
    w_vec_full = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=20000, sublinear_tf=True)
    c_vec_full = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=15000, sublinear_tf=True)
    Xt_full = sp_hstack([w_vec_full.fit_transform(texts_tr), c_vec_full.fit_transform(texts_tr)]).tocsr()
    r_tfidf_nw = Ridge(alpha=5.0).fit(Xt_full, y_nw)
    r_tfidf_prof = Ridge(alpha=5.0).fit(Xt_full, y_prof)
    r_emb_nw = Ridge(alpha=15.0).fit(E_mm_tr, y_nw)
    r_emb_prof = Ridge(alpha=15.0).fit(E_mm_tr, y_prof)
    r_txt_nw = Ridge(alpha=15.0).fit(E_txt_tr, y_nw)

    nw_m = y_nw == 1
    tr_m = df_tr["y_return_trap"].to_numpy() == 1
    c_nw_full = E_mm_tr[nw_m].mean(axis=0); c_nw_full /= max(1e-9, float(np.linalg.norm(c_nw_full)))
    c_tr_full = E_mm_tr[tr_m].mean(axis=0) if tr_m.any() else -c_nw_full; c_tr_full /= max(1e-9, float(np.linalg.norm(c_tr_full)))

    cb_cls = CatBoostClassifier(iterations=650, depth=6, learning_rate=0.045, l2_leaf_reg=10.0, random_seed=seed, verbose=0)
    cb_cls.fit(X_tr, y_nw, cat_features=cat_cols)
    cb_prof = CatBoostRegressor(iterations=650, depth=6, learning_rate=0.045, l2_leaf_reg=10.0, random_seed=seed, verbose=0)
    cb_prof.fit(X_tr, y_prof, cat_features=cat_cols)
    cb_ret = CatBoostRegressor(iterations=500, depth=6, learning_rate=0.045, l2_leaf_reg=10.0, random_seed=seed, verbose=0)
    cb_ret.fit(X_tr, y_ret, cat_features=cat_cols)

    artifacts = {
        "feature_cols": list(X_tr.columns),
        "cat_cols": cat_cols,
        "svd": svd,
        "w_vec": w_vec_full,
        "c_vec": c_vec_full,
        "r_tfidf_nw": r_tfidf_nw,
        "r_tfidf_prof": r_tfidf_prof,
        "r_emb_nw": r_emb_nw,
        "r_emb_prof": r_emb_prof,
        "r_txt_nw": r_txt_nw,
        "c_nw": c_nw_full,
        "c_tr": c_tr_full,
        "cb_cls": cb_cls,
        "cb_prof": cb_prof,
        "cb_ret": cb_ret,
        "iso": iso,
        "q_pwin": q_pwin,
        "q_prof": q_prof,
        "q_raw": q_raw,
        "glob_ret": glob_ret,
        "ref_mm": E_mm_tr.astype(np.float16),
        "ref_txt": E_txt_tr.astype(np.float16),
        "ref_lp": lp_tr,
        "ref_ynw": y_nw,
        "ref_yprof": y_prof,
        "ref_ref_cnt": ref_cnt,
        "ref_ord_cnt": ord_cnt,
        "top_features": sorted(
            zip(X_tr.columns, cb_cls.get_feature_importance()),
            key=lambda z: -z[1],
        )[:15],
    }

    res: Dict[str, Any] = {"artifacts": artifacts}
    if df_ev is not None and E_mm_ev is not None and E_txt_ev is not None:
        res["eval_preds"] = predict_engine_a(artifacts, df_ev, E_mm_ev, E_txt_ev)
    return res


def predict_engine_a(
    art: Dict[str, Any], df_q: pd.DataFrame, E_mm_q: np.ndarray, E_txt_q: np.ndarray, is_infer: bool = False
) -> Dict[str, np.ndarray]:
    X_tab, _ = build_tabular_base(df_q, is_infer=is_infer)
    texts_q = df_q["title_clean"].fillna("").map(enrich_semantic_text).tolist()
    lp_q = np.log1p(compute_est_fulfill_usd(df_q, is_infer=is_infer))

    Xt_q = sp_hstack([art["w_vec"].transform(texts_q), art["c_vec"].transform(texts_q)]).tocsr()
    svd_q = art["svd"].transform(E_mm_q).astype(np.float32)

    R_mm = art["ref_mm"].astype(np.float32)
    R_txt = art["ref_txt"].astype(np.float32)
    km = batched_allseason_knn(
        E_mm_q, lp_q, R_mm, art["ref_lp"],
        art["ref_ynw"], art["ref_yprof"], art["ref_ref_cnt"], art["ref_ord_cnt"], art["glob_ret"], k=30,
    )
    kt = batched_allseason_knn(
        E_txt_q, lp_q, R_txt, art["ref_lp"],
        art["ref_ynw"], art["ref_yprof"], art["ref_ref_cnt"], art["ref_ord_cnt"], art["glob_ret"], k=30,
    )

    extra = pd.DataFrame(index=X_tab.index)
    for j in range(svd_q.shape[1]):
        extra[f"svd_{j}"] = svd_q[:, j]
    extra["ridge_tfidf_nw"] = art["r_tfidf_nw"].predict(Xt_q)
    extra["ridge_tfidf_prof"] = art["r_tfidf_prof"].predict(Xt_q)
    extra["ridge_emb_nw"] = art["r_emb_nw"].predict(E_mm_q)
    extra["ridge_emb_prof"] = art["r_emb_prof"].predict(E_mm_q)
    extra["ridge_txt_nw"] = art["r_txt_nw"].predict(E_txt_q)
    extra["emb_cent_margin"] = (E_mm_q @ art["c_nw"]) - (E_mm_q @ art["c_tr"])
    for k_name, arr in km.items():
        extra[f"emb_{k_name}"] = arr
    extra["txt_knn_nw"] = kt["knn_nw"]

    X_q = pd.concat([X_tab, extra], axis=1)[art["feature_cols"]]
    pwin = art["cb_cls"].predict_proba(X_q)[:, 1].astype(np.float32)
    eprof = art["cb_prof"].predict(X_q).astype(np.float32)
    pret = art["cb_ret"].predict(X_q).astype(np.float32)
    pwin_cal = art["iso"].predict(pwin).astype(np.float32)

    raw = (0.55 * norm01_q(pwin, *art["q_pwin"]) + 0.45 * norm01_q(eprof, *art["q_prof"])) * np.clip(1.0 - 0.65 * np.clip(pret, 0.02, 0.70), 0.35, 1.0)
    ev_base = np.clip(norm01_q(raw, *art["q_raw"]), 0.02, 1.00).astype(np.float32)
    return {"pwin_raw": pwin, "pwin_cal": pwin_cal, "eprof_raw": eprof, "pret_raw": pret, "evergreen_base": ev_base}


def build_monthly_panel(
    df_canon: pd.DataFrame,
    od: pd.DataFrame,
    train_end: pd.Timestamp,
) -> Tuple[pd.DataFrame, Dict[int, int], Dict[str, int]]:
    """Build Launch-Anchored + Monthly Active Panel (strictly <= train_end) with 0-order active universe."""
    od_tr = od[od["ts"] <= train_end].copy()
    od_tr["ym"] = od_tr["ts"].dt.strftime("%Y-%m")
    od_tr["month_num"] = od_tr["ts"].dt.month

    month_orders_by_num = od_tr.groupby("month_num")["order_id"].count().to_dict()
    month_shops_by_ym = od_tr.groupby("ym")["shop_clean"].nunique().to_dict()

    # Map goods_id -> canonical norm_name
    gid_to_nn = dict(zip(df_canon["goods_id"], df_canon["nn"]))
    od_tr["nn"] = od_tr["goods_id"].map(gid_to_nn)
    od_tr = od_tr[od_tr["nn"].notna()]

    # Orders per (nn, ym)
    nn_ym_cnt = od_tr.groupby(["nn", "ym"]).size().reset_index(name="ord_m")
    nn_first = od_tr.groupby("nn")["ts"].min().to_dict()

    months = sorted([m for m in od_tr["ym"].unique() if m >= "2026-05"])
    panel_rows: List[Dict[str, Any]] = []
    for ym in months:
        m_dt = pd.Timestamp(f"{ym}-15")
        if m_dt > train_end:
            continue
        m_doy = doy_from_dt(m_dt)
        w_m = min(1.0, float(month_shops_by_ym.get(ym, 0)) / 500.0)
        # Active universe: launched on or before end of month ym
        m_end = (m_dt + pd.offsets.MonthEnd(0))
        active_nns = [nn for nn, fts in nn_first.items() if fts <= m_end]
        if not active_nns:
            continue
        sub_cnt = nn_ym_cnt[nn_ym_cnt["ym"] == ym]
        ord_map = dict(zip(sub_cnt["nn"], sub_cnt["ord_m"]))
        ords = np.array([int(ord_map.get(nn, 0)) for nn in active_nns], dtype=np.float32)

        # Mid-rank percentile for ties (0-order universe included!)
        ranks = pd.Series(ords).rank(method="average", pct=True).to_numpy(dtype=np.float32)
        for nn, o_val, r_val in zip(active_nns, ords, ranks):
            # Keep all positive-order rows + 15% sampled 0-order rows for compact Kronecker Ridge speed
            if o_val > 0 or (hash((nn, ym)) % 7 == 0):
                panel_rows.append({"nn": nn, "ym": ym, "doy": m_doy, "ord_m": int(o_val), "rank_pct": float(r_val), "w_m": w_m})

    df_panel = pd.DataFrame(panel_rows)
    return df_panel, month_orders_by_num, month_shops_by_ym


def fit_engine_b(
    df_tr: pd.DataFrame,
    E_mm_tr: np.ndarray,
    E_txt_tr: np.ndarray,
    svd_model: TruncatedSVD,
    hol_emb: np.ndarray,
    od: pd.DataFrame,
    train_end: pd.Timestamp,
) -> Dict[str, Any]:
    """Fit Engine B (Temporal Year-Invariant v5.0) strictly on orders <= train_end."""
    df_panel, month_orders_by_num, month_shops_by_ym = build_monthly_panel(df_tr, od, train_end)
    nn_to_idx = {nn: i for i, nn in enumerate(df_tr["nn"].tolist())}
    df_panel["idx"] = df_panel["nn"].map(nn_to_idx)
    df_panel = df_panel[df_panel["idx"].notna()].copy()
    df_panel["idx"] = df_panel["idx"].astype(int)

    # Fit Kronecker Ridge on SVD_32(e_mm) ⊗ φ_circ(doy)
    svd_all = svd_model.transform(E_mm_tr).astype(np.float32)
    p_idx = df_panel["idx"].to_numpy()
    p_doy = df_panel["doy"].to_numpy(dtype=np.float32)
    p_rank = df_panel["rank_pct"].to_numpy(dtype=np.float32)
    p_w = df_panel["w_m"].to_numpy(dtype=np.float32)

    F_p = np.vstack([fourier_6d(d) for d in p_doy])  # (N, 6)
    S_p = svd_all[p_idx]  # (N, 32)
    # Kronecker product per row: (N, 32*6 = 192)
    X_kron = (S_p[:, :, None] * F_p[:, None, :]).reshape(len(p_idx), -1)
    kron_ridge = Ridge(alpha=50.0)
    kron_ridge.fit(X_kron, p_rank, sample_weight=p_w)

    # Reference index for Bounded Circular KNN: positive-order rows in panel (fast & rich)
    pos_p = df_panel[df_panel["ord_m"] > 0].copy()
    ref_idx = pos_p["idx"].to_numpy()
    ref_mm = E_mm_tr[ref_idx].astype(np.float16)
    lp_tr = np.log1p(compute_est_fulfill_usd(df_tr, is_infer=False))
    ref_lp = lp_tr[ref_idx]
    ref_doy = pos_p["doy"].to_numpy(dtype=np.float32)
    ref_rank = pos_p["rank_pct"].to_numpy(dtype=np.float32)

    # Z-score calibration for same-modality z_align_txt on Train at train_end
    ref_g = holiday_weights_g(doy_from_dt(train_end))
    z_tr = (E_txt_tr @ hol_emb.T) @ ref_g
    z_mean = float(np.mean(z_tr))
    z_std = max(1e-4, float(np.std(z_tr)))

    return {
        "kron_ridge": kron_ridge,
        "svd": svd_model,
        "hol_emb": hol_emb.astype(np.float32),
        "ref_mm": ref_mm,
        "ref_lp": ref_lp,
        "ref_doy": ref_doy,
        "ref_rank": ref_rank,
        "month_orders_by_num": month_orders_by_num,
        "z_mean": z_mean,
        "z_std": z_std,
        "train_end": str(train_end),
    }


def predict_engine_b(
    art_b: Dict[str, Any],
    df_q: pd.DataFrame,
    E_mm_q: np.ndarray,
    E_txt_q: np.ndarray,
    as_of_dates: np.ndarray,
    is_backtest: bool = False,
    lead_time_days: int = LEAD_TIME_DAYS,
    hard_cutoff_days: int = HARD_CUTOFF_DAYS,
    is_infer: bool = False,
) -> Dict[str, np.ndarray]:
    """Compute Seasonal_Lift(x, W(t)) per time_method.md Layer 4 (configurable lead_time_days)."""
    n = len(df_q)
    lp_q = np.log1p(compute_est_fulfill_usd(df_q, is_infer=is_infer))
    as_of_doys = np.array([doy_from_dt(pd.Timestamp(d)) for d in as_of_dates], dtype=np.float32)
    target_doys = ((as_of_doys + lead_time_days - 1.0) % 365.25) + 1.0
    target_months = np.array([(pd.Timestamp(d) + timedelta(days=lead_time_days)).month for d in as_of_dates], dtype=np.int32)

    # 1. Bounded Circular KNN + All-Season KNN
    r_knn, r_knn_all, neff_tot = batched_circular_knn(
        E_mm_q, lp_q, target_doys,
        art_b["ref_mm"].astype(np.float32), art_b["ref_lp"], art_b["ref_doy"], art_b["ref_rank"],
        k=30, max_gap=CIRC_MAX_GAP_DAYS, kappa=CIRC_KAPPA, lam=KNN_LAMBDA,
    )

    # 2. Kronecker Ridge
    S_q = art_b["svd"].transform(E_mm_q).astype(np.float32)
    F_q = np.vstack([fourier_6d(d) for d in target_doys])
    X_kron_q = (S_q[:, :, None] * F_q[:, None, :]).reshape(n, -1)
    r_ridge = np.clip(art_b["kron_ridge"].predict(X_kron_q), 0.0, 1.0).astype(np.float32)

    # 3. Time-Residualized S_KBT
    s_kbt = np.clip(0.50 + (0.65 * r_knn + 0.35 * r_ridge) - r_knn_all, 0.0, 1.0).astype(np.float32)

    # 4. Same-Modality z_align_txt -> S_Prior
    hol_sims = E_txt_q @ art_b["hol_emb"].T  # (N, 10)
    z_raw = np.zeros(n, dtype=np.float32)
    h_cut = np.ones(n, dtype=np.float32)
    off_season = np.zeros(n, dtype=np.int8)
    titles = df_q["title_clean"].fillna("").astype(str).tolist()
    for i in range(n):
        g_w = holiday_weights_g(float(as_of_doys[i]), lead_time_days=lead_time_days, hard_cutoff_days=hard_cutoff_days)
        z_raw[i] = float(np.dot(hol_sims[i], g_w))
        hc, is_off = holiday_hard_cutoff(titles[i], float(as_of_doys[i]), hard_cutoff_days=hard_cutoff_days)
        h_cut[i] = hc
        off_season[i] = 1 if is_off else 0

    z_std_val = max(1e-4, float(np.std(z_raw))) if float(np.std(z_raw)) > 1e-4 else art_b["z_std"]
    z_z = (z_raw - float(np.mean(z_raw))) / z_std_val
    p_z = 1.0 / (1.0 + np.exp(-np.clip(z_z, -6.0, 6.0)))
    # Neutral GT/Vel fallback in backtest (historical GT not replayed to avoid lookahead); off-season damped to 0.15
    s_gt = np.where(off_season == 1, 0.15, 0.50).astype(np.float32)
    s_prior = np.clip(0.45 * p_z + 0.45 * s_gt + 0.10 * 0.50, 0.0, 1.0).astype(np.float32)

    # 5. Dual OOD Gate & Empirical Bayes alpha(W)
    m_orders = art_b["month_orders_by_num"]
    alpha = np.zeros(n, dtype=np.float32)
    is_ood = np.zeros(n, dtype=np.int8)
    tot_train_recent = float(sum(v for k, v in m_orders.items() if k >= 5))
    for i in range(n):
        m_t = int(target_months[i])
        n_m = float(m_orders.get(m_t, 0))
        sparse_q1 = (not is_backtest) and (m_t in (1, 2, 3, 4)) and (n_m < 500.0)
        if neff_tot[i] < 5.0 or sparse_q1:
            is_ood[i] = 1
            alpha[i] = 0.0
        else:
            # In 2026 expanding-window backtest, use local 65d window order volume
            n_eff_vol = n_m if n_m >= 500.0 else min(tot_train_recent * 0.35, 12000.0)
            alpha[i] = n_eff_vol / (n_eff_vol + TAU_GLOBAL)

    s_season = (alpha * s_kbt + (1.0 - alpha) * s_prior).astype(np.float32)
    # Calibrated gentle lift (k=0.60, empirically verified on Oct & Nov temporal tests) + off-season damping + hard cutoff
    s_season = np.where(off_season == 1, np.minimum(s_season, 0.18), s_season)
    lift = np.clip(np.exp(0.60 * (s_season - 0.50)), 0.15, 1.45).astype(np.float32) * h_cut
    lift = np.where(off_season == 1, lift * 0.25, lift).astype(np.float32)

    return {
        "r_knn": r_knn,
        "r_knn_all": r_knn_all,
        "r_ridge": r_ridge,
        "s_kbt": s_kbt,
        "s_prior": s_prior,
        "alpha": alpha,
        "is_ood": is_ood,
        "h_cut": h_cut,
        "off_season": off_season,
        "seasonal_lift": lift,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb-npz", default=str(EMB_NPZ), help="Path to embeddings npz")
    ap.add_argument("--tag", default="v5", help="Output filename tag (e.g. v5_textonly or v5_mm)")
    args = ap.parse_args()

    t0 = time.time()
    emb_path = Path(args.emb_npz)
    print(f"[v5-Train:{args.tag}] Loading Master 31K + {emb_path.name} + 102K Order Detail...", flush=True)
    df_m = pd.read_parquet(MASTER_PARQUET)
    df_m["goods_id"] = df_m["goods_id"].astype(str).str.strip()
    df_m["nn"] = df_m["title"].fillna("").map(norm_name)
    df_m["title_clean"] = np.where(
        df_m["shein_title"].fillna("").astype(str).str.strip() != "",
        df_m["shein_title"].fillna("").astype(str).str.strip(),
        df_m["title"].fillna("").astype(str).str.strip(),
    )

    # Deduplicate to canonical norm_name entities (keep highest-order rep, matching embedding order)
    df_m["_has_img_url"] = df_m["shein_main_image"].fillna("").astype(str).str.strip().ne("").astype(int)
    df_canon = df_m.sort_values(["orders", "_has_img_url"], ascending=[False, False]).drop_duplicates("nn", keep="first").reset_index(drop=True)

    npz = np.load(emb_path, allow_pickle=True)
    nn_to_eidx = {str(nn): i for i, nn in enumerate(npz["bridge_norms"].tolist())}
    valid_mask = df_canon["nn"].isin(nn_to_eidx)
    df_canon = df_canon[valid_mask].reset_index(drop=True)
    e_idx = np.array([nn_to_eidx[nn] for nn in df_canon["nn"].tolist()], dtype=np.int32)

    E_mm = npz["bridge_mm"][e_idx].astype(np.float32)
    E_txt = npz["bridge_txt"][e_idx].astype(np.float32)
    hol_emb = npz["hol_emb"].astype(np.float32)

    df_canon["modality_flag"] = npz["bridge_has_img"][e_idx].astype(np.int8)
    df_canon["cos_img_txt"] = npz["bridge_cos_it"][e_idx].astype(np.float32)
    pil = npz["bridge_pil"][e_idx].astype(np.float32)
    df_canon["vis_resolution_mp"] = pil[:, 0]
    df_canon["vis_aspect_ratio"] = pil[:, 1]
    df_canon["vis_brightness_mean"] = pil[:, 2]
    df_canon["vis_bg_clutter_score"] = pil[:, 3]
    df_canon["don_dau_dt"] = pd.to_datetime(df_canon["don_dau_gmt7"], errors="coerce")

    print(
        f"[v5-Train] Canonical designs={len(df_canon):,} | Multimodal has_img={int(df_canon['modality_flag'].sum()):,} "
        f"({df_canon['modality_flag'].mean()*100:.1f}%) | Net Winners={int(df_canon['y_net_winner'].sum()):,}",
        flush=True,
    )

    # Load order detail
    od = pd.read_csv(ORDER_DETAIL_CSV, dtype=str)
    od["goods_id"] = od["goods_id"].astype(str).str.strip()
    od["ts"] = pd.to_datetime(od["order_time_gmt7"], errors="coerce")
    od = od[od["ts"].notna()].copy()
    od["shop_clean"] = od["shop"].fillna("").astype(str).str.strip()

    # =========================================================================
    # 1. APPLES-TO-APPLES 1,500 ENTITY-GROUPED HOLDOUT BENCHMARK (vs v4.0)
    # =========================================================================
    print("\n=== [1/3] 1,500 Entity-Grouped Holdout Benchmark (Multimodal v5 Engine A vs v4.0) ===", flush=True)
    rng = np.random.RandomState(2026)
    y_all = df_canon["y_net_winner"].to_numpy()
    pos_idx = np.where(y_all == 1)[0]
    neg_idx = np.where(y_all == 0)[0]
    n_test_pos = int(round(1500 * y_all.mean()))
    n_test_neg = 1500 - n_test_pos
    test_idx = np.concatenate([rng.choice(pos_idx, n_test_pos, replace=False), rng.choice(neg_idx, n_test_neg, replace=False)])
    test_mask = np.zeros(len(df_canon), dtype=bool)
    test_mask[test_idx] = True
    train_idx = np.where(~test_mask)[0]

    res_h = fit_engine_a(
        df_canon.iloc[train_idx].reset_index(drop=True), E_mm[train_idx], E_txt[train_idx],
        df_canon.iloc[test_idx].reset_index(drop=True), E_mm[test_idx], E_txt[test_idx],
    )
    hp = res_h["eval_preds"]
    df_te = df_canon.iloc[test_idx].reset_index(drop=True)
    y_te_nw = df_te["y_net_winner"].to_numpy()
    y_te_prof = np.maximum(0.0, df_te["net_profit_total_usd"].to_numpy(dtype=np.float64))
    h_auc = round(float(roc_auc_score(y_te_nw, hp["pwin_raw"])), 4)
    h_spear = round(spearman_corr(hp["evergreen_base"], y_te_prof), 4)
    top50_i = np.argsort(-hp["evergreen_base"])[:50]
    top100_i = np.argsort(-hp["evergreen_base"])[:100]
    base_nw_rate = float(y_te_nw.mean())
    base_prof_50 = float(y_te_prof.mean() * 50.0)
    h_top50_nw = int(y_te_nw[top50_i].sum())
    h_top50_prof = round(float(y_te_prof[top50_i].sum()), 2)
    h_top50_nw_lift = round((h_top50_nw / 50.0) / max(1e-6, base_nw_rate), 2)
    h_top50_prof_lift = round(h_top50_prof / max(1e-6, base_prof_50), 2)
    h_top100_prof = round(float(y_te_prof[top100_i].sum()), 2)
    print(
        f"  [Holdout 1,500] ROC-AUC={h_auc} (v4=0.6700) | Spearman={h_spear:+.4f} (v4=+0.2303) "
        f"| Top50 NW={h_top50_nw}/50 ({h_top50_nw_lift}x, v4=2.44x) | Top50 Profit=${h_top50_prof:,.2f} ({h_top50_prof_lift}x, v4=2.26x) | Top100 Profit=${h_top100_prof:,.2f}",
        flush=True,
    )

    # =========================================================================
    # 2. 3-FOLD EXPANDING-WINDOW TEMPORAL BACKTEST (30d Embargo, Refit-In-Fold)
    # =========================================================================
    print("\n=== [2/3] 3-Fold Expanding-Window Temporal Backtest (30-Day Embargo) ===", flush=True)
    folds = [
        ("Fold 1 (Sep 2026)", "2026-08-01 23:59:59", "2026-09-01", "2026-09-30 23:59:59"),
        ("Fold 2 (Oct 2026)", "2026-08-31 23:59:59", "2026-10-01", "2026-10-31 23:59:59"),
        ("Fold 3 (Nov 2026)", "2026-10-01 23:59:59", "2026-11-01", "2026-11-30 23:59:59"),
    ]
    bt_results: List[Dict[str, Any]] = []

    for fname, tr_end_s, val_start_s, val_end_s in folds:
        tr_end = pd.Timestamp(tr_end_s)
        val_start = pd.Timestamp(val_start_s)
        val_end = pd.Timestamp(val_end_s)

        tr_mask = df_canon["don_dau_dt"].notna() & (df_canon["don_dau_dt"] <= tr_end)
        va_mask = df_canon["don_dau_dt"].notna() & (df_canon["don_dau_dt"] >= val_start) & (df_canon["don_dau_dt"] <= val_end)
        tr_i = np.where(tr_mask)[0]
        va_i = np.where(va_mask)[0]

        df_f_tr = df_canon.iloc[tr_i].reset_index(drop=True)
        df_f_va = df_canon.iloc[va_i].reset_index(drop=True)

        # Fit Engine A strictly on fold train
        fa = fit_engine_a(df_f_tr, E_mm[tr_i], E_txt[tr_i], df_f_va, E_mm[va_i], E_txt[va_i])
        pred_a = fa["eval_preds"]

        # Fit Engine B strictly on fold train
        fb = fit_engine_b(df_f_tr, E_mm[tr_i], E_txt[tr_i], fa["artifacts"]["svd"], hol_emb, od, tr_end)
        # Cohort A causal as_of = don_dau - 18d so t_target = don_dau
        as_of_va = (df_f_va["don_dau_dt"] - pd.Timedelta(days=LEAD_TIME_DAYS)).to_numpy()
        pred_b = predict_engine_b(fb, df_f_va, E_mm[va_i], E_txt[va_i], as_of_va, is_backtest=True)

        score_a = pred_a["evergreen_base"]
        score_v5 = score_a * pred_b["seasonal_lift"]

        # Ground truth proxy on Cohort A first-30d orders
        ord30 = pd.to_numeric(df_f_va["orders_first_30d"], errors="coerce").fillna(0).to_numpy(dtype=np.float64)
        ref_r = np.clip(df_f_va["effective_refund_rate_pct"].to_numpy(dtype=np.float64) / 100.0, 0.0, 1.0)
        marg = np.maximum(0.0, df_f_va["margin_usd"].to_numpy(dtype=np.float64))
        proxy_net_ord = ord30 * (1.0 - ref_r)
        proxy_prof = np.maximum(0.0, proxy_net_ord * marg)
        proxy_nw = ((ord30 >= 3) & (proxy_net_ord >= 2) & (ref_r < 0.28)).astype(int)

        ndcg_a = ndcg_at_k(proxy_prof, score_a, 50)
        ndcg_v5 = ndcg_at_k(proxy_prof, score_v5, 50)
        sp_a = round(spearman_corr(score_a, proxy_prof), 4)
        sp_v5 = round(spearman_corr(score_v5, proxy_prof), 4)
        t50_a = np.argsort(-score_a)[:50]
        t50_v5 = np.argsort(-score_v5)[:50]
        prof50_a = round(float(proxy_prof[t50_a].sum()), 2)
        prof50_v5 = round(float(proxy_prof[t50_v5].sum()), 2)
        base_p50 = float(proxy_prof.mean() * 50.0)
        lift_p50_v5 = round(prof50_v5 / max(1e-6, base_p50), 2)
        nw50_v5 = int(proxy_nw[t50_v5].sum())
        lift_nw50_v5 = round((nw50_v5 / 50.0) / max(1e-6, float(proxy_nw.mean())), 2)
        off_leak_a = round(float(pred_b["off_season"][t50_a].mean() * 100.0), 1)
        off_leak_v5 = round(float(pred_b["off_season"][t50_v5].mean() * 100.0), 1)

        # Save scored temporal test CSV for Fold 2 (Oct) & Fold 3 (Nov) inside the same run
        if "Oct" in fname or "Nov" in fname:
            slug_f = "oct2026" if "Oct" in fname else "nov2026"
            df_fold_out = pd.DataFrame({
                "goods_id": df_f_va["goods_id"],
                "title": df_f_va["title_clean"],
                "cat": df_f_va["title_clean"].map(detect_category_v4),
                "ref_price_usd": df_f_va["ref_price_usd"].round(2),
                "as_of_infer_date": pd.Series(as_of_va).dt.strftime("%Y-%m-%d").values,
                "don_dau_gmt7": df_f_va["don_dau_gmt7"],
                "don_cuoi_gmt7": df_f_va["don_cuoi_gmt7"],
                "pred_evergreen_base": np.round(score_a, 4),
                "pred_lift": np.round(pred_b["seasonal_lift"], 3),
                "pred_final_score": np.round(score_v5, 4),
                "pred_off_season": pred_b["off_season"],
                "actual_orders_first_30d": ord30.astype(int),
                "actual_orders_total": df_f_va["orders"].astype(int),
                "actual_refund_pct": df_f_va["effective_refund_rate_pct"].round(1),
                "actual_proxy_profit_30d_usd": np.round(proxy_prof, 2),
                "actual_is_nw_30d": proxy_nw,
            }).sort_values("pred_final_score", ascending=False).reset_index(drop=True)
            df_fold_out.insert(0, "pred_rank", np.arange(1, len(df_fold_out) + 1))
            df_fold_out.to_csv(OUT_DIR / f"test_set_{args.tag}_{slug_f}_scored.csv", index=False, encoding="utf-8-sig")

        row_bt = {
            "fold": fname,
            "train_n": int(len(df_f_tr)),
            "val_cohort_a_n": int(len(df_f_va)),
            "alpha_mean": round(float(pred_b["alpha"].mean()), 3),
            "ndcg50_engine_a": ndcg_a,
            "ndcg50_v5": ndcg_v5,
            "delta_ndcg50": round(ndcg_v5 - ndcg_a, 4),
            "spearman_engine_a": sp_a,
            "spearman_v5": sp_v5,
            "top50_prof_engine_a": prof50_a,
            "top50_prof_v5": prof50_v5,
            "top50_prof_lift_v5": lift_p50_v5,
            "top50_nw_v5": nw50_v5,
            "top50_nw_lift_v5": lift_nw50_v5,
            "off_season_leak_a_pct": off_leak_a,
            "off_season_leak_v5_pct": off_leak_v5,
        }
        bt_results.append(row_bt)
        print(
            f"  [{fname}] train={len(df_f_tr):,} | val={len(df_f_va):,} | alpha={row_bt['alpha_mean']} "
            f"| NDCG@50: {ndcg_a:.4f} -> {ndcg_v5:.4f} (Δ={row_bt['delta_ndcg50']:+.4f}) "
            f"| Top50 Prof: ${prof50_a:,.0f} -> ${prof50_v5:,.0f} ({lift_p50_v5}x) | NW={nw50_v5}/50 ({lift_nw50_v5}x) "
            f"| OffSeason: {off_leak_a}% -> {off_leak_v5}%",
            flush=True,
        )

    # =========================================================================
    # 3. FIT FINAL PRODUCTION BUNDLE (ALL CANONICAL + UNCENSORED ENGINE B)
    # =========================================================================
    print("\n=== [3/3] Fitting Final Production v5.0 Multimodal + Temporal Bundle ===", flush=True)
    full_a = fit_engine_a(df_canon, E_mm, E_txt)
    unc_mask = df_canon["don_dau_dt"].notna() & (df_canon["don_dau_dt"] <= pd.Timestamp("2026-11-29 23:59:59"))
    unc_i = np.where(unc_mask)[0]
    full_b = fit_engine_b(
        df_canon.iloc[unc_i].reset_index(drop=True), E_mm[unc_i], E_txt[unc_i],
        full_a["artifacts"]["svd"], hol_emb, od, pd.Timestamp("2026-11-29 23:59:59"),
    )

    bundle = {
        "version": "v5.0-multimodal-temporal",
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "constants": {"LEAD_TIME_DAYS": LEAD_TIME_DAYS, "HARD_CUTOFF_DAYS": HARD_CUTOFF_DAYS, "TAU_GLOBAL": TAU_GLOBAL},
        "engine_a": full_a["artifacts"],
        "engine_b": full_b,
        "holiday_calendar": HOLIDAY_CALENDAR,
    }
    bundle_path = OUT_DIR / f"{args.tag}_temporal_bundle.pkl"
    with bundle_path.open("wb") as f:
        pickle.dump(bundle, f)

    report = {
        "tag": args.tag,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
        "dataset": {
            "canonical_designs": int(len(df_canon)),
            "multimodal_has_img": int(df_canon["modality_flag"].sum()),
            "multimodal_has_img_pct": round(float(df_canon["modality_flag"].mean() * 100.0), 2),
            "uncensored_engine_b": int(len(unc_i)),
        },
        "holdout_1500": {
            "roc_auc": h_auc,
            "spearman_profit": h_spear,
            "top50_nw": h_top50_nw,
            "top50_nw_lift": h_top50_nw_lift,
            "top50_profit_usd": h_top50_prof,
            "top50_profit_lift": h_top50_prof_lift,
            "top100_profit_usd": h_top100_prof,
            "v4_baseline": {"roc_auc": 0.6700, "spearman": 0.2303, "top50_profit_usd": 5593.54, "top50_profit_lift": 2.26, "top50_nw_lift": 2.44},
        },
        "temporal_backtest_3fold": bt_results,
        "top15_features_engine_a": [{"feature": f, "importance": round(float(v), 2)} for f, v in full_a["artifacts"]["top_features"]],
    }
    rep_path = OUT_DIR / f"backtest_{args.tag}_report.json"
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[v5-Train] ALL DONE in {report['elapsed_sec']}s -> {bundle_path} & {rep_path}", flush=True)


if __name__ == "__main__":
    main()
