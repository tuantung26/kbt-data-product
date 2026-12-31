r"""KBT-TrendPulse v5.2 — Pure Deterministic Scoring Core, Contracts & Decision Ledger.

Single source of truth shared across:
  - Offline Ablation & Temporal Backtest (`run_ablation_v52.py`)
  - Live URL Infer App (`url_infer_app.py`, port 8767)
  - Live 5K UI Server (`v5_ui_server.py`, port 8766)
  - CLI Top-K Exporter (`infer_v5_top50.py`)

Guarantees enforced:
  1. Config Registry (`config_registry.json`) with profile versioning & SHA256 hash.
  2. Strict Batch & Permutation Invariance (train-fitted `price_ref_stats` ECDF + train-fitted `z_mean/z_std`).
  3. Point-in-Time Google Trends Lookahead Guard (`trend_as_of <= query_as_of` required to apply GT boost).
  4. Leakage-Free Canonicalization (`min(goods_id)` per `norm_name`, never future `orders` or `first_order_date`).
  5. Fold-Specific Maturity (`first_order_date + 30d <= fold_observation_end`).
  6. Full-Pool Decision Ledger logging (eligible pool + selected + excluded + uncertainty flags).
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(r"C:\dataproduct")
OUT_DIR = ROOT / "KBTBridgeTrain_v5"
CONFIG_REGISTRY_PATH = OUT_DIR / "config_registry.json"
LEDGER_DIR = OUT_DIR / "infer_outputs" / "decision_ledger"
LEDGER_DIR.mkdir(parents=True, exist_ok=True)

if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))
if str(ROOT / "KBTBridgeTrain") not in sys.path:
    sys.path.insert(0, str(ROOT / "KBTBridgeTrain"))
if str(ROOT / "Agent") not in sys.path:
    sys.path.insert(0, str(ROOT / "Agent"))

from train_kbt_bridge_v4 import detect_category_v4, norm_name
from train_kbt_v5_temporal import (
    CIRC_KAPPA,
    CIRC_MAX_GAP_DAYS,
    HOLIDAY_CALENDAR,
    KNN_LAMBDA,
    TAU_GLOBAL,
    batched_allseason_knn,
    batched_circular_knn,
    build_tabular_base,
    compute_est_fulfill_usd,
    doy_from_dt,
    fourier_6d,
    holiday_hard_cutoff,
    holiday_weights_g,
    norm01_q,
)
from live_infer_engine import enrich_semantic_text
from scipy.sparse import hstack as sp_hstack


# ---------------------------------------------------------------------------
# 1. Versioned Config Registry
# ---------------------------------------------------------------------------
def load_config_profile(profile_name: Optional[str] = None) -> Tuple[str, Dict[str, Any], str]:
    """Load named config profile from config_registry.json and return (name, profile_dict, sha256)."""
    if not CONFIG_REGISTRY_PATH.is_file():
        raise FileNotFoundError(f"Missing config registry: {CONFIG_REGISTRY_PATH}")
    raw = CONFIG_REGISTRY_PATH.read_text(encoding="utf-8")
    reg = json.loads(raw)
    name = profile_name or reg.get("active_profile") or "dropship_listing_v1"
    profiles = reg.get("profiles") or {}
    if name not in profiles:
        raise ValueError(f"Unknown config profile '{name}'. Available: {list(profiles.keys())}")
    prof = dict(profiles[name])
    prof["registry_version"] = reg.get("registry_version", "1.0.0")
    prof["profile_name"] = name
    cfg_hash = hashlib.sha256(json.dumps(prof, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
    return name, prof, cfg_hash


# ---------------------------------------------------------------------------
# 2. Leakage-Free Canonicalization & Fold-Specific Maturity
# ---------------------------------------------------------------------------
def canonicalize_point_in_time(df: pd.DataFrame) -> pd.DataFrame:
    """Group by norm_name and pick deterministic immutable representative (min goods_id).

    Strictly NEVER uses future orders, revenue, profit, or first_order_date to select representative.
    """
    out = df.copy()
    if "title_clean" not in out.columns:
        t = out.get("shein_title", pd.Series("", index=out.index)).fillna("").astype(str).str.strip()
        if "product_name" in out.columns:
            t = t.where(t != "", out["product_name"].fillna("").astype(str).str.strip())
        out["title_clean"] = t
    out["nn"] = out["title_clean"].map(norm_name)
    out["_gid_sort"] = out["goods_id"].astype(str).str.strip()
    out = out.sort_values(["nn", "_gid_sort"], ascending=[True, True])
    rep = out.drop_duplicates("nn", keep="first").drop(columns=["_gid_sort"]).reset_index(drop=True)
    return rep


def compute_fold_maturity_30d(
    first_order_dates: pd.Series,
    fold_observation_end: pd.Timestamp,
    horizon_days: int = 30,
) -> np.ndarray:
    """Fold-scoped maturity check: first_order_date + horizon_days <= fold_observation_end."""
    fdt = pd.to_datetime(first_order_dates, errors="coerce")
    cutoff = pd.Timestamp(fold_observation_end) - timedelta(days=int(horizon_days))
    return (fdt.notna() & (fdt <= cutoff)).to_numpy(dtype=bool)


# ---------------------------------------------------------------------------
# 3. Train-Fitted Category Price ECDF (100% Batch-Invariant PA1)
# ---------------------------------------------------------------------------
def fit_price_ref_stats(df_train: pd.DataFrame, is_infer: bool = False) -> Dict[str, Any]:
    """Fit per-category sorted est_fulfill_usd ECDF and log-price mean/std strictly on Train."""
    cats = df_train["title_clean"].fillna("").astype(str).map(detect_category_v4).astype(str)
    p = pd.Series(compute_est_fulfill_usd(df_train, is_infer=is_infer), index=df_train.index)
    lp = np.log1p(p)
    cat_sorted_p: Dict[str, np.ndarray] = {}
    cat_lp_mean: Dict[str, float] = {}
    cat_lp_std: Dict[str, float] = {}
    for c, sub_p in p.groupby(cats):
        arr = np.sort(sub_p.dropna().to_numpy(dtype=np.float32))
        if len(arr) > 0:
            cat_sorted_p[str(c)] = arr
            sub_lp = np.log1p(arr)
            cat_lp_mean[str(c)] = float(np.mean(sub_lp))
            cat_lp_std[str(c)] = max(0.15, float(np.std(sub_lp)))
    g_arr = np.sort(p.dropna().to_numpy(dtype=np.float32))
    g_lp = np.log1p(g_arr) if len(g_arr) else np.array([2.5], dtype=np.float32)
    return {
        "version": "price_ecdf_v1",
        "cat_sorted_p": cat_sorted_p,
        "cat_lp_mean": cat_lp_mean,
        "cat_lp_std": cat_lp_std,
        "global_sorted_p": g_arr,
        "global_lp_mean": float(np.mean(g_lp)),
        "global_lp_std": max(0.15, float(np.std(g_lp))),
    }


def apply_price_ref_stats(
    X_tab: pd.DataFrame,
    price_ref: Dict[str, Any],
) -> pd.DataFrame:
    """Overwrite price_pct_in_cat, price_z_in_cat, price_pct_global using train-fitted ECDF."""
    out = X_tab.copy()
    cats = out["cat_v4"].astype(str).tolist()
    p_vals = out["est_fulfill_usd"].to_numpy(dtype=np.float32)
    lp_vals = out["log_price"].to_numpy(dtype=np.float32)

    g_sorted = price_ref["global_sorted_p"]
    g_mean = price_ref["global_lp_mean"]
    g_std = price_ref["global_lp_std"]
    c_sorted = price_ref["cat_sorted_p"]
    c_mean = price_ref["cat_lp_mean"]
    c_std = price_ref["cat_lp_std"]

    n = len(out)
    pct_cat = np.empty(n, dtype=np.float32)
    z_cat = np.empty(n, dtype=np.float32)
    pct_glob = np.empty(n, dtype=np.float32)

    g_len = max(1, len(g_sorted))
    for i in range(n):
        pv = p_vals[i]
        lv = lp_vals[i]
        c = cats[i]
        if np.isnan(pv):
            pct_cat[i] = 0.5
            z_cat[i] = 0.0
            pct_glob[i] = 0.5
            continue
        arr = c_sorted.get(c, g_sorted)
        pct_cat[i] = float(np.searchsorted(arr, pv, side="right")) / max(1, len(arr))
        pct_glob[i] = float(np.searchsorted(g_sorted, pv, side="right")) / g_len
        mu = c_mean.get(c, g_mean)
        sd = c_std.get(c, g_std)
        z_cat[i] = float(np.clip((lv - mu) / max(0.15, sd), -3.5, 3.5))

    out["price_pct_in_cat"] = pct_cat
    out["price_z_in_cat"] = z_cat
    out["price_pct_global"] = pct_glob
    return out


# ---------------------------------------------------------------------------
# 4. Pure Deterministic Unified Scoring Function (Backtest == Live Infer)
# ---------------------------------------------------------------------------
def _parse_iso_date(s: Any) -> Optional[pd.Timestamp]:
    if not s:
        return None
    try:
        ts = pd.Timestamp(str(s))
        if ts.tzinfo is not None:
            ts = ts.tz_localize(None)
        return ts
    except Exception:
        return None


def predict_engine_a_invariant(
    art_a: Dict[str, Any],
    df_q: pd.DataFrame,
    E_mm_q: np.ndarray,
    E_txt_q: np.ndarray,
    is_infer: bool = False,
    price_ref: Optional[Dict[str, Any]] = None,
    ship_offset_delta: float = 0.0,
) -> Dict[str, np.ndarray]:
    """Batch-invariant Engine A prediction using train-fitted price ECDF when available."""
    df_use = df_q
    if is_infer and abs(ship_offset_delta) > 1e-9:
        df_use = df_q.copy()
        if "ref_price_usd" in df_use.columns:
            rp = pd.to_numeric(df_use["ref_price_usd"], errors="coerce")
            df_use["ref_price_usd"] = (rp + ship_offset_delta).clip(lower=1.0)

    X_tab, _ = build_tabular_base(df_use, is_infer=is_infer)
    pref = price_ref or art_a.get("price_ref_stats")
    if pref is not None:
        X_tab = apply_price_ref_stats(X_tab, pref)

    texts_q = df_use["title_clean"].fillna("").map(enrich_semantic_text).tolist()
    lp_q = X_tab["log_price"].to_numpy(dtype=np.float32)

    Xt_q = sp_hstack([art_a["w_vec"].transform(texts_q), art_a["c_vec"].transform(texts_q)]).tocsr()
    svd_q = art_a["svd"].transform(E_mm_q).astype(np.float32)

    R_mm = art_a["ref_mm"].astype(np.float32)
    R_txt = art_a["ref_txt"].astype(np.float32)
    km = batched_allseason_knn(
        E_mm_q, lp_q, R_mm, art_a["ref_lp"],
        art_a["ref_ynw"], art_a["ref_yprof"], art_a["ref_ref_cnt"], art_a["ref_ord_cnt"], art_a["glob_ret"], k=30,
    )
    kt = batched_allseason_knn(
        E_txt_q, lp_q, R_txt, art_a["ref_lp"],
        art_a["ref_ynw"], art_a["ref_yprof"], art_a["ref_ref_cnt"], art_a["ref_ord_cnt"], art_a["glob_ret"], k=30,
    )

    extra = pd.DataFrame(index=X_tab.index)
    for j in range(svd_q.shape[1]):
        extra[f"svd_{j}"] = svd_q[:, j]
    extra["ridge_tfidf_nw"] = art_a["r_tfidf_nw"].predict(Xt_q)
    extra["ridge_tfidf_prof"] = art_a["r_tfidf_prof"].predict(Xt_q)
    extra["ridge_emb_nw"] = art_a["r_emb_nw"].predict(E_mm_q)
    extra["ridge_emb_prof"] = art_a["r_emb_prof"].predict(E_mm_q)
    extra["ridge_txt_nw"] = art_a["r_txt_nw"].predict(E_txt_q)
    extra["emb_cent_margin"] = (E_mm_q @ art_a["c_nw"]) - (E_mm_q @ art_a["c_tr"])
    for k_name, arr in km.items():
        extra[f"emb_{k_name}"] = arr
    extra["txt_knn_nw"] = kt["knn_nw"]

    X_q = pd.concat([X_tab, extra], axis=1)[art_a["feature_cols"]]
    pwin = art_a["cb_cls"].predict_proba(X_q)[:, 1].astype(np.float32)
    eprof = art_a["cb_prof"].predict(X_q).astype(np.float32)
    pret = art_a["cb_ret"].predict(X_q).astype(np.float32)
    pwin_cal = art_a["iso"].predict(pwin).astype(np.float32)

    raw = (0.55 * norm01_q(pwin, *art_a["q_pwin"]) + 0.45 * norm01_q(eprof, *art_a["q_prof"])) * np.clip(
        1.0 - 0.65 * np.clip(pret, 0.02, 0.70), 0.35, 1.0
    )
    ev_base = np.clip(norm01_q(raw, *art_a["q_raw"]), 0.02, 1.00).astype(np.float32)
    return {"pwin_raw": pwin, "pwin_cal": pwin_cal, "eprof_raw": eprof, "pret_raw": pret, "evergreen_base": ev_base}


def score_candidates(
    bundle: Dict[str, Any],
    df_q: pd.DataFrame,
    E_mm_q: np.ndarray,
    E_txt_q: np.ndarray,
    as_of: str,
    mode: str = "gate_only",
    profile_name: Optional[str] = None,
    is_infer: bool = False,
    trend_pack: Optional[Dict[str, Any]] = None,
    kw_texts: Optional[List[str]] = None,
    kw_emb: Optional[np.ndarray] = None,
    price_ref: Optional[Dict[str, Any]] = None,
    precomputed_a: Optional[Dict[str, np.ndarray]] = None,
    ship_offset_delta: float = 0.0,
) -> Dict[str, Any]:
    """Pure deterministic scoring shared by backtest, ablation, and live inference.

    Modes:
      - 'engine_a_only'     : Evergreen Base only (no temporal gate, no lift, no GT)
      - 'gate_only'         : Evergreen Base * Hard-Cutoff * Off-Season damping (default safe v5.2)
      - 'gate_and_gt'       : gate_only + point-in-time verified Google Trends boost
      - 'full_experimental' : Includes Circular KNN + Kronecker Ridge + train-fitted z_align_txt
    """
    prof_name, prof, cfg_hash = load_config_profile(profile_name)
    lead_time = int(prof["lead_time_days"])
    hard_cutoff = int(prof["hard_cutoff_days"])
    seasonal_k = float(prof.get("seasonal_k", 0.60))

    as_of_dt = pd.Timestamp(as_of)
    as_of_doy = doy_from_dt(as_of_dt)
    target_doy = ((as_of_doy + lead_time - 1.0) % 365.25) + 1.0
    target_month = (as_of_dt + timedelta(days=lead_time)).month
    n = len(df_q)

    # 1. Engine A (strictly batch-invariant)
    pa = precomputed_a if precomputed_a is not None else predict_engine_a_invariant(
        bundle["engine_a"], df_q, E_mm_q, E_txt_q, is_infer=is_infer, price_ref=price_ref, ship_offset_delta=ship_offset_delta
    )
    ev_base = pa["evergreen_base"].astype(np.float32)

    # 2. Holiday Hard-Cutoff & Off-Season detection (100% deterministic per row)
    titles = df_q["title_clean"].fillna("").astype(str).tolist()
    h_cut = np.ones(n, dtype=np.float32)
    off_season = np.zeros(n, dtype=np.int8)
    for i, t_str in enumerate(titles):
        hc, is_off = holiday_hard_cutoff(t_str, as_of_doy, hard_cutoff_days=hard_cutoff)
        h_cut[i] = hc
        off_season[i] = 1 if is_off else 0

    # 3. Point-in-time Google Trends guard (refuse lookahead if trend_as_of > query as_of)
    gt_boost = np.zeros(n, dtype=np.float32)
    top_gt_kw = [""] * n
    top_gt_sim = np.zeros(n, dtype=np.float32)
    gt_skipped_lookahead = False
    trend_as_of_str = None
    active_kws_cnt = 0

    if mode in ("gate_and_gt", "full_experimental") and trend_pack and kw_texts and kw_emb is not None and len(kw_emb) > 0:
        t_dt = _parse_iso_date(trend_pack.get("as_of") or trend_pack.get("updated_at"))
        trend_as_of_str = str(t_dt.date()) if t_dt is not None else None
        if t_dt is not None and t_dt.normalize() > as_of_dt.normalize():
            gt_skipped_lookahead = True
        else:
            from infer_v5_top50 import is_kw_active_for_month
            kw_meta = {str(k["keyword"]): k for k in (trend_pack.get("keyword_signals") or [])}
            active_idx, active_w = [], []
            for j, kw in enumerate(kw_texts):
                ok_m, w_m = is_kw_active_for_month(kw_meta.get(kw, {}).get("season_type", ""), target_month)
                if ok_m:
                    active_idx.append(j)
                    active_w.append(w_m)
            active_kws_cnt = len(active_idx)
            if active_idx:
                sims = E_txt_q @ kw_emb[active_idx].T
                best_loc = np.argmax(sims, axis=1)
                best_s = sims[np.arange(n), best_loc]
                for i in range(n):
                    if best_s[i] >= 0.28:
                        lj = int(best_loc[i])
                        kw = kw_texts[active_idx[lj]]
                        top_gt_kw[i] = kw
                        top_gt_sim[i] = float(best_s[i])
                        met = (kw_meta.get(kw) or {}).get("metrics") or {}
                        yoy_r = float(met.get("gt_yoy_ratio") or 1.0)
                        burst = float(met.get("gt_multiscale_burst") or 1.0)
                        lc = str(met.get("lifecycle") or "")
                        if lc in ("RISING_SEASONAL", "EMERGING", "BREAKOUT_TRENDING") or yoy_r >= 1.15 or burst >= 1.15:
                            gt_boost[i] = min(
                                0.25,
                                active_w[lj]
                                * (
                                    0.08 * max(0.0, yoy_r - 0.95)
                                    + 0.08 * max(0.0, burst - 0.95)
                                    + (0.06 if lc in ("RISING_SEASONAL", "EMERGING", "BREAKOUT_TRENDING") else 0.0)
                                ),
                            )

    # 4. Combine by Mode (strictly train-fitted z_mean/z_std in full_experimental!)
    art_b = bundle["engine_b"]
    is_ood = np.zeros(n, dtype=np.int8)
    alpha = np.zeros(n, dtype=np.float32)

    if mode == "engine_a_only":
        seasonal_lift = np.ones(n, dtype=np.float32)
    elif mode in ("gate_only", "gate_and_gt"):
        base_gate = np.where(off_season == 1, 0.25, 1.0).astype(np.float32) * h_cut
        seasonal_lift = np.clip(base_gate * (1.0 + gt_boost), 0.0, 2.50).astype(np.float32)
    elif mode == "full_experimental":
        # Train-fitted z_mean / z_std (100% batch-invariant!)
        g_w = holiday_weights_g(as_of_doy, lead_time_days=lead_time, hard_cutoff_days=hard_cutoff)
        z_raw = (E_txt_q @ art_b["hol_emb"].T) @ g_w
        z_mean = float(art_b.get("z_mean", 0.0))
        z_std = max(1e-4, float(art_b.get("z_std", 0.1)))
        z_z = (z_raw - z_mean) / z_std
        p_z = (1.0 / (1.0 + np.exp(-np.clip(z_z, -6.0, 6.0)))).astype(np.float32)

        s_gt = np.where(off_season == 1, 0.15, 0.50).astype(np.float32)
        s_prior = np.clip(0.45 * p_z + 0.45 * s_gt + 0.10 * 0.50, 0.0, 1.0).astype(np.float32)

        m_orders = art_b["month_orders_by_num"]
        n_m = float(m_orders.get(target_month, 0))
        sparse_q1 = (target_month in (1, 2, 3, 4)) and (n_m < 500.0)
        if sparse_q1:
            is_ood[:] = 1
            alpha[:] = 0.0
            s_kbt = np.full(n, 0.50, dtype=np.float32)
        else:
            lp_q = np.log1p(compute_est_fulfill_usd(df_q, is_infer=is_infer))
            t_doys = np.full(n, target_doy, dtype=np.float32)
            r_knn, r_knn_all, neff_tot = batched_circular_knn(
                E_mm_q, lp_q, t_doys,
                art_b["ref_mm"].astype(np.float32), art_b["ref_lp"], art_b["ref_doy"], art_b["ref_rank"],
                k=30, max_gap=CIRC_MAX_GAP_DAYS, kappa=CIRC_KAPPA, lam=KNN_LAMBDA,
            )
            S_q = art_b["svd"].transform(E_mm_q).astype(np.float32)
            F_q = np.tile(fourier_6d(target_doy), (n, 1))
            X_kron_q = (S_q[:, :, None] * F_q[:, None, :]).reshape(n, -1)
            r_ridge = np.clip(art_b["kron_ridge"].predict(X_kron_q), 0.0, 1.0).astype(np.float32)
            s_kbt = np.clip(0.50 + (0.65 * r_knn + 0.35 * r_ridge) - r_knn_all, 0.0, 1.0).astype(np.float32)

            tot_recent = float(sum(v for k, v in m_orders.items() if k >= 5))
            n_eff_vol = n_m if n_m >= 500.0 else min(tot_recent * 0.35, 12000.0)
            a_val = n_eff_vol / (n_eff_vol + TAU_GLOBAL)
            is_ood = (neff_tot < 5.0).astype(np.int8)
            alpha = np.where(is_ood == 1, 0.0, a_val).astype(np.float32)

        s_season = (alpha * s_kbt + (1.0 - alpha) * s_prior).astype(np.float32)
        s_season = np.where(off_season == 1, np.minimum(s_season, 0.18), s_season)
        lift = np.clip(np.exp(seasonal_k * (s_season - 0.50)), 0.15, 1.45).astype(np.float32) * h_cut
        lift = np.where(off_season == 1, lift * 0.25, lift).astype(np.float32)
        seasonal_lift = np.clip(lift * (1.0 + gt_boost), 0.0, 2.50).astype(np.float32)
    else:
        raise ValueError(f"Unknown scoring mode: {mode}")

    final_score = (ev_base * seasonal_lift).astype(np.float32)

    # 5. Uncertainty / Abstention Flags per candidate
    cats = df_q["title_clean"].fillna("").astype(str).map(detect_category_v4).astype(str).tolist()
    has_img_arr = df_q["modality_flag"].to_numpy(dtype=np.int8) if "modality_flag" in df_q.columns else np.ones(n, dtype=np.int8)
    has_usd_arr = pd.to_numeric(df_q.get("shein_price", np.nan), errors="coerce").notna().to_numpy()
    uncertainty_flags: List[List[str]] = []
    for i in range(n):
        fl: List[str] = []
        if has_img_arr[i] == 0:
            fl.append("MISSING_IMAGE")
        if is_infer and not has_usd_arr[i]:
            fl.append("MISSING_USD_PRICE")
        if cats[i] in ("Khác", "Trang trí / quà"):
            fl.append("NON_CORE_FASHION_OOD")
        if float(pa["pret_raw"][i]) >= float((prof.get("provisional_guardrails") or {}).get("high_risk_pret_flag", 0.28)):
            fl.append("HIGH_RETURN_RISK")
        uncertainty_flags.append(fl)

    return {
        "profile_name": prof_name,
        "config_sha256": cfg_hash,
        "mode": mode,
        "as_of": as_of,
        "lead_time_days": lead_time,
        "hard_cutoff_days": hard_cutoff,
        "trend_snapshot_as_of": trend_as_of_str,
        "gt_skipped_lookahead": gt_skipped_lookahead,
        "active_kws": active_kws_cnt,
        "pwin_raw": pa["pwin_raw"],
        "pwin_cal": pa["pwin_cal"],
        "eprof_raw": pa["eprof_raw"],
        "pret_raw": pa["pret_raw"],
        "evergreen_base": ev_base,
        "h_cut": h_cut,
        "off_season": off_season,
        "is_ood": is_ood,
        "alpha": alpha,
        "gt_boost": gt_boost,
        "top_gt_kw": top_gt_kw,
        "top_gt_sim": top_gt_sim,
        "seasonal_lift": seasonal_lift,
        "final_score": final_score,
        "uncertainty_flags": uncertainty_flags,
    }


# ---------------------------------------------------------------------------
# 5. Full-Pool Decision Ledger Writer (Prospective 0-Order + Outcome Tracking)
# ---------------------------------------------------------------------------
def write_decision_ledger(
    run_id: str,
    as_of: str,
    source_url: str,
    score_meta: Dict[str, Any],
    pool_records: List[Dict[str, Any]],
    model_version: str = "v5_1_mm_temporal_bundle",
) -> Path:
    """Write immutable full-pool Decision Ledger (eligible + selected + excluded) as JSONL."""
    ts_utc = datetime.now(timezone.utc).isoformat()
    out_path = LEDGER_DIR / f"ledger_{as_of}_{run_id}.jsonl"
    tmp_path = out_path.with_suffix(".jsonl.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        for rec in pool_records:
            row = {
                "run_id": run_id,
                "logged_at_utc": ts_utc,
                "as_of": as_of,
                "source_url": source_url,
                "model_version": model_version,
                "config_profile": score_meta.get("profile_name"),
                "config_sha256": score_meta.get("config_sha256"),
                "scoring_mode": score_meta.get("mode"),
                "trend_snapshot_as_of": score_meta.get("trend_snapshot_as_of"),
                "gt_skipped_lookahead": score_meta.get("gt_skipped_lookahead"),
                "operator_action": "pending",
                "override_reason": "",
                **rec,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp_path.replace(out_path)
    return out_path
