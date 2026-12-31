r"""KBT-TrendPulse v5.2 — True Out-of-Sample Retrain, Confound Ablation & Live Re-Infer.

Strictly enforces all contracts from `improve.md` (Section 13):
  1. Leakage-free canonicalization (`min(goods_id)` per `norm_name`, never `max(orders)`).
  2. Strict 0% `norm_name` overlap between Train and Frozen Multi-Stratified 1,500 Test.
  3. Train-fitted `price_ref_stats` (ECDF per category + log-price mean/std) -> 100% batch-invariant.
  4. True Out-of-Sample A/B test: WITH vs WITHOUT `shein_n_gallery_imgs` (source confound audit).
  5. Paired Bootstrap 95% CI, Calibration (ECE/Brier/Slope), Subgroups, and Mode Ablation (`engine_a_only`, `gate_only`, `gate_and_gt`).
  6. Fits final v5.2 production bundle (`v5_2_mm_bundle.pkl`) with embedded `price_ref_stats` + `config_registry` hash,
     and re-runs live inference on `data_infer.csv` (5,149 SKUs) -> `infer_outputs/v5_2_top50.csv`.
"""
from __future__ import annotations

import hashlib
import json
import pickle
import sys
import time
import warnings
from datetime import datetime, timezone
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
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

ROOT = Path(r"C:\dataproduct")
OUT_DIR = ROOT / "KBTBridgeTrain_v5"
INFER_OUT_DIR = OUT_DIR / "infer_outputs"
INFER_OUT_DIR.mkdir(parents=True, exist_ok=True)

if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))
if str(ROOT / "KBTBridgeTrain") not in sys.path:
    sys.path.insert(0, str(ROOT / "KBTBridgeTrain"))
if str(ROOT / "Agent") not in sys.path:
    sys.path.insert(0, str(ROOT / "Agent"))

from generate_manifest import git_commit_short, sha256_file
from infer_v5_top50 import fuzzy_dedup_top
from live_infer_engine import enrich_semantic_text
from run_ablation_v52 import compute_ece, eval_scores_summary, paired_bootstrap_ci, prep_master_eval_df
from scoring_core import (
    apply_price_ref_stats,
    fit_price_ref_stats,
    load_config_profile,
    predict_engine_a_invariant,
    score_candidates,
)
from train_kbt_bridge_v4 import detect_category_v4
from train_kbt_v5_temporal import (
    batched_allseason_knn,
    build_tabular_base,
    compute_est_fulfill_usd,
    doy_from_dt,
    holiday_weights_g,
    norm01_q,
)

MASTER_PQ = ROOT / "data" / "master" / "kbt_master_31k.parquet"
EMB_NPZ = OUT_DIR / "embeddings_v5_multimodal.npz"
FROZEN_TEST_CSV = OUT_DIR / "frozen_split_test_1500_ids.csv"
INFER_CSV = ROOT / "data" / "camoucat_crawl" / "data_infer.csv"
TREND_PACK = ROOT / "Agent" / "seasonal_trend_packs.json"
V51_BUNDLE = OUT_DIR / "v5_1_mm_temporal_bundle.pkl"
V52_BUNDLE = OUT_DIR / "v5_2_mm_bundle.pkl"
REPORT_OUT = OUT_DIR / "v5_2_final_report.json"


def fit_engine_a_v52(
    df_tr: pd.DataFrame,
    E_mm_tr: np.ndarray,
    E_txt_tr: np.ndarray,
    drop_gallery_imgs: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    """Fit Engine A with train-fitted ECDF PA1 (batch-invariant) and optional gallery_imgs removal."""
    n_tr = len(df_tr)
    y_nw = ((pd.to_numeric(df_tr["orders"], errors="coerce").fillna(0) >= 3) & (pd.to_numeric(df_tr["net_profit_total_usd"], errors="coerce").fillna(0) > 0)).astype(int).to_numpy()
    y_prof = np.log1p(np.maximum(0.0, pd.to_numeric(df_tr["net_profit_total_usd"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)))
    y_ret = np.clip(pd.to_numeric(df_tr["effective_refund_rate_pct"], errors="coerce").fillna(14.0).to_numpy(dtype=np.float32) / 100.0, 0.0, 0.80)
    ord_cnt = np.maximum(1.0, pd.to_numeric(df_tr["orders"], errors="coerce").fillna(1.0).to_numpy(dtype=np.float32))
    ref_cnt = y_ret * ord_cnt
    glob_ret = float(ref_cnt.sum() / max(1.0, ord_cnt.sum()))
    y_trap = ((ord_cnt >= 3) & (y_ret >= 0.25)).astype(int)

    # Fit train-only price ECDF (100% batch-invariant)
    price_ref = fit_price_ref_stats(df_tr, is_infer=False)
    X_tab_tr, cat_cols = build_tabular_base(df_tr, is_infer=False)
    X_tab_tr = apply_price_ref_stats(X_tab_tr, price_ref)
    if drop_gallery_imgs and "shein_n_gallery_imgs" in X_tab_tr.columns:
        X_tab_tr = X_tab_tr.drop(columns=["shein_n_gallery_imgs"])

    lp_tr = X_tab_tr["log_price"].to_numpy(dtype=np.float32)
    texts_tr = df_tr["title_clean"].fillna("").map(enrich_semantic_text).tolist()

    svd = TruncatedSVD(n_components=32, random_state=seed)
    svd_tr = svd.fit_transform(E_mm_tr).astype(np.float32)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_tfidf_nw = np.zeros(n_tr, dtype=np.float32)
    oof_tfidf_prof = np.zeros(n_tr, dtype=np.float32)
    oof_emb_nw = np.zeros(n_tr, dtype=np.float32)
    oof_emb_prof = np.zeros(n_tr, dtype=np.float32)
    oof_txt_nw = np.zeros(n_tr, dtype=np.float32)
    oof_cent_margin = np.zeros(n_tr, dtype=np.float32)
    oof_knn_mm = {k: np.zeros(n_tr, dtype=np.float32) for k in ("knn_nw", "knn_prof", "knn_ret", "knn_max_sim", "knn_top5_sim")}
    oof_knn_txt_nw = np.zeros(n_tr, dtype=np.float32)

    for tr_i, va_i in skf.split(np.zeros(n_tr), y_nw):
        wv = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=20000, sublinear_tf=True)
        cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=15000, sublinear_tf=True)
        tr_txt = [texts_tr[i] for i in tr_i]
        va_txt = [texts_tr[i] for i in va_i]
        Xt_tr = sp_hstack([wv.fit_transform(tr_txt), cv.fit_transform(tr_txt)]).tocsr()
        Xt_va = sp_hstack([wv.transform(va_txt), cv.transform(va_txt)]).tocsr()

        oof_tfidf_nw[va_i] = Ridge(alpha=5.0).fit(Xt_tr, y_nw[tr_i]).predict(Xt_va)
        oof_tfidf_prof[va_i] = Ridge(alpha=5.0).fit(Xt_tr, y_prof[tr_i]).predict(Xt_va)
        oof_emb_nw[va_i] = Ridge(alpha=15.0).fit(E_mm_tr[tr_i], y_nw[tr_i]).predict(E_mm_tr[va_i])
        oof_emb_prof[va_i] = Ridge(alpha=15.0).fit(E_mm_tr[tr_i], y_prof[tr_i]).predict(E_mm_tr[va_i])
        oof_txt_nw[va_i] = Ridge(alpha=15.0).fit(E_txt_tr[tr_i], y_nw[tr_i]).predict(E_txt_tr[va_i])

        nw_m = y_nw[tr_i] == 1
        tr_m = y_trap[tr_i] == 1
        c_nw = E_mm_tr[tr_i][nw_m].mean(axis=0); c_nw /= max(1e-9, float(np.linalg.norm(c_nw)))
        c_tr = E_mm_tr[tr_i][tr_m].mean(axis=0) if tr_m.any() else -c_nw; c_tr /= max(1e-9, float(np.linalg.norm(c_tr)))
        oof_cent_margin[va_i] = (E_mm_tr[va_i] @ c_nw) - (E_mm_tr[va_i] @ c_tr)

        km = batched_allseason_knn(E_mm_tr[va_i], lp_tr[va_i], E_mm_tr[tr_i], lp_tr[tr_i], y_nw[tr_i], y_prof[tr_i], ref_cnt[tr_i], ord_cnt[tr_i], glob_ret, k=30)
        for kn, arr in km.items():
            oof_knn_mm[kn][va_i] = arr
        kt = batched_allseason_knn(E_txt_tr[va_i], lp_tr[va_i], E_txt_tr[tr_i], lp_tr[tr_i], y_nw[tr_i], y_prof[tr_i], ref_cnt[tr_i], ord_cnt[tr_i], glob_ret, k=30)
        oof_knn_txt_nw[va_i] = kt["knn_nw"]

    extra = pd.DataFrame(index=X_tab_tr.index)
    for j in range(svd_tr.shape[1]):
        extra[f"svd_{j}"] = svd_tr[:, j]
    extra["ridge_tfidf_nw"] = oof_tfidf_nw
    extra["ridge_tfidf_prof"] = oof_tfidf_prof
    extra["ridge_emb_nw"] = oof_emb_nw
    extra["ridge_emb_prof"] = oof_emb_prof
    extra["ridge_txt_nw"] = oof_txt_nw
    extra["emb_cent_margin"] = oof_cent_margin
    for kn, arr in oof_knn_mm.items():
        extra[f"emb_{kn}"] = arr
    extra["txt_knn_nw"] = oof_knn_txt_nw
    X_tr = pd.concat([X_tab_tr, extra], axis=1)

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

    iso = IsotonicRegression(y_min=0.02, y_max=0.92, out_of_bounds="clip").fit(oof_pwin, y_nw)
    q_pwin = (float(np.quantile(oof_pwin, 0.02)), float(np.quantile(oof_pwin, 0.98)))
    q_prof = (float(np.quantile(oof_eprof, 0.02)), float(np.quantile(oof_eprof, 0.98)))
    oof_raw = (0.55 * norm01_q(oof_pwin, *q_pwin) + 0.45 * norm01_q(oof_eprof, *q_prof)) * np.clip(1.0 - 0.65 * np.clip(oof_pret, 0.02, 0.70), 0.35, 1.0)
    q_raw = (float(np.quantile(oof_raw, 0.02)), float(np.quantile(oof_raw, 0.98)))

    w_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=20000, sublinear_tf=True)
    c_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=15000, sublinear_tf=True)
    Xt_full = sp_hstack([w_vec.fit_transform(texts_tr), c_vec.fit_transform(texts_tr)]).tocsr()
    r_tfidf_nw = Ridge(alpha=5.0).fit(Xt_full, y_nw)
    r_tfidf_prof = Ridge(alpha=5.0).fit(Xt_full, y_prof)
    r_emb_nw = Ridge(alpha=15.0).fit(E_mm_tr, y_nw)
    r_emb_prof = Ridge(alpha=15.0).fit(E_mm_tr, y_prof)
    r_txt_nw = Ridge(alpha=15.0).fit(E_txt_tr, y_nw)

    nw_m = y_nw == 1
    tr_m = y_trap == 1
    c_nw = E_mm_tr[nw_m].mean(axis=0); c_nw /= max(1e-9, float(np.linalg.norm(c_nw)))
    c_tr = E_mm_tr[tr_m].mean(axis=0) if tr_m.any() else -c_nw; c_tr /= max(1e-9, float(np.linalg.norm(c_tr)))

    cb_cls = CatBoostClassifier(iterations=650, depth=6, learning_rate=0.045, l2_leaf_reg=10.0, random_seed=seed, verbose=0).fit(X_tr, y_nw, cat_features=cat_cols)
    cb_prof = CatBoostRegressor(iterations=650, depth=6, learning_rate=0.045, l2_leaf_reg=10.0, random_seed=seed, verbose=0).fit(X_tr, y_prof, cat_features=cat_cols)
    cb_ret = CatBoostRegressor(iterations=500, depth=6, learning_rate=0.045, l2_leaf_reg=10.0, random_seed=seed, verbose=0).fit(X_tr, y_ret, cat_features=cat_cols)

    return {
        "feature_cols": list(X_tr.columns),
        "cat_cols": cat_cols,
        "drop_gallery_imgs": drop_gallery_imgs,
        "price_ref_stats": price_ref,
        "svd": svd,
        "w_vec": w_vec,
        "c_vec": c_vec,
        "r_tfidf_nw": r_tfidf_nw,
        "r_tfidf_prof": r_tfidf_prof,
        "r_emb_nw": r_emb_nw,
        "r_emb_prof": r_emb_prof,
        "r_txt_nw": r_txt_nw,
        "c_nw": c_nw,
        "c_tr": c_tr,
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
        "top_features": [(k, round(float(v), 2)) for k, v in sorted(zip(X_tr.columns, cb_cls.get_feature_importance()), key=lambda z: -z[1])[:15]],
    }


def main() -> None:
    t0 = time.time()
    prof_name, prof_cfg, cfg_hash = load_config_profile("dropship_listing_v1")
    npz = np.load(EMB_NPZ, allow_pickle=True)
    trend_pack = json.loads(TREND_PACK.read_text(encoding="utf-8")) if TREND_PACK.is_file() else {}
    kw_texts = npz["kw_texts"].tolist()
    kw_emb = npz["kw_emb"].astype(np.float32)
    with V51_BUNDLE.open("rb") as f:
        v51_b = pickle.load(f)
    engine_b_ref = v51_b["engine_b"]

    print("[v5.2-Retrain] Loading Master 31K + Leakage-Free Canonicalization...", flush=True)
    df_raw = pd.read_parquet(MASTER_PQ)
    df_all, E_mm_all, E_txt_all = prep_master_eval_df(df_raw, npz)

    # Strict 0% norm_name overlap split against Frozen 1,500 Test
    frozen_ids = set(pd.read_csv(FROZEN_TEST_CSV, dtype=str)["goods_id"].astype(str).str.strip().tolist())
    test_nns = set(df_all[df_all["goods_id"].isin(frozen_ids)]["nn"].tolist())
    m_te = df_all["nn"].isin(test_nns).to_numpy()
    m_tr = ~m_te

    df_tr, E_mm_tr, E_txt_tr = df_all[m_tr].reset_index(drop=True), E_mm_all[m_tr], E_txt_all[m_tr]
    df_te, E_mm_te, E_txt_te = df_all[m_te].reset_index(drop=True), E_mm_all[m_te], E_txt_all[m_te]
    assert len(set(df_tr["nn"]) & set(df_te["nn"])) == 0, "LEAKAGE: norm_name overlap!"
    print(f"[v5.2-Retrain] Strict Split: Train={len(df_tr):,} | Frozen OOS Test={len(df_te):,} (0% overlap)", flush=True)

    y_nw_te = ((pd.to_numeric(df_te["orders"], errors="coerce").fillna(0) >= 3) & (pd.to_numeric(df_te["net_profit_total_usd"], errors="coerce").fillna(0) > 0)).astype(int).to_numpy()
    y_ord_te = pd.to_numeric(df_te["orders"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    y_prof_te = pd.to_numeric(df_te["net_profit_total_usd"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    y_ret_te = (pd.to_numeric(df_te["effective_refund_rate_pct"], errors="coerce").fillna(14.0) / 100.0).to_numpy(dtype=np.float64)

    # 1. TRUE Out-of-Sample A/B: WITH vs WITHOUT `shein_n_gallery_imgs`
    print("[v5.2-Retrain] Training OOS Model A (WITH shein_n_gallery_imgs)...", flush=True)
    art_with = fit_engine_a_v52(df_tr, E_mm_tr, E_txt_tr, drop_gallery_imgs=False, seed=42)
    b_with = {"engine_a": art_with, "engine_b": engine_b_ref}
    pa_with = predict_engine_a_invariant(art_with, df_te, E_mm_te, E_txt_te, is_infer=False)

    print("[v5.2-Retrain] Training OOS Model B (NO shein_n_gallery_imgs — Confound Removed)...", flush=True)
    art_nogal = fit_engine_a_v52(df_tr, E_mm_tr, E_txt_tr, drop_gallery_imgs=True, seed=42)
    b_nogal = {"engine_a": art_nogal, "engine_b": engine_b_ref}
    pa_nogal = predict_engine_a_invariant(art_nogal, df_te, E_mm_te, E_txt_te, is_infer=False)

    # Simple Baseline Rule on Frozen Test
    p_te = pd.to_numeric(df_te["fulfill_price"], errors="coerce").fillna(20.0).to_numpy()
    sz_te = pd.to_numeric(df_te.get("shein_n_sizes", 3.0), errors="coerce").fillna(3.0).to_numpy()
    base_score = (1.0 / (1.0 + np.exp((p_te - 22.0) / 6.0))) * (0.6 + 0.4 * np.clip(sz_te / 6.0, 0.0, 1.0))

    def rich_eval(scores: np.ndarray, pwin_cal: Optional[np.ndarray], off_arr: np.ndarray) -> Dict[str, Any]:
        s = eval_scores_summary(y_nw_te, y_prof_te, y_ret_te, scores, off_arr, k=50)
        top50 = np.argsort(-scores)[:50]
        base_nw_rate = float(y_nw_te.mean())
        s["top50_nw_lift_vs_random"] = round(s["top50_nw_rate"] / max(1e-6, base_nw_rate), 2)
        s["top50_orders_share_pct"] = round(float(y_ord_te[top50].sum() / max(1.0, y_ord_te.sum()) * 100.0), 2)
        s["top50_orders_lift"] = round(s["top50_orders_share_pct"] / (50.0 / len(y_nw_te) * 100.0), 2)
        s["top50_profit_share_pct"] = round(float(y_prof_te[top50].sum() / max(1.0, y_prof_te.sum()) * 100.0), 2)
        s["top50_profit_lift"] = round(s["top50_profit_share_pct"] / (50.0 / len(y_nw_te) * 100.0), 2)
        if pwin_cal is not None:
            ece, _ = compute_ece(y_nw_te, pwin_cal, n_bins=10)
            s["ece_10bin"] = ece
            s["brier_score"] = round(float(brier_score_loss(y_nw_te, np.clip(pwin_cal, 0.0, 1.0))), 4)
        return s

    oos_results: Dict[str, Any] = {}
    z_off = np.zeros(len(df_te), dtype=np.int8)
    oos_results["baseline_rule"] = rich_eval(base_score, None, z_off)
    oos_results["v52_with_gallery_engine_a"] = {
        **rich_eval(pa_with["evergreen_base"], pa_with["pwin_cal"], z_off),
        "paired_vs_baseline": paired_bootstrap_ci(y_prof_te, pa_with["evergreen_base"], base_score),
    }
    oos_results["v52_no_gallery_engine_a"] = {
        **rich_eval(pa_nogal["evergreen_base"], pa_nogal["pwin_cal"], z_off),
        "paired_vs_baseline": paired_bootstrap_ci(y_prof_te, pa_nogal["evergreen_base"], base_score),
        "paired_vs_with_gallery": paired_bootstrap_ci(y_prof_te, pa_nogal["evergreen_base"], pa_with["evergreen_base"]),
    }

    # Mode ablation on True OOS (no_gallery model)
    for mode in ("gate_only", "gate_and_gt", "full_experimental"):
        rm = score_candidates(
            b_nogal, df_te, E_mm_te, E_txt_te, as_of="2026-12-30", mode=mode, is_infer=False,
            trend_pack=trend_pack, kw_texts=kw_texts, kw_emb=kw_emb, precomputed_a=pa_nogal,
        )
        oos_results[f"v52_no_gallery_{mode}"] = {
            **rich_eval(rm["final_score"], pa_nogal["pwin_cal"], rm["off_season"]),
            "paired_vs_engine_a": paired_bootstrap_ci(y_prof_te, rm["final_score"], pa_nogal["evergreen_base"]),
        }

    # 2. Fit FINAL clean v5.2 Production Bundle on all canonical designs (dropping confounded gallery_imgs!)
    print("[v5.2-Retrain] Fitting FINAL v5.2 Production Bundle (all 28,483 designs, NO gallery confound, train-fitted ECDF)...", flush=True)
    art_prod = fit_engine_a_v52(df_all, E_mm_all, E_txt_all, drop_gallery_imgs=True, seed=42)
    prod_bundle = {
        "version": "v5.2_contract_locked_clean",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_profile": prof_name,
        "config_sha256": cfg_hash,
        "code_commit": git_commit_short(),
        "drop_gallery_imgs": True,
        "n_train_designs": int(len(df_all)),
        "engine_a": art_prod,
        "engine_b": engine_b_ref,
    }
    tmp_b = V52_BUNDLE.with_suffix(".pkl.tmp")
    with tmp_b.open("wb") as f:
        pickle.dump(prod_bundle, f)
    tmp_b.replace(V52_BUNDLE)
    print(f"[v5.2-Retrain] Saved {V52_BUNDLE} ({V52_BUNDLE.stat().st_size / 1e6:.1f} MB)", flush=True)

    # 3. Re-run Live Inference on 5,149 SKUs (`as_of=2026-12-31`, `mode=gate_and_gt`)
    infer_summary: Dict[str, Any] = {}
    if INFER_CSV.is_file():
        df_inf = pd.read_csv(INFER_CSV, dtype=str)
        df_inf["goods_id"] = df_inf["goods_id"].astype(str).str.strip()
        imap = {str(g): i for i, g in enumerate(npz["infer_ids"].tolist())}
        df_inf = df_inf[df_inf["goods_id"].isin(imap)].drop_duplicates("goods_id").reset_index(drop=True)
        ii = np.array([imap[g] for g in df_inf["goods_id"].tolist()], dtype=np.int32)
        E_mm_i = npz["infer_mm"][ii].astype(np.float32)
        E_txt_i = npz["infer_txt"][ii].astype(np.float32)
        df_inf["title_clean"] = df_inf["title"].fillna("").astype(str).str.strip()
        raw_p = pd.to_numeric(df_inf.get("price", np.nan), errors="coerce")
        if "currency" in df_inf.columns:
            cur = df_inf["currency"].fillna("").astype(str).str.strip().str.upper()
            raw_p = raw_p.where((cur == "") | (cur == "USD"), np.nan)
        df_inf["shein_price"] = raw_p
        df_inf["ref_price_usd"] = raw_p
        df_inf["shein_brand"] = df_inf.get("brand", "").fillna("").astype(str)
        df_inf["shein_n_sizes"] = df_inf.get("sizes", "").fillna("").apply(lambda s: len([x for x in str(s).split("|") if x.strip()]) or np.nan)
        df_inf["shein_n_colors"] = df_inf.get("colors", "").fillna("").apply(lambda s: len([x for x in str(s).split("|") if x.strip()]) or np.nan)
        df_inf["shein_n_gallery_imgs"] = np.nan
        df_inf["has_shein_enrich"] = 1
        df_inf["modality_flag"] = npz["infer_has_img"][ii].astype(np.int8)
        df_inf["cos_img_txt"] = npz["infer_cos_it"][ii].astype(np.float32)
        pil_i = npz["infer_pil"][ii]
        df_inf["vis_resolution_mp"] = pil_i[:, 0]
        df_inf["vis_aspect_ratio"] = pil_i[:, 1]
        df_inf["vis_brightness_mean"] = pil_i[:, 2]
        df_inf["vis_bg_clutter_score"] = pil_i[:, 3]
        df_inf["cat"] = df_inf["title_clean"].map(detect_category_v4)

        sc_i = score_candidates(
            prod_bundle, df_inf, E_mm_i, E_txt_i, as_of="2026-12-31", mode="gate_and_gt",
            is_infer=True, trend_pack=trend_pack, kw_texts=kw_texts, kw_emb=kw_emb,
        )
        df_inf["pwin_cal"] = sc_i["pwin_cal"]
        df_inf["pret_raw"] = sc_i["pret_raw"]
        df_inf["evergreen_base"] = sc_i["evergreen_base"]
        df_inf["seasonal_lift"] = sc_i["seasonal_lift"]
        df_inf["final_score"] = sc_i["final_score"]
        df_inf["off_season"] = sc_i["off_season"]
        df_inf["h_cut"] = sc_i["h_cut"]
        df_inf["top_gt_kw"] = sc_i["top_gt_kw"]
        df_inf["uncertainty_flags"] = ["|".join(fl) for fl in sc_i["uncertainty_flags"]]

        clean = df_inf[(df_inf["cat"] != "Trang trí / quà") & (df_inf["h_cut"] > 0.0) & (df_inf["off_season"] == 0)].sort_values("final_score", ascending=False)
        deduped = fuzzy_dedup_top(clean, sim_thr=0.78, price_close=0.22, limit_scan=600)
        top50 = deduped.head(50).copy()
        top50.insert(0, "rank", range(1, len(top50) + 1))
        out_csv = INFER_OUT_DIR / "v5_2_top50_2026-12-31.csv"
        top50[["rank", "goods_id", "title_clean", "cat", "shein_price", "final_score", "evergreen_base", "seasonal_lift", "pwin_cal", "pret_raw", "top_gt_kw", "uncertainty_flags"]].to_csv(out_csv, index=False, encoding="utf-8-sig")

        infer_summary = {
            "as_of": "2026-12-31",
            "pool_total": int(len(df_inf)),
            "pool_clean": int(len(clean)),
            "top50_csv": str(out_csv),
            "top50_avg_pwin_pct": round(float(top50["pwin_cal"].mean() * 100.0), 1),
            "top50_avg_pret_pct": round(float(top50["pret_raw"].mean() * 100.0), 1),
            "top50_cat_dist": top50["cat"].value_counts().to_dict(),
            "top5_preview": [
                {
                    "rank": int(r["rank"]),
                    "goods_id": r["goods_id"],
                    "cat": r["cat"],
                    "title": r["title_clean"][:65],
                    "price": round(float(r["shein_price"]), 2) if pd.notna(r["shein_price"]) else None,
                    "pwin_pct": round(float(r["pwin_cal"] * 100), 1),
                    "pret_pct": round(float(r["pret_raw"] * 100), 1),
                    "score": round(float(r["final_score"]), 4),
                }
                for _, r in top50.head(5).iterrows()
            ],
        }

    report = {
        "version": "v5.2_true_oos_retrain",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.time() - t0, 1),
        "config_profile": prof_name,
        "config_sha256": cfg_hash,
        "train_n": int(len(df_tr)),
        "frozen_oos_test_n": int(len(df_te)),
        "true_oos_frozen_results": oos_results,
        "prod_top_features_no_gallery": art_prod["top_features"],
        "live_infer_v52": infer_summary,
    }
    REPORT_OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== V5.2 TRUE OUT-OF-SAMPLE SUMMARY ({report['elapsed_sec']}s) ===")
    print(json.dumps(oos_results, ensure_ascii=False, indent=2))
    print("\n=== LIVE INFER TOP-50 SUMMARY ===")
    print(json.dumps(infer_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
