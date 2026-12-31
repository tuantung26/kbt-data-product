r"""KBT-TrendPulse v5.2 — Fair Ablation, Paired Bootstrap 95% CI, Calibration, Gate & Confound Audit.

Outputs immutable `KBTBridgeTrain_v5/eval_manifest.json` using the exact same `scoring_core.score_candidates`
function used in live inference (`url_infer_app.py`, `v5_ui_server.py`).
"""
from __future__ import annotations

import hashlib
import json
import pickle
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

ROOT = Path(r"C:\dataproduct")
OUT_DIR = ROOT / "KBTBridgeTrain_v5"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))
if str(ROOT / "KBTBridgeTrain") not in sys.path:
    sys.path.insert(0, str(ROOT / "KBTBridgeTrain"))

from generate_manifest import git_commit_short, sha256_file
from scoring_core import (
    canonicalize_point_in_time,
    compute_fold_maturity_30d,
    fit_price_ref_stats,
    load_config_profile,
    predict_engine_a_invariant,
    score_candidates,
)
from train_kbt_bridge_v4 import detect_category_v4
from train_kbt_v5_temporal import ndcg_at_k

MASTER_PQ = ROOT / "data" / "master" / "kbt_master_31k.parquet"
ORDER_CSV = ROOT / "data" / "kbt_bridge" / "kbt_31k_goods_ids_chi_tiet_don.csv"
EMB_NPZ = OUT_DIR / "embeddings_v5_multimodal.npz"
BUNDLE_PKL = OUT_DIR / "v5_1_mm_temporal_bundle.pkl"
FROZEN_TEST_CSV = OUT_DIR / "frozen_split_test_1500_ids.csv"
INFER_CSV = ROOT / "data" / "camoucat_crawl" / "data_infer.csv"
TREND_PACK = ROOT / "Agent" / "seasonal_trend_packs.json"
EVAL_MANIFEST_OUT = OUT_DIR / "eval_manifest.json"


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> Tuple[float, List[Dict[str, Any]]]:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    rows = []
    n = len(y_true)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        m = (y_prob >= lo) & (y_prob <= hi if b == n_bins - 1 else y_prob < hi)
        cnt = int(m.sum())
        if cnt == 0:
            continue
        acc = float(y_true[m].mean())
        conf = float(y_prob[m].mean())
        ece += (cnt / max(1, n)) * abs(acc - conf)
        rows.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": cnt, "avg_pred": round(conf, 4), "emp_rate": round(acc, 4)})
    return round(float(ece), 4), rows


def paired_bootstrap_ci(
    y_profit: np.ndarray,
    score_cand: np.ndarray,
    score_ref: np.ndarray,
    k: int = 50,
    n_boot: int = 500,
    seed: int = 42,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(y_profit)
    k_eff = min(k, n)
    d_prof = np.empty(n_boot, dtype=np.float64)
    d_ndcg = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yp = y_profit[idx]
        sc = score_cand[idx]
        sr = score_ref[idx]
        pc = float(yp[np.argsort(-sc)[:k_eff]].sum())
        pr = float(yp[np.argsort(-sr)[:k_eff]].sum())
        d_prof[b] = pc - pr
        d_ndcg[b] = ndcg_at_k(yp, sc, k=k_eff) - ndcg_at_k(yp, sr, k=k_eff)
    return {
        "delta_profit_mean": round(float(np.mean(d_prof)), 2),
        "delta_profit_ci95": [round(float(np.quantile(d_prof, 0.025)), 2), round(float(np.quantile(d_prof, 0.975)), 2)],
        "delta_ndcg_mean": round(float(np.mean(d_ndcg)), 4),
        "delta_ndcg_ci95": [round(float(np.quantile(d_ndcg, 0.025)), 4), round(float(np.quantile(d_ndcg, 0.975)), 4)],
        "ci_excludes_zero_profit": bool(np.quantile(d_prof, 0.025) > 0 or np.quantile(d_prof, 0.975) < 0),
    }


def prep_master_eval_df(df_m: pd.DataFrame, npz: Any) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    df = df_m.copy()
    df["goods_id"] = df["goods_id"].astype(str).str.strip()
    t = df["shein_title"].fillna("").astype(str).str.strip()
    if "product_name" in df.columns:
        t = t.where(t != "", df["product_name"].fillna("").astype(str).str.strip())
    df["title_clean"] = t
    df = canonicalize_point_in_time(df)

    id_map = {str(g): i for i, g in enumerate(npz["bridge_gids"].tolist())}
    df = df[df["goods_id"].isin(id_map)].reset_index(drop=True)
    e_idx = np.array([id_map[g] for g in df["goods_id"].tolist()], dtype=np.int32)
    E_mm = npz["bridge_mm"][e_idx].astype(np.float32)
    E_txt = npz["bridge_txt"][e_idx].astype(np.float32)
    df["modality_flag"] = npz["bridge_has_img"][e_idx].astype(np.int8)
    df["cos_img_txt"] = npz["bridge_cos_it"][e_idx].astype(np.float32)
    pil = npz["bridge_pil"][e_idx]
    df["vis_resolution_mp"] = pil[:, 0].astype(np.float32)
    df["vis_aspect_ratio"] = pil[:, 1].astype(np.float32)
    df["vis_brightness_mean"] = pil[:, 2].astype(np.float32)
    df["vis_bg_clutter_score"] = pil[:, 3].astype(np.float32)
    df["cat_v4"] = df["title_clean"].map(detect_category_v4).astype(str)
    df["shein_price"] = pd.to_numeric(df.get("shein_price", np.nan), errors="coerce")
    df["ref_price_usd"] = pd.to_numeric(df.get("ref_price_usd", df.get("fulfill_price", np.nan)), errors="coerce")
    return df, E_mm, E_txt


def eval_scores_summary(
    y_nw: np.ndarray,
    y_prof: np.ndarray,
    y_ret: np.ndarray,
    scores: np.ndarray,
    off_season: np.ndarray,
    k: int = 50,
) -> Dict[str, Any]:
    k_eff = min(k, len(y_nw))
    top_i = np.argsort(-scores)[:k_eff]
    auc = round(float(roc_auc_score(y_nw, scores)), 4) if len(np.unique(y_nw)) > 1 else 0.0
    return {
        "n": int(len(y_nw)),
        "roc_auc": auc,
        "ndcg_at_50": ndcg_at_k(y_prof, scores, k=k_eff),
        "top50_nw_count": int(y_nw[top_i].sum()),
        "top50_nw_rate": round(float(y_nw[top_i].mean()), 4),
        "top50_proxy_profit_usd": round(float(y_prof[top_i].sum()), 2),
        "top50_avg_return_rate": round(float(np.nanmean(y_ret[top_i])), 4),
        "top50_off_season_rate": round(float(off_season[top_i].mean()), 4),
    }


def main() -> None:
    t0 = time.time()
    prof_name, prof_cfg, cfg_hash = load_config_profile("dropship_listing_v1")
    with BUNDLE_PKL.open("rb") as f:
        bundle = pickle.load(f)
    npz = np.load(EMB_NPZ, allow_pickle=True)
    trend_pack = json.loads(TREND_PACK.read_text(encoding="utf-8")) if TREND_PACK.is_file() else {}
    kw_texts = npz["kw_texts"].tolist()
    kw_emb = npz["kw_emb"].astype(np.float32)

    df_raw = pd.read_parquet(MASTER_PQ)
    df_all, E_mm_all, E_txt_all = prep_master_eval_df(df_raw, npz)
    price_ref = fit_price_ref_stats(df_all, is_infer=False)

    # Load frozen 1,500 candidate IDs
    frozen_ids = set(pd.read_csv(FROZEN_TEST_CSV, dtype=str)["goods_id"].astype(str).str.strip().tolist())
    m_froz = df_all["goods_id"].isin(frozen_ids).to_numpy()
    df_f = df_all[m_froz].reset_index(drop=True)
    E_mm_f = E_mm_all[m_froz]
    E_txt_f = E_txt_all[m_froz]
    cand_hash = hashlib.sha256("\n".join(sorted(df_f["goods_id"].tolist())).encode("utf-8")).hexdigest()[:16]

    y_nw_f = ((pd.to_numeric(df_f["orders"], errors="coerce").fillna(0) >= 3) & (pd.to_numeric(df_f["net_profit_total_usd"], errors="coerce").fillna(0) > 0)).astype(int).to_numpy()
    y_prof_f = pd.to_numeric(df_f["net_profit_total_usd"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    y_ret_f = (pd.to_numeric(df_f["effective_refund_rate_pct"], errors="coerce").fillna(14.0) / 100.0).to_numpy(dtype=np.float64)

    # 1. Ablation on Frozen 1,500 (same candidates, same scoring_core, as_of=2026-12-30)
    pa_f = predict_engine_a_invariant(bundle["engine_a"], df_f, E_mm_f, E_txt_f, is_infer=False, price_ref=price_ref)
    # Simple baseline rule: lower price (<$25) + more sizes
    p_f = pd.to_numeric(df_f["fulfill_price"], errors="coerce").fillna(20.0).to_numpy()
    sz_f = pd.to_numeric(df_f.get("shein_n_sizes", 3.0), errors="coerce").fillna(3.0).to_numpy()
    base_rule_score = (1.0 / (1.0 + np.exp((p_f - 22.0) / 6.0))) * (0.6 + 0.4 * np.clip(sz_f / 6.0, 0.0, 1.0))

    ablation_frozen: Dict[str, Any] = {}
    res_a = score_candidates(bundle, df_f, E_mm_f, E_txt_f, as_of="2026-12-30", mode="engine_a_only", is_infer=False, price_ref=price_ref, precomputed_a=pa_f)
    ablation_frozen["baseline_price_sizes_rule"] = {
        **eval_scores_summary(y_nw_f, y_prof_f, y_ret_f, base_rule_score, np.zeros(len(df_f), dtype=np.int8)),
        "paired_vs_engine_a": paired_bootstrap_ci(y_prof_f, base_rule_score, res_a["final_score"]),
    }
    for mode in ("engine_a_only", "gate_only", "gate_and_gt", "full_experimental"):
        rm = score_candidates(
            bundle, df_f, E_mm_f, E_txt_f, as_of="2026-12-30", mode=mode, is_infer=False,
            trend_pack=trend_pack, kw_texts=kw_texts, kw_emb=kw_emb, price_ref=price_ref, precomputed_a=pa_f,
        )
        entry = eval_scores_summary(y_nw_f, y_prof_f, y_ret_f, rm["final_score"], rm["off_season"])
        entry["gt_skipped_lookahead"] = rm["gt_skipped_lookahead"]
        if mode != "engine_a_only":
            entry["paired_vs_engine_a"] = paired_bootstrap_ci(y_prof_f, rm["final_score"], res_a["final_score"])
        ablation_frozen[mode] = entry

    # 2. Hard-Cutoff / Off-Season Gate Audit on Frozen 1,500 (false-veto, coverage, opportunity cost)
    res_gate = score_candidates(bundle, df_f, E_mm_f, E_txt_f, as_of="2026-12-30", mode="gate_only", is_infer=False, price_ref=price_ref, precomputed_a=pa_f)
    vetoed_mask = (res_gate["h_cut"] == 0.0) | (res_gate["off_season"] == 1)
    gate_audit = {
        "as_of": "2026-12-30",
        "pool_size": int(len(df_f)),
        "vetoed_or_damped_count": int(vetoed_mask.sum()),
        "coverage_pct": round(float((~vetoed_mask).mean() * 100.0), 2),
        "false_veto_nw_count": int(y_nw_f[vetoed_mask].sum()) if vetoed_mask.any() else 0,
        "false_veto_rate_among_vetoed": round(float(y_nw_f[vetoed_mask].mean()), 4) if vetoed_mask.any() else 0.0,
        "opportunity_cost_proxy_profit_usd": round(float(np.maximum(0.0, y_prof_f[vetoed_mask]).sum()), 2) if vetoed_mask.any() else 0.0,
    }

    # 3. Calibration Audit (ECE, Brier, Reliability) & Subgroup Metrics on Frozen 1,500
    ece, rel_bins = compute_ece(y_nw_f, pa_f["pwin_cal"], n_bins=10)
    brier = round(float(brier_score_loss(y_nw_f, np.clip(pa_f["pwin_cal"], 0.0, 1.0))), 4)
    slope, intercept = np.polyfit(pa_f["pwin_cal"], y_nw_f, 1)
    calibration = {
        "ece_10bin": ece,
        "brier_score": brier,
        "calibration_slope": round(float(slope), 4),
        "calibration_intercept": round(float(intercept), 4),
        "reliability_bins": rel_bins,
    }

    subgroups: Dict[str, Any] = {}
    for label, mask in [
        ("has_image_1", df_f["modality_flag"].to_numpy() == 1),
        ("has_image_0", df_f["modality_flag"].to_numpy() == 0),
        ("fashion_core", ~df_f["cat_v4"].isin(["Khác", "Trang trí / quà"]).to_numpy()),
        ("non_core_other", df_f["cat_v4"].isin(["Khác", "Trang trí / quà"]).to_numpy()),
        ("price_under_25", p_f < 25.0),
        ("price_25_plus", p_f >= 25.0),
    ]:
        if int(mask.sum()) >= 10:
            subgroups[label] = {
                "n": int(mask.sum()),
                "nw_rate": round(float(y_nw_f[mask].mean()), 4),
                "roc_auc": round(float(roc_auc_score(y_nw_f[mask], res_a["final_score"][mask])), 4) if len(np.unique(y_nw_f[mask])) > 1 else None,
                "avg_pred_pwin": round(float(pa_f["pwin_cal"][mask].mean()), 4),
            }

    # 4. Fold-Specific Maturity Temporal Ablation (T9, T10, T11; observation_end = fold_end + 30d)
    fdt_col = "first_order_date" if "first_order_date" in df_all.columns else "don_dau_gmt7"
    df_all["_fdt"] = pd.to_datetime(df_all[fdt_col], errors="coerce")
    temporal_folds: Dict[str, Any] = {}
    for fold_name, as_of_str, win_start, win_end, obs_end in [
        ("2026-09", "2026-09-01", "2026-09-01", "2026-09-30", "2026-10-30"),
        ("2026-10", "2026-10-01", "2026-10-01", "2026-10-31", "2026-11-30"),
        ("2026-11", "2026-11-01", "2026-11-01", "2026-11-30", "2026-12-30"),
    ]:
        m_win = (df_all["_fdt"] >= pd.Timestamp(win_start)) & (df_all["_fdt"] <= pd.Timestamp(win_end))
        m_mat = compute_fold_maturity_30d(df_all["_fdt"], pd.Timestamp(obs_end), horizon_days=30)
        m_fold = (m_win & m_mat).to_numpy()
        df_k = df_all[m_fold].reset_index(drop=True)
        E_mm_k = E_mm_all[m_fold]
        E_txt_k = E_txt_all[m_fold]
        if len(df_k) < 50:
            continue
        # Proxy 30d profit: orders in [first_order, first_order + 30d] * avg net profit per order
        yk_nw = ((pd.to_numeric(df_k["orders"], errors="coerce").fillna(0) >= 3) & (pd.to_numeric(df_k["net_profit_total_usd"], errors="coerce").fillna(0) > 0)).astype(int).to_numpy()
        yk_prof = pd.to_numeric(df_k["net_profit_total_usd"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        yk_ret = (pd.to_numeric(df_k["effective_refund_rate_pct"], errors="coerce").fillna(14.0) / 100.0).to_numpy(dtype=np.float64)

        pa_k = predict_engine_a_invariant(bundle["engine_a"], df_k, E_mm_k, E_txt_k, is_infer=False, price_ref=price_ref)
        r_a = score_candidates(bundle, df_k, E_mm_k, E_txt_k, as_of=as_of_str, mode="engine_a_only", is_infer=False, price_ref=price_ref, precomputed_a=pa_k)
        r_g = score_candidates(bundle, df_k, E_mm_k, E_txt_k, as_of=as_of_str, mode="gate_only", is_infer=False, price_ref=price_ref, precomputed_a=pa_k)
        r_gt = score_candidates(bundle, df_k, E_mm_k, E_txt_k, as_of=as_of_str, mode="gate_and_gt", is_infer=False, trend_pack=trend_pack, kw_texts=kw_texts, kw_emb=kw_emb, price_ref=price_ref, precomputed_a=pa_k)
        r_exp = score_candidates(bundle, df_k, E_mm_k, E_txt_k, as_of=as_of_str, mode="full_experimental", is_infer=False, trend_pack=trend_pack, kw_texts=kw_texts, kw_emb=kw_emb, price_ref=price_ref, precomputed_a=pa_k)
        temporal_folds[fold_name] = {
            "as_of": as_of_str,
            "fold_observation_end": obs_end,
            "n_mature_candidates": int(len(df_k)),
            "gt_skipped_lookahead": r_gt["gt_skipped_lookahead"],
            "engine_a_only": eval_scores_summary(yk_nw, yk_prof, yk_ret, r_a["final_score"], r_a["off_season"]),
            "gate_only": {
                **eval_scores_summary(yk_nw, yk_prof, yk_ret, r_g["final_score"], r_g["off_season"]),
                "paired_vs_engine_a": paired_bootstrap_ci(yk_prof, r_g["final_score"], r_a["final_score"]),
            },
            "full_experimental": {
                **eval_scores_summary(yk_nw, yk_prof, yk_ret, r_exp["final_score"], r_exp["off_season"]),
                "paired_vs_engine_a": paired_bootstrap_ci(yk_prof, r_exp["final_score"], r_a["final_score"]),
            },
        }

    # 5. Confound Audit: neutralize `shein_n_gallery_imgs` -> measure rank flip & metric delta
    df_f_nogal = df_f.copy()
    df_f_nogal["shein_n_gallery_imgs"] = np.nan
    pa_nogal = predict_engine_a_invariant(bundle["engine_a"], df_f_nogal, E_mm_f, E_txt_f, is_infer=False, price_ref=price_ref)
    top50_orig = set(np.argsort(-res_a["final_score"])[:50].tolist())
    top50_nogal = set(np.argsort(-pa_nogal["evergreen_base"])[:50].tolist())
    gallery_confound_audit = {
        "top50_overlap_when_gallery_neutralized": int(len(top50_orig & top50_nogal)),
        "rank_flip_at_50_pct": round((1.0 - len(top50_orig & top50_nogal) / 50.0) * 100.0, 1),
        "metrics_with_gallery": eval_scores_summary(y_nw_f, y_prof_f, y_ret_f, res_a["final_score"], np.zeros(len(df_f), dtype=np.int8)),
        "metrics_gallery_neutralized": eval_scores_summary(y_nw_f, y_prof_f, y_ret_f, pa_nogal["evergreen_base"], np.zeros(len(df_f), dtype=np.int8)),
    }

    # 6. Shipping Offset Sensitivity (±$2 on Infer Pool)
    ship_sens: Dict[str, Any] = {}
    if INFER_CSV.is_file():
        df_inf = pd.read_csv(INFER_CSV, dtype=str)
        df_inf["goods_id"] = df_inf["goods_id"].astype(str).str.strip()
        imap = {str(g): i for i, g in enumerate(npz["infer_ids"].tolist())}
        df_inf = df_inf[df_inf["goods_id"].isin(imap)].drop_duplicates("goods_id").head(1000).reset_index(drop=True)
        ii = np.array([imap[g] for g in df_inf["goods_id"].tolist()], dtype=np.int32)
        E_mm_i = npz["infer_mm"][ii].astype(np.float32)
        E_txt_i = npz["infer_txt"][ii].astype(np.float32)
        df_inf["title_clean"] = df_inf["title"].fillna("").astype(str).str.strip()
        df_inf["shein_price"] = pd.to_numeric(df_inf.get("price", np.nan), errors="coerce")
        df_inf["ref_price_usd"] = df_inf["shein_price"]
        df_inf["shein_brand"] = df_inf.get("brand", "").fillna("").astype(str)
        df_inf["shein_n_sizes"] = df_inf.get("sizes", "").fillna("").apply(lambda s: len([x for x in str(s).split("|") if x.strip()]) or np.nan)
        df_inf["shein_n_colors"] = df_inf.get("colors", "").fillna("").apply(lambda s: len([x for x in str(s).split("|") if x.strip()]) or np.nan)
        df_inf["shein_n_gallery_imgs"] = df_inf.get("images", "").fillna("").apply(lambda s: len([x for x in str(s).split("|") if x.strip()]) or np.nan)
        df_inf["has_shein_enrich"] = 1
        df_inf["modality_flag"] = npz["infer_has_img"][ii].astype(np.int8)
        df_inf["cos_img_txt"] = npz["infer_cos_it"][ii].astype(np.float32)
        pil_i = npz["infer_pil"][ii]
        df_inf["vis_resolution_mp"] = pil_i[:, 0]
        df_inf["vis_aspect_ratio"] = pil_i[:, 1]
        df_inf["vis_brightness_mean"] = pil_i[:, 2]
        df_inf["vis_bg_clutter_score"] = pil_i[:, 3]

        base_i = score_candidates(bundle, df_inf, E_mm_i, E_txt_i, as_of="2026-12-30", mode="gate_only", is_infer=True, price_ref=price_ref)["final_score"]
        t50_base = set(np.argsort(-base_i)[:50].tolist())
        for delta in (-2.0, +2.0):
            alt_i = score_candidates(bundle, df_inf, E_mm_i, E_txt_i, as_of="2026-12-30", mode="gate_only", is_infer=True, price_ref=price_ref, ship_offset_delta=delta)["final_score"]
            t50_alt = set(np.argsort(-alt_i)[:50].tolist())
            ship_sens[f"offset_{delta:+.1f}_usd"] = {
                "sample_size": int(len(df_inf)),
                "top50_overlap": int(len(t50_base & t50_alt)),
                "rank_flip_at_50_pct": round((1.0 - len(t50_base & t50_alt) / 50.0) * 100.0, 1),
            }

    manifest = {
        "eval_manifest_version": "1.0.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.time() - t0, 1),
        "code_commit": git_commit_short(),
        "config_profile": prof_name,
        "config_sha256": cfg_hash,
        "master_parquet_sha256": sha256_file(MASTER_PQ),
        "bundle_sha256": sha256_file(BUNDLE_PKL),
        "frozen_candidate_ids_sha256": cand_hash,
        "scope_disclaimer": "Relative Quality Ranking / Proxy-Margin Decision Support on observed positive-order universe (Proxy 30d Profit).",
        "ablation_frozen_1500": ablation_frozen,
        "gate_audit_frozen_1500": gate_audit,
        "calibration_frozen_1500": calibration,
        "subgroups_frozen_1500": subgroups,
        "temporal_folds_maturity_checked": temporal_folds,
        "gallery_confound_audit": gallery_confound_audit,
        "shipping_offset_sensitivity": ship_sens,
    }

    tmp = EVAL_MANIFEST_OUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(EVAL_MANIFEST_OUT)
    print(f"[Eval-v5.2] Saved {EVAL_MANIFEST_OUT} in {manifest['elapsed_sec']}s")
    print(json.dumps({
        "frozen_ablation": {k: {m: v[m] for m in ("roc_auc", "ndcg_at_50", "top50_proxy_profit_usd", "top50_avg_return_rate", "paired_vs_engine_a") if m in v} for k, v in ablation_frozen.items()},
        "gate_audit": gate_audit,
        "calibration": {k: calibration[k] for k in ("ece_10bin", "brier_score", "calibration_slope", "calibration_intercept")},
        "gallery_confound": {k: gallery_confound_audit[k] for k in ("top50_overlap_when_gallery_neutralized", "rank_flip_at_50_pct")},
        "ship_sens": ship_sens,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
