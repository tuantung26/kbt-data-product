r"""Out-of-Time Temporal Test Set Extractor & Performance Evaluator (Zero-Leakage).

Extracts real unseen future-month Test Sets WITH exact order timestamps (`don_dau_gmt7`,
`don_cuoi_gmt7`, `as_of_date = don_dau - 18d`, `peak_month`, `orders_first_30d`,
`real_profit_30d`, `effective_refund_rate_pct`, `y_net_winner`):
  - Test Set Oct 2026 (Halloween): Train <= 2026-08-31 | Embargo Sep | Test 2026-10-01..31
  - Test Set Nov 2026 (BFCM/Winter): Train <= 2026-10-01 | Embargo Oct | Test 2026-11-01..30

Compares:
  1. Random Baseline
  2. Engine A Only (No Time)
  3. v5.0 Temporal Calibrated (k=0.60 + Hard Cutoff 14d + Off-Season Damping)
  4. v5.0 Temporal Strong (k=1.80 + Hard Cutoff 14d)

Exports full scored CSVs (with timestamps + ground truth) and `temporal_test_report.json`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(r"C:\dataproduct")
OUT_DIR = ROOT / "KBTBridgeTrain_v5"
MASTER_PARQUET = ROOT / "data" / "master" / "kbt_master_31k.parquet"
ORDER_DETAIL_CSV = ROOT / "data" / "kbt_bridge" / "kbt_31k_goods_ids_chi_tiet_don.csv"
EMB_NPZ = OUT_DIR / "embeddings_v5_textonly.npz"

if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))
if str(ROOT / "KBTBridgeTrain") not in sys.path:
    sys.path.insert(0, str(ROOT / "KBTBridgeTrain"))
if str(ROOT / "Agent") not in sys.path:
    sys.path.insert(0, str(ROOT / "Agent"))

from train_kbt_bridge_v4 import detect_category_v4, norm_name, spearman_corr
from train_kbt_v5_temporal import (
    LEAD_TIME_DAYS,
    fit_engine_a,
    fit_engine_b,
    ndcg_at_k,
    predict_engine_b,
)


def eval_ranking(
    name: str,
    scores: np.ndarray,
    proxy_prof: np.ndarray,
    proxy_nw: np.ndarray,
    ord30: np.ndarray,
    off_season: np.ndarray,
) -> Dict[str, Any]:
    n = len(scores)
    t50 = np.argsort(-scores)[:50]
    t100 = np.argsort(-scores)[:100]
    base_nw = float(proxy_nw.mean())
    base_p50 = float(proxy_prof.mean() * 50.0)
    base_o50 = float(ord30.mean() * 50.0)

    auc = round(float(roc_auc_score(proxy_nw, scores)), 4) if len(np.unique(proxy_nw)) > 1 else 0.5
    sp = round(spearman_corr(scores, proxy_prof), 4)
    nd50 = ndcg_at_k(proxy_prof, scores, 50)
    nd100 = ndcg_at_k(proxy_prof, scores, 100)

    nw50 = int(proxy_nw[t50].sum())
    prof50 = round(float(proxy_prof[t50].sum()), 2)
    ord50 = int(ord30[t50].sum())
    nw100 = int(proxy_nw[t100].sum())
    prof100 = round(float(proxy_prof[t100].sum()), 2)
    off50 = round(float(off_season[t50].mean() * 100.0), 1)

    return {
        "model": name,
        "roc_auc_30d_nw": auc,
        "spearman_30d_profit": sp,
        "ndcg50": nd50,
        "ndcg100": nd100,
        "top50_nw": nw50,
        "top50_nw_lift": round((nw50 / 50.0) / max(1e-6, base_nw), 2),
        "top50_orders_30d": ord50,
        "top50_orders_lift": round(ord50 / max(1e-6, base_o50), 2),
        "top50_profit_30d_usd": prof50,
        "top50_profit_lift": round(prof50 / max(1e-6, base_p50), 2),
        "top100_nw": nw100,
        "top100_profit_30d_usd": prof100,
        "off_season_leak_top50_pct": off50,
    }


def main() -> None:
    t0 = time.time()
    print("[Temporal-Test] Loading Master 31K + embeddings + 102K order details...", flush=True)
    df_m = pd.read_parquet(MASTER_PARQUET)
    df_m["goods_id"] = df_m["goods_id"].astype(str).str.strip()
    df_m["nn"] = df_m["title"].fillna("").map(norm_name)
    df_m["title_clean"] = np.where(
        df_m["shein_title"].fillna("").astype(str).str.strip() != "",
        df_m["shein_title"].fillna("").astype(str).str.strip(),
        df_m["title"].fillna("").astype(str).str.strip(),
    )
    df_m["_has_img_url"] = df_m["shein_main_image"].fillna("").astype(str).str.strip().ne("").astype(int)
    df_canon = df_m.sort_values(["orders", "_has_img_url"], ascending=[False, False]).drop_duplicates("nn", keep="first").reset_index(drop=True)

    npz = np.load(EMB_NPZ, allow_pickle=True)
    nn_to_eidx = {str(nn): i for i, nn in enumerate(npz["bridge_norms"].tolist())}
    df_canon = df_canon[df_canon["nn"].isin(nn_to_eidx)].reset_index(drop=True)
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
    df_canon["cat"] = df_canon["title_clean"].map(detect_category_v4)

    od = pd.read_csv(ORDER_DETAIL_CSV, dtype=str)
    od["goods_id"] = od["goods_id"].astype(str).str.strip()
    od["ts"] = pd.to_datetime(od["order_time_gmt7"], errors="coerce")
    od = od[od["ts"].notna()].copy()
    od["shop_clean"] = od["shop"].fillna("").astype(str).str.strip()

    test_configs = [
        ("oct2026", "Test Set 1 — Tháng 10/2026 (Halloween)", "2026-08-31 23:59:59", "2026-10-01", "2026-10-31 23:59:59"),
        ("nov2026", "Test Set 2 — Tháng 11/2026 (BFCM / Đầu Đông)", "2026-10-01 23:59:59", "2026-11-01", "2026-11-30 23:59:59"),
    ]

    all_reports: Dict[str, Any] = {}
    for slug, label, tr_end_s, te_start_s, te_end_s in test_configs:
        print(f"\n=== {label} (Train <= {tr_end_s[:10]} | Embargo 30d | Test {te_start_s}..{te_end_s[:10]}) ===", flush=True)
        tr_end = pd.Timestamp(tr_end_s)
        te_start = pd.Timestamp(te_start_s)
        te_end = pd.Timestamp(te_end_s)

        tr_i = np.where(df_canon["don_dau_dt"].notna() & (df_canon["don_dau_dt"] <= tr_end))[0]
        te_i = np.where(df_canon["don_dau_dt"].notna() & (df_canon["don_dau_dt"] >= te_start) & (df_canon["don_dau_dt"] <= te_end))[0]

        df_tr = df_canon.iloc[tr_i].reset_index(drop=True)
        df_te = df_canon.iloc[te_i].reset_index(drop=True)

        fa = fit_engine_a(df_tr, E_mm[tr_i], E_txt[tr_i], df_te, E_mm[te_i], E_txt[te_i])
        pa = fa["eval_preds"]
        fb = fit_engine_b(df_tr, E_mm[tr_i], E_txt[tr_i], fa["artifacts"]["svd"], hol_emb, od, tr_end)

        as_of_te = (df_te["don_dau_dt"] - pd.Timedelta(days=LEAD_TIME_DAYS)).to_numpy()
        pb = predict_engine_b(fb, df_te, E_mm[te_i], E_txt[te_i], as_of_te, is_backtest=True)

        # Ground truth in first 30 days after actual launch timestamp
        ord30 = pd.to_numeric(df_te["orders_first_30d"], errors="coerce").fillna(0).to_numpy(dtype=np.float64)
        ref_r = np.clip(df_te["effective_refund_rate_pct"].to_numpy(dtype=np.float64) / 100.0, 0.0, 1.0)
        marg = np.maximum(0.0, df_te["margin_usd"].to_numpy(dtype=np.float64))
        proxy_net_ord = ord30 * (1.0 - ref_r)
        proxy_prof = np.maximum(0.0, proxy_net_ord * marg)
        proxy_nw = ((ord30 >= 3) & (proxy_net_ord >= 2) & (ref_r < 0.28)).astype(int)

        # Reconstruct s_season from pb
        s_season = pb["alpha"] * pb["s_kbt"] + (1.0 - pb["alpha"]) * pb["s_prior"]
        s_season_damped = np.where(pb["off_season"] == 1, np.minimum(s_season, 0.18), s_season)

        # Compare Engine A only vs Gentle Temporal (k=0.60 + hard cutoff + off-season gate) vs Strong (k=1.80)
        score_a = pa["evergreen_base"]
        lift_k060 = np.clip(np.exp(0.60 * (s_season_damped - 0.50)), 0.15, 1.45).astype(np.float32) * pb["h_cut"]
        lift_k060 = np.where(pb["off_season"] == 1, lift_k060 * 0.25, lift_k060)
        score_v5_cal = score_a * lift_k060
        score_v5_strong = score_a * pb["seasonal_lift"]

        # Random baseline (average over 20 seeds)
        rng = np.random.RandomState(42)
        rand_nw50 = np.mean([proxy_nw[rng.choice(len(df_te), 50, replace=False)].sum() for _ in range(50)])
        rand_p50 = np.mean([proxy_prof[rng.choice(len(df_te), 50, replace=False)].sum() for _ in range(50)])

        m_a = eval_ranking("Engine A Only (Phi thời gian)", score_a, proxy_prof, proxy_nw, ord30, pb["off_season"])
        m_cal = eval_ranking("v5.0 Temporal Calibrated (k=0.60 + Cutoff 14d)", score_v5_cal, proxy_prof, proxy_nw, ord30, pb["off_season"])
        m_str = eval_ranking("v5.0 Temporal Strong (k=1.80 + Cutoff 14d)", score_v5_strong, proxy_prof, proxy_nw, ord30, pb["off_season"])

        for m in (m_a, m_cal, m_str):
            print(
                f"  {m['model']:46s} | AUC={m['roc_auc_30d_nw']:.4f} | Spear={m['spearman_30d_profit']:+.4f} "
                f"| NDCG@50={m['ndcg50']:.4f} | Top50 NW={m['top50_nw']:2d}/50 ({m['top50_nw_lift']:.2f}x) "
                f"| Top50 Ord30={m['top50_orders_30d']:4d} ({m['top50_orders_lift']:.2f}x) "
                f"| Top50 Prof=${m['top50_profit_30d_usd']:8,.2f} ({m['top50_profit_lift']:.2f}x) "
                f"| OffSeason={m['off_season_leak_top50_pct']}%",
                flush=True,
            )

        # Export full scored test CSV WITH exact timestamps & real ground truth!
        out_df = pd.DataFrame({
            "goods_id": df_te["goods_id"],
            "title": df_te["title_clean"],
            "cat": df_te["cat"],
            "ref_price_usd": df_te["ref_price_usd"].round(2),
            "as_of_infer_date": pd.Series(as_of_te).dt.strftime("%Y-%m-%d").values,
            "don_dau_gmt7": df_te["don_dau_gmt7"],
            "don_cuoi_gmt7": df_te["don_cuoi_gmt7"],
            "peak_month": df_te["peak_month"],
            "pred_evergreen_base": np.round(score_a, 4),
            "pred_pwin_cal": np.round(pa["pwin_cal"], 4),
            "pred_pret": np.round(pa["pret_raw"], 4),
            "pred_lift_cal": np.round(lift_k060, 3),
            "pred_final_score_cal": np.round(score_v5_cal, 4),
            "pred_off_season": pb["off_season"],
            "pred_h_cut": pb["h_cut"],
            "actual_orders_first_30d": ord30.astype(int),
            "actual_orders_total": df_te["orders"].astype(int),
            "actual_refund_pct": df_te["effective_refund_rate_pct"].round(1),
            "actual_margin_usd": df_te["margin_usd"].round(2),
            "actual_proxy_profit_30d_usd": np.round(proxy_prof, 2),
            "actual_is_nw_30d": proxy_nw,
        }).sort_values("pred_final_score_cal", ascending=False).reset_index(drop=True)
        out_df.insert(0, "pred_rank", np.arange(1, len(out_df) + 1))

        csv_path = OUT_DIR / f"test_set_{slug}_scored.csv"
        out_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

        top15_preview = out_df.head(15)[[
            "pred_rank", "goods_id", "cat", "don_dau_gmt7", "as_of_infer_date",
            "pred_final_score_cal", "pred_lift_cal", "actual_orders_first_30d",
            "actual_orders_total", "actual_refund_pct", "actual_proxy_profit_30d_usd", "actual_is_nw_30d", "title",
        ]].to_dict("records")

        all_reports[slug] = {
            "label": label,
            "train_end": tr_end_s,
            "test_window": f"{te_start_s} -> {te_end_s[:10]}",
            "train_n": int(len(df_tr)),
            "test_n": int(len(df_te)),
            "test_nw_30d_count": int(proxy_nw.sum()),
            "test_nw_30d_rate_pct": round(float(proxy_nw.mean() * 100.0), 2),
            "random_top50_nw": round(float(rand_nw50), 1),
            "random_top50_profit_usd": round(float(rand_p50), 2),
            "comparisons": [m_a, m_cal, m_str],
            "csv_path": str(csv_path),
            "top15_predictions": top15_preview,
        }

    rep_path = OUT_DIR / "temporal_test_report.json"
    rep_path.write_text(json.dumps(all_reports, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Temporal-Test] ALL DONE in {time.time()-t0:.1f}s -> {rep_path}", flush=True)


if __name__ == "__main__":
    main()
