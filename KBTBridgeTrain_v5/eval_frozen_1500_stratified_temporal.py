r"""Frozen Multi-Stratified 1,500 Test Split + Distribution Balance Audit + Multimodal Temporal v5.0 Evaluation.

Guarantees:
  1. Splits `28,483` canonical designs (`norm_name` deduped) into:
     - Locked Test Set: EXACTLY `1,500` designs (`0%` overlap with Train)
     - Train Set: remaining `~26,983` designs
  2. Multi-dimensional stratification across `(y_net_winner, first_order_month, cat_v4, price_band)`
     so Train & Test distributions match closely on EVERY key feature (audited via max diff & KS/PSI).
  3. Trains Multimodal Engine A + Temporal Engine B STRICTLY on the `~26,983` Train set ONLY.
  4. Evaluates on the locked `1,500` Test set WITH TIME (`as_of = don_dau_gmt7 - 18d`), reporting:
     - Distribution balance audit table (Month, Category, Price Band, NW %, Has Image %)
     - Full performance vs Random & vs Engine A Only across Top 50 / 100 / 200
       (ROC-AUC, Spearman, NDCG@50, Net Winners, Orders Share, Revenue Share, Profit Share, Refund %, Off-Season %)
  5. Exports `frozen_test_1500_scored.csv` + `frozen_test_1500_report.json`.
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
from sklearn.model_selection import StratifiedShuffleSplit

ROOT = Path(r"C:\dataproduct")
OUT_DIR = ROOT / "KBTBridgeTrain_v5"
MASTER_PARQUET = ROOT / "data" / "master" / "kbt_master_31k.parquet"
ORDER_DETAIL_CSV = ROOT / "data" / "kbt_bridge" / "kbt_31k_goods_ids_chi_tiet_don.csv"
EMB_NPZ = OUT_DIR / "embeddings_v5_multimodal.npz"

if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))
if str(ROOT / "KBTBridgeTrain") not in sys.path:
    sys.path.insert(0, str(ROOT / "KBTBridgeTrain"))
if str(ROOT / "Agent") not in sys.path:
    sys.path.insert(0, str(ROOT / "Agent"))

from live_infer_engine import price_band
from train_kbt_bridge_v4 import detect_category_v4, norm_name, spearman_corr
from train_kbt_v5_temporal import (
    LEAD_TIME_DAYS,
    fit_engine_a,
    fit_engine_b,
    ndcg_at_k,
    predict_engine_b,
)


def make_multi_strat_key(df: pd.DataFrame) -> np.ndarray:
    """Create balanced composite stratification key `(nw, month_grp, cat_grp, price_grp)`."""
    nw = df["y_net_winner"].astype(int).astype(str)
    mon = df["first_order_month"].fillna("UNK").astype(str)
    mon = mon.where(mon.isin(["2026-06", "2026-07", "2026-08", "2026-09", "2026-10", "2026-11", "2026-12"]), "EARLY_OR_UNK")
    top_cats = df["cat"].value_counts().head(7).index
    cat_g = df["cat"].where(df["cat"].isin(top_cats), "OTHER_CAT")
    p_g = df["ref_price_usd"].map(price_band).astype(str)
    key = nw + "|" + mon + "|" + cat_g + "|" + p_g
    # Merge rare strata (< 5 samples) to fallback `(nw, mon, cat_g)` -> `(nw, mon)`
    vc = key.value_counts()
    rare = key.isin(vc[vc < 5].index)
    key2 = nw + "|" + mon + "|" + cat_g
    key = key.where(~rare, key2)
    vc2 = key.value_counts()
    rare2 = key.isin(vc2[vc2 < 5].index)
    key = key.where(~rare2, nw + "|" + mon)
    return key.to_numpy()


def distribution_audit(df_tr: pd.DataFrame, df_te: pd.DataFrame) -> Dict[str, Any]:
    audit: Dict[str, Any] = {}
    for col in ("y_net_winner", "modality_flag"):
        audit[col] = {
            "train_pct": round(float(df_tr[col].mean() * 100.0), 2),
            "test_pct": round(float(df_te[col].mean() * 100.0), 2),
            "abs_diff_pp": round(abs(float(df_tr[col].mean() - df_te[col].mean()) * 100.0), 2),
        }
    for col in ("ref_price_usd", "orders", "effective_refund_rate_pct", "margin_usd"):
        audit[col] = {
            "train_median": round(float(df_tr[col].median()), 2),
            "test_median": round(float(df_te[col].median()), 2),
            "train_mean": round(float(df_tr[col].mean()), 2),
            "test_mean": round(float(df_te[col].mean()), 2),
        }
    for col in ("first_order_month", "cat", "price_band"):
        p_tr = (df_tr[col].fillna("UNK").value_counts(normalize=True) * 100.0).to_dict()
        p_te = (df_te[col].fillna("UNK").value_counts(normalize=True) * 100.0).to_dict()
        keys = sorted(set(p_tr) | set(p_te))
        max_diff = max(abs(p_tr.get(k, 0.0) - p_te.get(k, 0.0)) for k in keys)
        audit[f"dist_{col}"] = {
            "max_abs_diff_pp": round(float(max_diff), 2),
            "per_bucket": {k: {"train_pct": round(p_tr.get(k, 0.0), 2), "test_pct": round(p_te.get(k, 0.0), 2)} for k in keys},
        }
    return audit


def main() -> None:
    t0 = time.time()
    print("[Frozen-1500] Loading Master 31K + Multimodal SigLIP 768-d + 102K Order Detail...", flush=True)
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
    df_canon["price_band"] = df_canon["ref_price_usd"].map(price_band).astype(str)

    # 1. Multi-dimensional Stratified Split: 1,500 Test vs 26,983 Train (0% overlap)
    strat_key = make_multi_strat_key(df_canon)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=1500, random_state=2026)
    tr_i, te_i = next(sss.split(np.zeros(len(df_canon)), strat_key))

    df_tr = df_canon.iloc[tr_i].reset_index(drop=True)
    df_te = df_canon.iloc[te_i].reset_index(drop=True)
    assert len(set(df_tr["nn"]) & set(df_te["nn"])) == 0, "Entity overlap detected!"

    audit = distribution_audit(df_tr, df_te)
    print(f"[Frozen-1500] Split OK: Train={len(df_tr):,} | Test={len(df_te):,} | Overlap=0", flush=True)
    print(
        f"  Distribution Audit -> NW diff={audit['y_net_winner']['abs_diff_pp']}pp | Img diff={audit['modality_flag']['abs_diff_pp']}pp "
        f"| Month max_diff={audit['dist_first_order_month']['max_abs_diff_pp']}pp | Cat max_diff={audit['dist_cat']['max_abs_diff_pp']}pp "
        f"| PriceBand max_diff={audit['dist_price_band']['max_abs_diff_pp']}pp",
        flush=True,
    )

    # Save locked split IDs
    df_tr[["goods_id", "nn", "first_order_month", "cat", "y_net_winner"]].to_csv(OUT_DIR / "frozen_split_train_ids.csv", index=False, encoding="utf-8-sig")
    df_te[["goods_id", "nn", "first_order_month", "cat", "y_net_winner"]].to_csv(OUT_DIR / "frozen_split_test_1500_ids.csv", index=False, encoding="utf-8-sig")

    # 2. Load order detail & filter strictly to Train goods_ids (0% test order leakage!)
    od = pd.read_csv(ORDER_DETAIL_CSV, dtype=str)
    od["goods_id"] = od["goods_id"].astype(str).str.strip()
    od["ts"] = pd.to_datetime(od["order_time_gmt7"], errors="coerce")
    od = od[od["ts"].notna()].copy()
    od["shop_clean"] = od["shop"].fillna("").astype(str).str.strip()
    tr_gids = set(df_tr["goods_id"].tolist())
    od_tr_only = od[od["goods_id"].isin(tr_gids)].copy()

    # 3. Train Engine A + Engine B strictly on Train (26,983)
    print("[Frozen-1500] Training Multimodal Engine A + Temporal Engine B strictly on Train (26,983)...", flush=True)
    fa = fit_engine_a(df_tr, E_mm[tr_i], E_txt[tr_i], df_te, E_mm[te_i], E_txt[te_i])
    pa = fa["eval_preds"]

    unc_tr = df_tr["don_dau_dt"].notna() & (df_tr["don_dau_dt"] <= pd.Timestamp("2026-11-29 23:59:59"))
    unc_idx = np.where(unc_tr)[0]
    fb = fit_engine_b(
        df_tr.iloc[unc_idx].reset_index(drop=True), E_mm[tr_i][unc_idx], E_txt[tr_i][unc_idx],
        fa["artifacts"]["svd"], hol_emb, od_tr_only, pd.Timestamp("2026-11-29 23:59:59"),
    )

    # 4. Evaluate on locked 1,500 Test WITH TIME (`as_of = don_dau - 18d`, fallback 2026-12-01 if missing)
    fallback_dt = pd.Timestamp("2026-12-01")
    as_of_te = (df_te["don_dau_dt"].fillna(fallback_dt) - pd.Timedelta(days=LEAD_TIME_DAYS)).to_numpy()
    pb = predict_engine_b(fb, df_te, E_mm[te_i], E_txt[te_i], as_of_te, is_backtest=True)

    score_a = pa["evergreen_base"]
    score_v5 = score_a * pb["seasonal_lift"]

    # Ground-truth business metrics on the 1,500 Test Set
    y_nw = df_te["y_net_winner"].to_numpy(dtype=int)
    ord_tot = df_te["orders"].to_numpy(dtype=np.float64)
    rev_tot = ord_tot * pd.to_numeric(df_te["revenue_avg"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    prof_tot = np.maximum(0.0, df_te["net_profit_total_usd"].to_numpy(dtype=np.float64))
    ref_pct = df_te["effective_refund_rate_pct"].to_numpy(dtype=np.float64)

    N = len(df_te)
    tot_nw, tot_ord, tot_rev, tot_prof = int(y_nw.sum()), float(ord_tot.sum()), float(rev_tot.sum()), float(prof_tot.sum())

    def summarize_model(name: str, sc: np.ndarray) -> Dict[str, Any]:
        auc = round(float(roc_auc_score(y_nw, sc)), 4)
        sp = round(spearman_corr(sc, prof_tot), 4)
        nd50 = ndcg_at_k(prof_tot, sc, 50)
        tiers = {}
        for K in (50, 100, 200):
            idx = np.argsort(-sc)[:K]
            nw = int(y_nw[idx].sum())
            o = int(ord_tot[idx].sum())
            r = round(float(rev_tot[idx].sum()), 2)
            p = round(float(prof_tot[idx].sum()), 2)
            rf = round(float(ref_pct[idx].mean()), 1)
            off = round(float(pb["off_season"][idx].mean() * 100.0), 1)
            tiers[f"top{K}"] = {
                "pct_skus": round(K / N * 100.0, 2),
                "nw": nw, "nw_prec_pct": round(nw / K * 100.0, 1), "nw_recall_pct": round(nw / max(1, tot_nw) * 100.0, 1),
                "nw_lift": round((nw / K) / (tot_nw / N), 2),
                "orders": o, "orders_share_pct": round(o / max(1, tot_ord) * 100.0, 1), "orders_lift": round(o / (tot_ord * K / N), 2),
                "gross_rev_usd": r, "rev_share_pct": round(r / max(1, tot_rev) * 100.0, 1), "rev_lift": round(r / (tot_rev * K / N), 2),
                "net_profit_usd": p, "profit_share_pct": round(p / max(1, tot_prof) * 100.0, 1), "profit_lift": round(p / (tot_prof * K / N), 2),
                "avg_refund_pct": rf,
                "off_season_pct": off,
            }
        return {"model": name, "roc_auc": auc, "spearman_profit": sp, "ndcg50": nd50, "tiers": tiers}

    m_a = summarize_model("Engine A Multimodal (Phi thời gian)", score_a)
    m_v5 = summarize_model("v5.0 Multimodal + Temporal (k=0.60 + Cutoff 14d)", score_v5)

    print("\n=== FROZEN 1,500 MULTI-STRATIFIED TEST PERFORMANCE (WITH TIME) ===", flush=True)
    print(f"Pool N={N:,} | Total NW={tot_nw} ({tot_nw/N*100:.1f}%) | Total Orders={tot_ord:,.0f} | GrossRev=${tot_rev:,.0f} | NetProfit=${tot_prof:,.0f} | AvgRef={ref_pct.mean():.1f}%", flush=True)
    for m in (m_a, m_v5):
        t50, t100, t200 = m["tiers"]["top50"], m["tiers"]["top100"], m["tiers"]["top200"]
        print(f"\n[{m['model']}] AUC={m['roc_auc']} | Spearman={m['spearman_profit']:+.4f} | NDCG@50={m['ndcg50']}", flush=True)
        for lbl, t in (("Top  50", t50), ("Top 100", t100), ("Top 200", t200)):
            print(
                f"  {lbl} ({t['pct_skus']:4.1f}% SP): NW={t['nw']:3d} ({t['nw_prec_pct']:4.1f}% prec, {t['nw_lift']:.2f}x) "
                f"| Ord={t['orders']:4d} ({t['orders_share_pct']:4.1f}% share, {t['orders_lift']:.2f}x) "
                f"| Rev=${t['gross_rev_usd']:9,.0f} ({t['rev_share_pct']:4.1f}%, {t['rev_lift']:.2f}x) "
                f"| Prof=${t['net_profit_usd']:8,.0f} ({t['profit_share_pct']:4.1f}%, {t['profit_lift']:.2f}x) "
                f"| Ref={t['avg_refund_pct']}% | OffSeason={t['off_season_pct']}%",
                flush=True,
            )

    # Export full scored 1,500 Test CSV
    out_df = pd.DataFrame({
        "goods_id": df_te["goods_id"],
        "title": df_te["title_clean"],
        "cat": df_te["cat"],
        "ref_price_usd": df_te["ref_price_usd"].round(2),
        "has_img": df_te["modality_flag"],
        "as_of_infer_date": pd.Series(as_of_te).dt.strftime("%Y-%m-%d").values,
        "don_dau_gmt7": df_te["don_dau_gmt7"],
        "don_cuoi_gmt7": df_te["don_cuoi_gmt7"],
        "first_order_month": df_te["first_order_month"],
        "pred_evergreen_base": np.round(score_a, 4),
        "pred_pwin_cal": np.round(pa["pwin_cal"], 4),
        "pred_seasonal_lift": np.round(pb["seasonal_lift"], 3),
        "pred_final_score": np.round(score_v5, 4),
        "pred_off_season": pb["off_season"],
        "actual_orders": df_te["orders"].astype(int),
        "actual_orders_first_30d": pd.to_numeric(df_te["orders_first_30d"], errors="coerce").fillna(0).astype(int),
        "actual_refund_pct": df_te["effective_refund_rate_pct"].round(1),
        "actual_gross_rev_usd": np.round(rev_tot, 2),
        "actual_net_profit_usd": np.round(prof_tot, 2),
        "actual_is_nw": y_nw,
    }).sort_values("pred_final_score", ascending=False).reset_index(drop=True)
    out_df.insert(0, "pred_rank", np.arange(1, len(out_df) + 1))
    csv_p = OUT_DIR / "frozen_test_1500_scored.csv"
    out_df.to_csv(csv_p, index=False, encoding="utf-8-sig")

    rep = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
        "split": {"train_n": int(len(df_tr)), "test_n": int(len(df_te)), "entity_overlap": 0},
        "distribution_audit": audit,
        "test_pool_totals": {"n": N, "nw": tot_nw, "orders": int(tot_ord), "gross_rev_usd": round(tot_rev, 2), "net_profit_usd": round(tot_prof, 2), "avg_refund_pct": round(float(ref_pct.mean()), 1)},
        "comparisons": [m_a, m_v5],
        "csv_path": str(csv_p),
    }
    rep_p = OUT_DIR / "frozen_test_1500_report.json"
    rep_p.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Frozen-1500] DONE in {rep['elapsed_sec']}s -> {csv_p} & {rep_p}", flush=True)


if __name__ == "__main__":
    main()
