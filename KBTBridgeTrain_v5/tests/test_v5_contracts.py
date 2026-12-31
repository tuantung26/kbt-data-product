"""Contract & Invariance Tests for KBT-TrendPulse v5.2 (scoring_core + config_registry).

Tests:
  1. Batch & Permutation Invariance (single SKU vs shuffled batch vs expanded batch)
  2. Point-in-Time Google Trends Lookahead Guard (refuses future trend snapshots)
  3. Leakage-Free Canonicalization (invariant to future orders / first_order_date)
  4. Fold-Specific 30-day Maturity (independent of global max_order_date)
  5. Config Registry loading + Holiday Cutoff boundary dates + Leap year safety
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\dataproduct")
OUT_DIR = ROOT / "KBTBridgeTrain_v5"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

from scoring_core import (
    canonicalize_point_in_time,
    compute_fold_maturity_30d,
    fit_price_ref_stats,
    load_config_profile,
    score_candidates,
)
from train_kbt_v5_temporal import doy_from_dt, holiday_hard_cutoff


def test_config_registry_and_boundaries() -> None:
    name, prof, cfg_hash = load_config_profile("dropship_listing_v1")
    assert name == "dropship_listing_v1"
    assert prof["lead_time_days"] == 0
    assert prof["hard_cutoff_days"] == 10
    assert prof["horizon_days"] == 30
    assert len(cfg_hash) == 16

    # Christmas (doy=359) boundary check with hard_cutoff=10
    hc_before, off_before = holiday_hard_cutoff("Women Christmas Santa Sweater", doy_from_dt(pd.Timestamp("2026-12-10")), hard_cutoff_days=10)
    assert hc_before == 1.0 and not off_before
    hc_too_close, off_too_close = holiday_hard_cutoff("Women Christmas Santa Sweater", doy_from_dt(pd.Timestamp("2026-12-20")), hard_cutoff_days=10)
    assert hc_too_close == 0.0 and off_too_close
    hc_after, off_after = holiday_hard_cutoff("Women Christmas Santa Sweater", doy_from_dt(pd.Timestamp("2026-12-27")), hard_cutoff_days=10)
    assert hc_after == 0.0 and off_after

    # Leap year date safety
    doy_leap = doy_from_dt(pd.Timestamp("2028-02-29"))
    assert doy_leap == 60.0


def test_canonicalization_no_future_leakage() -> None:
    df1 = pd.DataFrame([
        {"goods_id": "100", "shein_title": "Red Floral Midi Dress", "orders": 1, "first_order_date": "2026-11-15"},
        {"goods_id": "200", "shein_title": "  RED   Floral Midi Dress ", "orders": 500, "first_order_date": "2026-05-01"},
        {"goods_id": "300", "shein_title": "Black Knit Cardigan", "orders": 10, "first_order_date": "2026-09-01"},
    ])
    df2 = df1.copy()
    df2.loc[0, "orders"] = 9999
    df2.loc[0, "first_order_date"] = "2026-03-01"
    df2.loc[1, "orders"] = 1

    c1 = canonicalize_point_in_time(df1)
    c2 = canonicalize_point_in_time(df2)
    assert list(c1["goods_id"]) == list(c2["goods_id"])
    assert "100" in set(c1["goods_id"]) and "200" not in set(c1["goods_id"])


def test_fold_specific_maturity_30d() -> None:
    dates = pd.Series(["2026-09-29", "2026-09-30", "2026-10-01", "2026-10-15", None])
    mask = compute_fold_maturity_30d(dates, fold_observation_end=pd.Timestamp("2026-10-30"), horizon_days=30)
    assert mask.tolist() == [True, True, False, False, False]


def test_batch_invariance_and_gt_lookahead_guard() -> None:
    bundle_path = OUT_DIR / "v5_1_mm_temporal_bundle.pkl"
    npz_path = OUT_DIR / "embeddings_v5_multimodal.npz"
    infer_csv = ROOT / "data" / "camoucat_crawl" / "data_infer.csv"
    trend_pack_path = ROOT / "Agent" / "seasonal_trend_packs.json"
    master_pq = ROOT / "data" / "master" / "kbt_master_31k.parquet"

    with bundle_path.open("rb") as f:
        bundle = pickle.load(f)
    npz = np.load(npz_path, allow_pickle=True)
    trend_pack = json.loads(trend_pack_path.read_text(encoding="utf-8"))

    # Fit train-side price_ref_stats on master
    df_m = pd.read_parquet(master_pq)
    df_m["title_clean"] = df_m["shein_title"].fillna("").astype(str).str.strip()
    price_ref = fit_price_ref_stats(df_m, is_infer=False)

    # Load 40 real infer candidates
    df_i = pd.read_csv(infer_csv, dtype=str).head(60).copy()
    df_i["goods_id"] = df_i["goods_id"].astype(str).str.strip()
    id_map = {str(g): i for i, g in enumerate(npz["infer_ids"].tolist())}
    df_i = df_i[df_i["goods_id"].isin(id_map)].drop_duplicates("goods_id").head(40).reset_index(drop=True)
    e_idx = np.array([id_map[g] for g in df_i["goods_id"].tolist()], dtype=np.int32)
    E_mm = npz["infer_mm"][e_idx].astype(np.float32)
    E_txt = npz["infer_txt"][e_idx].astype(np.float32)
    df_i["title_clean"] = df_i["title"].fillna("").astype(str).str.strip()
    df_i["shein_price"] = pd.to_numeric(df_i.get("price", np.nan), errors="coerce")
    df_i["ref_price_usd"] = df_i["shein_price"]
    df_i["shein_brand"] = df_i.get("brand", "").fillna("").astype(str)
    df_i["shein_n_sizes"] = 4.0
    df_i["shein_n_colors"] = 2.0
    df_i["shein_n_gallery_imgs"] = 5.0
    df_i["has_shein_enrich"] = 1
    df_i["modality_flag"] = npz["infer_has_img"][e_idx].astype(np.int8)
    df_i["cos_img_txt"] = npz["infer_cos_it"][e_idx].astype(np.float32)
    pil = npz["infer_pil"][e_idx]
    df_i["vis_resolution_mp"] = pil[:, 0]
    df_i["vis_aspect_ratio"] = pil[:, 1]
    df_i["vis_brightness_mean"] = pil[:, 2]
    df_i["vis_bg_clutter_score"] = pil[:, 3]

    kw_texts = npz["kw_texts"].tolist()
    kw_emb = npz["kw_emb"].astype(np.float32)

    # 1. Batch & Permutation Invariance across ALL 4 modes
    for mode in ("engine_a_only", "gate_only", "gate_and_gt", "full_experimental"):
        full_res = score_candidates(
            bundle, df_i, E_mm, E_txt, as_of="2026-12-30", mode=mode, is_infer=True,
            trend_pack=trend_pack, kw_texts=kw_texts, kw_emb=kw_emb, price_ref=price_ref,
        )
        # Reversed subset of first 12 items
        sub_idx = np.array([11, 4, 0, 9, 2, 7, 1, 5, 10, 3, 8, 6])
        sub_res = score_candidates(
            bundle, df_i.iloc[sub_idx].reset_index(drop=True), E_mm[sub_idx], E_txt[sub_idx],
            as_of="2026-12-30", mode=mode, is_infer=True,
            trend_pack=trend_pack, kw_texts=kw_texts, kw_emb=kw_emb, price_ref=price_ref,
        )
        diff = float(np.max(np.abs(full_res["final_score"][sub_idx] - sub_res["final_score"])))
        assert diff < 1e-5, f"Batch invariance violated in {mode}: max_diff={diff}"

        # Single-row batch (size=1) must match batch of 40 identically!
        one_res = score_candidates(
            bundle, df_i.iloc[[0]].reset_index(drop=True), E_mm[[0]], E_txt[[0]],
            as_of="2026-12-30", mode=mode, is_infer=True,
            trend_pack=trend_pack, kw_texts=kw_texts, kw_emb=kw_emb, price_ref=price_ref,
        )
        diff1 = abs(float(full_res["final_score"][0]) - float(one_res["final_score"][0]))
        assert diff1 < 1e-5, f"Single-row invariance violated in {mode}: diff={diff1}"

    # 2. Point-in-Time Google Trends Lookahead Guard
    past_res = score_candidates(
        bundle, df_i.iloc[:10].reset_index(drop=True), E_mm[:10], E_txt[:10],
        as_of="2026-10-01", mode="gate_and_gt", is_infer=True,
        trend_pack=trend_pack, kw_texts=kw_texts, kw_emb=kw_emb, price_ref=price_ref,
    )
    assert past_res["gt_skipped_lookahead"] is True
    assert float(np.max(np.abs(past_res["gt_boost"]))) == 0.0


if __name__ == "__main__":
    test_config_registry_and_boundaries()
    print("PASS: test_config_registry_and_boundaries")
    test_canonicalization_no_future_leakage()
    print("PASS: test_canonicalization_no_future_leakage")
    test_fold_specific_maturity_30d()
    print("PASS: test_fold_specific_maturity_30d")
    test_batch_invariance_and_gt_lookahead_guard()
    print("PASS: test_batch_invariance_and_gt_lookahead_guard")
    print("ALL CONTRACT TESTS PASSED 100%!")
