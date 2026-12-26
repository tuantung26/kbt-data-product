"""
Unit Tests cho KBT-TrendPulse v3.0:
  - Visual ML Missingness-Safe (NaN native), PIL/dHash-64, Zero Test Leakage
  - Forward-Looking Time Analysis (t_target, 52w YoY Lead, 4 Phases, CONFLICT & PEAKING Guards)
  - gop_y.md P0/P1 Gates (without_image label, NMF default OFF, MCP stale/coverage guard,
    6-column unit_economics schema, Provenance v1)
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(r"C:\dataproduct")
AGENT_DIR = ROOT / "Agent"
if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

from visual_feature_extractor import (
    ALL_VISUAL_NUMERIC_COLS,
    build_visual_feature_table,
    compute_train_only_visual_similarity,
    extract_pil_features,
    hamming_distance_hex64,
    should_enable_visual_ml,
)
from time_features import (
    classify_trend_phase,
    compute_holiday_lead_features,
    compute_target_window_features,
    compute_trajectory_metrics,
)
from trend_updater import compute_vel_mcp_safe, match_trend_pulse_for_item
from dossier_builder import compute_unit_economics_guard, evaluate_policy_tier
from multimodal_judge import judge_single_live_dossier
from nmf_style_anchor import TrainOnlyNMFStyleAnchor


def test_zero_images_missingness_safe_nan() -> None:
    with tempfile.TemporaryDirectory() as td:
        empty_dir = Path(td)
        df, embs = build_visual_feature_table(
            ["999001", "999002"],
            search_dirs=[empty_dir],
            cache_path=empty_dir / "cache.parquet",
            use_clip=False,
            persist_cache=False,
        )
        assert len(df) == 2
        assert (df["has_image"] == 0).all()
        for col in ALL_VISUAL_NUMERIC_COLS:
            assert df[col].isna().all(), f"Expected NaN for missing image on {col}, got {df[col].tolist()}"
        assert not should_enable_visual_ml(0)
        assert not should_enable_visual_ml(199, env_flag="1")
        assert should_enable_visual_ml(200, env_flag="1")
        assert not should_enable_visual_ml(500, env_flag="0")


def test_pil_features_and_dhash_dedup() -> None:
    with tempfile.TemporaryDirectory() as td:
        p1 = Path(td) / "111222.png"
        p2 = Path(td) / "111223.png"
        arr = np.zeros((160, 120, 3), dtype=np.uint8)
        arr[:, :60, 0] = 220
        arr[:, 60:, 2] = 180
        Image.fromarray(arr).save(p1)
        Image.fromarray(arr).save(p2)

        f1 = extract_pil_features(p1)
        f2 = extract_pil_features(p2)
        assert f1["has_image"] == 1
        assert f1["sha256"] == f2["sha256"]
        assert hamming_distance_hex64(f1["dhash_64"], f2["dhash_64"]) == 0
        assert f1["vis_resolution_mp"] > 0


def test_visual_centroid_zero_test_leakage() -> None:
    ids = ["tr1", "tr2", "tr3", "te1", "te2"]
    embs = {
        "tr1": np.array([1.0, 0.0, 0.0], dtype=np.float32),
        "tr2": np.array([0.9, 0.1, 0.0], dtype=np.float32),
        "tr3": np.array([0.0, 1.0, 0.0], dtype=np.float32),
        "te1": np.array([0.95, 0.05, 0.0], dtype=np.float32),
        "te2": None,
    }
    train_mask = np.array([True, True, True, False, False])
    y_a = np.array([1.0, 1.0, 0.0, 0.0, 0.0])
    y_b = np.array([1.0, 1.0, 0.0, 1.0, 1.0])  # flip Test labels!

    res_a = compute_train_only_visual_similarity(ids, embs, train_mask, y_a)
    res_b = compute_train_only_visual_similarity(ids, embs, train_mask, y_b)
    np.testing.assert_allclose(res_a["vis_sim_nw_centroid"].values[:4], res_b["vis_sim_nw_centroid"].values[:4], equal_nan=True)
    np.testing.assert_allclose(res_a["vis_knn5_nw_prob"].values[:4], res_b["vis_knn5_nw_prob"].values[:4], equal_nan=True)
    assert np.isnan(res_a["vis_sim_nw_centroid"].iloc[4])


def test_trend_conflict_and_peaking_zero_bonus() -> None:
    # 1. Mock gop_y.md §4.1 bug: BREAKOUT_TRENDING with rel_burst = -2.297
    mock_pack = {
        "as_of": "2026-12-24",
        "updated_at": "2026-12-24",
        "keyword_signals": [
            {
                "keyword": "sequin party dress",
                "category": "Váy liền",
                "data_origin": "live_google_trends_us_52w",
                "attributes": ["Dịp::Tiệc / đi chơi đêm"],
                "metrics": {
                    "gt_multiscale_burst": 1.35,
                    "gt_yoy_lead": 60.0,
                    "gt_yoy_ratio": 1.4,
                    "gt_recent_4w": 40.0,
                    "gt_entropy": 0.72,
                    "yoy_future_demand_ratio": 1.15,
                    "yoy_future_peak_weeks": 4,
                    "slope_4w": 0.05,
                    "accel_4w_vs_8w": 0.02,
                    "lifecycle": "BREAKOUT_TRENDING",
                },
            },
            {
                "keyword": "velvet maxi dress",
                "category": "Váy liền",
                "data_origin": "live_google_trends_us_52w",
                "attributes": ["Chất liệu::Nhung"],
                "metrics": {
                    "gt_multiscale_burst": 3.647,  # makes rel_burst_vs_cat = 1.35 - 3.647 = -2.297
                    "gt_yoy_lead": 70.0,
                    "gt_yoy_ratio": 1.8,
                    "gt_recent_4w": 75.0,
                    "gt_entropy": 0.65,
                    "lifecycle": "BREAKOUT_TRENDING",
                },
            },
        ],
        "by_category": {},
    }
    os.environ["KBT_ENABLE_LIVE_GT"] = "1"
    res = match_trend_pulse_for_item(
        category="Váy liền",
        extracted_flags=["Dịp::Tiệc / đi chơi đêm"],
        title="Women Sequin Party Dress",
        as_of="2026-12-24",
        trend_pack=mock_pack,
    )
    qm = res["qar_metrics"]
    assert qm["relative_burst_vs_category"] <= -2.0
    assert qm["trend_state"] == "CONFLICT"
    assert qm["trend_discovery_bonus"] == 0.0
    assert qm["trend_alignment_bonus"] <= 0.0

    # 2. PEAKING guard
    p_eval = classify_trend_phase(
        burst=1.50,
        gt_entropy=0.65,
        rel_burst_vs_cat=0.20,
        trajectory={"slope_4w": 0.01, "accel_4w_vs_8w": -0.05, "yoy_future_demand_ratio": 0.78, "yoy_future_peak_weeks": 1},
        origin="live",
    )
    assert p_eval["trend_state"] == "PEAKING"
    assert p_eval["allow_positive_bonus"] is False


def test_no_image_backend_label_and_caps() -> None:
    ue = compute_unit_economics_guard(price_usd=32.0, pred_ret_pct=20.0, cost_usd=None)
    pol = evaluate_policy_tier(
        title="Women Elegant Satin Midi Dress",
        category="Váy liền",
        price_usd=32.0,
        piece_count=1,
        vetoed=False,
        veto_reasons=[],
        unit_economics=ue,
        seasonality={"holiday_tag": "EVERGREEN", "window_status": "EVERGREEN_OR_NORMAL"},
        neg_rules=[],
        matched_formulas=[],
        has_image=False,
    )
    dossier = {
        "id": "555001",
        "name": "Women Elegant Satin Midi Dress",
        "category": "Váy liền",
        "price_usd": 32.0,
        "quantitative_signals": {
            "v2_cascade_score_100": 82.0,
            "unclipped_rank_score": 82.0,
            "predicted_return_risk_pct": 20.0,
            "predicted_size_issue_share_pct": 35.0,
            "is_tight_or_cup_fit": False,
            "knn_historical_twins": [],
        },
        "statistical_evidence": {"positive_rules_matched": [], "negative_rules_matched": [], "product_formulas_matched": []},
        "seasonality_and_timing": {"holiday_tag": "EVERGREEN", "seasonal_adjustment_hint": 0.0},
        "multimodal_visual": {"has_image": False, "visual_status": "no_local_image", "visual_hint": "no img"},
        "unit_economics": ue,
        "policy_guard": pol,
    }
    judged = judge_single_live_dossier(dossier, use_llm=False)
    av = judged["agent_verdict"]
    assert "without_image" in av["judge_backend"]
    assert av["visual_verdict"] == "unavailable_no_image"
    assert av["decision"] != "PRIORITY_TEST"
    assert av["agent_delta"] <= 1.0
    assert av["confidence"] != "high"


def test_nmf_disabled_by_default() -> None:
    os.environ.pop("KBT_ENABLE_NMF_ANCHOR", None)
    train_rows = [{"name": f"Women Elegant Satin Dress Style {i % 15} Color {i % 7}", "is_test": False} for i in range(210)]
    nmf = TrainOnlyNMFStyleAnchor(train_rows, n_components=4, seed=42)
    nmf.gt_origin = "live"
    nmf.kw_style_burst = np.array([2.0, 2.0, 2.0, 2.0])
    sc = nmf.score_item("Women Elegant Satin Dress")
    assert sc["nmf_discovery_bonus"] == 0.0


def test_mcp_stale_or_low_coverage_zero_bonus() -> None:
    stale_mcp = {
        "available": True,
        "as_of": "2026-12-01",
        "coverage": 1.0,
        "safe_shein_products": [{"ma_shein": "1", "ten": "Women Satin Dress", "gia_usd": 30.0, "ban_7d": 100, "ban_30d": 200}],
        "safe_kbt_keywords": [],
    }
    res_stale = compute_vel_mcp_safe("Váy liền", "Women Satin Dress", 30.0, stale_mcp, as_of="2026-12-24")
    assert res_stale["mcp_discovery_bonus"] == 0.0
    assert res_stale["fallback_reason"] == "stale_or_low_coverage"

    low_cov_mcp = {
        "available": True,
        "as_of": "2026-12-24",
        "coverage": 0.2,
        "safe_shein_products": [{"ma_shein": "1", "ten": "Women Satin Dress", "gia_usd": 30.0, "ban_7d": 100, "ban_30d": 200}],
        "safe_kbt_keywords": [],
    }
    res_low = compute_vel_mcp_safe("Váy liền", "Women Satin Dress", 30.0, low_cov_mcp, as_of="2026-12-24")
    assert res_low["mcp_discovery_bonus"] == 0.0
    assert res_low["fallback_reason"] == "stale_or_low_coverage"


def test_unit_economics_schema_and_unknown_guard() -> None:
    req_keys = {
        "source_cost_usd",
        "platform_fee_usd",
        "shipping_cost_usd",
        "ad_cost_usd",
        "return_handling_cost_usd",
        "net_profit_per_order",
    }
    ue_unk = compute_unit_economics_guard(30.0, 22.0, cost_usd=None)
    assert req_keys.issubset(ue_unk.keys())
    assert ue_unk["source_cost_usd"] is None
    assert ue_unk["net_profit_per_order"] is None
    assert "cost ceiling estimate" in ue_unk["note_vi"].lower()

    ue_exact = compute_unit_economics_guard(35.0, 18.0, cost_usd=10.0)
    assert req_keys.issubset(ue_exact.keys())
    assert ue_exact["net_profit_per_order"] is not None


def test_forward_time_features_12_months() -> None:
    tw = compute_target_window_features("2026-12-24", lead_time_days=16)
    assert tw["target_sell_start"] == "2027-01-09"
    assert tw["target_date_mode"] == "auto_as_of_plus_lead"
    assert -1.0 <= tw["target_week_sin"] <= 1.0
    assert -1.0 <= tw["target_week_cos"] <= 1.0

    # Custom user-entered target_sell_date (e.g. Valentine wave starting 2027-02-01)
    tw_custom = compute_target_window_features("2026-12-25", lead_time_days=16, target_sell_date="2027-02-01")
    assert tw_custom["target_date_mode"] == "user_target_sell_date"
    assert tw_custom["target_sell_start"] == "2027-02-01"
    assert tw_custom["order_deadline"] == "2027-01-16"
    assert tw_custom["days_until_order_deadline"] == 22

    hl_custom = compute_holiday_lead_features(
        "Red Lace Valentine Dress", "Váy liền", as_of="2026-12-25", lead_time_days=16, target_sell_date="2027-02-01"
    )
    assert hl_custom["matched_holiday_key"] == "valentine"
    assert hl_custom["sell_window_remaining_days"] == 13

    hl_xmas = compute_holiday_lead_features("Christmas Santa Sweater", "Áo", as_of="2026-12-20", lead_time_days=16)
    assert hl_xmas["sell_window_remaining_days"] <= 0
    assert hl_xmas["window_status"] == "EXPIRED_BEFORE_ARRIVAL"
    assert hl_xmas["lead_time_decay_factor"] == 0.0

    hl_val = compute_holiday_lead_features("Red Lace Valentine Dress", "Váy liền", as_of="2026-12-24", lead_time_days=16)
    assert hl_val["matched_holiday_key"] == "valentine"
    assert hl_val["window_status"] == "IN_PRIME_LEAD_WINDOW"

    # Rising series -> positive slope_4w
    series = [20 + i * 0.5 for i in range(52)]
    traj = compute_trajectory_metrics(series, lead_weeks=2)
    assert traj["slope_4w"] > 0


def test_crawlora_sold_out_hard_block_and_price_parse() -> None:
    from crawlora_backfill import parse_usd_price

    assert parse_usd_price("$23.48") == 23.48
    assert parse_usd_price("HK$119.00") == 119.0
    assert parse_usd_price(None) is None

    ue = compute_unit_economics_guard(30.0, 20.0, cost_usd=None)
    pol = evaluate_policy_tier(
        title="Women Satin Midi Dress",
        category="Váy liền",
        price_usd=30.0,
        piece_count=1,
        vetoed=False,
        veto_reasons=[],
        unit_economics=ue,
        seasonality={"holiday_tag": "EVERGREEN", "window_status": "EVERGREEN_OR_NORMAL"},
        neg_rules=[],
        matched_formulas=[],
        has_image=True,
        shein_crawlora={"sold_out": True, "shein_us_retail_price_usd": 23.48},
    )
    assert pol["policy_tier"] == "HARD_BLOCK"
    assert any("SHEIN_SOLD_OUT" in r for r in pol["hard_block_reasons"])


if __name__ == "__main__":
    tests = [
        test_zero_images_missingness_safe_nan,
        test_pil_features_and_dhash_dedup,
        test_visual_centroid_zero_test_leakage,
        test_trend_conflict_and_peaking_zero_bonus,
        test_no_image_backend_label_and_caps,
        test_nmf_disabled_by_default,
        test_mcp_stale_or_low_coverage_zero_bonus,
        test_unit_economics_schema_and_unknown_guard,
        test_forward_time_features_12_months,
        test_crawlora_sold_out_hard_block_and_price_parse,
    ]
    for fn in tests:
        fn()
        print(f"  [PASS] {fn.__name__}")
    print(f"\nALL {len(tests)}/{len(tests)} V3 VISUAL/TIME/POLICY TESTS PASSED!")
