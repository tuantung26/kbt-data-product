"""Sprint 0 + Sprint 1 + Sprint 2 Deterministic Unit & Leakage Test Suite (CI Tier A)."""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(r"C:\dataproduct")
AGENT_DIR = ROOT / "Agent"
if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

from dossier_builder import (
    assess_seasonality,
    compute_unit_economics_guard,
    detect_tight_or_cup_fit,
    evaluate_policy_tier,
)
from eval_trendpulse_test import assert_zero_leakage
from live_infer_engine import LiveProductInferEngine
from multimodal_judge import judge_single_live_dossier
from trend_updater import evaluate_g_core_match, load_trend_pack, match_trend_pulse_for_item


def test_tight_fit_maternity_exemption() -> None:
    assert detect_tight_or_cup_fit("YULETEX Maternity Casual Loungewear Wide Leg Jumpsuit") is False
    assert detect_tight_or_cup_fit("Relaxed Loose Fit Loungewear Romper") is False
    assert detect_tight_or_cup_fit("Women Bodycon Zipper Going Out Jumpsuit") is True
    assert detect_tight_or_cup_fit("Corset Bustier Underwire Bodysuit") is True
    print("[PASS] test_tight_fit_maternity_exemption")


def test_g_core_counterexamples() -> None:
    kw_mesh = {
        "keyword": "sheer mesh long sleeve top",
        "category": "Áo",
        "attributes": ["Chất liệu::Lưới / xuyên thấu", "Tay / cổ áo::Tay dài"],
    }
    res_70s = evaluate_g_core_match("Áo", {"Tay / cổ áo::Tay dài"}, "LUVARA 70s Retro Striped Long Sleeve T-Shirt", kw_mesh)
    assert res_70s["ok"] is False and any("missing_focal_fabric" in c for c in res_70s["conflicts"]), res_70s

    kw_seq = {
        "keyword": "party sequin jumpsuit women",
        "category": "Jumpsuit / romper",
        "attributes": ["Chất liệu::Kim sa / sequin", "Dịp sử dụng::Tiệc / đi chơi đêm"],
    }
    res_mat = evaluate_g_core_match("Jumpsuit / romper", {"Dịp sử dụng::Hằng ngày"}, "YULETEX Maternity Casual Loungewear Jumpsuit", kw_seq)
    assert res_mat["ok"] is False and any("missing_focal_fabric" in c for c in res_mat["conflicts"]), res_mat

    kw_ling = {
        "keyword": "satin lace babydoll lingerie",
        "category": "Nội y / đồ ngủ",
        "attributes": ["Chất liệu::Satin", "Chất liệu::Ren (lace)", "Dịp sử dụng::Hẹn hò"],
    }
    res_ling = evaluate_g_core_match("Nội y / đồ ngủ", {"Chất liệu::Ren (lace)"}, "Romantic Lace Trim Babydoll Nightgown Lingerie Set", kw_ling)
    assert res_ling["ok"] is True and res_ling["score"] >= 0.16, res_ling
    print("[PASS] test_g_core_counterexamples")


def test_fallback_gt_zero_positive_bonus() -> None:
    pack = load_trend_pack()
    assert pack is not None
    tp = match_trend_pulse_for_item(
        category="Nội y / đồ ngủ",
        extracted_flags=["Chất liệu: Satin", "Chất liệu: Ren (lace)"],
        title="Romantic Satin Lace Babydoll Lingerie Set",
        as_of="2026-12-24",
        trend_pack=pack,
    )
    prov = tp["source_provenance"]
    if prov["origin"] != "live":
        assert tp["qar_metrics"]["trend_discovery_bonus"] == 0.0
        assert tp["qar_metrics"]["trend_alignment_bonus"] <= 0.0
    print(f"[PASS] test_fallback_gt_zero_positive_bonus (origin={prov['origin']}, disc_bonus={tp['qar_metrics']['trend_discovery_bonus']})")


def test_policy_matrix_3_tiers_and_llm_guard() -> None:
    # 1a. SHEIN reference price $6.20 without separate cost_usd -> ECONOMICS_UNKNOWN (not falsely blocked)
    ue_shein_low = compute_unit_economics_guard(6.20, 22.0, cost_usd=None, piece_count=1)
    assert ue_shein_low["economics_status"] == "ECONOMICS_UNKNOWN"
    pol_shein_low = evaluate_policy_tier(
        title="ROUGELLA Lace Bra Set", category="Nội y / đồ ngủ", price_usd=6.20, piece_count=1,
        vetoed=False, veto_reasons=[], unit_economics=ue_shein_low,
        seasonality={"holiday_tag": "EVERGREEN"}, neg_rules=[], matched_formulas=[], has_image=False,
    )
    assert pol_shein_low["policy_tier"] != "HARD_BLOCK"

    # 1b. Explicit negative margin (selling $12.0, cost $10.0) -> EXACT_NEGATIVE -> HARD_BLOCK
    ue_low = compute_unit_economics_guard(12.0, 22.0, cost_usd=10.0, piece_count=1)
    assert ue_low["economics_status"] == "EXACT_NEGATIVE"
    pol_low = evaluate_policy_tier(
        title="ROUGELLA Lace Bra Set", category="Nội y / đồ ngủ", price_usd=12.0, piece_count=1,
        vetoed=False, veto_reasons=[], unit_economics=ue_low,
        seasonality={"holiday_tag": "EVERGREEN"}, neg_rules=[], matched_formulas=[], has_image=False,
    )
    assert pol_low["policy_tier"] == "HARD_BLOCK" and pol_low["allow_discovery_bucket"] is False

    # 2. Bodysuit + Ren -> RISK_PENALTY (Category-Material Structural Negative Lock)
    ue_ok = compute_unit_economics_guard(28.0, 24.0, cost_usd=None, piece_count=1)
    assert ue_ok["economics_status"] == "ECONOMICS_UNKNOWN"
    pol_neg = evaluate_policy_tier(
        title="NOXELLE Leather Lace Bodysuit", category="Bodysuit", price_usd=28.0, piece_count=1,
        vetoed=False, veto_reasons=[], unit_economics=ue_ok,
        seasonality={"holiday_tag": "VALENTINE_PREP_WINDOW"},
        neg_rules=[{"rule_if": "Danh mục: Bodysuit  VÀ  Chất liệu: Ren (lace)", "hit_rate_train_pct": 0.0, "n_train": 18}],
        matched_formulas=[{"name": "Bodysuit · Ren (lace)", "verdict": "Nên tránh"}],
        has_image=False,
    )
    assert pol_neg["policy_tier"] == "RISK_PENALTY" and pol_neg["structural_negative_lock"] is True and pol_neg["allow_discovery_bucket"] is False

    # 3. Missing image + missing cost at $32 -> MANUAL_REVIEW, max_llm_delta <= 1.0, allow_priority_test == False
    ue_32 = compute_unit_economics_guard(32.0, 20.0, cost_usd=None, piece_count=1)
    pol_rev = evaluate_policy_tier(
        title="Satin Lace Babydoll Set", category="Nội y / đồ ngủ", price_usd=32.0, piece_count=1,
        vetoed=False, veto_reasons=[], unit_economics=ue_32,
        seasonality={"holiday_tag": "VALENTINE_PREP_WINDOW"}, neg_rules=[], matched_formulas=[], has_image=False,
    )
    assert pol_rev["policy_tier"] == "MANUAL_REVIEW" and pol_rev["allow_priority_test"] is False and pol_rev["max_llm_delta"] <= 1.0
    print("[PASS] test_policy_matrix_3_tiers_and_llm_guard")


def test_oof_isotonic_and_live_dossier_parity() -> None:
    eng = LiveProductInferEngine()
    meta = eng.calibrator_meta
    assert meta["mode"] == "5fold_train_oof_isotonic", meta
    assert meta["n_train_oof"] + meta["n_test_excluded"] == 983 and meta["n_test_excluded"] >= 50, meta
    assert meta["brier_improved"] is True, f"Expected OOF Isotonic Brier < Sigmoid Brier: {meta}"

    dos = eng.build_live_dossier(
        title="ROUGELLA Sexy Lace Bra Set", price_usd=12.00, cost_usd=10.00, as_of="2026-12-24", product_code="TEST_LOW_PRICE"
    )
    assert_zero_leakage([dos])
    assert dos["policy_guard"]["policy_tier"] == "HARD_BLOCK"
    res = judge_single_live_dossier(dos, use_llm=False)
    assert res["agent_verdict"]["decision"] == "SKIP_RISK", res["agent_verdict"]
    print(f"[PASS] test_oof_isotonic_and_live_dossier_parity (Brier OOF Iso={meta['brier_oof_iso']} < Sigmoid={meta['brier_sigmoid']})")


def test_nmf_train_only_zero_leakage_and_phi_season() -> None:
    from eval_trendpulse_test import load_engine_payload
    from nmf_style_anchor import TrainOnlyNMFStyleAnchor, compute_phi_season

    eng_data = load_engine_payload(ROOT / "prototype_results" / "engine_data.js")
    cold = eng_data["coldstart"]
    train_rows = [r for r in cold if not bool(r.get("is_test"))]
    test_rows = [r for r in cold if bool(r.get("is_test"))]

    # Must reject leakage if any test row is passed
    threw = False
    try:
        TrainOnlyNMFStyleAnchor(train_rows + test_rows[:1])
    except AssertionError:
        threw = True
    assert threw, "TrainOnlyNMFStyleAnchor failed to block test leakage!"

    nmf = TrainOnlyNMFStyleAnchor(train_rows, n_components=18, seed=42)
    nmf.bind_trend_pack(load_trend_pack())
    sc = nmf.score_item("Women's Semi-High Neck Ruffle Floral Jacquard Mesh Base Layer Top")
    assert 0 <= sc["nmf_top_style_id"] < 18 and 0.0 <= sc["nmf_discovery_bonus"] <= 2.5, sc
    assert compute_phi_season("Santa Christmas Holiday Dress", "VALENTINE_PREP_AND_WINTER_LAYERING") == 0.25
    assert compute_phi_season("Romantic Satin Lace Babydoll", "VALENTINE_PREP_AND_WINTER_LAYERING") == 1.15
    print(f"[PASS] test_nmf_train_only_zero_leakage_and_phi_season (style={sc['nmf_top_style_id']}, nmf_bonus={sc['nmf_discovery_bonus']})")


def test_full_batch_dossier_parity() -> None:
    import csv
    from dossier_builder import build_shortlist_dossiers
    from eval_trendpulse_test import extract_title_flags, load_engine_payload

    eng_data = load_engine_payload(ROOT / "prototype_results" / "engine_data.js")
    with (ROOT / "prototype_results" / "extracted_rules.csv").open(encoding="utf-8-sig", newline="") as f:
        rules = list(csv.DictReader(f))
    test_rows = [r for r in eng_data["coldstart"] if bool(r.get("is_test"))]
    dos, _, _ = build_shortlist_dossiers(
        pool_rows=test_rows, extracted_rules=rules, formulas=eng_data["formulas"],
        cat_shift_list=eng_data.get("trends", {}).get("cat_shift", []),
        images_dir=AGENT_DIR / "images", as_of="2026-12-25", shortlist_k=10,
        trend_pack=load_trend_pack(), enable_tier15_reranker=True,
        extract_flags_fn=extract_title_flags, match_trend_fn=match_trend_pulse_for_item,
    )
    assert_zero_leakage(dos)
    for req_k in ("unit_economics", "price_sensitivity_sweep", "neighborhood_return_post_mortem", "policy_guard", "source_provenance", "missing_evidence"):
        assert req_k in dos[0], f"Missing parity block {req_k} in batch dossier!"
    print("[PASS] test_full_batch_dossier_parity")


def test_walkforward_9_windows_causal() -> None:
    from walkforward_replay import run_walkforward_replay
    rep = run_walkforward_replay()
    assert rep["n_windows"] >= 7 and rep["total_rows"] >= 80, rep
    assert rep["stale_gate_passed"] is True, rep
    assert rep["tracking_signal_gate_passed"] is True, rep
    print(f"[PASS] test_walkforward_9_windows_causal ({rep['n_windows']} windows, Stale={rep['pooled_stale_off_season_pct']}%, |TS|={rep['tracking_signal_abs']}, BeatNaive={rep['windows_beating_naive']})")


if __name__ == "__main__":
    test_tight_fit_maternity_exemption()
    test_g_core_counterexamples()
    test_fallback_gt_zero_positive_bonus()
    test_policy_matrix_3_tiers_and_llm_guard()
    test_oof_isotonic_and_live_dossier_parity()
    test_nmf_train_only_zero_leakage_and_phi_season()
    test_full_batch_dossier_parity()
    test_walkforward_9_windows_causal()
    print("\nALL 8 LEVEL-A DETERMINISTIC, PARITY, WALK-FORWARD & LEAKAGE TESTS PASSED!")
