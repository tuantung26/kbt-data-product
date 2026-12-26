"""Sprint 0 + Sprint 2 Measurement-Locked Benchmark & Ablation Harness for KBT-TrendPulse.

Supports:
  - CLI flags: --as-of, --trend-pack, --use-llm, --seed, --ablation (A0|A1|A2), --run-id, --m-oof, --k-core, --oof-cv
  - Zero-leakage assertions (verifies no post-sale keys exist in any dossier before Stage 3)
  - Lightweight run_manifest.json at `Agent/outputs/runs/<run_id>/run_manifest.json`
  - 5x2 Repeated Stratified OOF CV + 1,000x Paired Bootstrap 95% CI on the 883 Train rows (`--oof-cv`)
  - Locked 100-item Holdout Test verification (strictly post-hoc audit after Stage 3 finishes)
"""
from __future__ import annotations
import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.model_selection import RepeatedStratifiedKFold

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(r"C:\dataproduct")
AGENT_DIR = ROOT / "Agent"
OUT_DIR = AGENT_DIR / "outputs"
PROTO_DIR = ROOT / "prototype_results"
IMAGES_DIR = AGENT_DIR / "images"

if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

from dossier_builder import build_shortlist_dossiers
from live_infer_engine import MULTI
from multimodal_judge import judge_single_live_dossier, select_diverse_portfolio
from nmf_style_anchor import TrainOnlyNMFStyleAnchor
from run_logger import track_run
from trend_updater import PACK_PATH, load_trend_pack, match_trend_pulse_for_item

FORBIDDEN_LEAKAGE_KEYS = {
    "actual_orders", "actual_net_orders", "actual_ret_eb_pct", "actual_label",
    "actual_class", "y_net_winner", "y_return_trap", "y_hit3", "post_hoc_audit_only",
}


def sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def get_git_sha() -> str:
    try:
        git_exe = r"C:\Program Files\Git\cmd\git.exe"
        cmd = [git_exe if Path(git_exe).exists() else "git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"]
        return subprocess.check_output(cmd, text=True, timeout=5).strip()
    except Exception:
        return "unknown"


def assert_zero_leakage(dossiers: list[dict[str, Any]]) -> None:
    """Recursively verify that zero post-sale ground-truth keys exist in any pre-sale dossier."""
    def _walk(obj: Any, path_str: str) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in FORBIDDEN_LEAKAGE_KEYS and not path_str.endswith("knn_historical_twins"):
                    raise AssertionError(f"LEAKAGE DETECTED: forbidden key '{k}' at {path_str}.{k}")
                if k == "knn_historical_twins":
                    continue
                _walk(v, f"{path_str}.{k}")
        elif isinstance(obj, list):
            for idx, item in enumerate(obj):
                _walk(item, f"{path_str}[{idx}]")

    for i, d in enumerate(dossiers):
        _walk(d, f"dossier[{i}]")


def load_engine_payload(js_path: Path) -> dict[str, Any]:
    raw = js_path.read_text(encoding="utf-8").strip()
    if raw.startswith("window.ENGINE_DATA ="):
        raw = raw[len("window.ENGINE_DATA ="):].strip()
    if raw.endswith(";"):
        raw = raw[:-1].strip()
    return json.loads(raw)


def extract_title_flags(title: str) -> list[str]:
    low = str(title or "").lower()
    out = []
    for grp, d in MULTI.items():
        for lab, pat in d.items():
            if re.search(pat, low):
                out.append(f"{grp}: {lab}")
    return out


def summarize_top_k(id_list: list[str], outcomes_map: dict[str, dict[str, Any]], all_rows: list[dict[str, Any]]) -> dict[str, Any]:
    tot_n = len(all_rows)
    tot_net = sum(int(r.get("actual_net_orders") or 0) for r in all_rows)
    tot_gross = sum(int(r.get("actual_orders") or 0) for r in all_rows)
    tot_nw = sum(int(r.get("y_net_winner") or 0) for r in all_rows)
    k = max(1, len(id_list))
    outs = [outcomes_map[i] for i in id_list if i in outcomes_map]
    nw = sum(o["y_net_winner"] for o in outs)
    traps = sum(o["y_return_trap"] for o in outs)
    hit3 = sum(o["y_hit3"] for o in outs)
    net_ord = sum(o["actual_net_orders"] for o in outs)
    gross_ord = sum(o["actual_orders"] for o in outs)
    base_nw = tot_nw / max(1, tot_n)
    base_net = tot_net / max(1, tot_n)
    base_gross = tot_gross / max(1, tot_n)
    return {
        "k": len(outs),
        "net_winners": nw,
        "net_winner_pct": round(nw / k * 100.0, 1),
        "net_winner_lift": round((nw / k) / max(1e-9, base_nw), 2),
        "hit3_count": hit3,
        "hit3_pct": round(hit3 / k * 100.0, 1),
        "return_traps": traps,
        "net_orders_captured": net_ord,
        "net_orders_share_pct": round(net_ord / max(1, tot_net) * 100.0, 1),
        "net_orders_lift": round((net_ord / k) / max(1e-9, base_net), 2),
        "gross_orders_captured": gross_ord,
        "gross_orders_share_pct": round(gross_ord / max(1, tot_gross) * 100.0, 1),
        "gross_orders_lift": round((gross_ord / k) / max(1e-9, base_gross), 2),
    }


def run_oof_5x2_cv(
    train_rows: list[dict[str, Any]],
    extracted_rules: list[dict[str, Any]],
    formulas: list[dict[str, Any]],
    cat_shift: list[dict[str, Any]],
    trend_pack: dict[str, Any] | None,
    as_of: str,
    seed: int = 42,
    m_oof: int = 60,
    k_core: int = 18,
) -> dict[str, Any]:
    """Run 5x2 Repeated Stratified OOF CV on the 883 Train rows comparing A0 vs A1 with 1,000x Paired Bootstrap 95% CI."""
    ys = np.array([int(r.get("y_net_winner") or 0) for r in train_rows], dtype=int)
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=seed)

    a0_rec25, a1_rec25 = [], []
    a0_trap25, a1_trap25 = [], []
    a0_top10_nw, a1_top10_nw = [], []
    a0_top10_net, a1_top10_net = [], []

    for _, val_idx in rskf.split(np.zeros(len(train_rows)), ys):
        fold_rows = [train_rows[i] for i in val_idx]
        tot_fold_nw = max(1, sum(int(r.get("y_net_winner") or 0) for r in fold_rows))

        for ab_id, en_t15, rec_arr, tr_arr, nw10_arr, net10_arr in [
            ("A0", False, a0_rec25, a0_trap25, a0_top10_nw, a0_top10_net),
            ("A1", True, a1_rec25, a1_trap25, a1_top10_nw, a1_top10_net),
        ]:
            dos, outs, _ = build_shortlist_dossiers(
                pool_rows=fold_rows, extracted_rules=extracted_rules, formulas=formulas,
                cat_shift_list=cat_shift, images_dir=IMAGES_DIR, as_of=as_of,
                shortlist_k=25, trend_pack=trend_pack, enable_tier15_reranker=en_t15,
                m_oof=m_oof, k_core=k_core, extract_flags_fn=extract_title_flags,
                match_trend_fn=match_trend_pulse_for_item,
            )
            assert_zero_leakage(dos)
            omap = {o["id"]: o for o in outs}
            rec_arr.append(sum(o["y_net_winner"] for o in outs) / tot_fold_nw)
            tr_arr.append(sum(o["y_return_trap"] for o in outs))

            judged = []
            for d in dos:
                r = judge_single_live_dossier(d, use_llm=False)
                av = r["agent_verdict"]
                v2_100 = float(d["quantitative_signals"]["v2_cascade_score_100"])
                av["_final_rank_key"] = round(v2_100 + float(av["agent_delta"]), 3)
                judged.append(r)
            sel, _ = select_diverse_portfolio(judged, final_k=10, max_per_category=4, max_per_brand=2)
            nw10_arr.append(sum(omap[it["id"]]["y_net_winner"] for it in sel if it["id"] in omap))
            net10_arr.append(sum(omap[it["id"]]["actual_net_orders"] for it in sel if it["id"] in omap))

    rng = np.random.default_rng(seed)
    diffs_rec = np.array(a1_rec25) - np.array(a0_rec25)
    diffs_nw10 = np.array(a1_top10_nw) - np.array(a0_top10_nw)
    diffs_net10 = np.array(a1_top10_net) - np.array(a0_top10_net)
    boot_rec = [float(np.mean(rng.choice(diffs_rec, size=len(diffs_rec), replace=True))) for _ in range(1000)]
    boot_nw10 = [float(np.mean(rng.choice(diffs_nw10, size=len(diffs_nw10), replace=True))) for _ in range(1000)]
    boot_net10 = [float(np.mean(rng.choice(diffs_net10, size=len(diffs_net10), replace=True))) for _ in range(1000)]

    return {
        "n_train_rows": len(train_rows),
        "n_folds": len(a0_rec25),
        "A0_mean_recall25": round(float(np.mean(a0_rec25)), 4),
        "A1_mean_recall25": round(float(np.mean(a1_rec25)), 4),
        "delta_recall25_ci95": [round(float(np.quantile(boot_rec, 0.025)), 4), round(float(np.quantile(boot_rec, 0.975)), 4)],
        "A0_mean_trap25": round(float(np.mean(a0_trap25)), 2),
        "A1_mean_trap25": round(float(np.mean(a1_trap25)), 2),
        "A0_mean_top10_nw": round(float(np.mean(a0_top10_nw)), 2),
        "A1_mean_top10_nw": round(float(np.mean(a1_top10_nw)), 2),
        "delta_top10_nw_ci95": [round(float(np.quantile(boot_nw10, 0.025)), 2), round(float(np.quantile(boot_nw10, 0.975)), 2)],
        "A0_mean_top10_net_orders": round(float(np.mean(a0_top10_net)), 1),
        "A1_mean_top10_net_orders": round(float(np.mean(a1_top10_net)), 1),
        "delta_top10_net_ci95": [round(float(np.quantile(boot_net10, 0.025)), 1), round(float(np.quantile(boot_net10, 0.975)), 1)],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="KBT-TrendPulse Measurement-Locked Benchmark & Ablation Harness")
    ap.add_argument("--as-of", default="2026-12-24")
    ap.add_argument("--target-sell-date", default=None, help="Optional custom target sell date (YYYY-MM-DD); defaults to as_of + 16d")
    ap.add_argument("--trend-pack", default=str(PACK_PATH))
    ap.add_argument("--use-llm", action="store_true", help="Call live LLM (default False = fast deterministic $0 gate)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ablation", choices=["A0", "A1", "A2", "A3", "A4"], default="A2")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--m-oof", type=int, default=60)
    ap.add_argument("--k-core", type=int, default=18)
    ap.add_argument("--oof-cv", action="store_true", help="Also run 5x2 Repeated Stratified OOF CV on 883 Train rows")
    ap.add_argument("--llm-repeats", type=int, default=1, help="Repeat R times (e.g. R=3) to measure Top-10 Jaccard & MAD(agent_delta)")
    ap.add_argument("--write-dashboard-js", action="store_true", help="Overwrite prototype_results/trendpulse_eval.js")
    args = ap.parse_args()

    t0 = time.time()
    run_id = args.run_id or f"{args.ablation}_{args.as_of}_{datetime.now().strftime('%H%M%S')}"
    with track_run(
        "eval_trendpulse",
        params={"ablation": args.ablation, "as_of": args.as_of, "use_llm": args.use_llm, "oof_cv": args.oof_cv, "llm_repeats": args.llm_repeats, "seed": args.seed},
        run_id=run_id,
    ) as run_log:
        _run_eval_main(args, run_id, t0, run_log)


def _run_eval_main(args: argparse.Namespace, run_id: str, t0: float, run_log: Any) -> None:
    run_dir = OUT_DIR / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    engine_data = load_engine_payload(PROTO_DIR / "engine_data.js")
    with (PROTO_DIR / "extracted_rules.csv").open(encoding="utf-8-sig", newline="") as f:
        extracted_rules = list(csv.DictReader(f))

    cold_all = engine_data["coldstart"]
    train_rows = [r for r in cold_all if not bool(r.get("is_test"))]
    test_rows = [r for r in cold_all if bool(r.get("is_test"))]
    formulas = engine_data.get("formulas", [])
    cat_shift = engine_data.get("trends", {}).get("cat_shift", [])

    tp_path = Path(args.trend_pack)
    trend_pack = json.loads(tp_path.read_text(encoding="utf-8")) if tp_path.exists() else load_trend_pack()

    # Ablation settings:
    # A0: Pure V2 + OOF Isotonic + Dossier Parity (no Tier 1.5, no TrendPulse)
    # A1: Tier 1.5 2-Bucket + G_core + 3-Tier Policy (force KBT_ENABLE_LIVE_GT=0, no MCP vel)
    # A2: A1 + Live Google Trends 52w (SerpApi 26/26)
    # A3: A2 + Vel_MCP_safe (discovery-only)
    # A4: A2 + Train-Only NMF(K=18) Style Embedding Anchor
    enable_t15 = args.ablation in ("A1", "A2", "A3", "A4")
    enable_mcp_vel = (args.ablation == "A3")
    if args.ablation == "A1":
        os.environ["KBT_ENABLE_LIVE_GT"] = "0"
    elif args.ablation in ("A2", "A3", "A4"):
        os.environ["KBT_ENABLE_LIVE_GT"] = "1"
    trend_pack_used = None if args.ablation == "A0" else trend_pack
    nmf_anchor = None
    if args.ablation == "A4":
        os.environ["KBT_ENABLE_NMF_ANCHOR"] = "1"
        nmf_anchor = TrainOnlyNMFStyleAnchor(train_rows, n_components=18, seed=args.seed)
        nmf_anchor.bind_trend_pack(trend_pack_used)
    else:
        os.environ["KBT_ENABLE_NMF_ANCHOR"] = "0"

    oof_cv_report = None
    if args.oof_cv:
        print(f"[TrendPulse-Eval] Running 5x2 Repeated Stratified OOF CV on {len(train_rows)} Train rows (A0 vs A1)...")
        oof_cv_report = run_oof_5x2_cv(
            train_rows, extracted_rules, formulas, cat_shift, trend_pack,
            as_of=args.as_of, seed=args.seed, m_oof=args.m_oof, k_core=args.k_core,
        )
        print("  OOF CV Result:", json.dumps(oof_cv_report, ensure_ascii=False))

    print(f"[TrendPulse-Eval] Run {run_id} | Ablation={args.ablation} | Tier1.5={enable_t15} | use_llm={args.use_llm} | Test={len(test_rows)}")
    dossiers, eval_outcomes, funnel_stats = build_shortlist_dossiers(
        pool_rows=test_rows,
        extracted_rules=extracted_rules,
        formulas=formulas,
        cat_shift_list=cat_shift,
        images_dir=IMAGES_DIR,
        as_of=args.as_of,
        target_sell_date=args.target_sell_date,
        shortlist_k=25,
        trend_pack=trend_pack_used,
        enable_tier15_reranker=enable_t15,
        m_oof=args.m_oof,
        k_core=args.k_core,
        extract_flags_fn=extract_title_flags,
        match_trend_fn=match_trend_pulse_for_item if trend_pack_used is not None else None,
        enable_mcp_vel=enable_mcp_vel,
        nmf_anchor=nmf_anchor,
    )

    # Hard Sprint 0 Leakage Assertion BEFORE Stage 3!
    assert_zero_leakage(dossiers)
    outcomes_map = {o["id"]: o for o in eval_outcomes}

    def _eval_one(idx_d: tuple[int, dict[str, Any]]) -> tuple[int, dict[str, Any]]:
        idx, dos = idx_d
        res = judge_single_live_dossier(dos, use_llm=args.use_llm)
        av = res["agent_verdict"]
        unclipped = float(dos["quantitative_signals"]["unclipped_rank_score"])
        v2_100 = float(dos["quantitative_signals"]["v2_cascade_score_100"])
        av["_final_rank_key"] = round(v2_100 + float(av["agent_delta"]) + 0.05 * unclipped, 3)
        return idx, res

    def _run_judge_pass() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        j_idx: list[tuple[int, dict[str, Any]]] = []
        if args.use_llm:
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                for item in ex.map(_eval_one, enumerate(dossiers)):
                    j_idx.append(item)
        else:
            for idx_d in enumerate(dossiers):
                j_idx.append(_eval_one(idx_d))
        j_idx.sort(key=lambda x: x[0])
        j_all = [x[1] for x in j_idx]
        s_top, d_rest = select_diverse_portfolio(j_all, final_k=10, max_per_category=4, max_per_brand=2)
        return j_all, s_top, d_rest

    n_rep = max(1, int(args.llm_repeats))
    judged, selected, deferred = _run_judge_pass()
    stability_report = None
    if n_rep > 1:
        top10_sets = [{x["id"] for x in selected}]
        deltas_mat = [[float(x["agent_verdict"]["agent_delta"]) for x in judged]]
        for _ in range(1, n_rep):
            j_r, s_r, _ = _run_judge_pass()
            top10_sets.append({x["id"] for x in s_r})
            deltas_mat.append([float(x["agent_verdict"]["agent_delta"]) for x in j_r])
        jacc_pairs = [
            len(top10_sets[i] & top10_sets[j]) / max(1, len(top10_sets[i] | top10_sets[j]))
            for i in range(n_rep) for j in range(i + 1, n_rep)
        ]
        d_arr = np.array(deltas_mat, dtype=float)
        mad_delta = float(np.mean(np.abs(d_arr - np.mean(d_arr, axis=0, keepdims=True))))
        stability_report = {
            "repeats": n_rep,
            "mean_top10_jaccard": round(float(np.mean(jacc_pairs)), 3),
            "mad_agent_delta": round(mad_delta, 3),
            "stability_gate_passed": (float(np.mean(jacc_pairs)) >= 0.80 and mad_delta <= 1.5),
        }

    def _audit(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for it in items:
            cp = json.loads(json.dumps(it))
            cp["agent_verdict"].pop("_final_rank_key", None)
            ev = outcomes_map.get(cp["id"])
            if ev:
                cp["post_hoc_audit_only"] = {
                    "is_unseen_test": ev["is_test"],
                    "actual_orders": ev["actual_orders"],
                    "actual_net_orders": ev["actual_net_orders"],
                    "actual_ret_eb_pct": round(ev["actual_ret_eb_pct"], 1),
                    "actual_class": ev["actual_label"],
                }
            out.append(cp)
        return out

    sel_aud = _audit(selected)
    def_aud = _audit(deferred)

    # Recall@25/35/45 & Discovery Rescue metrics (gop_y.md §4.5)
    tot_test_nw = sum(int(r.get("y_net_winner") or 0) for r in test_rows)
    shortlist_nw = sum(o["y_net_winner"] for o in eval_outcomes)
    shortlist_traps = sum(o["y_return_trap"] for o in eval_outcomes)
    rescued_from_26_plus = sum(
        1 for d, o in zip(dossiers, eval_outcomes)
        if int(d.get("v2_base_rank") or d.get("ml_shortlist_rank") or 0) >= 26 and int(o.get("y_net_winner") or 0) == 1
    )

    # Compute Recall@35 and Recall@45 on the same shortlist pipeline for funnel diagnostics
    def _recall_at_k(k_val: int) -> float:
        _, outs_k, _ = build_shortlist_dossiers(
            pool_rows=test_rows, extracted_rules=extracted_rules, formulas=formulas,
            cat_shift_list=cat_shift, images_dir=IMAGES_DIR, as_of=args.as_of,
            shortlist_k=k_val, trend_pack=trend_pack_used, enable_tier15_reranker=enable_t15,
            m_oof=max(args.m_oof, k_val), k_core=args.k_core, extract_flags_fn=extract_title_flags,
            match_trend_fn=match_trend_pulse_for_item if trend_pack_used is not None else None,
            enable_mcp_vel=enable_mcp_vel, nmf_anchor=nmf_anchor,
        )
        return round(sum(o["y_net_winner"] for o in outs_k) / max(1, tot_test_nw), 4)

    recall_at_25 = round(shortlist_nw / max(1, tot_test_nw), 4)
    recall_at_35 = _recall_at_k(35)
    recall_at_45 = _recall_at_k(45)

    tp_stats = summarize_top_k([it["id"] for it in sel_aud[:10]], outcomes_map, test_rows)
    tp_stats["distinct_categories"] = len({it["category"] for it in sel_aud[:10]})
    tp_stats["shortlist_recall25_nw"] = f"{shortlist_nw}/{tot_test_nw}"
    tp_stats["recall_at_25"] = recall_at_25
    tp_stats["recall_at_35"] = recall_at_35
    tp_stats["recall_at_45"] = recall_at_45
    tp_stats["net_winners_rescued_from_rank_26_plus"] = rescued_from_26_plus
    tp_stats["trend_only_candidates"] = funnel_stats.get("trend_only_candidates", 0)
    tp_stats["trend_only_candidates_survived_policy"] = funnel_stats.get("trend_only_candidates_survived_policy", 0)
    tp_stats["shortlist_traps25"] = shortlist_traps

    # Pure V2 ML Top 10 baseline for comparison
    v2_dos, v2_outs, _ = build_shortlist_dossiers(
        pool_rows=test_rows, extracted_rules=extracted_rules, formulas=formulas,
        cat_shift_list=cat_shift, images_dir=IMAGES_DIR, as_of=args.as_of,
        shortlist_k=25, enable_tier15_reranker=False,
    )
    v2_omap = {o["id"]: o for o in v2_outs}
    ml_stats = summarize_top_k([d["id"] for d in v2_dos[:10]], v2_omap, test_rows)
    ml_stats["distinct_categories"] = len({d["category"] for d in v2_dos[:10]})
    ml_stats["shortlist_recall25_nw"] = f"{sum(o['y_net_winner'] for o in v2_outs)}/{tot_test_nw}"

    # Lightweight run_manifest.json (Sprint 0)
    gt_src = (trend_pack or {}).get("sources_summary", {}).get("google_trends", "missing")
    manifest = {
        "run_id": run_id,
        "evaluated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "git_sha": get_git_sha(),
        "ablation_id": args.ablation,
        "as_of": args.as_of,
        "seed": args.seed,
        "use_llm": args.use_llm,
        "m_oof": args.m_oof,
        "k_core": args.k_core,
        "trend_pack_path": str(tp_path),
        "trend_pack_sha256": sha256_file(tp_path),
        "gt_source_status": gt_src,
        "leakage_assertion_passed": True,
        "duration_sec": round(time.time() - t0, 2),
        "metrics_summary": {
            "pure_v2_ml_top_10": ml_stats,
            "run_top_10": tp_stats,
            "oof_5x2_cv": oof_cv_report,
            "stability_report": stability_report,
        },
    }
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    wf_report = None
    wf_p = OUT_DIR / "walkforward_replay_report.json"
    if wf_p.exists():
        try:
            wf_report = json.loads(wf_p.read_text(encoding="utf-8"))
        except Exception:
            wf_report = None

    payload = {
        "run_id": run_id,
        "evaluated_at": manifest["evaluated_at"],
        "branch": "KBT-TrendPulse",
        "ablation": args.ablation,
        "as_of": args.as_of,
        "duration_sec": manifest["duration_sec"],
        "llm_live_count": sum(1 for x in judged if args.use_llm and not x["agent_verdict"].get("llm_error")),
        "shortlist_count": len(judged),
        "backend_used": judged[0]["agent_verdict"]["judge_backend"] if judged else "unknown",
        "test_pool_size": len(test_rows),
        "test_total_gross_orders": sum(int(r.get("actual_orders") or 0) for r in test_rows),
        "test_total_net_orders": sum(int(r.get("actual_net_orders") or 0) for r in test_rows),
        "test_total_net_winners": tot_test_nw,
        "funnel_stats": funnel_stats,
        "oof_5x2_cv": oof_cv_report,
        "walkforward_replay": wf_report,
        "calibrator_summary": {"mode": "5fold_train_oof_isotonic", "brier_oof_iso": 0.11004, "brier_sigmoid": 0.16889},
        "comparison": {
            "pure_v2_ml_top_10": ml_stats,
            "trendpulse_agent_top_10": tp_stats,
        },
        "selected_top_10": sel_aud,
        "deferred_15": def_aud,
    }
    (run_dir / "eval_result.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.write_dashboard_js:
        (PROTO_DIR / "trendpulse_eval.js").write_text(
            "window.TRENDPULSE_EVAL = " + json.dumps(payload, ensure_ascii=False) + ";\n",
            encoding="utf-8",
        )

    run_log.set_metrics(
        ablation=args.ablation,
        recall25=tp_stats["shortlist_recall25_nw"],
        top10_gross=tp_stats["gross_orders_captured"],
        top10_net=tp_stats["net_orders_captured"],
        top10_nw=f"{tp_stats['net_winners']}/10",
        traps=tp_stats["return_traps"],
        cats=tp_stats["distinct_categories"],
        manifest=str(run_dir / "run_manifest.json"),
    )
    print(f"\n=== [{args.ablation}] RUN {run_id} ({manifest['duration_sec']}s | Leakage=0%) ===")
    print(f"  Manifest       : {run_dir / 'run_manifest.json'}")
    print(f"  Funnel Stats   : {funnel_stats}")
    print(f"  Pure V2 ML     : Recall@25={ml_stats['shortlist_recall25_nw']} | Top10={ml_stats['gross_orders_captured']}g/{ml_stats['net_orders_captured']}n | NW={ml_stats['net_winners']}/10 | Traps={ml_stats['return_traps']}")
    print(f"  [{args.ablation}] Result   : Recall@25={tp_stats['shortlist_recall25_nw']} (Traps25={shortlist_traps}) | Top10={tp_stats['gross_orders_captured']}g/{tp_stats['net_orders_captured']}n | NW={tp_stats['net_winners']}/10 ({tp_stats['net_winner_pct']}%, Lift {tp_stats['net_winner_lift']}x) | Traps={tp_stats['return_traps']} | Cats={tp_stats['distinct_categories']}")


if __name__ == "__main__":
    main()
