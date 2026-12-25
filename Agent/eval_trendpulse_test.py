"""100% Blind Holdout Test Benchmark for KBT-TrendPulse (100 unseen canonical Test designs).

Strictly leak-free evaluation:
  1. Loads the 100 unseen canonical Test designs (`is_test == 1`) from `prototype_results/coldstart_ranking.csv`.
  2. Runs Stage 1 (Veto Gate + Brand-Stripped Fuzzy Dedup) & Stage 2 (Top-25 unclipped V2 shortlist).
  3. Enriches each of the 25 blind dossiers with KBT-TrendPulse (`match_trend_pulse_for_item`:
     Google Trends 52w Snapchat Multi-Scale Burst + GTM YoY + MuQAR [A+X] + US Customer Pain Points)
     WITHOUT exposing any post-sale outcome (`don`, `hoan`, `huy`, `actual_class`, `y_net_winner`).
  4. Runs live `DeepSeek-V4.1-Flash` (from `.env`) concurrently on the 25 blind dossiers.
  5. Selects the Final Diversified Top-10 Portfolio (`max_per_category=4`, `max_per_brand=2`).
  6. ONLY AFTER verdicts are finalized, joins ground-truth outcomes for post-hoc audit and exports
     `prototype_results/trendpulse_eval.js` + `Agent/outputs/trendpulse_holdout_eval.json`.
"""
from __future__ import annotations
import concurrent.futures
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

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
from trend_updater import load_trend_pack, match_trend_pulse_for_item


def load_engine_payload(js_path: Path) -> dict[str, Any]:
    raw = js_path.read_text(encoding="utf-8").strip()
    if raw.startswith("window.ENGINE_DATA ="):
        raw = raw[len("window.ENGINE_DATA ="):].strip()
    if raw.endswith(";"):
        raw = raw[:-1].strip()
    return json.loads(raw)


def extract_title_flags(title: str) -> list[str]:
    import re
    low = str(title or "").lower()
    out = []
    for grp, d in MULTI.items():
        for lab, pat in d.items():
            if re.search(pat, low):
                out.append(f"{grp}: {lab}")
    return out


def summarize_top_k(id_list: list[str], outcomes_map: dict[str, dict[str, Any]], all_test_rows: list[dict[str, Any]]) -> dict[str, Any]:
    tot_test = len(all_test_rows)
    tot_net = sum(int(r.get("actual_net_orders") or 0) for r in all_test_rows)
    tot_gross = sum(int(r.get("actual_orders") or 0) for r in all_test_rows)
    tot_nw = sum(int(r.get("y_net_winner") or 0) for r in all_test_rows)
    k = max(1, len(id_list))
    outs = [outcomes_map[i] for i in id_list if i in outcomes_map]
    nw = sum(o["y_net_winner"] for o in outs)
    traps = sum(o["y_return_trap"] for o in outs)
    hit3 = sum(o["y_hit3"] for o in outs)
    net_ord = sum(o["actual_net_orders"] for o in outs)
    gross_ord = sum(o["actual_orders"] for o in outs)
    base_nw = tot_nw / max(1, tot_test)
    base_net = tot_net / max(1, tot_test)
    base_gross = tot_gross / max(1, tot_test)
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


def main() -> None:
    t0 = time.time()
    as_of = "2026-12-24"
    engine_data = load_engine_payload(PROTO_DIR / "engine_data.js")
    with (PROTO_DIR / "extracted_rules.csv").open(encoding="utf-8-sig", newline="") as f:
        extracted_rules = list(csv.DictReader(f))

    test_rows = [r for r in engine_data["coldstart"] if bool(r.get("is_test"))]
    formulas = engine_data.get("formulas", [])
    cat_shift = engine_data.get("trends", {}).get("cat_shift", [])
    trend_pack = load_trend_pack()

    print(f"[TrendPulse-Eval] Building 100% blind Top-25 shortlist from {len(test_rows)} unseen Test designs...")
    dossiers, eval_outcomes, funnel_stats = build_shortlist_dossiers(
        pool_rows=test_rows,
        extracted_rules=extracted_rules,
        formulas=formulas,
        cat_shift_list=cat_shift,
        images_dir=IMAGES_DIR,
        as_of=as_of,
        shortlist_k=25,
    )
    outcomes_map = {o["id"]: o for o in eval_outcomes}

    # Attach KBT-TrendPulse (QAR [A+X] + Pain Points) strictly from pre-sale attributes (0% leakage!)
    for d in dossiers:
        flags = extract_title_flags(d["name"])
        d["extracted_attributes"] = flags
        d["external_trend_pulse"] = match_trend_pulse_for_item(
            category=d["category"],
            extracted_flags=flags,
            title=d["name"],
            as_of=as_of,
            trend_pack=trend_pack,
        )

    print(f"[TrendPulse-Eval] Running 100% blind live VLM (DeepSeek-V4.1-Flash) on {len(dossiers)} Test candidates (4 workers)...")

    def _eval_one(idx_d: tuple[int, dict[str, Any]]) -> tuple[int, dict[str, Any]]:
        idx, dos = idx_d
        res = judge_single_live_dossier(dos, use_llm=True)
        av = res["agent_verdict"]
        unclipped = float(dos["quantitative_signals"]["unclipped_rank_score"])
        v2_100 = float(dos["quantitative_signals"]["v2_cascade_score_100"])
        av["_final_rank_key"] = round(v2_100 + float(av["agent_delta"]) + 0.05 * unclipped, 3)
        print(f"  [{idx+1:02d}/25] #{dos['id']} ({dos['category']}) -> {av['decision']} | Hybrid {av['final_hybrid_score']} (ML {v2_100} {av['agent_delta']:+.1f}) | {av['judge_backend']}")
        return idx, res

    judged_indexed: list[tuple[int, dict[str, Any]]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for item in ex.map(_eval_one, enumerate(dossiers)):
            judged_indexed.append(item)
    judged_indexed.sort(key=lambda x: x[0])
    judged = [x[1] for x in judged_indexed]

    selected, deferred = select_diverse_portfolio(judged, final_k=10, max_per_category=4, max_per_brand=2)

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

    ml_top10_ids = [d["id"] for d in dossiers[:10]]
    tp_top10_ids = [it["id"] for it in sel_aud[:10]]
    ml_stats = summarize_top_k(ml_top10_ids, outcomes_map, test_rows)
    ml_stats["distinct_categories"] = len({d["category"] for d in dossiers[:10]})
    tp_stats = summarize_top_k(tp_top10_ids, outcomes_map, test_rows)
    tp_stats["distinct_categories"] = len({it["category"] for it in sel_aud[:10]})

    # Also read previous Hybrid V2 Agent stats from agent_data.js if available for 4-way comparison
    prev_v2_agent = None
    ag_js = PROTO_DIR / "agent_data.js"
    if ag_js.exists():
        raw_ag = ag_js.read_text(encoding="utf-8").strip()
        if raw_ag.startswith("window.AGENT_DATA ="):
            raw_ag = raw_ag[len("window.AGENT_DATA ="):].strip()
        if raw_ag.endswith(";"):
            raw_ag = raw_ag[:-1].strip()
        prev_v2_agent = json.loads(raw_ag).get("holdout_benchmark", {}).get("comparison", {}).get("hybrid_agent_top_k")

    llm_ok_cnt = sum(1 for x in judged if not x["agent_verdict"].get("llm_error") and "fallback" not in str(x["agent_verdict"].get("judge_backend")))
    payload = {
        "evaluated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "branch": "KBT-TrendPulse",
        "as_of": as_of,
        "duration_sec": round(time.time() - t0, 1),
        "llm_live_count": llm_ok_cnt,
        "shortlist_count": len(judged),
        "backend_used": judged[0]["agent_verdict"]["judge_backend"] if judged else "unknown",
        "trend_pack_updated_at": (trend_pack or {}).get("updated_at"),
        "test_pool_size": len(test_rows),
        "test_total_gross_orders": sum(int(r.get("actual_orders") or 0) for r in test_rows),
        "test_total_net_orders": sum(int(r.get("actual_net_orders") or 0) for r in test_rows),
        "test_total_net_winners": sum(int(r.get("y_net_winner") or 0) for r in test_rows),
        "funnel_stats": funnel_stats,
        "comparison": {
            "pure_v2_ml_top_10": ml_stats,
            "hybrid_v2_agent_top_10": prev_v2_agent,
            "trendpulse_agent_top_10": tp_stats,
        },
        "selected_top_10": sel_aud,
        "deferred_15": def_aud,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "trendpulse_holdout_eval.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (PROTO_DIR / "trendpulse_eval.js").write_text(
        "window.TRENDPULSE_EVAL = " + json.dumps(payload, ensure_ascii=False) + ";\n",
        encoding="utf-8",
    )

    print("\n=== KBT-TRENDPULSE 100-TEST BLIND BENCHMARK SUMMARY ===")
    print(f"Duration: {payload['duration_sec']}s | Live VLM OK: {llm_ok_cnt}/{len(judged)}")
    print(f"Pure V2 ML Top 10       : {ml_stats['gross_orders_captured']} gross / {ml_stats['net_orders_captured']} net | NW {ml_stats['net_winners']}/10 ({ml_stats['net_winner_pct']}%, Lift {ml_stats['net_winner_lift']}x) | Traps {ml_stats['return_traps']}")
    if prev_v2_agent:
        print(f"Hybrid Agent V2 Top 10  : {prev_v2_agent['gross_orders_captured']} gross / {prev_v2_agent['net_orders_captured']} net | NW {prev_v2_agent['net_winners']}/10 ({prev_v2_agent['net_winner_pct']}%, Lift {prev_v2_agent['net_winner_lift']}x) | Traps {prev_v2_agent['return_traps']}")
    print(f"KBT-TrendPulse Top 10   : {tp_stats['gross_orders_captured']} gross / {tp_stats['net_orders_captured']} net | NW {tp_stats['net_winners']}/10 ({tp_stats['net_winner_pct']}%, Lift {tp_stats['net_winner_lift']}x) | Traps {tp_stats['return_traps']} | Cats {tp_stats['distinct_categories']}")


if __name__ == "__main__":
    main()
