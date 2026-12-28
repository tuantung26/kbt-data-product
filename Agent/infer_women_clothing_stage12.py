"""Tầng 1–2 Inference riêng cho nhóm Women Clothing (2.396 SKUs trong data_infer.csv).

Xuất:
  - result/women_clothing_shortlist100.json (Top 100 ứng viên đa danh mục cho Hội đồng 3 Agent)
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

ROOT = Path(r"C:\dataproduct")
AGENT_DIR = ROOT / "Agent"
RESULT_DIR = ROOT / "result"
INPUT_CSV = ROOT / "data" / "camoucat_crawl" / "data_infer.csv"

if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

os.environ["KBT_ENABLE_LIVE_GT"] = "1"
os.environ["KBT_ENABLE_NMF_ANCHOR"] = "0"

from dossier_builder import fuzzy_dedup_candidates
from infer_data_infer_top50 import _to_float, _to_int, fast_batch_prescore
from live_infer_engine import LiveProductInferEngine, brand_of, detect_category
from multimodal_judge import judge_single_live_dossier


def main() -> None:
    t0 = time.time()
    as_of = datetime.now().strftime("%Y-%m-%d")
    df_all = pd.read_csv(INPUT_CSV, dtype=str)
    df = df_all[df_all["group"] == "women_clothing_recommend"].copy().reset_index(drop=True)
    print(f"[WC-Stage12] Loaded {len(df)} Women Clothing SKUs (group=women_clothing_recommend)", flush=True)

    eng = LiveProductInferEngine()
    scored_df = fast_batch_prescore(df, eng)
    scored_df["_dm"] = scored_df["title"].fillna("").map(detect_category)

    # Deduplicate near-identical listings
    cands = []
    for idx, r in scored_df.sort_values(
        by=["_raw_score", "_rating_num", "_rev_num"], ascending=[False, False, False]
    ).iterrows():
        cands.append({
            "id": str(r["goods_id"]),
            "name": str(r["title"]),
            "gia_ban_tb": float(r["_price_num"]),
            "brand": brand_of(str(r["title"])),
            "dm": str(r["_dm"]),
            "row_idx": idx,
        })
    deduped = fuzzy_dedup_candidates(cands, sim_threshold=0.78)
    clones_collapsed = len(cands) - len(deduped)
    print(f"[WC-Stage12] Prescore + dedup done in {time.time()-t0:.1f}s | clones={clones_collapsed} | unique={len(deduped)}", flush=True)

    # Evaluate top 220 unique Women Clothing candidates through Stage 2 Dossier + Policy
    shortlist_pool = deduped[:220]
    eligible_scored: List[Dict[str, Any]] = []
    hard_blocked = 0

    for c in shortlist_pool:
        r = scored_df.loc[c["row_idx"]]
        gid = str(r["goods_id"])
        title = str(r["title"])
        price_f = float(r["_price_num"])
        rt = _to_float(r.get("rating"))
        rv = _to_int(r.get("review_count"))

        dos = eng.build_live_dossier(
            title=title,
            price_usd=price_f,
            as_of=as_of,
            product_code=gid,
            shein_rating=rt,
            shein_reviews=rv,
            enable_adaptive_search=False,
        )
        judged = judge_single_live_dossier(dos, use_llm=False)
        pol = judged.get("policy_guard") or {}
        if pol.get("policy_tier") == "HARD_BLOCK":
            hard_blocked += 1
            continue

        av = judged["agent_verdict"]
        q = judged["quantitative_signals"]
        ue = judged.get("unit_economics") or {}
        sea = judged.get("seasonality_and_timing") or {}
        tp = judged.get("external_trend_pulse") or {}
        qm = tp.get("qar_metrics") or {}

        v2_s = float(q.get("v2_cascade_score_100") or 0.0)
        unclipped = float(q.get("unclipped_rank_score") or v2_s)
        final_s = float(av.get("final_hybrid_score") or v2_s)
        tr_disc = max(0.0, float(qm.get("trend_discovery_bonus") or 0.0))
        fv_disc = max(0.0, float(qm.get("fv_discovery_bonus") or 0.0))
        decay = float(sea.get("lead_time_decay_factor") or 1.0)
        risk_pen = 6.0 if pol.get("policy_tier") == "RISK_PENALTY" else 0.0
        rat_tie = 0.8 if (rt is not None and rv is not None and rt >= 4.6 and rv >= 50) else 0.0

        rank_key = round(final_s + 0.05 * unclipped + 0.35 * (tr_disc + fv_disc) * decay + rat_tie - risk_pen, 3)

        eligible_scored.append({
            "rank_key": rank_key,
            "goods_id": gid,
            "title": title,
            "category": judged.get("category") or "Khác",
            "shein_category": str(r.get("category") or ""),
            "brand": judged.get("brand") or "",
            "price_usd": price_f,
            "original_price_usd": _to_float(r.get("original_price")),
            "shein_rating": rt,
            "shein_reviews": rv,
            "v2_score": v2_s,
            "final_hybrid_score": final_s,
            "predicted_return_risk_pct": float(q.get("predicted_return_risk_pct") or 0.0),
            "max_safe_cost_usd": ue.get("max_safe_shein_cost_usd_for_5usd_profit"),
            "policy_tier": pol.get("policy_tier"),
            "decision": av.get("decision"),
            "confidence": av.get("confidence"),
            "trend_state": qm.get("trend_state"),
            "trend_discovery_bonus": tr_disc,
            "fv_discovery_bonus": fv_disc,
            "reasoning_vi": av.get("reasoning_vi"),
            "main_image": str(r.get("main_image") or "").strip(),
            "url": str(r.get("url") or "").strip(),
        })

    eligible_scored.sort(key=lambda x: (-x["rank_key"], -x["v2_score"]))
    shortlist_100 = eligible_scored[:100]
    for idx_s, it in enumerate(shortlist_100, start=1):
        it["stage12_rank"] = idx_s

    out_path = RESULT_DIR / "women_clothing_shortlist100.json"
    out_path.write_text(
        json.dumps(
            {
                "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "as_of": as_of,
                "source_group": "women_clothing_recommend",
                "total_input": int(len(df)),
                "clones_collapsed": int(clones_collapsed),
                "shortlist_evaluated": int(len(shortlist_pool)),
                "hard_blocked_tier1": int(hard_blocked),
                "candidates": shortlist_100,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    cats = {}
    for x in shortlist_100:
        cats[x["category"]] = cats.get(x["category"], 0) + 1
    print(f"[WC-Stage12] DONE in {time.time()-t0:.1f}s | Eligible={len(eligible_scored)} | HARD_BLOCK={hard_blocked} | Shortlist100 cats={cats}", flush=True)


if __name__ == "__main__":
    main()
