"""KBT Phase 2 Read-Only Hybrid Funnel + Multimodal Agent Closing-Round Pipeline.

3-Stage Hybrid Funnel Architecture:
  - Stage 1 (Quantitative Veto & Brand-Stripped Fuzzy Dedup):
      Eliminates statistical non-winner pockets (Chốt 1 Veto Gate) and collapses
      near-duplicate clones across different listing brands.
  - Stage 2 (Quantitative Multi-View Ranker — CatBoost + RuleFit + Semantic Ridge/KNN):
      Filters the clean pool down to a high-signal Top-25 Shortlist using unclipped
      pre-sale expected net-value scores (eliminating score==100.0 tie saturation).
  - Stage 3 (Multimodal Agent Closing Round — Live VLM or Structured Evidence Judge):
      Evaluates each Top-25 candidate's 360° dossier (matched IF-THEN rules, product
      formulas, KNN historical twins, 5-week category momentum, US Holiday shipping
      lead-time, size-vs-quality return decomposition, and product image in Agent/images/)
      to select a diversified Final Top-10 Portfolio requiring human approval.

Safety & Anti-Leakage Guarantees:
  - Read-only: never calls write APIs, never buys stock, never publishes listings.
  - Never exposes post-sale outcomes (`actual_orders`, `actual_label`) to the Agent;
    outcomes are joined strictly AFTER Stage 3 finishes for holdout backtest auditing.
"""
from __future__ import annotations
import argparse
import csv
import io
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

ROOT = Path(r"C:\dataproduct")
AGENT_DIR = ROOT / "Agent"
IMAGES_DIR = AGENT_DIR / "images"
OUT_DIR = AGENT_DIR / "outputs"
PROTO_DIR = ROOT / "prototype_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
IMAGES_DIR.mkdir(parents=True, exist_ok=True)

if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

from dossier_builder import build_shortlist_dossiers
from multimodal_judge import judge_shortlist, select_diverse_portfolio


def load_engine_payload(js_path: Path) -> dict[str, Any]:
    raw = js_path.read_text(encoding="utf-8").strip()
    prefix = "window.ENGINE_DATA ="
    if raw.startswith(prefix):
        raw = raw[len(prefix):].strip()
    if raw.endswith(";"):
        raw = raw[:-1].strip()
    return json.loads(raw)


def read_csv_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def evaluate_portfolio_on_holdout(
    selected_items: list[dict[str, Any]],
    shortlist_dossiers: list[dict[str, Any]],
    outcomes_by_id: dict[str, dict[str, Any]],
    all_test_rows: list[dict[str, Any]],
    final_k: int = 10,
) -> dict[str, Any]:
    """Compare Pure ML Top-K vs Hybrid Agent Final Top-K on the 100 unseen canonical Test designs."""
    tot_test = len(all_test_rows)
    tot_net_orders = sum(int(r.get("actual_net_orders") or 0) for r in all_test_rows)
    tot_gross_orders = sum(int(r.get("actual_orders") or 0) for r in all_test_rows)
    tot_nw = sum(int(r.get("y_net_winner") or 0) for r in all_test_rows)

    def summarize_ids(id_list: list[str]) -> dict[str, Any]:
        k = max(1, len(id_list))
        outs = [outcomes_by_id[i] for i in id_list if i in outcomes_by_id]
        nw = sum(o["y_net_winner"] for o in outs)
        traps = sum(o["y_return_trap"] for o in outs)
        hit3 = sum(o["y_hit3"] for o in outs)
        net_ord = sum(o["actual_net_orders"] for o in outs)
        gross_ord = sum(o["actual_orders"] for o in outs)
        base_nw_rate = tot_nw / max(1, tot_test)
        base_net_per_item = tot_net_orders / max(1, tot_test)
        return {
            "k": len(outs),
            "net_winners": nw,
            "net_winner_pct": round(nw / k * 100.0, 1),
            "net_winner_lift": round((nw / k) / max(1e-9, base_nw_rate), 2),
            "hit3_count": hit3,
            "hit3_pct": round(hit3 / k * 100.0, 1),
            "return_traps": traps,
            "net_orders_captured": net_ord,
            "net_orders_share_pct": round(net_ord / max(1, tot_net_orders) * 100.0, 1),
            "net_orders_lift": round((net_ord / k) / max(1e-9, base_net_per_item), 2),
            "gross_orders_captured": gross_ord,
        }

    ml_top_ids = [d["id"] for d in shortlist_dossiers[:final_k]]
    agent_top_ids = [item["id"] for item in selected_items[:final_k]]

    cats_ml = len({d["category"] for d in shortlist_dossiers[:final_k]})
    cats_ag = len({item["category"] for item in selected_items[:final_k]})

    ml_stats = summarize_ids(ml_top_ids)
    ml_stats["distinct_categories"] = cats_ml
    ag_stats = summarize_ids(agent_top_ids)
    ag_stats["distinct_categories"] = cats_ag

    return {
        "test_pool_size": tot_test,
        "test_total_net_winners": tot_nw,
        "test_total_net_orders": tot_net_orders,
        "test_total_gross_orders": tot_gross_orders,
        "pure_v2_ml_top_k": ml_stats,
        "hybrid_agent_top_k": ag_stats,
    }


def attach_eval_for_audit(items: list[dict[str, Any]], outcomes_by_id: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach post-sale outcomes ONLY after Agent decision-making is complete, clearly namespaced."""
    out = []
    for it in items:
        cp = json.loads(json.dumps(it))
        cp["agent_verdict"].pop("_final_rank_key", None)
        ev = outcomes_by_id.get(cp["id"])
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


def load_cached_blind_llm_verdicts() -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Map anonymized HOLD_xx / CAT_xx LLM subagent verdicts back to real product IDs."""
    prep_path = OUT_DIR / "blind_dossiers_prepared.json"
    h_path = OUT_DIR / "llm_holdout_verdicts.json"
    c_path = OUT_DIR / "llm_catalog_verdicts.json"
    if not (prep_path.exists() and h_path.exists() and c_path.exists()):
        return {}, {}
    prep = json.loads(prep_path.read_text(encoding="utf-8"))
    h_map = prep.get("holdout_map", {})
    c_map = prep.get("catalog_map", {})
    h_verdicts = {h_map[v["cand_key"]]: v for v in json.loads(h_path.read_text(encoding="utf-8")) if v.get("cand_key") in h_map}
    c_verdicts = {c_map[v["cand_key"]]: v for v in json.loads(c_path.read_text(encoding="utf-8")) if v.get("cand_key") in c_map}
    return h_verdicts, c_verdicts


def run_single_pool(
    pool_rows: list[dict[str, Any]],
    extracted_rules: list[dict[str, Any]],
    formulas: list[dict[str, Any]],
    cat_shift: list[dict[str, Any]],
    as_of: str,
    shortlist_k: int,
    final_k: int,
    backend: str,
    max_per_cat: int,
    max_per_brand: int,
    cached_llm_map: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    dossiers, eval_outcomes, funnel_stats = build_shortlist_dossiers(
        pool_rows=pool_rows,
        extracted_rules=extracted_rules,
        formulas=formulas,
        cat_shift_list=cat_shift,
        images_dir=IMAGES_DIR,
        as_of=as_of,
        shortlist_k=shortlist_k,
    )
    outcomes_map = {o["id"]: o for o in eval_outcomes}
    judged, used_backend, vlm_prompts = judge_shortlist(dossiers, backend=backend, cached_llm_map=cached_llm_map)
    selected, deferred = select_diverse_portfolio(
        judged, final_k=final_k, max_per_category=max_per_cat, max_per_brand=max_per_brand
    )
    funnel_stats["final_selected_by_agent"] = len(selected)
    funnel_stats["deferred_or_capped_by_agent"] = len(deferred)
    funnel_stats["images_attached"] = sum(1 for d in dossiers if d["multimodal_visual"]["has_image"])

    return {
        "backend_used": used_backend,
        "funnel_stats": funnel_stats,
        "dossiers_raw": dossiers,
        "outcomes_map": outcomes_map,
        "selected_audited": attach_eval_for_audit(selected, outcomes_map),
        "deferred_audited": attach_eval_for_audit(deferred, outcomes_map),
        "vlm_prompts": vlm_prompts,
    }


def write_markdown_report(path: Path, result: dict[str, Any]) -> None:
    hb = result["holdout_benchmark"]["comparison"]
    ml_k = hb["pure_v2_ml_top_k"]
    ag_k = hb["hybrid_agent_top_k"]
    fs_te = result["holdout_benchmark"]["funnel_stats"]
    fs_op = result["operational_catalog_run"]["funnel_stats"]

    lines = [
        "# KBT Hybrid Funnel + Multimodal Agent — Báo cáo Vòng Chốt Cuối",
        "",
        f"- **Run ID:** `{result['run_id']}` · **Ngày mốc (`as_of`):** `{result['request']['as_of']}`",
        f"- **Chế độ vận hành:** `read-only` (bắt buộc con người duyệt trước khi đăng listing / chi vốn)",
        f"- **Backend Agent vòng cuối:** `{result['backend_used']}` (Ảnh local đã nạp: `{fs_op['images_attached']}/{fs_op['shortlist_sent_to_agent']}` mẫu tại `Agent/images/`)",
        "",
        "## 1. Luồng Phễu Hybrid 3 Tầng",
        "",
        f"1. **Tầng 1 (Cổng Veto thống kê & Khử trùng lặp mờ khác Brand):**",
        f"   - Tập kiểm chứng 100 mẫu Test: `{fs_te['input_pool']}` → chặn Veto `{fs_te['vetoed_stage1']}` → gộp clone mờ `{fs_te['fuzzy_clones_collapsed']}` → còn `{fs_te['unique_eligible']}` mẫu sạch.",
        f"   - Toàn bộ 983 mẫu thiết kế: `{fs_op['input_pool']}` → chặn Veto `{fs_op['vetoed_stage1']}` → gộp clone mờ `{fs_op['fuzzy_clones_collapsed']}` → còn `{fs_op['unique_eligible']}` mẫu sạch.",
        f"2. **Tầng 2 (Chốt 2 Định lượng — CatBoost + RuleFit + Semantic Ridge/KNN):** lọc lấy **Top {result['request']['shortlist_k']} ứng viên** điểm kỳ vọng đơn ròng cao nhất (dùng điểm liên tục không cắt trần nên xóa bỏ hoàn toàn lỗi đồng hạng `100.0`).",
        f"3. **Tầng 3 (Multimodal Agent Vòng Chốt Cuối):** đọc hồ sơ bằng chứng 360° (luật IF–THEN khớp, công thức sản phẩm, 2 mẫu lịch sử gần nhất, xu thế ngành 5 tuần, hạn ship lịch lễ Mỹ từ `{result['request']['as_of']}`, tách rủi ro lệch size vs chất lượng, và ảnh sản phẩm) để chốt **Top {result['request']['final_k']} danh mục đa dạng hóa**.",
        "",
        f"## 2. Kiểm chứng định lượng trên 100 mẫu thiết kế Test (0% rò rỉ đáp án)",
        "",
        "| Chỉ số (trên Top 10 chốt cuối) | Thuần V2 ML Top 10 | Phễu Hybrid + Agent Top 10 |",
        "|---|---:|---:|",
        f"| **Trúng Net Winner (`Bán tốt · Hoàn ổn`)** | {ml_k['net_winners']}/{ml_k['k']} ({ml_k['net_winner_pct']}%, Lift {ml_k['net_winner_lift']}×) | **{ag_k['net_winners']}/{ag_k['k']} ({ag_k['net_winner_pct']}%, Lift {ag_k['net_winner_lift']}×)** |",
        f"| **Đạt ≥ 3 đơn tổng** | {ml_k['hit3_count']}/{ml_k['k']} ({ml_k['hit3_pct']}%) | **{ag_k['hit3_count']}/{ag_k['k']} ({ag_k['hit3_pct']}%)** |",
        f"| **Dính Bẫy hoàn cao** | {ml_k['return_traps']} mẫu | **{ag_k['return_traps']} mẫu** |",
        f"| **Đơn ròng gom được (% tổng đơn ròng Test)** | {ml_k['net_orders_captured']}/{hb['test_total_net_orders']} ({ml_k['net_orders_share_pct']}%, Lift {ml_k['net_orders_lift']}×) | **{ag_k['net_orders_captured']}/{hb['test_total_net_orders']} ({ag_k['net_orders_share_pct']}%, Lift {ag_k['net_orders_lift']}×)** |",
        f"| **Độ đa dạng danh mục trong Top 10** | {ml_k['distinct_categories']} danh mục | **{ag_k['distinct_categories']} danh mục** |",
        "",
        "## 3. Top 10 Sản phẩm Chốt Cuối trên Tập Kiểm Chứng (100 mẫu Test)",
        "",
    ]
    for it in result["holdout_benchmark"]["selected_top_k"]:
        av = it["agent_verdict"]
        au = it.get("post_hoc_audit_only", {})
        sg = f" · *Lưu ý size:* {av['size_guard_note']}" if av.get("size_guard_note") else ""
        lines.append(
            f"{it['final_portfolio_rank']}. **#{it['id']}** (`{av['decision']}` · Hybrid **{av['final_hybrid_score']}** [ML {it['quantitative_signals']['v2_cascade_score_100']} {av['agent_delta']:+.1f}] · ${it['price_usd']} · {it['category']}) — {it['name']}  \n"
            f"   - *Lý luận Agent:* {av['reasoning_vi']}{sg}  \n"
            f"   - *Đối chiếu hậu kiểm (ẩn với Agent):* **{au.get('actual_net_orders', '–')} đơn ròng / {au.get('actual_orders', '–')} đơn** · `{au.get('actual_class', '–')}`"
        )

    lines.extend([
        "",
        "## 4. Top 10 Shortlist Vận Hành Toàn Danh Mục (đã khử clone mờ & kiểm tra mùa vụ)",
        "",
    ])
    for it in result["operational_catalog_run"]["selected_top_k"]:
        av = it["agent_verdict"]
        clones = it.get("fuzzy_clones_merged", [])
        clone_txt = f" *(đã gộp {len(clones)} bản clone khác brand)*" if clones else ""
        lines.append(
            f"{it['final_portfolio_rank']}. **#{it['id']}** (`{av['decision']}` · Hybrid **{av['final_hybrid_score']}** · ${it['price_usd']} · {it['category']}){clone_txt} — {it['name']}  \n"
            f"   - *Lý luận Agent:* {av['reasoning_vi']}  \n"
            f"   - *Kiểm tra ảnh thật trước duyệt:* {it['multimodal_visual']['geekbi_reference_url']}"
        )

    lines.extend([
        "",
        "## 5. Giới hạn Kinh tế & Quy tắc An toàn",
        "",
        "- **Trạng thái kinh tế:** `partial_economics` — chưa có giá vốn (`gia_nhap` đủ 100%), phí sàn TikTok US, chi phí quảng cáo và chi phí xử lý hoàn, nên Agent chỉ khuyến nghị **Test có kiểm soát (`PRIORITY_TEST` / `TEST_WITH_SIZE_GUARD`)**, không tự động lệnh nhập kho lớn.",
        "- **Kích hoạt kiểm định ảnh trực tiếp bằng VLM:** bỏ ảnh sản phẩm vào `C:\\dataproduct\\Agent\\images\\<ma_shein>.jpg` và đặt biến môi trường `GEMINI_API_KEY` (hoặc `OPENAI_API_KEY`), sau đó chạy lại `python .\\Agent\\agent_pipeline.py --backend vlm`.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="KBT Hybrid Funnel + Multimodal Agent Closing-Round Pipeline")
    ap.add_argument("--as-of", default="2026-12-22", help="Decision date YYYY-MM-DD for US Holiday lead-time checks")
    ap.add_argument("--shortlist-k", type=int, default=25, help="Top-M candidates sent from V2 ML to Stage 3 Agent")
    ap.add_argument("--final-k", type=int, default=10, help="Final Top-K diversified portfolio chosen by Agent")
    ap.add_argument("--backend", choices=["auto", "vlm", "llm_blind_cache", "structured"], default="auto", help="Agent reasoning backend")
    ap.add_argument("--max-per-cat", type=int, default=4, help="Max items per category in final Top-K")
    ap.add_argument("--max-per-brand", type=int, default=2, help="Max items per listing brand in final Top-K")
    args = ap.parse_args()

    engine = load_engine_payload(PROTO_DIR / "engine_data.js")
    extracted_rules = read_csv_rows(PROTO_DIR / "extracted_rules.csv")
    cold_all = engine["coldstart"]
    formulas = engine["formulas"]
    cat_shift = engine.get("trends", {}).get("cat_shift", [])
    h_llm_cache, c_llm_cache = load_cached_blind_llm_verdicts()

    # 1. Holdout Test Pool Run (100 unseen canonical Test designs — rigorous zero-leakage benchmark)
    test_pool = [r for r in cold_all if bool(r.get("is_test"))]
    holdout_run = run_single_pool(
        pool_rows=test_pool,
        extracted_rules=extracted_rules,
        formulas=formulas,
        cat_shift=cat_shift,
        as_of=args.as_of,
        shortlist_k=args.shortlist_k,
        final_k=args.final_k,
        backend=args.backend,
        max_per_cat=args.max_per_cat,
        max_per_brand=args.max_per_brand,
        cached_llm_map=h_llm_cache,
    )
    holdout_comp = evaluate_portfolio_on_holdout(
        selected_items=holdout_run["selected_audited"],
        shortlist_dossiers=holdout_run["dossiers_raw"],
        outcomes_by_id=holdout_run["outcomes_map"],
        all_test_rows=test_pool,
        final_k=args.final_k,
    )

    # 2. Full Catalog Operational Run (983 canonical designs — de-cloned & seasonally gated)
    op_run = run_single_pool(
        pool_rows=cold_all,
        extracted_rules=extracted_rules,
        formulas=formulas,
        cat_shift=cat_shift,
        as_of=args.as_of,
        shortlist_k=args.shortlist_k,
        final_k=args.final_k,
        backend=args.backend,
        max_per_cat=args.max_per_cat,
        max_per_brand=args.max_per_brand,
        cached_llm_map=c_llm_cache,
    )

    run_id = "hybrid-agent-v2-" + datetime.now().strftime("%Y%m%d-%H%M%S")
    result = {
        "run_id": run_id,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "backend_used": holdout_run["backend_used"],
        "request": {
            "goal": "maximize_expected_net_orders_with_return_and_season_guards",
            "as_of": args.as_of,
            "shortlist_k": args.shortlist_k,
            "final_k": args.final_k,
            "max_per_category": args.max_per_cat,
            "max_per_brand": args.max_per_brand,
            "mode": "read_only",
        },
        "economics": {
            "status": "partial_economics",
            "missing": ["product_cost_100pct", "platform_fee", "ad_spend", "return_shipping_cost", "live_stock"],
        },
        "approval": {
            "required": True,
            "images_directory": str(IMAGES_DIR),
            "blocked_actions": ["buy_stock", "publish_listing", "change_shop", "spend_ads"],
        },
        "holdout_benchmark": {
            "funnel_stats": holdout_run["funnel_stats"],
            "comparison": holdout_comp,
            "selected_top_k": holdout_run["selected_audited"],
            "deferred_from_shortlist": holdout_run["deferred_audited"],
        },
        "operational_catalog_run": {
            "funnel_stats": op_run["funnel_stats"],
            "selected_top_k": op_run["selected_audited"],
            "deferred_from_shortlist": op_run["deferred_audited"],
        },
    }

    (OUT_DIR / "decision_run.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT_DIR / "vlm_prompts_top25.json").write_text(
        json.dumps(
            {"as_of": args.as_of, "holdout_top25_prompts": holdout_run["vlm_prompts"], "catalog_top25_prompts": op_run["vlm_prompts"]},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    write_markdown_report(OUT_DIR / "decision_run.md", result)
    (PROTO_DIR / "agent_data.js").write_text(
        "window.AGENT_DATA = " + json.dumps(result, ensure_ascii=False) + ";\n",
        encoding="utf-8",
    )

    print(json.dumps({
        "run_id": run_id,
        "backend": holdout_run["backend_used"],
        "holdout_funnel": holdout_run["funnel_stats"],
        "holdout_ml_top10": holdout_comp["pure_v2_ml_top_k"],
        "holdout_hybrid_agent_top10": holdout_comp["hybrid_agent_top_k"],
        "catalog_funnel": op_run["funnel_stats"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
