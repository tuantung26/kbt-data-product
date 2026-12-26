r"""
Batch Inference cho `C:\dataproduct\newdate.txt` bằng nhánh mới nhất KBT-TrendPulse v3 (A2).

Quy trình:
  1. Đọc `C:\dataproduct\newdate.txt` (TSV: STT, Tên sản phẩm, Giá gốc USD).
  2. Điền `price_usd = round(source_cost_usd * 3.0, 2)` (giá bán = giá gốc × 3).
  3. Chuẩn hóa dữ liệu có cấu trúc -> `C:\dataproduct\result\newdate_structured.csv`.
  4. Chạy full pipeline KBT-TrendPulse v3 (A2):
     - Frozen V2 ML Ensemble (CatBoost + RuleFit + Ridge + KNN + Return-Risk + 5-Fold OOF Isotonic)
     - 3-Tier Deterministic Policy Matrix (HARD_BLOCK non-apparel, giá sàn, Noel trễ hạn ship, Exact Unit Economics với source_cost_usd)
     - Forward-Looking Time Analysis (t_target = as_of + 16d) + Live Google Trends 52w (CONFLICT/PEAKING guards) + Fashion-Vault SHEIN US Velocity
     - Structured Evidence Judge + Near-Duplicate Collapse (Token Jaccard)
  5. Chọn **Top 25 mẫu tốt nhất** (loại HARD_BLOCK & bản sao trùng) -> lưu vào `C:\dataproduct\result\`:
     - `top25_best_products.csv`
     - `top25_best_products.json`
     - `top25_report.md`
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(r"C:\dataproduct")
AGENT_DIR = ROOT / "Agent"
RESULT_DIR = ROOT / "result"
INPUT_TXT = ROOT / "newdate.txt"

if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

os.environ["KBT_ENABLE_LIVE_GT"] = "1"
os.environ["KBT_ENABLE_NMF_ANCHOR"] = "0"

from dossier_builder import fuzzy_dedup_candidates
from live_infer_engine import LiveProductInferEngine, detect_category
from multimodal_judge import judge_single_live_dossier
from run_logger import track_run


def parse_price(raw: str) -> float:
    m = re.search(r"(\d+(?:\.\d+)?)", str(raw or "").replace(",", ""))
    return round(float(m.group(1)), 2) if m else 0.0


def load_newdate_rows(path: Path = INPUT_TXT) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    for line in lines[1:]:
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        stt = parts[0].strip()
        title = parts[1].strip()
        cost_usd = parse_price(parts[2])
        if not title or cost_usd <= 0:
            continue
        price_usd = round(cost_usd * 3.0, 2)
        rows.append(
            {
                "stt": int(stt) if stt.isdigit() else len(rows) + 1,
                "product_code": f"NEW_{int(stt):03d}" if stt.isdigit() else f"NEW_{len(rows) + 1:03d}",
                "title": title,
                "source_cost_usd": cost_usd,
                "price_usd": price_usd,
                "category_auto": detect_category(title),
            }
        )
    return rows


def main() -> None:
    as_of = "2026-12-26"
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    with track_run("infer_newdate_top25", params={"input": str(INPUT_TXT), "as_of": as_of, "markup": 3.0}) as run_log:
        raw_rows = load_newdate_rows()
        print(f"[NewData-Infer] Loaded {len(raw_rows)} products from {INPUT_TXT.name} (price_usd = source_cost_usd * 3)")

        eng = LiveProductInferEngine()

        structured_records: List[Dict[str, Any]] = []
        scored_items: List[Dict[str, Any]] = []
        hard_blocked_items: List[Dict[str, Any]] = []

        for r in raw_rows:
            dos = eng.build_live_dossier(
                title=r["title"],
                price_usd=r["price_usd"],
                as_of=as_of,
                product_code=r["product_code"],
                cost_usd=r["source_cost_usd"],
                enable_adaptive_search=False,
            )
            judged = judge_single_live_dossier(dos, use_llm=False)
            av = judged["agent_verdict"]
            q = judged["quantitative_signals"]
            pol = judged.get("policy_guard") or {}
            ue = judged.get("unit_economics") or {}
            sea = judged.get("seasonality_and_timing") or {}
            tp = judged.get("external_trend_pulse") or {}
            qm = tp.get("qar_metrics") or {}
            fv = tp.get("fashion_vault_match") or {}

            v2_score = float(q.get("v2_cascade_score_100") or 0.0)
            unclipped = float(q.get("unclipped_rank_score") or v2_score)
            delta = float(av.get("agent_delta") or 0.0)
            final_score = float(av.get("final_hybrid_score") or v2_score)
            tr_disc = max(0.0, float(qm.get("trend_discovery_bonus") or 0.0))
            fv_disc = max(0.0, float(qm.get("fv_discovery_bonus") or 0.0))
            decay = float(sea.get("lead_time_decay_factor") or 1.0)
            policy_tier = str(pol.get("policy_tier") or "CLEAR")
            risk_pen = 6.0 if policy_tier == "RISK_PENALTY" else 0.0

            # Ranking key combining Frozen V2 + Agent Delta + valid Discovery lift - Risk Penalty
            rank_key = round(
                final_score
                + 0.05 * unclipped
                + 0.35 * (tr_disc + fv_disc) * decay
                - risk_pen,
                3,
            )

            flat = {
                "stt": r["stt"],
                "product_code": r["product_code"],
                "title": r["title"],
                "category": judged.get("category"),
                "brand": judged.get("brand"),
                "color": judged.get("color"),
                "piece_count": judged.get("piece_count"),
                "source_cost_usd": r["source_cost_usd"],
                "price_usd": r["price_usd"],
                "price_band": judged.get("price_band"),
                "extracted_attributes": " | ".join(judged.get("extracted_attributes") or []),
                "v2_score": v2_score,
                "agent_delta": delta,
                "final_hybrid_score": final_score,
                "rank_key": rank_key,
                "predicted_return_risk_pct": float(q.get("predicted_return_risk_pct") or 0.0),
                "expected_net_profit_per_order_usd": ue.get("net_profit_per_order"),
                "breakeven_return_rate_pct": ue.get("breakeven_return_rate_pct"),
                "economics_status": ue.get("economics_status"),
                "policy_tier": policy_tier,
                "decision": av.get("decision"),
                "confidence": av.get("confidence"),
                "holiday_tag": sea.get("holiday_tag"),
                "window_status": sea.get("window_status"),
                "target_sell_start": sea.get("target_sell_start"),
                "trend_state": qm.get("trend_state"),
                "trend_discovery_bonus": tr_disc,
                "fv_discovery_bonus": fv_disc,
                "fv_matched_sold_7d": fv.get("matched_fv_sold_7d", 0),
                "hard_block_reasons": " ; ".join(pol.get("hard_block_reasons") or []),
                "risk_penalty_reasons": " ; ".join(pol.get("risk_penalty_reasons") or []),
                "reasoning_vi": av.get("reasoning_vi"),
                "recommended_action_vi": av.get("recommended_action_vi"),
                "seo_keywords": ", ".join(((av.get("keyword_strategy") or {}).get("tiktok_us_seo_keywords") or [])[:4]),
            }
            structured_records.append(flat)

            item_bundle = {
                "id": r["product_code"],
                "name": r["title"],
                "gia_ban_tb": r["price_usd"],
                "brand": judged.get("brand") or "",
                "flat": flat,
                "dossier": judged,
            }
            if policy_tier == "HARD_BLOCK":
                hard_blocked_items.append(item_bundle)
            else:
                scored_items.append(item_bundle)

        # 1. Save full structured dataset (all 123 products with price = cost * 3)
        struct_csv = RESULT_DIR / "newdate_structured.csv"
        fieldnames = list(structured_records[0].keys())
        with struct_csv.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(structured_records)

        # 2. Sort eligible items & collapse near-duplicate clones before picking Top 25
        scored_items.sort(key=lambda x: (-x["flat"]["rank_key"], -x["flat"]["v2_score"]))
        deduped = fuzzy_dedup_candidates(scored_items, sim_threshold=0.78)
        clones_collapsed = len(scored_items) - len(deduped)

        top25 = deduped[:25]
        top25_rows = []
        top25_json = []
        for rank_i, item in enumerate(top25, start=1):
            row_f = dict(item["flat"])
            row_f["top25_rank"] = rank_i
            top25_rows.append(row_f)
            dos_cp = dict(item["dossier"])
            dos_cp["top25_rank"] = rank_i
            top25_json.append(dos_cp)

        # 3. Save Top 25 CSV
        top25_csv = RESULT_DIR / "top25_best_products.csv"
        top25_fields = ["top25_rank"] + fieldnames
        with top25_csv.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=top25_fields)
            w.writeheader()
            w.writerows(top25_rows)

        # 4. Save Top 25 JSON (full 360° dossiers)
        top25_json_path = RESULT_DIR / "top25_best_products.json"
        top25_json_path.write_text(
            json.dumps(
                {
                    "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "branch": "KBT-TrendPulse v3 (A2)",
                    "as_of": as_of,
                    "pricing_rule": "price_usd = source_cost_usd * 3",
                    "total_input": len(raw_rows),
                    "hard_blocked_tier1": len(hard_blocked_items),
                    "clones_collapsed": clones_collapsed,
                    "eligible_unique": len(deduped),
                    "top_k": len(top25_json),
                    "top25": top25_json,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        # 5. Save readable Markdown summary report
        md_lines = [
            "# Kết Quả Infer `newdate.txt` — Top 25 Mẫu Tốt Nhất (KBT-TrendPulse v3 · A2)",
            "",
            f"- **Ngày chạy (`as_of`):** `{as_of}` · **Cửa sổ bán mục tiêu (`t+16d`):** `{top25_rows[0]['target_sell_start'] if top25_rows else ''}`",
            "- **Quy tắc giá:** `Giá bán (price_usd) = Giá gốc (source_cost_usd) × 3`",
            f"- **Phễu lọc:** `{len(raw_rows)}` mẫu đầu vào → chặn cứng Tier 1 **`{len(hard_blocked_items)}`** mẫu (`HARD_BLOCK`: trễ hạn Noel, phụ kiện non-apparel, dưới sàn giá `$12/$15`, âm biên) → gộp **`{clones_collapsed}`** bản sao trùng → còn **`{len(deduped)}`** mẫu hợp lệ → chốt **Top 25**.",
            "",
            "## Bảng Top 25 Sản Phẩm Đề Xuất",
            "",
            "| Hạng | STT | Mã | Danh mục | Giá gốc | Giá bán (×3) | Lãi ròng/đơn | Điểm V2 | Hybrid | Hoàn dự báo | Trend / Policy | Quyết định | Tên sản phẩm |",
            "|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---|---|---|",
        ]
        for r in top25_rows:
            profit_s = f"${r['expected_net_profit_per_order_usd']:.2f}" if r["expected_net_profit_per_order_usd"] is not None else "—"
            tr_tag = r["trend_state"] or "—"
            if r["fv_discovery_bonus"] > 0:
                tr_tag += f" +FV({r['fv_matched_sold_7d']}/7d)"
            short_title = r["title"][:72] + ("…" if len(r["title"]) > 72 else "")
            md_lines.append(
                f"| {r['top25_rank']} | {r['stt']} | `{r['product_code']}` | {r['category']} | "
                f"${r['source_cost_usd']:.2f} | ${r['price_usd']:.2f} | **{profit_s}** | "
                f"{r['v2_score']:.1f} | **{r['final_hybrid_score']:.1f}** | {r['predicted_return_risk_pct']:.1f}% | "
                f"{tr_tag} | `{r['decision']}` | {short_title} |"
            )

        md_lines.extend(
            [
                "",
                f"## Thống Kê {len(hard_blocked_items)} Mẫu Bị Chặn Cứng Ở Tầng 1 (`HARD_BLOCK`)",
                "",
                "| STT | Giá gốc | Giá bán (×3) | Lý do chặn | Tên sản phẩm |",
                "|---:|---:|---:|---|---|",
            ]
        )
        for hb in hard_blocked_items[:20]:
            f_hb = hb["flat"]
            st_t = f_hb["title"][:65] + ("…" if len(f_hb["title"]) > 65 else "")
            md_lines.append(
                f"| {f_hb['stt']} | ${f_hb['source_cost_usd']:.2f} | ${f_hb['price_usd']:.2f} | {f_hb['hard_block_reasons']} | {st_t} |"
            )
        if len(hard_blocked_items) > 20:
            md_lines.append(f"\n*(Còn {len(hard_blocked_items) - 20} mẫu HARD_BLOCK khác — xem đầy đủ trong `newdate_structured.csv`.)*")

        (RESULT_DIR / "top25_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

        dur = round(time.time() - t0, 2)
        run_log.set_metrics(
            total_input=len(raw_rows),
            hard_blocked=len(hard_blocked_items),
            clones_collapsed=clones_collapsed,
            eligible=len(deduped),
            top25_mean_v2=round(sum(r["v2_score"] for r in top25_rows) / max(1, len(top25_rows)), 1),
            top25_mean_profit=round(
                sum(float(r["expected_net_profit_per_order_usd"] or 0.0) for r in top25_rows) / max(1, len(top25_rows)),
                2,
            ),
            duration_sec=dur,
        )
        print(
            f"\n[NewData-Infer] DONE in {dur}s | Input={len(raw_rows)} | HARD_BLOCK={len(hard_blocked_items)} | "
            f"Clones={clones_collapsed} | Eligible={len(deduped)} -> Saved Top 25 to {RESULT_DIR}"
        )


if __name__ == "__main__":
    main()
