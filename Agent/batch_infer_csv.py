"""Batch CSV Multimodal Inference Runner V3 for `infer_sample/infer_samples.csv`.

Executes the complete V3 2-Pass Multimodal Sandwich Pipeline on every row of the CSV:
  1. Loads product image from `image_path` (resizing cleanly for VLM + generating UI thumbnail).
  2. Pass 0 (`extract_visual_features_vlm`): VLM reads `Image + Title` to fill missing
     Closed-Schema ML attributes (`Chất liệu`, `Dáng/chi tiết`, `Độ dài`, `Tay/cổ`, `Màu`, ...)
     and synthesize `visual_search_keywords`.
  3. Stage 1 & 2 (`LiveProductInferEngine.build_live_dossier`): runs Veto Gate, CatBoost +
     RuleFit, KNN-15 Twins + Return Post-Mortem RAG (`Sổ đối chiếu`), 5-point Price Sweep,
     Category/Color Benchmarks, OOD Novelty Check, and Unit Economics ceiling.
  4. Pass 3 (`judge_single_live_dossier`): VLM executes Dialectical Bull-vs-Bear evaluation
     and produces the final decision & ranking.

Outputs:
  - `infer_sample/infer_results.csv`  (UTF-8-SIG for Excel)
  - `infer_sample/infer_results.json` (Full 360° dossiers & verdicts)
  - `infer_sample/infer_results.md`   (Detailed Vietnamese merchandising report)
  - `prototype_results/batch_sample_data.js` (Embedded directly into Dashboard Tab 7!)
"""
from __future__ import annotations
import argparse
import base64
import csv
import io
import json
import mimetypes
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(r"C:\dataproduct")
AGENT_DIR = ROOT / "Agent"
SAMPLE_DIR = ROOT / "data" / "infer_sample"
PROTO_DIR = ROOT / "prototype_results"
OUT_DIR = AGENT_DIR / "outputs"

if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

from live_infer_engine import LiveProductInferEngine
from multimodal_judge import extract_visual_features_vlm, judge_single_live_dossier


def load_image_as_data_urls(img_path_str: str, base_dir: Path) -> tuple[str | None, str | None, str | None]:
    """Return (vlm_data_url_max960px, thumb_data_url_160px, resolved_path_str)."""
    s = (img_path_str or "").strip()
    if not s:
        return None, None, None
    p = Path(s)
    if not p.is_absolute():
        cand1 = base_dir / p
        cand2 = base_dir / "images" / p.name
        p = cand1 if cand1.exists() else cand2
    if not p.exists() or not p.is_file():
        return None, None, None

    try:
        from PIL import Image
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            # 1. VLM image (max 960px)
            v_im = rgb.copy()
            v_im.thumbnail((960, 960))
            b1 = io.BytesIO()
            v_im.save(b1, format="JPEG", quality=86)
            vlm_url = "data:image/jpeg;base64," + base64.b64encode(b1.getvalue()).decode("ascii")

            # 2. Lightweight UI thumbnail (max 180px, ~8-12KB) for instant Dashboard rendering
            t_im = rgb.copy()
            t_im.thumbnail((180, 180))
            b2 = io.BytesIO()
            t_im.save(b2, format="JPEG", quality=80)
            thumb_url = "data:image/jpeg;base64," + base64.b64encode(b2.getvalue()).decode("ascii")
            return vlm_url, thumb_url, str(p)
    except Exception:
        mime, _ = mimetypes.guess_type(str(p))
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        d_url = f"data:{mime or 'image/jpeg'};base64,{b64}"
        return d_url, d_url, str(p)


def run_batch_csv(csv_path: Path, use_llm: bool = True, model_override: str | None = None) -> dict[str, Any]:
    engine = LiveProductInferEngine()
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    results: list[dict[str, Any]] = []
    for idx, r in enumerate(rows, 1):
        code = str(r.get("product_code") or f"ROW_{idx:02d}").strip()
        title = str(r.get("title") or "").strip()
        price = float(r.get("price_usd") or 0.0)
        cat = str(r.get("category") or "auto").strip() or "auto"
        as_of = str(r.get("as_of") or "2026-12-23").strip()
        notes = str(r.get("user_notes") or "").strip()
        cost_raw = str(r.get("cost_usd") or "").strip()
        cost_val = float(cost_raw) if cost_raw else None

        vlm_img_url, thumb_url, resolved_img_path = load_image_as_data_urls(r.get("image_path", ""), csv_path.parent)
        print(f"[{idx}/{len(rows)}] {code} | ${price:.2f} | img={'YES' if vlm_img_url else 'NO'} | {title[:58]}...")

        # Comparison baseline: V2 ML score BEFORE VLM Step-0 fills image features (title-only)
        dos_title_only = engine.build_live_dossier(
            title=title, price_usd=price, category_override=cat, as_of=as_of,
            product_code=code, user_notes=notes, vlm_perception=None, cost_usd=cost_val,
        )
        v2_title_only = dos_title_only["quantitative_signals"]["v2_cascade_score_100"]

        # Pass 0: VLM reads Image + Title to fill missing attributes & visual search keywords
        vlm_step0 = None
        if use_llm and vlm_img_url:
            vlm_step0 = extract_visual_features_vlm(title=title, price_usd=price, image_data_url=vlm_img_url, model_override=model_override)
            added = (vlm_step0 or {}).get("salient_attributes", [])
            print(f"   -> Pass-0 VLM extracted: color={(vlm_step0 or {}).get('primary_color')} | attrs={added}")

        # Stage 1 & 2: Full V3 ML + Post-Mortem RAG + Price Sweep with VLM-enriched features
        dossier = engine.build_live_dossier(
            title=title, price_usd=price, category_override=cat, as_of=as_of,
            image_data_url=vlm_img_url, product_code=code, user_notes=notes,
            vlm_perception=vlm_step0, cost_usd=cost_val,
        )
        dossier["v2_score_before_vlm_step0"] = v2_title_only

        # Pass 3: Dialectical Bull-vs-Bear Multimodal Closing Judge
        judged = judge_single_live_dossier(dossier, model_override=model_override, use_llm=use_llm)
        judged["v2_score_before_vlm_step0"] = v2_title_only
        judged["image_file_path"] = resolved_img_path
        judged["thumbnail_data_url"] = thumb_url
        av = judged["agent_verdict"]
        print(f"   -> Pass-3 Verdict: {av['decision']} | Hybrid={av['final_hybrid_score']} (ML_title={v2_title_only} -> ML_img={judged['quantitative_signals']['v2_cascade_score_100']}, delta={av['agent_delta']:+.1f})")
        results.append(judged)

    # Sort ranked recommendations by Final Hybrid Score descending
    ranked = sorted(results, key=lambda x: x["agent_verdict"]["final_hybrid_score"], reverse=True)
    for rk, item in enumerate(ranked, 1):
        item["batch_rank"] = rk

    payload = {
        "evaluated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source_csv": str(csv_path),
        "total_items": len(ranked),
        "items": ranked,
    }

    # 1. Save JSON & Dashboard JS
    out_json = csv_path.parent / "infer_results.json"
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    js_payload = "window.BATCH_SAMPLE_DATA = " + json.dumps(payload, ensure_ascii=False) + ";\n"
    (PROTO_DIR / "batch_sample_data.js").write_text(js_payload, encoding="utf-8")

    # 2. Save Excel-friendly CSV (`utf-8-sig`)
    out_csv = csv_path.parent / "infer_results.csv"
    csv_cols = [
        "batch_rank", "id", "name", "category", "color", "price_usd",
        "decision", "final_hybrid_score", "v2_score_title_only", "v2_score_with_image_features",
        "agent_delta", "predicted_return_risk_pct", "optimal_price_usd", "max_safe_shein_cost_usd",
        "vetoed_stage1", "attributes_from_title", "attributes_added_by_vlm_image",
        "visual_verdict", "optimal_price_note_vi", "size_guard_note", "recommended_action_vi", "reasoning_vi",
    ]
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        for it in ranked:
            q = it["quantitative_signals"]
            av = it["agent_verdict"]
            prov = it.get("attribute_provenance") or {}
            opt_p = (it.get("price_sensitivity_sweep") or {}).get("optimal_price_point") or {}
            ue = it.get("unit_economics") or {}
            w.writerow({
                "batch_rank": it["batch_rank"],
                "id": it["id"],
                "name": it["name"],
                "category": it["category"],
                "color": it.get("color"),
                "price_usd": it["price_usd"],
                "decision": av["decision"],
                "final_hybrid_score": av["final_hybrid_score"],
                "v2_score_title_only": it.get("v2_score_before_vlm_step0"),
                "v2_score_with_image_features": q["v2_cascade_score_100"],
                "agent_delta": av["agent_delta"],
                "predicted_return_risk_pct": q["predicted_return_risk_pct"],
                "optimal_price_usd": opt_p.get("price_usd"),
                "max_safe_shein_cost_usd": ue.get("max_safe_shein_cost_usd_for_5usd_profit"),
                "vetoed_stage1": bool((it.get("stage1_veto") or {}).get("vetoed")),
                "attributes_from_title": "; ".join(prov.get("from_title") or []),
                "attributes_added_by_vlm_image": "; ".join(prov.get("added_by_vlm_image") or []),
                "visual_verdict": av["visual_verdict"],
                "optimal_price_note_vi": av.get("optimal_price_note_vi") or "",
                "size_guard_note": av.get("size_guard_note") or "",
                "recommended_action_vi": av.get("recommended_action_vi") or "",
                "reasoning_vi": av.get("reasoning_vi") or "",
            })

    # 3. Save Markdown Report
    md_lines = [
        "# Báo cáo Thẩm định Batch Sản phẩm Mới (Kiến trúc V3: 2-Pass VLM + Post-Mortem RAG + Price Sweep)",
        "",
        f"- **Thời điểm chạy:** `{payload['evaluated_at']}` · **Nguồn:** `{csv_path.name}` ({len(ranked)} mẫu có ảnh thật)",
        "",
        "## Bảng Xếp hạng Tổng hợp",
        "",
        "| Hạng | Mã | Sản phẩm | Danh mục · Màu | Giá ($) | ML (Chỉ tên → Có ảnh) | **Điểm Hybrid** | **Quyết định** | Giá tối ưu ($) |",
        "|---:|---|---|---|---:|---:|---:|---|---:|",
    ]
    for it in ranked:
        q = it["quantitative_signals"]
        av = it["agent_verdict"]
        opt_p = ((it.get("price_sensitivity_sweep") or {}).get("optimal_price_point") or {}).get("price_usd", it["price_usd"])
        md_lines.append(
            f"| #{it['batch_rank']} | `{it['id']}` | {it['name']} | {it['category']} · `{it.get('color')}` | ${it['price_usd']:.2f} | "
            f"{it.get('v2_score_before_vlm_step0')} → **{q['v2_cascade_score_100']}** | **{av['final_hybrid_score']}** | `{av['decision']}` | ${opt_p:.2f} |"
        )
    md_lines.append("")
    md_lines.append("## Phân tích Chi tiết Từng Sản phẩm")
    for it in ranked:
        q = it["quantitative_signals"]
        av = it["agent_verdict"]
        prov = it.get("attribute_provenance") or {}
        md_lines.extend([
            "",
            f"### #{it['batch_rank']}. `{it['id']}` — {it['name']} (${it['price_usd']:.2f})",
            f"- **Quyết định:** `{av['decision']}` · **Điểm Hybrid:** **{av['final_hybrid_score']}/100** (ML chỉ từ tên: `{it.get('v2_score_before_vlm_step0')}` → ML sau khi VLM đọc ảnh: `{q['v2_cascade_score_100']}`, Agent Δ: `{av['agent_delta']:+.1f}`) · **Hoàn dự báo:** `{q['predicted_return_risk_pct']}%`",
            f"- **Bước 0 VLM rút từ ảnh:** Màu `{it.get('color')}` · Bổ sung: `{', '.join(prov.get('added_by_vlm_image') or ['(đủ từ tên)'])}` — *{prov.get('vlm_step0_note') or ''}*",
            f"- **Luận điểm Ủng hộ (Bull):** {' | '.join(av.get('bull_case_vi') or [])}",
            f"- **Rủi ro Phản biện (Bear):** {' | '.join(av.get('bear_case_vi') or [])}",
            f"- **Tối ưu Giá & Giá vốn:** {av.get('optimal_price_note_vi') or ''}",
            f"- **Kiểm định Ảnh (`{av['visual_verdict']}`):** {av.get('visual_notes') or ''}",
            f"- **Hành động & Bảng size:** {av.get('recommended_action_vi') or ''} {('· ⚠️ ' + av['size_guard_note']) if av.get('size_guard_note') else ''}",
            f"- **Tổng hợp:** {av.get('reasoning_vi') or ''}",
        ])
    (csv_path.parent / "infer_results.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(SAMPLE_DIR / "infer_samples.csv"))
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--model", default=None)
    args = ap.parse_args()
    run_batch_csv(Path(args.csv), use_llm=not args.no_llm, model_override=args.model)


if __name__ == "__main__":
    main()
