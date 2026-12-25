"""KBT Local Web & Live Product Inference Server V3 (Port 8765).

Serves both dashboards (`dashboard/index.html` and `prototype_results/index.html`)
AND exposes V3 real-time + batch CSV evaluation APIs:
  - GET  /api/health       : Model bundle status + active LLM/VLM config from `.env` + 50 attribute catalog.
  - POST /api/infer        : Full V3 2-Pass Multimodal Sandwich (Pass-0 VLM Image Feature Extraction ->
                             Stage 1 Veto + Stage 2 CatBoost/RuleFit/KNN + Return Post-Mortem RAG +
                             5-Point Price Sweep + Benchmarks + Unit Economics -> Pass-3 Bull/Bear Judge).
  - GET  /api/batch_results: Latest evaluated batch results from `infer_sample/infer_results.json`.
  - POST /api/batch_csv    : Re-runs V3 batch inference on `infer_sample/infer_samples.csv` on demand.
  - GET  /api/history      : Recent single-item live evaluations.
"""
from __future__ import annotations
import argparse
import functools
import io
import json
import sys
import traceback
from datetime import datetime
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(r"C:\dataproduct")
AGENT_DIR = ROOT / "Agent"
OUT_DIR = AGENT_DIR / "outputs"
SAMPLE_DIR = ROOT / "data" / "infer_sample"
HISTORY_PATH = OUT_DIR / "live_infer_history.jsonl"

if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

from batch_infer_csv import run_batch_csv
from live_infer_engine import CATEGORY, MULTI, LiveProductInferEngine
from multimodal_judge import (
    extract_visual_features_vlm,
    judge_single_live_dossier,
    load_dotenv_vars,
    normalize_chat_endpoint,
    resolve_model_id,
)
from run_logger import read_run_history, track_run
from trend_updater import load_trend_pack, update_trend_packs

ENGINE: LiveProductInferEngine | None = None


def build_health_status() -> dict[str, Any]:
    env = load_dotenv_vars()
    fpt_key = env.get("FPT_API_KEY")
    fpt_url = env.get("FPT_BASE_URL")
    fpt_model = env.get("FPT_MODEL") or "DeepSeek-V4.1-Flash"
    openai_key = env.get("OPENAI_API_KEY")
    gemini_key = env.get("GEMINI_API_KEY") or env.get("GOOGLE_API_KEY")

    provider = "offline_structured_only"
    resolved_model = "structured_evidence_agent"
    models_list: list[dict[str, Any]] = []
    has_key = False

    if fpt_key:
        has_key = True
        provider = "fpt_ai_vlm"
        endpoint = normalize_chat_endpoint(fpt_url or "https://token-api.fpt.ai/v1/chat/completions")
        resolved_model, models_list = resolve_model_id(fpt_model, endpoint, fpt_key)
    elif openai_key:
        has_key = True
        provider = "openai_vlm"
        endpoint = normalize_chat_endpoint(env.get("OPENAI_BASE_URL") or "https://api.openai.com/v1")
        resolved_model, models_list = resolve_model_id(env.get("KBT_VLM_MODEL") or "gpt-4o-mini", endpoint, openai_key)
    elif gemini_key:
        has_key = True
        provider = "gemini_vlm"
        resolved_model = env.get("KBT_VLM_MODEL") or "gemini-2.5-flash"

    tp_pack = load_trend_pack()
    tp_meta = None
    if tp_pack:
        tw = tp_pack.get("target_wear_window") or {}
        src = tp_pack.get("sources_summary") or {}
        kw_sigs = tp_pack.get("keyword_signals") or []
        gt_live = sum(1 for k in kw_sigs if str(k.get("data_origin") or "") != "us_retail_seasonal_prior_52w")
        themes = tw.get("active_themes") or []
        tp_meta = {
            "updated_at": tp_pack.get("updated_at"),
            "as_of": tp_pack.get("as_of"),
            "window_label": f"{tw.get('target_wear_start', '')} → {tw.get('target_wear_end', '')} ({tw.get('window_code', '')})",
            "theme": ", ".join(themes[:2]) if themes else "",
            "gt_live_count": gt_live,
            "gt_total": len(kw_sigs),
            "gt_backend": src.get("google_trends"),
            "reddit_posts": int(src.get("reddit_discussions_fetched") or 0),
            "kb_docs": len(src.get("knowledge_base_files") or []),
            "compiler_backend": src.get("compiler_backend"),
        }

    return {
        "ok": True,
        "version": "v3_trendpulse_multimodal_rag",
        "engine_ready": ENGINE is not None,
        "catalog_designs": len(ENGINE.bundle.get("hist_records", [])) if ENGINE else 0,
        "has_api_key": has_key,
        "provider": provider,
        "base_url": fpt_url or env.get("OPENAI_BASE_URL") or ("google_genai" if gemini_key else None),
        "configured_model": fpt_model if fpt_key else resolved_model,
        "resolved_model": resolved_model,
        "available_models": models_list,
        "categories": [c[0] for c in CATEGORY] + ["Khác"],
        "attribute_groups": {grp: list(d.keys()) for grp, d in MULTI.items()},
        "trend_pack_summary": tp_meta,
    }


def read_recent_history(limit: int = 20) -> list[dict[str, Any]]:
    if not HISTORY_PATH.exists():
        return []
    rows = []
    for line in HISTORY_PATH.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s:
            try:
                rows.append(json.loads(s))
            except Exception:
                pass
    return list(reversed(rows[-limit:]))


def append_history_entry(result: dict[str, Any]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    av = result.get("agent_verdict", {})
    q = result.get("quantitative_signals", {})
    prov = result.get("attribute_provenance") or {}
    opt_p = ((result.get("price_sensitivity_sweep") or {}).get("optimal_price_point") or {}).get("price_usd")
    compact = {
        "evaluated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "id": result.get("id"),
        "name": result.get("name"),
        "category": result.get("category"),
        "brand": result.get("brand"),
        "color": result.get("color"),
        "price_usd": result.get("price_usd"),
        "optimal_price_usd": opt_p,
        "vetoed": bool((result.get("stage1_veto") or {}).get("vetoed")),
        "v2_score_title_only": result.get("v2_score_before_vlm_step0"),
        "v2_score": q.get("v2_cascade_score_100"),
        "pred_ret_pct": q.get("predicted_return_risk_pct"),
        "equiv_rank": q.get("equivalent_catalog_rank"),
        "final_hybrid_score": av.get("final_hybrid_score"),
        "agent_delta": av.get("agent_delta"),
        "decision": av.get("decision"),
        "visual_verdict": av.get("visual_verdict"),
        "vlm_added_attrs": prov.get("added_by_vlm_image") or [],
        "judge_backend": av.get("judge_backend"),
        "reasoning_vi": av.get("reasoning_vi"),
    }
    with HISTORY_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(compact, ensure_ascii=False) + "\n")


class KBTRequestHandler(SimpleHTTPRequestHandler):
    def end_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Cache-Control", "no-store, must-revalidate")
        super().end_headers()

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.end_headers()

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/api/health":
            self._send_json(200, build_health_status())
            return
        if path == "/api/history":
            self._send_json(200, {"ok": True, "items": read_recent_history(25)})
            return
        if path == "/api/batch_results":
            res_p = SAMPLE_DIR / "infer_results.json"
            if res_p.exists():
                self._send_json(200, {"ok": True, "batch": json.loads(res_p.read_text(encoding="utf-8"))})
            else:
                self._send_json(200, {"ok": True, "batch": None})
            return
        if path == "/api/trend_pack":
            self._send_json(200, {"ok": True, "trend_pack": load_trend_pack()})
            return
        if path == "/api/logs":
            self._send_json(200, {"ok": True, "runs": read_run_history(limit=30)})
            return
        super().do_GET()

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/api/update_trends":
            try:
                length = int(self.headers.get("Content-Length") or 0)
                req_data = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
                as_of = str(req_data.get("as_of") or datetime.now().strftime("%Y-%m-%d")).strip()
                skip_live_gt = bool(req_data.get("skip_live_gt", False))
                use_llm_comp = bool(req_data.get("use_llm_compiler", True))
                pack = update_trend_packs(
                    as_of=as_of,
                    skip_live_gt=skip_live_gt,
                    use_llm_compiler=use_llm_comp,
                )
                self._send_json(200, {"ok": True, "trend_pack": pack, "health": build_health_status()})
            except Exception as exc:
                traceback.print_exc()
                self._send_json(500, {"ok": False, "error": f"Lỗi cập nhật TrendPulse: {exc}"})
            return

        if path == "/api/batch_csv":
            try:
                length = int(self.headers.get("Content-Length") or 0)
                req_data = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
                csv_p = Path(req_data.get("csv_path") or (SAMPLE_DIR / "infer_samples.csv"))
                if not csv_p.exists():
                    self._send_json(404, {"ok": False, "error": f"Không tìm thấy file CSV: {csv_p}"})
                    return
                use_llm = bool(req_data.get("use_llm", True))
                model_ov = str(req_data.get("model") or "").strip() or None
                batch_payload = run_batch_csv(csv_p, use_llm=use_llm, model_override=model_ov)
                self._send_json(200, {"ok": True, "batch": batch_payload})
            except Exception as exc:
                traceback.print_exc()
                self._send_json(500, {"ok": False, "error": f"Lỗi chạy batch CSV: {exc}"})
            return

        if path != "/api/infer":
            self._send_json(404, {"ok": False, "error": f"Unknown endpoint: {path}"})
            return

        if ENGINE is None:
            self._send_json(503, {"ok": False, "error": "LiveInferEngine chưa khởi tạo xong."})
            return

        try:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length).decode("utf-8")
            req_data = json.loads(raw) if raw else {}
        except Exception as exc:
            self._send_json(400, {"ok": False, "error": f"JSON đầu vào không hợp lệ: {exc}"})
            return

        title = str(req_data.get("title") or "").strip()
        if len(title) < 3:
            self._send_json(400, {"ok": False, "error": "Vui lòng nhập Tên sản phẩm (tối thiểu 3 ký tự)."})
            return

        try:
            price = float(req_data.get("price_usd"))
            if price <= 0 or price > 2000:
                raise ValueError()
        except Exception:
            self._send_json(400, {"ok": False, "error": "Vui lòng nhập Giá bán dự kiến (USD) hợp lệ (> $0)."})
            return

        try:
            use_llm = bool(req_data.get("use_llm", True))
            use_vlm_step0 = bool(req_data.get("use_vlm_step0", True)) and use_llm
            model_override = str(req_data.get("model") or "").strip() or None
            img_url = req_data.get("image_data_url")
            cost_raw = req_data.get("cost_usd")
            cost_val = float(cost_raw) if (cost_raw not in (None, "", 0, "0")) else None
            rating_raw = req_data.get("shein_rating")
            rating_val = float(rating_raw) if (rating_raw not in (None, "")) else None
            rev_raw = req_data.get("shein_reviews")
            rev_val = int(float(rev_raw)) if (rev_raw not in (None, "")) else None
            manual_attrs = req_data.get("manual_attributes") or []
            target_sell_date = str(req_data.get("target_sell_date") or "").strip() or None

            # Baseline title-only V2 score for transparent before/after comparison
            dos_base = ENGINE.build_live_dossier(
                title=title, price_usd=price, category_override=req_data.get("category"),
                brand_override=req_data.get("brand"), as_of=str(req_data.get("as_of") or "2026-12-23"),
                target_sell_date=target_sell_date,
                product_code=req_data.get("product_code"), user_notes=req_data.get("user_notes"),
                cost_usd=cost_val, shein_rating=rating_val, shein_reviews=rev_val,
            )
            v2_before = dos_base["quantitative_signals"]["v2_cascade_score_100"]

            # Pass 0: VLM reads Image + Title to fill missing attributes & visual search keywords
            vlm_step0 = None
            if use_vlm_step0 and img_url:
                vlm_step0 = extract_visual_features_vlm(
                    title=title, price_usd=price, image_data_url=img_url, model_override=model_override
                )

            with track_run(
                "api_infer",
                params={"title": title[:80], "price_usd": price, "category": req_data.get("category"), "as_of": str(req_data.get("as_of") or "2026-12-25"), "target_sell_date": target_sell_date, "use_llm": use_llm, "has_image": bool(img_url)},
            ) as run_log:
                dossier = ENGINE.build_live_dossier(
                    title=title, price_usd=price, category_override=req_data.get("category"),
                    brand_override=req_data.get("brand"), as_of=str(req_data.get("as_of") or "2026-12-25"),
                    target_sell_date=target_sell_date,
                    image_data_url=img_url, product_code=req_data.get("product_code"),
                    user_notes=req_data.get("user_notes"), vlm_perception=vlm_step0,
                    manual_attributes=manual_attrs, cost_usd=cost_val,
                    shein_rating=rating_val, shein_reviews=rev_val,
                    enable_adaptive_search=bool(req_data.get("enable_adaptive_search", True)),
                )
                result = judge_single_live_dossier(dossier, model_override=model_override, use_llm=use_llm)
                result["v2_score_before_vlm_step0"] = v2_before
                av = result.get("agent_verdict") or {}
                run_log.set_metrics(
                    decision=av.get("decision"),
                    final_hybrid_score=av.get("final_hybrid_score"),
                    v2_score=result.get("quantitative_signals", {}).get("v2_cascade_score_100"),
                    policy_tier=(result.get("policy_guard") or {}).get("policy_tier"),
                    backend=av.get("judge_backend"),
                )
                append_history_entry(result)
                self._send_json(200, {"ok": True, "result": result, "history": read_recent_history(15), "run_id": run_log.run_id})
        except Exception as exc:
            traceback.print_exc()
            self._send_json(500, {"ok": False, "error": f"Lỗi khi chấm điểm sản phẩm: {exc}"})


def main() -> None:
    global ENGINE
    ap = argparse.ArgumentParser(description="KBT Dashboard & V3 Live Product Inference Server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()

    ENGINE = LiveProductInferEngine()
    health = build_health_status()
    print(f"[Server V3] LLM Provider: {health['provider']} | Configured: {health['configured_model']} -> Resolved: {health['resolved_model']}")
    print(f"[Server V3] Dashboard 1 : http://{args.host}:{args.port}/dashboard/index.html")
    print(f"[Server V3] Dashboard 2 : http://{args.host}:{args.port}/prototype_results/index.html")
    print(f"[Server V3] Live API    : http://{args.host}:{args.port}/api/infer & /api/batch_csv")

    handler = functools.partial(KBTRequestHandler, directory=str(ROOT))
    httpd = ThreadingHTTPServer((args.host, args.port), handler)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[Server] Đã dừng server.")


if __name__ == "__main__":
    main()
