"""Export all available read-only datasets from KBT MCP servers (`kbt-danh-gia-shop` & `kbt-du-doan`).

Saves clean JSON files into `C:\dataproduct\data\kbt_mcp_export\`.
"""
from __future__ import annotations
import json
import ssl
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

import certifi

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(r"C:\dataproduct")
MCP_CFG = Path(r"C:\Users\Admin\.gemini\config\mcp_config.json")
OUT_DIR = ROOT / "data" / "kbt_mcp_export"
REGISTRY_PATH = ROOT / "Agent" / "trend_keyword_registry.json"


class MCPHttpClient:
    def __init__(self, name: str, url: str, headers: dict[str, str]) -> None:
        self.name = name
        self.url = url
        self.ctx = ssl.create_default_context(cafile=certifi.where())
        self.headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "User-Agent": "Mozilla/5.0",
            **headers,
        }
        self._id = 0
        self._init()

    def _next_id(self) -> int:
        self._id += 1
        return self._id

    def _init(self) -> None:
        body = json.dumps({
            "jsonrpc": "2.0",
            "id": self._next_id(),
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "kbt-mcp-exporter", "version": "1.0.0"},
            },
        }).encode("utf-8")
        req = urllib.request.Request(self.url, data=body, headers=self.headers, method="POST")
        with urllib.request.urlopen(req, context=self.ctx, timeout=30) as resp:
            sid = resp.headers.get("Mcp-Session-Id") or resp.headers.get("mcp-session-id")
            _ = resp.read()
        if sid:
            self.headers["Mcp-Session-Id"] = sid

    def call_tool(self, tool_name: str, arguments: dict[str, Any] | None = None) -> Any:
        body = json.dumps({
            "jsonrpc": "2.0",
            "id": self._next_id(),
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": arguments or {}},
        }).encode("utf-8")
        req = urllib.request.Request(self.url, data=body, headers=self.headers, method="POST")
        with urllib.request.urlopen(req, context=self.ctx, timeout=90) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        if "error" in payload:
            return {"_rpc_error": payload["error"]}
        res = payload.get("result") or {}
        content = res.get("content") or []
        if len(content) == 1 and content[0].get("type") == "text":
            txt = content[0].get("text", "")
            try:
                return json.loads(txt)
            except Exception:
                return {"text": txt}
        return res


def save_json(path: Path, data: Any) -> int:
    raw = json.dumps(data, ensure_ascii=False, indent=2)
    path.write_text(raw, encoding="utf-8")
    return len(raw)


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(MCP_CFG.read_text(encoding="utf-8"))["mcpServers"]
    manifest: dict[str, Any] = {
        "exported_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "files": [],
    }

    # ---------------- 1. kbt-danh-gia-shop ----------------
    shop_cfg = cfg["kbt-danh-gia-shop"]
    shop = MCPHttpClient("kbt-danh-gia-shop", shop_cfg["url"], shop_cfg.get("headers", {}))
    shop_calls: list[tuple[str, str, dict[str, Any]]] = [
        ("shop_toi_la_ai.json", "toi_la_ai", {}),
        ("shop_huong_dan.json", "huong_dan", {}),
        ("shop_bao_cao_hang_ngay.json", "bao_cao_hang_ngay", {"kem_kiem_chung": True}),
        ("shop_diem_shop_all.json", "diem_shop", {"top": 500}),
        ("shop_diem_shop_hang_A.json", "diem_shop", {"hang": "A", "top": 200}),
        ("shop_diem_shop_hang_B.json", "diem_shop", {"hang": "B", "top": 200}),
        ("shop_diem_shop_hang_C.json", "diem_shop", {"hang": "C", "top": 200}),
        ("shop_diem_shop_hang_D.json", "diem_shop", {"hang": "D", "top": 200}),
        ("shop_tra_ma_all.json", "tra_ma", {"top": 500}),
        ("shop_tra_ma_hang_A.json", "tra_ma", {"hang": "A", "top": 300}),
        ("shop_tra_ma_hang_B.json", "tra_ma", {"hang": "B", "top": 300}),
        ("shop_tra_ma_hang_C.json", "tra_ma", {"hang": "C", "top": 300}),
        ("shop_tra_ma_hang_D.json", "tra_ma", {"hang": "D", "top": 300}),
        ("shop_ly_do_hoan.json", "ly_do_hoan", {}),
        ("shop_review_vs_khach.json", "review_vs_khach", {"top": 500}),
        ("shop_canh_bao_som.json", "canh_bao_som", {"chi_dang_ban": False, "top": 500}),
        ("shop_giao_tre.json", "giao_tre", {"top": 500}),
        ("shop_thay_the.json", "shop_thay_the", {"top": 500}),
    ]
    for fname, tname, args in shop_calls:
        try:
            data = shop.call_tool(tname, args)
            sz = save_json(OUT_DIR / fname, data)
            manifest["files"].append({"server": "kbt-danh-gia-shop", "file": fname, "tool": tname, "bytes": sz})
            print(f"[shop] {fname}: {sz:,} bytes")
        except Exception as exc:
            print(f"[shop] {fname} ERROR: {exc}")

    # ---------------- 2. kbt-du-doan ----------------
    tr_cfg = cfg["kbt-du-doan"]
    tr = MCPHttpClient("kbt-du-doan", tr_cfg["url"], tr_cfg.get("headers", {}))
    trend_calls: list[tuple[str, str, dict[str, Any]]] = [
        ("trend_toi_la_ai.json", "toi_la_ai", {}),
        ("trend_huong_dan.json", "huong_dan", {}),
        ("trend_du_bao_theo_dip_overview.json", "du_bao_theo_dip", {"top": 100}),
        ("trend_san_pham_nen_nhap_all.json", "san_pham_nen_nhap", {"top": 200, "chi_con_hang": False}),
        ("trend_goi_y_kbt_all.json", "goi_y_kbt", {"top": 200}),
    ]
    dip_overview = None
    for fname, tname, args in trend_calls:
        try:
            data = tr.call_tool(tname, args)
            if fname == "trend_du_bao_theo_dip_overview.json":
                dip_overview = data
            sz = save_json(OUT_DIR / fname, data)
            manifest["files"].append({"server": "kbt-du-doan", "file": fname, "tool": tname, "bytes": sz})
            print(f"[trend] {fname}: {sz:,} bytes")
        except Exception as exc:
            print(f"[trend] {fname} ERROR: {exc}")

    # Pull detailed holiday forecasts for every holiday discovered in dip_overview
    if isinstance(dip_overview, dict):
        dips = dip_overview.get("cac_dip") or dip_overview.get("danh_sach_dip") or dip_overview.get("dip") or []
        dip_details: dict[str, Any] = {}
        for d in dips:
            d_key = d.get("ma") or d.get("dip") or d.get("ten") if isinstance(d, dict) else str(d)
            if not d_key:
                continue
            try:
                dip_details[str(d_key)] = tr.call_tool("du_bao_theo_dip", {"dip": str(d_key), "top": 50})
            except Exception as exc:
                dip_details[str(d_key)] = {"error": str(exc)}
        if dip_details:
            sz = save_json(OUT_DIR / "trend_du_bao_theo_dip_details.json", dip_details)
            manifest["files"].append({"server": "kbt-du-doan", "file": "trend_du_bao_theo_dip_details.json", "tool": "du_bao_theo_dip", "bytes": sz})
            print(f"[trend] trend_du_bao_theo_dip_details.json ({len(dip_details)} holidays): {sz:,} bytes")

    # Pull `tim_san_pham` for all 26 canonical keywords in trend_keyword_registry.json
    if REGISTRY_PATH.exists():
        reg = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        kw_results: dict[str, Any] = {}
        for kdef in reg.get("keywords", []):
            kw = kdef["keyword"]
            try:
                kw_results[kw] = tr.call_tool("tim_san_pham", {"tu_khoa": kw, "top": 20})
            except Exception as exc:
                kw_results[kw] = {"error": str(exc)}
        sz = save_json(OUT_DIR / "trend_tim_san_pham_26_keywords.json", kw_results)
        manifest["files"].append({"server": "kbt-du-doan", "file": "trend_tim_san_pham_26_keywords.json", "tool": "tim_san_pham", "bytes": sz})
        print(f"[trend] trend_tim_san_pham_26_keywords.json ({len(kw_results)} keywords): {sz:,} bytes")

    manifest["duration_sec"] = round(time.time() - t0, 2)
    manifest["total_files"] = len(manifest["files"])
    manifest["total_bytes"] = sum(f["bytes"] for f in manifest["files"])
    save_json(OUT_DIR / "_manifest.json", manifest)
    print(f"\nDONE! Exported {manifest['total_files']} files ({manifest['total_bytes'] / 1024:.1f} KB) in {manifest['duration_sec']}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
