"""Export all available read-only datasets from KBT MCP servers (`kbt-danh-gia-shop` & `kbt-du-doan`).

Sprint 3B fixes over v1:
  - Reads MCP config path from `KBT_MCP_CONFIG_PATH` env var (defaults to `~/.gemini/config/mcp_config.json`, no hardcoded user path).
  - Stitches `diem_shop` across grades A, B, C, D into `shop_diem_shop_stitched.json` so all 174+ shops are captured without server top=100 truncation.
  - Saves clean JSON snapshots into `C:\dataproduct\data\kbt_mcp_export\`.
"""
from __future__ import annotations
import json
import os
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
if str(ROOT / "Agent") not in sys.path:
    sys.path.insert(0, str(ROOT / "Agent"))
from run_logger import track_run
MCP_CFG = Path(os.environ.get("KBT_MCP_CONFIG_PATH") or (Path.home() / ".gemini" / "config" / "mcp_config.json"))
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
                "clientInfo": {"name": "kbt-mcp-exporter-v2", "version": "2.0.0"},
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
    with track_run("export_kbt_mcp", params={"mcp_cfg": str(MCP_CFG)}) as run_log:
        _run_export_main(run_log)


def _run_export_main(run_log: Any) -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not MCP_CFG.exists():
        raise FileNotFoundError(f"MCP config not found at {MCP_CFG} (set KBT_MCP_CONFIG_PATH to override).")
    cfg = json.loads(MCP_CFG.read_text(encoding="utf-8"))["mcpServers"]
    manifest: dict[str, Any] = {
        "exported_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "mcp_cfg_path": str(MCP_CFG),
        "files": [],
    }

    # ---------------- 1. kbt-danh-gia-shop ----------------
    shop_cfg = cfg["kbt-danh-gia-shop"]
    shop = MCPHttpClient("kbt-danh-gia-shop", shop_cfg["url"], shop_cfg.get("headers", {}))
    stitched_shops: dict[str, dict[str, Any]] = {}
    shop_meta: dict[str, Any] = {}

    shop_calls: list[tuple[str, str, dict[str, Any]]] = [
        ("shop_toi_la_ai.json", "toi_la_ai", {}),
        ("shop_bao_cao_hang_ngay.json", "bao_cao_hang_ngay", {"kem_kiem_chung": True}),
        ("shop_diem_shop_hang_A.json", "diem_shop", {"hang": "A", "top": 200}),
        ("shop_diem_shop_hang_B.json", "diem_shop", {"hang": "B", "top": 200}),
        ("shop_diem_shop_hang_C.json", "diem_shop", {"hang": "C", "top": 200}),
        ("shop_diem_shop_hang_D.json", "diem_shop", {"hang": "D", "top": 200}),
        ("shop_tra_ma_all.json", "tra_ma", {"top": 500}),
        ("shop_ly_do_hoan.json", "ly_do_hoan", {}),
        ("shop_canh_bao_som.json", "canh_bao_som", {"chi_dang_ban": False, "top": 500}),
        ("shop_giao_tre.json", "giao_tre", {"top": 500}),
        ("shop_thay_the.json", "shop_thay_the", {"top": 500}),
    ]
    for fname, tname, args in shop_calls:
        try:
            data = shop.call_tool(tname, args)
            sz = save_json(OUT_DIR / fname, data)
            manifest["files"].append({"server": "kbt-danh-gia-shop", "file": fname, "tool": tname, "bytes": sz})
            if fname.startswith("shop_diem_shop_hang_") and isinstance(data, dict):
                shop_meta = {k: data.get(k) for k in ("bao_cao_ngay", "cap_nhat_luc", "so_don_tikcrm", "don_tikcrm_den") if k in data}
                for s_row in (data.get("shop") or data.get("danh_sach") or data.get("ket_qua") or []):
                    mid = str(s_row.get("mall_id") or "").strip()
                    if mid:
                        stitched_shops[mid] = s_row
            print(f"[shop] {fname}: {sz:,} bytes")
        except Exception as exc:
            print(f"[shop] {fname} ERROR: {exc}")

    stitched_payload = {
        **shop_meta,
        "total_stitched_shops": len(stitched_shops),
        "shop": list(stitched_shops.values()),
    }
    sz_st = save_json(OUT_DIR / "shop_diem_shop_stitched.json", stitched_payload)
    manifest["files"].append({"server": "kbt-danh-gia-shop", "file": "shop_diem_shop_stitched.json", "tool": "diem_shop_stitched", "bytes": sz_st})
    print(f"[shop] shop_diem_shop_stitched.json ({len(stitched_shops)} shops stitched): {sz_st:,} bytes")

    # ---------------- 2. kbt-du-doan ----------------
    tr_cfg = cfg["kbt-du-doan"]
    tr = MCPHttpClient("kbt-du-doan", tr_cfg["url"], tr_cfg.get("headers", {}))
    for fname, tname, args in [
        ("trend_toi_la_ai.json", "toi_la_ai", {}),
        ("trend_du_bao_theo_dip_overview.json", "du_bao_theo_dip", {"top": 100}),
        ("trend_san_pham_nen_nhap_all.json", "san_pham_nen_nhap", {"top": 200, "chi_con_hang": False}),
        ("trend_goi_y_kbt_all.json", "goi_y_kbt", {"top": 200}),
    ]:
        try:
            data = tr.call_tool(tname, args)
            sz = save_json(OUT_DIR / fname, data)
            manifest["files"].append({"server": "kbt-du-doan", "file": fname, "tool": tname, "bytes": sz})
            print(f"[trend] {fname}: {sz:,} bytes")
        except Exception as exc:
            print(f"[trend] {fname} ERROR: {exc}")

    manifest["duration_sec"] = round(time.time() - t0, 2)
    manifest["total_files"] = len(manifest["files"])
    manifest["stitched_shops_count"] = len(stitched_shops)
    save_json(OUT_DIR / "_manifest.json", manifest)
    run_log.set_metrics(total_files=manifest["total_files"], stitched_shops=len(stitched_shops), out_dir=str(OUT_DIR))
    print(f"\nDONE! Exported {manifest['total_files']} files ({len(stitched_shops)} stitched shops) in {manifest['duration_sec']}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
