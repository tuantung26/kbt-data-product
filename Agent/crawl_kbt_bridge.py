r"""Crawl KBT historical SKU performance from apps.kbt.global Agent Bridge API.

Reads `AGENT_BRIDGE_SECRET` (or `AGENT_BRIDGE_API`) from `.env` without ever printing secrets.
Supports `--windows all` (default) or comma-separated windows such as `--windows 7,30,90`.
Saves raw JSON + normalized CSV to `C:\dataproduct\data\kbt_bridge\`.
"""
from __future__ import annotations

import argparse
import csv
import json
import ssl
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(r"C:\dataproduct")
ENV_PATH = ROOT / ".env"
OUT_DIR = ROOT / "data" / "kbt_bridge"
DEFAULT_BASE_URL = "https://apps.kbt.global/api-proxy/agent/sku-performance"


def load_env(path: Path = ENV_PATH) -> dict[str, str]:
    env: dict[str, str] = {}
    if not path.exists():
        return env
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        k = k.strip()
        v = v.strip()
        if len(v) >= 2 and ((v[0] == '"' and v[-1] == '"') or (v[0] == "'" and v[-1] == "'")):
            v = v[1:-1]
        env[k] = v
    return env


def build_window_url(base_url: str, days_val: str) -> str:
    parsed = urllib.parse.urlsplit(base_url)
    qs = urllib.parse.parse_qs(parsed.query)
    qs["days"] = [days_val]
    new_query = urllib.parse.urlencode({k: v[0] for k, v in qs.items()})
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, parsed.path, new_query, parsed.fragment))


def fetch_window(base_url: str, secret: str, days_val: str) -> dict[str, Any]:
    url = build_window_url(base_url, days_val)
    suffix = "all" if days_val == "all" else f"{days_val}d"
    print(f"\n[KBT-Bridge] GET {url} (header x-agent-secret=***)", flush=True)
    req = urllib.request.Request(
        url,
        headers={
            "x-agent-secret": secret,
            "User-Agent": "KBT-DataProduct/1.0",
            "Accept": "application/json",
        },
    )
    ctx = ssl.create_default_context()
    try:
        with urllib.request.urlopen(req, context=ctx, timeout=90) as resp:
            status = resp.status
            raw = resp.read()
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")[:400]
        print(f"[KBT-Bridge] HTTP ERROR {e.code} (days={days_val}): {err_body}", flush=True)
        raise SystemExit(1)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUT_DIR / f"sku_performance_{suffix}.json"
    json_path.write_bytes(raw)
    print(f"[KBT-Bridge] HTTP {status} | Saved {len(raw):,} bytes -> {json_path}", flush=True)

    data: Any = json.loads(raw.decode("utf-8"))
    rows: list[dict[str, Any]] = []
    if isinstance(data, list):
        rows = [r for r in data if isinstance(r, dict)]
    elif isinstance(data, dict):
        rows = data.get("rows") if isinstance(data.get("rows"), list) else []
        print(
            f"[KBT-Bridge] days={days_val} | generated_at={data.get('generated_at')} | "
            f"window={data.get('window')} | prev_window={data.get('prev_window')} | count={len(rows):,}",
            flush=True,
        )

    if rows:
        csv_path = OUT_DIR / f"sku_performance_{suffix}.csv"
        all_cols = list(dict.fromkeys(k for r in rows[:200] for k in r.keys()))
        with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=all_cols, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                flat = {k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v) for k, v in r.items()}
                w.writerow(flat)
        print(f"[KBT-Bridge] Exported CSV ({len(rows):,} rows) -> {csv_path}", flush=True)

    return {
        "days": days_val,
        "count": len(rows),
        "window": data.get("window") if isinstance(data, dict) else None,
        "prev_window": data.get("prev_window") if isinstance(data, dict) else None,
        "generated_at": data.get("generated_at") if isinstance(data, dict) else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Crawl KBT Bridge SKU performance windows.")
    ap.add_argument("--windows", default="all", help="Comma-separated days values, e.g. 'all' or '7,30,90' or '7,30,90,all'")
    args = ap.parse_args()

    env = load_env()
    bridge_keys = [k for k in env if "AGENT" in k.upper() or "BRIDGE" in k.upper()]
    print(f"[KBT-Bridge] Detected env keys: {bridge_keys}", flush=True)

    base_url = DEFAULT_BASE_URL
    secret = env.get("AGENT_BRIDGE_SECRET") or ""
    api_val = env.get("AGENT_BRIDGE_API") or ""
    if api_val.startswith("http"):
        base_url = api_val
    elif api_val and not secret:
        secret = api_val

    if not secret:
        raise RuntimeError("Không tìm thấy secret trong AGENT_BRIDGE_SECRET / AGENT_BRIDGE_API ở .env")

    windows = [w.strip() for w in args.windows.split(",") if w.strip()]
    for w in windows:
        fetch_window(base_url, secret, w)


if __name__ == "__main__":
    main()
