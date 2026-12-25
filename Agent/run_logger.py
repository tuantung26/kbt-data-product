"""Centralized Run & Execution Logger for KBT Data Product Repo.

Every execution of any pipeline or API endpoint automatically records:
  1. Per-run detailed text log : `C:\dataproduct\logs\runs\<run_id>.log`
  2. Global structured ledger  : `C:\dataproduct\logs\run_history.jsonl` (1 JSON line per run)

CLI usage to trace past runs:
  python -I -W ignore Agent/run_logger.py --list 20
  python -I -W ignore Agent/run_logger.py --component eval_trendpulse --list 10
  python -I -W ignore Agent/run_logger.py --failed
  python -I -W ignore Agent/run_logger.py --show <run_id>
"""
from __future__ import annotations
import argparse
import json
import secrets
import subprocess
import sys
import time
import traceback
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(r"C:\dataproduct")
LOGS_DIR = ROOT / "logs"
RUNS_LOG_DIR = LOGS_DIR / "runs"
HISTORY_JSONL = LOGS_DIR / "run_history.jsonl"


def _git_info() -> tuple[str, str]:
    git_exe = r"C:\Program Files\Git\cmd\git.exe"
    exe = git_exe if Path(git_exe).exists() else "git"
    try:
        br = subprocess.check_output([exe, "-C", str(ROOT), "branch", "--show-current"], text=True, timeout=4).strip()
        sha = subprocess.check_output([exe, "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True, timeout=4).strip()
        return br or "detached", sha or "unknown"
    except Exception:
        return "unknown", "unknown"


class RunTracker:
    """Tracks a single script/API execution, writing human-readable lines + structured JSONL summary."""

    def __init__(self, component: str, params: dict[str, Any] | None = None, run_id: str | None = None) -> None:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        RUNS_LOG_DIR.mkdir(parents=True, exist_ok=True)
        self.component = str(component)
        self.params = params or {}
        ts_slug = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_comp = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in self.component)
        self.run_id = run_id or f"{ts_slug}_{safe_comp}_{secrets.token_hex(2)}"
        self.log_path = RUNS_LOG_DIR / f"{self.run_id}.log"
        self.started_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self._t0 = time.time()
        self.git_branch, self.git_sha = _git_info()
        self.metrics: dict[str, Any] = {}
        self.status = "RUNNING"
        self.error: str | None = None
        self.log("INFO", f"START component={self.component} run_id={self.run_id} branch={self.git_branch} sha={self.git_sha}")
        if self.params:
            self.log("INFO", f"PARAMS {json.dumps(self.params, ensure_ascii=False, default=str)}")

    def log(self, level: str, message: str) -> None:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] [{level.upper():5s}] {message}\n"
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(line)

    def info(self, message: str) -> None:
        self.log("INFO", message)

    def warn(self, message: str) -> None:
        self.log("WARN", message)

    def set_metrics(self, **kwargs: Any) -> None:
        self.metrics.update(kwargs)
        self.log("INFO", f"METRICS {json.dumps(kwargs, ensure_ascii=False, default=str)}")

    def finish(self, status: str = "SUCCESS", error: str | None = None) -> dict[str, Any]:
        self.status = status
        self.error = error
        dur = round(time.time() - self._t0, 2)
        ended_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if error:
            self.log("ERROR", f"FAILED after {dur}s: {error}")
        else:
            self.log("INFO", f"DONE status={status} duration_sec={dur}")
        entry = {
            "run_id": self.run_id,
            "component": self.component,
            "status": self.status,
            "started_at": self.started_at,
            "ended_at": ended_at,
            "duration_sec": dur,
            "git_branch": self.git_branch,
            "git_sha": self.git_sha,
            "params": self.params,
            "metrics": self.metrics,
            "error": self.error,
            "log_file": str(self.log_path),
        }
        with HISTORY_JSONL.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
        return entry


@contextmanager
def track_run(component: str, params: dict[str, Any] | None = None, run_id: str | None = None) -> Iterator[RunTracker]:
    tr = RunTracker(component=component, params=params, run_id=run_id)
    try:
        yield tr
        tr.finish("SUCCESS")
    except Exception as exc:
        tr.log("ERROR", traceback.format_exc())
        tr.finish("FAILED", error=f"{type(exc).__name__}: {exc}")
        raise


def read_run_history(limit: int = 20, component: str | None = None, only_failed: bool = False) -> list[dict[str, Any]]:
    if not HISTORY_JSONL.exists():
        return []
    rows = []
    for line in HISTORY_JSONL.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except Exception:
            continue
        if component and component.lower() not in str(obj.get("component") or "").lower():
            continue
        if only_failed and obj.get("status") != "FAILED":
            continue
        rows.append(obj)
    return list(reversed(rows[-limit:]))


def main() -> None:
    ap = argparse.ArgumentParser(description="KBT Repo Run Log Viewer & Tracer")
    ap.add_argument("--list", type=int, default=20, help="Show latest N runs from logs/run_history.jsonl")
    ap.add_argument("--component", default=None, help="Filter by component substring (e.g. eval, trend, infer)")
    ap.add_argument("--failed", action="store_true", help="Show only FAILED runs")
    ap.add_argument("--show", default=None, help="Print full log file for a specific run_id")
    args = ap.parse_args()

    if args.show:
        p = RUNS_LOG_DIR / f"{args.show}.log"
        if not p.exists():
            matches = list(RUNS_LOG_DIR.glob(f"*{args.show}*.log"))
            if not matches:
                print(f"Không tìm thấy log cho run_id: {args.show}")
                sys.exit(1)
            p = matches[-1]
        print(f"=== LOG FILE: {p} ===\n")
        print(p.read_text(encoding="utf-8"))
        return

    rows = read_run_history(limit=args.list, component=args.component, only_failed=args.failed)
    if not rows:
        print("Chưa có bản ghi log nào khớp bộ lọc.")
        return

    print(f"=== KBT RUN LOG HISTORY (showing {len(rows)} latest) ===")
    for r in rows:
        m_str = json.dumps(r.get("metrics") or {}, ensure_ascii=False)[:110]
        err_str = f" | ERR: {r['error']}" if r.get("error") else ""
        print(
            f"[{r['started_at']}] {r['status']:7s} | {r['component']:20s} | {r['duration_sec']:6.2f}s | "
            f"{r['git_branch']}@{r['git_sha']} | {r['run_id']}\n    metrics: {m_str}{err_str}"
        )


if __name__ == "__main__":
    main()
