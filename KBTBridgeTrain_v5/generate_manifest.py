"""Generate atomic data manifest for kbt_master_31k.parquet (resolves 82/84-col mismatch)."""
from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import pandas as pd

ROOT = Path(r"C:\dataproduct")
MASTER_DIR = ROOT / "data" / "master"
PARQUET_PATH = MASTER_DIR / "kbt_master_31k.parquet"
MANIFEST_PATH = MASTER_DIR / "manifest.json"
SUMMARY_PATH = MASTER_DIR / "kbt_master_31k_summary.json"
CONFIG_PATH = ROOT / "KBTBridgeTrain_v5" / "config_registry.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit_short() -> str:
    for g in (r"C:\Program Files\Git\cmd\git.exe", "git"):
        try:
            out = subprocess.check_output([g, "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True, timeout=5)
            return out.strip()
        except Exception:
            continue
    return "unknown"


def build_manifest() -> Dict[str, Any]:
    df = pd.read_parquet(PARQUET_PATH)
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8")) if CONFIG_PATH.is_file() else {}
    active_p = cfg.get("active_profile", "dropship_listing_v1")
    prof = (cfg.get("profiles") or {}).get(active_p, {})

    source_files = {
        "order_detail_csv": ROOT / "data" / "kbt_bridge" / "kbt_31k_goods_ids_chi_tiet_don.csv",
        "trend_pack_json": ROOT / "Agent" / "seasonal_trend_packs.json",
        "config_registry_json": CONFIG_PATH,
    }
    source_hashes = {
        k: sha256_file(p) if p.is_file() else None
        for k, p in source_files.items()
    }

    null_counts = {c: int(df[c].isna().sum()) for c in df.columns}
    dtypes = {c: str(df[c].dtype) for c in df.columns}
    gid_hash = hashlib.sha256("\n".join(sorted(df["goods_id"].astype(str).tolist())).encode("utf-8")).hexdigest()

    manifest = {
        "manifest_version": "1.0.0",
        "snapshot_id": f"master_31k_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "code_commit": git_commit_short(),
        "file_path": str(PARQUET_PATH),
        "file_sha256": sha256_file(PARQUET_PATH),
        "row_count": int(len(df)),
        "column_count": int(df.shape[1]),
        "unique_goods_id": int(df["goods_id"].nunique()),
        "goods_id_list_sha256": gid_hash,
        "zero_order_count": int((pd.to_numeric(df["orders"], errors="coerce").fillna(0) == 0).sum()) if "orders" in df.columns else None,
        "universe_scope": "observed_positive_order_universe_only (no retrospective 0-order listings)",
        "canonicalization_version": prof.get("canonicalization_version", "norm_name_first_seen_deterministic_v2"),
        "target_version": prof.get("target_version", "proxy_30d_net_winner_v1"),
        "source_hashes": source_hashes,
        "null_semantics": {
            "shein_price": "NaN when unenriched or non-USD FX-polluted (never FX-divided)",
            "first_order_date": "NaT when order timing row missing in DB export",
            "shein_n_sizes": "NaN when size metadata absent in listing/detail crawl",
        },
        "schema_dtypes": dtypes,
        "null_counts": null_counts,
    }

    tmp = MANIFEST_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(MANIFEST_PATH)

    # Also reconcile legacy summary JSON column count if present
    if SUMMARY_PATH.is_file():
        try:
            summ = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
            summ["columns"] = int(df.shape[1])
            summ["rows"] = int(len(df))
            summ["manifest_synced_at_utc"] = manifest["created_at_utc"]
            stmp = SUMMARY_PATH.with_suffix(".json.tmp")
            stmp.write_text(json.dumps(summ, ensure_ascii=False, indent=2), encoding="utf-8")
            stmp.replace(SUMMARY_PATH)
        except Exception:
            pass

    return manifest


if __name__ == "__main__":
    m = build_manifest()
    print(f"[Manifest] Saved {MANIFEST_PATH} | rows={m['row_count']} cols={m['column_count']} sha256={m['file_sha256'][:12]}")
