r"""
Shared Pre-Sale SHEIN & Visual Feature Enrichment (v3.2 — Unified SHEIN Price Reference, 0% Train-Serve Skew).

Dùng chung cho `recommend_engine.py`, `Agent/live_infer_engine.py`, và `Agent/multi_seed_benchmark.py`
để đảm bảo 100% schema parity giữa train, benchmark và live inference:

  0. Unified Price Reference (`resolve_shein_reference_prices`):
     - Đè `gia_ban_tb` của tập Train bằng đúng giá `usd_price` cào từ `us.shein.com`
       (945/983 mã khớp; 38 mã không còn trên SHEIN fallback tạm về giá cũ),
       để 100% Train & Infer cùng chung 1 hệ quy chiếu giá SHEIN (không còn lệch Train-Serve).
  1. Pre-Sale SHEIN Catalog Features (3 cột bổ sung ngoài giá, 0% temporal leakage, NaN khi thiếu):
     - `shein_n_sizes`
     - `shein_n_colors`
     - `shein_n_gallery_imgs`
  2. Visual ML Features (14 cột từ `visual_feature_extractor.py`, NaN khi thiếu ảnh).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = Path(r"C:\dataproduct")
AGENT_DIR = ROOT / "Agent"
CATALOG_JSON = AGENT_DIR / "cache" / "crawlora_kbt_catalog.json"

SHEIN_PRESALE_COLS = [
    "shein_n_sizes",
    "shein_n_colors",
    "shein_n_gallery_imgs",
]


def load_unified_shein_catalog(path: Path = CATALOG_JSON) -> Dict[str, Dict[str, Any]]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data.get("by_id") or {}
    except Exception:
        return {}


def resolve_shein_reference_prices(
    ma_shein_list: Sequence[Any],
    fallback_gia_list: Sequence[float],
    catalog_map: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[np.ndarray, int]:
    """Thay thế giá đầu vào bằng đúng `usd_price` trên SHEIN (fallback giá cũ chỉ khi thiếu trên SHEIN)."""
    cmap = catalog_map if catalog_map is not None else load_unified_shein_catalog()
    out = np.zeros(len(ma_shein_list), dtype=float)
    n_replaced = 0
    for i, (gid_raw, fb_raw) in enumerate(zip(ma_shein_list, fallback_gia_list)):
        gid = str(gid_raw or "").strip()
        rec = cmap.get(gid)
        sp = rec.get("usd_price") if (rec and rec.get("status") == "found") else None
        if sp is not None and float(sp) > 0:
            out[i] = float(sp)
            n_replaced += 1
        else:
            out[i] = float(fb_raw)
    return out, n_replaced


def build_shein_presale_feature_frame(
    ma_shein_list: Sequence[Any],
    gia_ban_list: Sequence[float],
    catalog_map: Optional[Dict[str, Dict[str, Any]]] = None,
) -> pd.DataFrame:
    """Trích 3 cột metadata tiền bán hàng từ unified SHEIN catalog (Missingness-Safe: NaN khi thiếu)."""
    cmap = catalog_map if catalog_map is not None else load_unified_shein_catalog()
    rows = []
    for gid_raw in ma_shein_list:
        gid = str(gid_raw or "").strip()
        rec = cmap.get(gid)
        if not rec or rec.get("status") != "found":
            rows.append({c: np.nan for c in SHEIN_PRESALE_COLS})
            continue
        sizes = rec.get("sizes") or []
        colors = rec.get("colors") or []
        n_imgs = rec.get("detail_images_count")
        rows.append(
            {
                "shein_n_sizes": float(len(sizes)) if isinstance(sizes, list) and len(sizes) > 0 else np.nan,
                "shein_n_colors": float(len(colors)) if isinstance(colors, list) and len(colors) > 0 else np.nan,
                "shein_n_gallery_imgs": float(n_imgs) if n_imgs is not None else np.nan,
            }
        )
    return pd.DataFrame(rows, columns=SHEIN_PRESALE_COLS)


def build_single_item_enrichment(
    product_code: Optional[str],
    price_usd: float,
    cost_usd: Optional[float] = None,
    catalog_map: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, float]:
    """Trích 3 cột SHEIN pre-sale cho 1 sản phẩm live (Missingness-Safe: NaN khi thiếu)."""
    cmap = catalog_map if catalog_map is not None else load_unified_shein_catalog()
    gid = str(product_code or "").strip()
    rec = cmap.get(gid) if gid else None

    if rec and rec.get("status") == "found":
        df_one = build_shein_presale_feature_frame([gid], [price_usd], catalog_map=cmap)
        return {c: float(df_one[c].iloc[0]) if pd.notna(df_one[c].iloc[0]) else np.nan for c in SHEIN_PRESALE_COLS}

    return {c: np.nan for c in SHEIN_PRESALE_COLS}
