r"""
Production-Scale Inference (`2,757` SKUs -> `Top 50`) cho `C:\dataproduct\data\camoucat_crawl\data_infer.csv`
sử dụng nhánh mới nhất KBT-TrendPulse v3.1 (Visual + SHEIN metadata + A2).

Luồng 2 pha tốc độ cao:
  - Pha 1 (Vectorized Stage 1 + V2 ML trên toàn bộ 2.757 mẫu):
      Chấm nhanh bằng bundle V2+Visual+SHEIN đã train, khử trùng lặp mờ (Token Jaccard),
      lọc ứng viên sạch -> chọn Shortlist M = 220 ứng viên tiềm năng nhất.
  - Pha 2 (Full Stage 2 + Stage 3 trên Shortlist M = 220):
      Chạy đầy đủ `build_live_dossier` (truyền `shein_rating`, `shein_reviews`, `as_of="2026-12-26"`)
      + TrendPulse A2 (Live GT 52w + Fashion-Vault SHEIN US + Time Analysis)
      + 3-Tier Deterministic Policy Matrix (chặn HARD_BLOCK)
      + Structured Evidence Judge -> chốt **Top 50** tốt nhất!
  - Tải 50 ảnh thật (`main_image`) song song -> lưu `C:\dataproduct\result\top50_images\<goods_id>.jpg`
    và xuất:
      + `C:\dataproduct\result\data_infer_top50.csv`
      + `C:\dataproduct\result\data_infer_top50.json`
      + `C:\dataproduct\result\top50_gallery.html` (UI xem ảnh trực quan)
"""

from __future__ import annotations

import base64
import concurrent.futures
import csv
import io
import json
import os
import re
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from scipy.sparse import hstack as sp_hstack

ROOT = Path(r"C:\dataproduct")
AGENT_DIR = ROOT / "Agent"
RESULT_DIR = ROOT / "result"
IMG_OUT_DIR = RESULT_DIR / "top50_images"
INPUT_CSV = ROOT / "data" / "camoucat_crawl" / "data_infer.csv"

if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

os.environ["KBT_ENABLE_LIVE_GT"] = "1"
os.environ["KBT_ENABLE_NMF_ANCHOR"] = "0"

from dossier_builder import fuzzy_dedup_candidates
from live_infer_engine import (
    COLORS,
    MULTI,
    LiveProductInferEngine,
    brand_of,
    detect_category,
    enrich_semantic_text,
    norm01_scalar,
    price_band,
)


def detect_color(title: str) -> str:
    low = str(title).lower()
    for c in COLORS:
        if re.search(rf"\b{c}\b", low):
            return c
    return "(không rõ)"
from multimodal_judge import judge_single_live_dossier
from run_logger import track_run
from shein_feature_enrichment import SHEIN_PRESALE_COLS
from visual_feature_extractor import ALL_VISUAL_FEATURE_COLS


def _to_float(v: Any) -> Optional[float]:
    if v in (None, "", "nan", "None"):
        return None
    m = re.search(r"(\d+(?:\.\d+)?)", str(v).replace(",", ""))
    return round(float(m.group(1)), 2) if m else None


def _to_int(v: Any) -> Optional[int]:
    if v in (None, "", "nan", "None"):
        return None
    m = re.search(r"(\d+)", str(v).replace(",", ""))
    return int(m.group(1)) if m else None


def _download_thumb(gid: str, url: str) -> Tuple[str, Optional[str], Optional[str]]:
    """Tải ảnh thật vào result/top50_images/<gid>.jpg và tạo base64 JPEG thumbnail gọn cho UI."""
    IMG_OUT_DIR.mkdir(parents=True, exist_ok=True)
    dst = IMG_OUT_DIR / f"{gid}.jpg"
    raw_bytes: Optional[bytes] = None
    if dst.exists() and dst.stat().st_size > 500:
        raw_bytes = dst.read_bytes()
    elif url:
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126.0.0.0 Safari/537.36",
                    "Referer": "https://us.shein.com/",
                },
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                raw_bytes = resp.read()
        except Exception:
            raw_bytes = None

    if not raw_bytes or len(raw_bytes) < 500:
        return gid, None, None

    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            rgb = im.convert("RGB")
            if not dst.exists() or dst.stat().st_size < 500:
                rgb.save(dst, format="JPEG", quality=88)
            thumb = rgb.copy()
            thumb.thumbnail((280, 360), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            thumb.save(buf, format="JPEG", quality=72, optimize=True)
            b64 = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
            return gid, str(dst), b64
    except Exception:
        return gid, None, None


def fast_batch_prescore(df: pd.DataFrame, eng: LiveProductInferEngine) -> pd.DataFrame:
    """Pha 1: Chấm điểm vectorized V2+Visual+SHEIN cho toàn bộ 2.757 mẫu trong ~2 giây."""
    b = eng.bundle
    n = len(df)
    titles = df["title"].fillna("").astype(str).tolist()
    prices = [max(0.5, _to_float(x) or 0.5) for x in df["price"].tolist()]
    ratings = [_to_float(x) for x in df["rating"].tolist()]
    revs = [_to_int(x) for x in df["review_count"].tolist()]

    clean_texts = [enrich_semantic_text(t) for t in titles]
    Xw = b["tf_word"].transform(clean_texts)
    Xc = b["tf_char"].transform(clean_texts)
    Xtxt = sp_hstack([Xw, Xc]).tocsr()
    Xsvd = b["svd"].transform(Xtxt)
    rg_net_all = b["rg_net"].predict(Xtxt)
    rg_ret_all = b["rg_ret"].predict(Xtxt)

    # Vectorized text cosine against 983 historical KBT designs
    S_text = (Xw @ b["Xw_all"].T).toarray() * 0.65 + (Xc @ b["Xc_all"].T).toarray() * 0.35
    hist_recs = b["hist_records"]
    hist_lp = np.array([r["log_price"] for r in hist_recs], dtype=float)
    hist_dm = np.array([r["category"] for r in hist_recs], dtype=object)
    hist_yprof = np.array([r["y_prof_log"] for r in hist_recs], dtype=float)
    hist_ynw = np.array([r["y_net_winner"] for r in hist_recs], dtype=float)
    hist_hdh = np.array([r["hoan_du_han"] for r in hist_recs], dtype=float)
    hist_ddh = np.array([r["don_du_han"] for r in hist_recs], dtype=float)

    rows_feat = []
    rf_rows = []
    veto_flags = np.zeros(n, dtype=bool)
    flag_cols = b["flag_cols"]

    for i in range(n):
        t = titles[i]
        low = t.lower()
        p = prices[i]
        lp = float(np.log1p(p))
        dm = detect_category(t)
        th = brand_of(t)
        mau = detect_color(t)
        kg = price_band(p)

        flags_dict = {c: 0.0 for c in flag_cols}
        for grp, dmap in MULTI.items():
            for lab, pat in dmap.items():
                col = f"{grp}::{lab}"
                if col in flags_dict and re.search(pat, low):
                    flags_dict[col] = 1.0

        mat_top = next((k.split("::", 1)[1] for k, v in flags_dict.items() if k.startswith("Chất liệu::") and v > 0), "Khác")
        dip_top = next((k.split("::", 1)[1] for k, v in flags_dict.items() if k.startswith("Dịp sử dụng::") and v > 0), "Khác")
        m_pcs = re.search(r"(\d+)[- ]?(?:piece|pcs|pc\b)", low)
        so_mon = float(m_pcs.group(1)) if m_pcs else 1.0
        plus_sz = 1.0 if re.search(r"plus size|curvy|\bplus\b", low) else 0.0
        so_tu = float(len(t.split()))

        # Veto & RuleFit binary vector
        vf_arr = np.zeros(len(b["veto_specs"]), dtype=bool)
        for j, (_lbl, kind, val) in enumerate(b["veto_specs"]):
            if kind == "flag":
                vf_arr[j] = flags_dict.get(val, 0.0) > 0
            elif kind == "danh_muc":
                vf_arr[j] = (dm == val)
            elif kind == "khoang_gia":
                vf_arr[j] = (kg == val)
            elif kind == "thuong_hieu":
                vf_arr[j] = (th == val)
            elif kind == "plus_size":
                vf_arr[j] = (plus_sz > 0)
            elif kind == "mid_price":
                vf_arr[j] = (20.0 <= p <= 45.0)
        vetoed = False
        for _rlbl, idxs, _ns, _nnw in b["veto_rule_defs"]:
            if (len(idxs) == 1 and vf_arr[idxs[0]]) or (len(idxs) == 2 and vf_arr[idxs[0]] and vf_arr[idxs[1]]):
                vetoed = True
                break
        veto_flags[i] = vetoed

        rf_rows.append(
            np.hstack([
                vf_arr.astype(float),
                np.array([float(vf_arr[j1] and vf_arr[j2]) for j1, j2 in b["rf_pair_indices"]], dtype=float),
            ])
        )

        # KNN top-15
        p_sim = np.exp(-0.35 * np.abs(lp - hist_lp))
        same_dm = (dm == hist_dm).astype(float)
        S = S_text[i] * (0.70 + 0.20 * p_sim + 0.10 * same_dm)
        tk = np.argpartition(-S, 15)[:15]
        tk = tk[np.argsort(-S[tk])]
        w = np.maximum(S[tk], 0.0)
        ws = float(w.sum())
        if ws > 1e-9:
            k_log = float((w * hist_yprof[tk]).sum() / ws)
            k_nw = float((w * hist_ynw[tk]).sum() / ws)
            k_ret = float(((w * hist_hdh[tk]).sum() + 4.0 * b["glob_ret"]) / ((w * hist_ddh[tk]).sum() + 4.0))
            k_sim = float(w[0])
        else:
            k_log, k_nw, k_ret, k_sim = float(hist_yprof.mean()), float(b["global_nw_rate"]), float(b["glob_ret"]), 0.0

        rf = {
            "danh_muc": dm, "khoang_gia": kg, "thuong_hieu": th, "mau_trong_ten": mau,
            "dm_x_kg": f"{dm}|{kg}", "dm_x_mat": f"{dm}|{mat_top}", "dm_x_dip": f"{dm}|{dip_top}",
            "clean_text": clean_texts[i], "gia_ban_tb": p, "log_price": lp,
            "price_rel_cat": p / max(1.0, b["cat_med_p"].get(dm, b["glob_med_p"])),
            "price_z_cat": (lp - b["cat_mean_p"].get(dm, b["glob_mean_lp"])) / max(0.15, b["cat_std_p"].get(dm, 0.4)),
            "so_tu_ten": so_tu, "plus_size": plus_sz, "so_mon": so_mon,
            "n_flags": float(sum(flags_dict.values())), "veto_flag": 1.0 if vetoed else 0.0,
            "brand_eb_net": float(b["bmap_full"].get(th, b["global_net_per_ma"])),
            "dmkg_eb_nw": float(b["dkmap_full"].get(f"{dm}|{kg}", b["global_nw_rate"])),
            "ridge_net_text": float(rg_net_all[i]), "ridge_ret_text": float(rg_ret_all[i]),
            "knn_net_logdon": k_log, "knn_nw_prob": k_nw, "knn_ret_eb": k_ret, "knn_sim": k_sim,
        }
        for c in flag_cols:
            rf[c] = flags_dict[c]
        for j in range(Xsvd.shape[1]):
            rf[f"svd_{j}"] = float(Xsvd[i, j])
        # Pre-sale SHEIN & Visual columns (v3.2 unified SHEIN price reference)
        n_imgs_g = len([x for x in str(df["images"].iloc[i] or "").split("|") if x.strip()])
        n_sizes_g = len([x for x in str(df["sizes"].iloc[i] or "").split("|") if x.strip()]) if "sizes" in df.columns else 0
        n_colors_g = len([x for x in str(df["colors"].iloc[i] or "").split("|") if x.strip()]) if "colors" in df.columns else 0
        shein_vals = {
            "shein_n_sizes": float(n_sizes_g) if n_sizes_g > 0 else np.nan,
            "shein_n_colors": float(n_colors_g) if n_colors_g > 0 else np.nan,
            "shein_n_gallery_imgs": float(n_imgs_g) if n_imgs_g > 0 else np.nan,
        }
        for sc in SHEIN_PRESALE_COLS:
            if sc in b["feature_columns"]:
                rf[sc] = shein_vals.get(sc, np.nan)
        for vc in ALL_VISUAL_FEATURE_COLS:
            if vc in b["feature_columns"]:
                rf[vc] = 0.0 if vc == "has_image" else np.nan
        rows_feat.append(rf)

    X_all = pd.DataFrame(rows_feat)[b["feature_columns"]]
    X_rf_all = np.vstack(rf_rows)

    p_cb_cls = b["cb_cls"].predict_proba(X_all)[:, 1]
    p_cb_reg = b["cb_reg"].predict(X_all)
    p_cb_ret = np.clip(b["cb_ret"].predict(X_all), 0.05, 0.70)
    p_rf_cls = b["rf_cls"].predict_proba(X_rf_all)[:, 1]

    scores_100 = np.zeros(n, dtype=float)
    raw_scores = np.zeros(n, dtype=float)
    for i in range(n):
        head_a = (
            0.35 * norm01_scalar(float(p_cb_cls[i]), *b["q_cb_cls"])
            + 0.25 * norm01_scalar(float(p_cb_reg[i]), *b["q_cb_reg"])
            + 0.40 * norm01_scalar(float(p_rf_cls[i]), *b["q_rf_cls"])
        )
        ret_est = float(np.clip(0.70 * p_cb_ret[i] + 0.30 * np.clip(rg_ret_all[i], 0.05, 0.70), 0.05, 0.70))
        # Empirical SHEIN rating boost/penalty
        rt, rv = ratings[i], revs[i]
        if rt is not None and rv is not None and rv >= 20:
            if rt >= 4.70:
                ret_est = max(0.05, ret_est - 0.025)
            elif rt < 4.20:
                ret_est = min(0.70, ret_est + 0.045)
        raw_s = float(head_a * np.clip(1.0 - 0.75 * ret_est, 0.30, 1.0) * (0.18 if veto_flags[i] else 1.0))
        raw_scores[i] = raw_s
        scores_100[i] = round(norm01_scalar(raw_s, *b["q_cascade"]) * 100.0, 1)

    out = df.copy()
    out["_price_num"] = prices
    out["_vetoed"] = veto_flags
    out["_raw_score"] = raw_scores
    out["_v2_100"] = scores_100
    out["_rating_num"] = [r if r is not None else -1.0 for r in ratings]
    out["_rev_num"] = [r if r is not None else 0 for r in revs]
    return out


def build_gallery_html(top50_rows: List[Dict[str, Any]], stats: Dict[str, Any]) -> str:
    data_json = json.dumps(top50_rows, ensure_ascii=False)
    stats_json = json.dumps(stats, ensure_ascii=False)
    return f"""<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>KBT-TrendPulse v3.1 — Top 50 Visual Gallery (2,757 SKUs)</title>
  <script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
  <style>
    .prod-card {{
      transition: transform 160ms ease, border-color 160ms ease, box-shadow 160ms ease;
    }}
    .prod-card:hover {{
      transform: translateY(-2px);
      border-color: var(--primary);
      box-shadow: 0 6px 18px rgba(0,0,0,0.08);
    }}
  </style>
</head>
<body class="bg-[var(--background)] text-[var(--foreground)] antialiased m-0 p-0">
  <div class="max-w-7xl mx-auto px-3 sm:px-6 py-4 sm:py-6 space-y-4 min-w-0">
    <!-- Header -->
    <header class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 sm:p-5 space-y-3">
      <div class="flex flex-wrap items-start justify-between gap-3">
        <div class="space-y-1">
          <div class="flex flex-wrap items-center gap-2">
            <span class="px-2.5 py-0.5 rounded-full text-xs font-mono font-semibold bg-[var(--primary)] text-[var(--primary-foreground)]">KBT-TrendPulse v3.1</span>
            <span class="px-2 py-0.5 rounded-full text-xs font-mono border border-[var(--border)] text-[var(--muted-foreground)]">Visual ML + SHEIN Metadata + A2</span>
            <span class="px-2 py-0.5 rounded-full text-xs font-mono border border-[var(--success)] text-[var(--success)]">Top 50 / 2,757 SKUs</span>
          </div>
          <h1 class="text-lg sm:text-xl font-semibold">Thư Viện Ảnh Top 50 Sản Phẩm Đề Xuất (`data_infer.csv`)</h1>
          <p id="meta-line" class="text-xs sm:text-sm text-[var(--muted-foreground)]"></p>
        </div>
        <div id="kpi-strip" class="grid grid-cols-2 sm:grid-cols-4 gap-2 text-center w-full sm:w-auto"></div>
      </div>

      <!-- Filter & Sort Bar -->
      <div class="flex flex-wrap items-center gap-2 pt-2 border-t border-[var(--border)] text-xs">
        <input id="f-search" type="search" placeholder="Tìm theo tên hoặc mã SHEIN..." class="flex-1 min-w-[180px] px-3 py-1.5 rounded-lg bg-[var(--background)] border border-[var(--border)] text-[var(--foreground)]" />
        <select id="f-cat" class="px-2.5 py-1.5 rounded-lg bg-[var(--background)] border border-[var(--border)] text-[var(--foreground)]">
          <option value="ALL">Tất cả danh mục</option>
        </select>
        <select id="f-dec" class="px-2.5 py-1.5 rounded-lg bg-[var(--background)] border border-[var(--border)] text-[var(--foreground)]">
          <option value="ALL">Tất cả quyết định</option>
        </select>
        <select id="f-sort" class="px-2.5 py-1.5 rounded-lg bg-[var(--background)] border border-[var(--border)] text-[var(--foreground)]">
          <option value="rank">Sắp xếp: Hạng Top 50</option>
          <option value="score">Điểm Hybrid cao → thấp</option>
          <option value="rating">Rating SHEIN cao → thấp</option>
          <option value="return">Rủi ro hoàn thấp → cao</option>
          <option value="price">Giá bán thấp → cao</option>
        </select>
        <span id="f-count" class="font-mono text-[var(--muted-foreground)] ml-auto">50 / 50 mẫu</span>
      </div>
    </header>

    <!-- Gallery Grid -->
    <main id="gallery-grid" class="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-4 xl:grid-cols-5 gap-3.5"></main>
  </div>

  <!-- Modal Detail -->
  <div id="modal" class="hidden fixed inset-0 z-50 bg-black/60 p-3 sm:p-6 flex items-center justify-center">
    <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl max-w-2xl w-full max-h-[90vh] overflow-y-auto p-4 sm:p-5 space-y-3">
      <div class="flex items-start justify-between gap-2">
        <div id="m-title" class="text-sm sm:text-base font-semibold"></div>
        <button id="m-close" class="px-2.5 py-1 rounded-lg border border-[var(--border)] bg-[var(--background)] text-xs cursor-pointer">✕ Đóng</button>
      </div>
      <div id="m-body" class="space-y-3 text-xs"></div>
    </div>
  </div>

  <script>
    const ITEMS = {data_json};
    const STATS = {stats_json};

    document.getElementById('meta-line').textContent =
      `Phễu lọc thực tế: ${{STATS.total_input.toLocaleString()}} SKU đầu vào → lọc trùng ${{STATS.clones_collapsed.toLocaleString()}} bản sao → chặn cứng Tier 1 ${{STATS.hard_blocked_tier1}} mẫu → chốt Top ${{ITEMS.length}} (as_of: ${{STATS.as_of}}).`;

    const avgScore = (ITEMS.reduce((a, b) => a + b.final_hybrid_score, 0) / ITEMS.length).toFixed(1);
    const avgRet = (ITEMS.reduce((a, b) => a + b.predicted_return_risk_pct, 0) / ITEMS.length).toFixed(1);
    const rated = ITEMS.filter(x => x.shein_rating);
    const avgRat = rated.length ? (rated.reduce((a, b) => a + b.shein_rating, 0) / rated.length).toFixed(2) : '—';

    document.getElementById('kpi-strip').innerHTML = [
      ['Đầu vào', STATS.total_input.toLocaleString()],
      ['Hybrid TB', avgScore],
      ['Hoàn dự báo TB', avgRet + '%'],
      ['Rating SHEIN TB', avgRat + ' ★'],
    ].map(([k, v]) => `
      <div class="bg-[var(--background)] border border-[var(--border)] rounded-lg px-3 py-1.5">
        <div class="text-xs text-[var(--muted-foreground)]">${{k}}</div>
        <div class="text-sm font-mono font-semibold">${{v}}</div>
      </div>
    `).join('');

    const cats = [...new Set(ITEMS.map(x => x.category))].sort();
    const decs = [...new Set(ITEMS.map(x => x.decision))].sort();
    const fCat = document.getElementById('f-cat');
    const fDec = document.getElementById('f-dec');
    cats.forEach(c => fCat.insertAdjacentHTML('beforeend', `<option value="${{c}}">${{c}}</option>`));
    decs.forEach(d => fDec.insertAdjacentHTML('beforeend', `<option value="${{d}}">${{d}}</option>`));

    function openModal(item) {{
      document.getElementById('m-title').textContent = `#${{item.rank}} · ${{item.title}}`;
      document.getElementById('m-body').innerHTML = `
        <div class="grid grid-cols-1 sm:grid-cols-12 gap-4">
          <div class="sm:col-span-5">
            ${{item.img_b64 ? `<img src="${{item.img_b64}}" alt="" class="w-full rounded-lg border border-[var(--border)] object-cover" />` : `<div class="h-60 rounded-lg bg-[var(--background)] flex items-center justify-center text-[var(--muted-foreground)]">Không có ảnh</div>`}}
          </div>
          <div class="sm:col-span-7 space-y-2">
            <div class="font-mono text-[var(--muted-foreground)]">SHEIN ID: <b>${{item.goods_id}}</b> · Danh mục: <b>${{item.category}}</b></div>
            <div class="grid grid-cols-2 gap-2 font-mono">
              <div class="p-2 rounded bg-[var(--background)] border border-[var(--border)]">Giá bán: <b>$${{item.price_usd.toFixed(2)}}</b></div>
              <div class="p-2 rounded bg-[var(--background)] border border-[var(--border)]">Trần giá nhập ($5 lãi): <b>$${{item.max_safe_cost_usd ?? '—'}}</b></div>
              <div class="p-2 rounded bg-[var(--background)] border border-[var(--border)]">V2 / Hybrid: <b>${{item.v2_score}} / ${{item.final_hybrid_score}}</b></div>
              <div class="p-2 rounded bg-[var(--background)] border border-[var(--border)]">Hoàn dự báo: <b>${{item.predicted_return_risk_pct}}%</b></div>
              <div class="p-2 rounded bg-[var(--background)] border border-[var(--border)]">Rating SHEIN: <b>${{item.shein_rating ? item.shein_rating + ' ★ (' + item.shein_reviews + ')' : 'Chưa có'}}</b></div>
              <div class="p-2 rounded bg-[var(--background)] border border-[var(--border)]">Trend: <b>${{item.trend_state || '—'}}</b></div>
            </div>
            <div class="p-2.5 rounded bg-[var(--background)] border border-[var(--border)]">
              <div class="font-semibold mb-1">Nhận định hệ thống:</div>
              <div class="text-[var(--muted-foreground)]">${{item.reasoning_vi || '—'}}</div>
            </div>
            ${{item.url ? `<a href="${{item.url}}" target="_blank" rel="noopener" class="inline-block px-3 py-1.5 rounded-lg bg-[var(--primary)] text-[var(--primary-foreground)] font-medium">Mở sản phẩm trên SHEIN US ↗</a>` : ''}}
          </div>
        </div>
      `;
      document.getElementById('modal').classList.remove('hidden');
    }}

    document.getElementById('m-close').addEventListener('click', () => document.getElementById('modal').classList.add('hidden'));
    document.getElementById('modal').addEventListener('click', e => {{ if (e.target.id === 'modal') e.target.classList.add('hidden'); }});

    function renderGrid() {{
      const q = document.getElementById('f-search').value.trim().toLowerCase();
      const cat = fCat.value;
      const dec = fDec.value;
      const sortBy = document.getElementById('f-sort').value;

      let list = ITEMS.filter(x => {{
        if (cat !== 'ALL' && x.category !== cat) return false;
        if (dec !== 'ALL' && x.decision !== dec) return false;
        if (q && !(x.title.toLowerCase().includes(q) || x.goods_id.includes(q))) return false;
        return true;
      }});

      if (sortBy === 'score') list.sort((a, b) => b.final_hybrid_score - a.final_hybrid_score);
      else if (sortBy === 'rating') list.sort((a, b) => (b.shein_rating || 0) - (a.shein_rating || 0));
      else if (sortBy === 'return') list.sort((a, b) => a.predicted_return_risk_pct - b.predicted_return_risk_pct);
      else if (sortBy === 'price') list.sort((a, b) => a.price_usd - b.price_usd);
      else list.sort((a, b) => a.rank - b.rank);

      document.getElementById('f-count').textContent = `${{list.length}} / ${{ITEMS.length}} mẫu`;

      const grid = document.getElementById('gallery-grid');
      grid.innerHTML = list.map(it => {{
        const decColor = it.decision === 'PRIORITY_TEST' ? 'var(--success)' : (it.decision === 'TEST_WITH_SIZE_GUARD' ? 'var(--warning)' : 'var(--primary)');
        return `
          <article class="prod-card bg-[var(--card)] border border-[var(--border)] rounded-xl overflow-hidden flex flex-col cursor-pointer" data-rank="${{it.rank}}">
            <div class="relative aspect-[3/4] bg-[var(--background)] overflow-hidden">
              ${{it.img_b64 ? `<img src="${{it.img_b64}}" alt="" loading="lazy" class="w-full h-full object-cover" />` : `<div class="w-full h-full flex items-center justify-center text-xs text-[var(--muted-foreground)]">Không tải được ảnh</div>`}}
              <span class="absolute top-2 left-2 px-2 py-0.5 rounded-md text-xs font-mono font-bold bg-[var(--primary)] text-[var(--primary-foreground)]">#${{it.rank}}</span>
              <span class="absolute top-2 right-2 px-2 py-0.5 rounded-md text-xs font-mono font-semibold bg-[var(--card)] border border-[var(--border)]">$${{it.price_usd.toFixed(2)}}</span>
              ${{it.shein_rating ? `<span class="absolute bottom-2 left-2 px-2 py-0.5 rounded-md text-xs font-mono bg-[var(--card)] border border-[var(--border)]">★ ${{it.shein_rating}} (${{it.shein_reviews}})</span>` : ''}}
            </div>
            <div class="p-3 flex-1 flex flex-col justify-between gap-2 text-xs">
              <div class="space-y-1">
                <div class="font-semibold line-clamp-2 leading-snug" title="${{it.title}}">${{it.title}}</div>
                <div class="font-mono text-[var(--muted-foreground)]">#${{it.goods_id}} · ${{it.category}}</div>
              </div>
              <div class="space-y-1.5 pt-1 border-t border-[var(--border)]">
                <div class="flex justify-between font-mono">
                  <span>Hybrid: <b>${{it.final_hybrid_score}}</b></span>
                  <span>Hoàn: <b>${{it.predicted_return_risk_pct}}%</b></span>
                </div>
                <div class="flex items-center justify-between gap-1">
                  <span class="px-1.5 py-0.5 rounded font-mono text-[12px] border" style="border-color:${{decColor}}; color:${{decColor}}">${{it.decision}}</span>
                  <span class="font-mono text-[var(--muted-foreground)] truncate">${{it.trend_state || '—'}}</span>
                </div>
              </div>
            </div>
          </article>
        `;
      }}).join('');

      grid.querySelectorAll('.prod-card').forEach(card => {{
        card.addEventListener('click', () => {{
          const rk = parseInt(card.dataset.rank, 10);
          const item = ITEMS.find(x => x.rank === rk);
          if (item) openModal(item);
        }});
      }});
    }}

    ['f-search', 'f-cat', 'f-dec', 'f-sort'].forEach(id => document.getElementById(id).addEventListener('input', renderGrid));
    renderGrid();
  </script>
</body>
</html>
"""


def main() -> None:
    as_of = "2026-12-26"
    top_k = 50
    t0 = time.time()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    with track_run("infer_data_infer_top50", params={"input": str(INPUT_CSV), "top_k": top_k, "as_of": as_of}) as run_log:
        df = pd.read_csv(INPUT_CSV, encoding="utf-8-sig", dtype=str)
        total_in = len(df)
        print(f"[DataInfer-Top50] Loaded {total_in} SKUs from {INPUT_CSV.name}", flush=True)

        eng = LiveProductInferEngine()
        scored_df = fast_batch_prescore(df, eng)

        # Deduplicate near-identical listings (same design, different listing IDs)
        cands = []
        for idx, r in scored_df.sort_values(by=["_raw_score", "_rating_num", "_rev_num"], ascending=[False, False, False]).iterrows():
            cands.append({
                "id": str(r["goods_id"]),
                "name": str(r["title"]),
                "gia_ban_tb": float(r["_price_num"]),
                "brand": brand_of(str(r["title"])),
                "row_idx": idx,
            })
        deduped = fuzzy_dedup_candidates(cands, sim_threshold=0.78)
        clones_collapsed = len(cands) - len(deduped)
        print(f"[DataInfer-Top50] Stage 1 prescore + dedup done in {time.time()-t0:.1f}s | clones_collapsed={clones_collapsed} | unique={len(deduped)}", flush=True)

        # Pass 2: Full 360° Dossier + TrendPulse A2 + Policy Guard on top M = 220 unique candidates
        shortlist_pool = deduped[:220]
        eligible_scored: List[Dict[str, Any]] = []
        hard_blocked = 0

        for c in shortlist_pool:
            r = scored_df.loc[c["row_idx"]]
            gid = str(r["goods_id"])
            title = str(r["title"])
            price_f = float(r["_price_num"])
            rt = _to_float(r.get("rating"))
            rv = _to_int(r.get("review_count"))

            dos = eng.build_live_dossier(
                title=title,
                price_usd=price_f,
                as_of=as_of,
                product_code=gid,
                shein_rating=rt,
                shein_reviews=rv,
                enable_adaptive_search=False,
            )
            judged = judge_single_live_dossier(dos, use_llm=False)
            pol = judged.get("policy_guard") or {}
            if pol.get("policy_tier") == "HARD_BLOCK":
                hard_blocked += 1
                continue

            av = judged["agent_verdict"]
            q = judged["quantitative_signals"]
            ue = judged.get("unit_economics") or {}
            sea = judged.get("seasonality_and_timing") or {}
            tp = judged.get("external_trend_pulse") or {}
            qm = tp.get("qar_metrics") or {}

            v2_s = float(q.get("v2_cascade_score_100") or 0.0)
            unclipped = float(q.get("unclipped_rank_score") or v2_s)
            final_s = float(av.get("final_hybrid_score") or v2_s)
            tr_disc = max(0.0, float(qm.get("trend_discovery_bonus") or 0.0))
            fv_disc = max(0.0, float(qm.get("fv_discovery_bonus") or 0.0))
            decay = float(sea.get("lead_time_decay_factor") or 1.0)
            risk_pen = 6.0 if pol.get("policy_tier") == "RISK_PENALTY" else 0.0
            # Light empirical tie-breaker from verified high SHEIN rating (>=4.6 with >=50 reviews)
            rat_tie = 0.8 if (rt is not None and rv is not None and rt >= 4.6 and rv >= 50) else 0.0

            rank_key = round(final_s + 0.05 * unclipped + 0.35 * (tr_disc + fv_disc) * decay + rat_tie - risk_pen, 3)

            eligible_scored.append({
                "rank_key": rank_key,
                "goods_id": gid,
                "title": title,
                "category": judged.get("category") or "Khác",
                "shein_category": str(r.get("category") or ""),
                "brand": judged.get("brand") or "",
                "price_usd": price_f,
                "original_price_usd": _to_float(r.get("original_price")),
                "shein_rating": rt,
                "shein_reviews": rv,
                "v2_score": v2_s,
                "final_hybrid_score": final_s,
                "predicted_return_risk_pct": float(q.get("predicted_return_risk_pct") or 0.0),
                "max_safe_cost_usd": ue.get("max_safe_shein_cost_usd_for_5usd_profit"),
                "policy_tier": pol.get("policy_tier"),
                "decision": av.get("decision"),
                "confidence": av.get("confidence"),
                "trend_state": qm.get("trend_state"),
                "trend_discovery_bonus": tr_disc,
                "fv_discovery_bonus": fv_disc,
                "reasoning_vi": av.get("reasoning_vi"),
                "main_image": str(r.get("main_image") or "").strip(),
                "url": str(r.get("url") or "").strip(),
            })

        eligible_scored.sort(key=lambda x: (-x["rank_key"], -x["v2_score"]))
        shortlist_100 = eligible_scored[:100]
        for idx_s, it in enumerate(shortlist_100, start=1):
            it["stage12_rank"] = idx_s
        (RESULT_DIR / "data_infer_shortlist100.json").write_text(
            json.dumps(
                {
                    "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "as_of": as_of,
                    "total_input": int(len(df)),
                    "clones_collapsed": int(clones_collapsed),
                    "shortlist_evaluated": int(len(shortlist_pool)),
                    "hard_blocked_tier1": int(hard_blocked),
                    "candidates": shortlist_100,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        top50 = eligible_scored[:top_k]
        for idx_r, it in enumerate(top50, start=1):
            it["rank"] = idx_r

        # Download 50 real product thumbnails in parallel
        print(f"[DataInfer-Top50] Downloading {len(top50)} product images for Gallery UI...", flush=True)
        img_map: Dict[str, Tuple[Optional[str], Optional[str]]] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
            for gid, local_p, b64 in ex.map(lambda x: _download_thumb(x["goods_id"], x["main_image"]), top50):
                img_map[gid] = (local_p, b64)

        for it in top50:
            lp, b64 = img_map.get(it["goods_id"], (None, None))
            it["local_image_path"] = lp
            it["img_b64"] = b64

        # Save CSV (without huge base64 column)
        csv_fields = [
            "rank", "goods_id", "title", "category", "shein_category", "brand",
            "price_usd", "original_price_usd", "shein_rating", "shein_reviews",
            "v2_score", "final_hybrid_score", "predicted_return_risk_pct",
            "max_safe_cost_usd", "policy_tier", "decision", "confidence",
            "trend_state", "trend_discovery_bonus", "fv_discovery_bonus",
            "main_image", "url", "reasoning_vi",
        ]
        csv_out = RESULT_DIR / "data_infer_top50.csv"
        with csv_out.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=csv_fields)
            w.writeheader()
            for it in top50:
                w.writerow({k: it.get(k) for k in csv_fields})

        # Save JSON (without base64)
        json_out = RESULT_DIR / "data_infer_top50.json"
        stats_obj = {
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "as_of": as_of,
            "total_input": total_in,
            "clones_collapsed": clones_collapsed,
            "shortlist_evaluated": len(shortlist_pool),
            "hard_blocked_tier1": hard_blocked,
            "top_k": len(top50),
            "images_loaded": sum(1 for it in top50 if it.get("img_b64")),
        }
        json_out.write_text(
            json.dumps(
                {**stats_obj, "top50": [{k: v for k, v in it.items() if k != "img_b64"} for it in top50]},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        # Save standalone interactive Gallery HTML in C:\dataproduct\result\top50_gallery.html
        html_str = build_gallery_html(top50, stats_obj)
        gallery_path = RESULT_DIR / "top50_gallery.html"
        gallery_path.write_text(html_str, encoding="utf-8")

        dur = round(time.time() - t0, 2)
        run_log.set_metrics(
            total_input=total_in,
            clones_collapsed=clones_collapsed,
            hard_blocked=hard_blocked,
            top_k=len(top50),
            images_loaded=stats_obj["images_loaded"],
            duration_sec=dur,
        )
        print(
            f"[DataInfer-Top50] DONE in {dur}s | Input={total_in} | Clones={clones_collapsed} | "
            f"HARD_BLOCK={hard_blocked} | Top50={len(top50)} | Images={stats_obj['images_loaded']}/50 -> {gallery_path}",
            flush=True,
        )


if __name__ == "__main__":
    main()
