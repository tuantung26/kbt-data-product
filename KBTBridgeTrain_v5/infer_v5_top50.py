r"""KBT-TrendPulse v5.0 — Live End-to-End Inference (Layers 3 -> 4 -> 5) on 5,149 `data_infer.csv` SKUs.

Implements `time_method.md`:
  - Layer 3 Gate: Non-apparel block, EXPIRED_BEFORE_ARRIVAL block (`HARD_CUTOFF_DAYS=14`),
    fuzzy clone dedup (`0.78 / 22%`), PRESERVES `ECONOMICS_UNKNOWN` (NO negative floor on SHEIN price).
  - Layer 4 ML Core: Engine A (`Evergreen_Base`, `P_win_cal`, `P_ret`) x Engine B (`Seasonal_Lift(x, W(t))`
    with live Google Trends 52w SigLIP matching + `z_align_txt` + Dual OOD Gate + Empirical Bayes `α(W)`).
  - Layer 5 Portfolio Mix Top 50: Evergreen Core / Rising Seasonal / Breakout Micro-Trend with
    Q1 OOD `75%/25%` rollover + diversity caps + inline-photo single-file HTML Gallery.
"""
from __future__ import annotations

import argparse
import base64
import json
import pickle
import re
import sys
import time
from datetime import datetime, timedelta
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(r"C:\dataproduct")
OUT_DIR = ROOT / "KBTBridgeTrain_v5"
INFER_OUT_DIR = OUT_DIR / "infer_outputs"
INFER_OUT_DIR.mkdir(parents=True, exist_ok=True)
IMG_DIR = ROOT / "data" / "product_images"
INFER_CSV = ROOT / "data" / "camoucat_crawl" / "data_infer.csv"
TREND_PACK = ROOT / "Agent" / "seasonal_trend_packs.json"
BUNDLE_PKL = OUT_DIR / "v5_temporal_bundle.pkl"
EMB_NPZ = OUT_DIR / "embeddings_v5_multimodal.npz"

if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))
if str(ROOT / "KBTBridgeTrain") not in sys.path:
    sys.path.insert(0, str(ROOT / "KBTBridgeTrain"))
if str(ROOT / "Agent") not in sys.path:
    sys.path.insert(0, str(ROOT / "Agent"))

from train_kbt_bridge_v4 import detect_category_v4, norm_name
from train_kbt_v5_temporal import (
    HARD_CUTOFF_DAYS,
    LEAD_TIME_DAYS,
    compute_est_fulfill_usd,
    detect_holiday_tag,
    doy_from_dt,
    holiday_hard_cutoff,
    holiday_weights_g,
    predict_engine_a,
    predict_engine_b,
)


def strip_brand_tokens(title: str) -> str:
    s = re.sub(r"[^a-z0-9\s]", " ", str(title or "").lower())
    s = re.sub(r"\b(shein|romwe|dazy|lune|ezwear|mod|vcay|privé|prive|icon|sxy|baewatch|babe|aloruh|lumigal|douciu|women|womens|woman)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def fuzzy_dedup_top(df_sorted: pd.DataFrame, sim_thr: float = 0.78, price_close: float = 0.22, limit_scan: int = 800) -> pd.DataFrame:
    """Brand-stripped fuzzy clone deduplication (Layer 3 Gate)."""
    kept_idx: List[int] = []
    kept_sigs: List[tuple[str, float]] = []
    for idx, r in df_sorted.head(limit_scan).iterrows():
        sig = strip_brand_tokens(r["title_clean"])
        p_raw = r.get("est_fulfill_usd", r.get("ref_price_usd", 12.0))
        p = float(p_raw) if pd.notna(p_raw) else 12.0
        dup = False
        for prev_sig, prev_p in kept_sigs:
            if prev_p > 0 and abs(p - prev_p) / max(p, prev_p) <= price_close:
                if SequenceMatcher(None, sig[:90], prev_sig[:90]).ratio() >= sim_thr:
                    dup = True
                    break
        if not dup:
            kept_idx.append(idx)
            kept_sigs.append((sig, p))
    return df_sorted.loc[kept_idx].copy()


def encode_thumb_b64(gid: str) -> str:
    p = IMG_DIR / f"{gid}.jpg"
    if not p.is_file():
        return ""
    try:
        return "data:image/jpeg;base64," + base64.b64encode(p.read_bytes()).decode("ascii")
    except Exception:
        return ""


def render_gallery_html(rows: List[Dict[str, Any]], meta: Dict[str, Any]) -> str:
    js_rows = json.dumps(rows, ensure_ascii=False)
    js_meta = json.dumps(meta, ensure_ascii=False)
    return f"""<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>KBT-TrendPulse v5.0 — Top 50 Multimodal + Temporal Gallery</title>
  <script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
</head>
<body class="bg-[var(--background)] text-[var(--foreground)] antialiased m-0 p-0">
  <div class="max-w-7xl mx-auto px-3 sm:px-6 py-4 space-y-4">
    <header class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-3">
      <div class="flex flex-wrap items-start justify-between gap-2">
        <div>
          <div class="flex flex-wrap gap-1.5 items-center mb-1">
            <span class="px-2.5 py-0.5 rounded-full text-xs font-mono font-semibold bg-[var(--primary)] text-[var(--primary-foreground)]">KBT-TrendPulse v5.0</span>
            <span class="px-2 py-0.5 rounded-full text-xs font-mono border border-[var(--border)]">Marqo-FashionSigLIP Multimodal (Img+Txt 768-d)</span>
            <span id="ood-badge" class="px-2 py-0.5 rounded-full text-xs font-mono border border-[var(--warning)] text-[var(--warning)]"></span>
          </div>
          <h1 class="text-lg font-semibold">Top 50 Sản Phẩm Đề Xuất — Cửa Sổ Bán <span id="win-lbl" class="font-mono text-[var(--primary)]"></span></h1>
          <p id="sub-lbl" class="text-xs text-[var(--muted-foreground)] mt-0.5"></p>
        </div>
        <div class="flex flex-wrap gap-1.5 text-xs">
          <select id="f-bucket" class="px-2.5 py-1.5 rounded-lg bg-[var(--background)] border border-[var(--border)]">
            <option value="ALL">Tất cả Bucket</option>
            <option value="Evergreen Core">Evergreen Core</option>
            <option value="Rising Seasonal">Rising Seasonal</option>
            <option value="Breakout Micro-Trend">Breakout Micro-Trend</option>
          </select>
          <select id="f-cat" class="px-2.5 py-1.5 rounded-lg bg-[var(--background)] border border-[var(--border)]">
            <option value="ALL">Tất cả Ngành hàng</option>
          </select>
        </div>
      </div>
      <div id="kpi-bar" class="grid grid-cols-2 sm:grid-cols-5 gap-2 pt-2 border-t border-[var(--border)] text-xs"></div>
    </header>
    <div id="grid" class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-3"></div>
  </div>
  <script>
    const ROWS = {js_rows};
    const META = {js_meta};
    const $ = id => document.getElementById(id);
    $("win-lbl").textContent = `${{META.window_start}} → ${{META.window_end}} (Lead-Time ${{META.lead_time_days}}d)`;
    $("sub-lbl").textContent = `Ngày infer: ${{META.as_of}} · Đã quét ${{META.pool_total.toLocaleString()}} SKUs → qua Gate & Dedup: ${{META.pool_clean.toLocaleString()}} SKUs · α(W) = ${{META.alpha_mean}}`;
    $("ood-badge").textContent = META.is_q1_ood ? "Q1 OOD Active -> Hybrid External Prior + 75/25 Rollover" : `Internal KBT Active (α=${{META.alpha_mean}})`;

    const kpis = [
      ["Top 50 Evergeen", META.mix["Evergreen Core"] || 0],
      ["Rising Seasonal", META.mix["Rising Seasonal"] || 0],
      ["Breakout Trend", META.mix["Breakout Micro-Trend"] || 0],
      ["TB P(Net Winner)", `${{META.avg_pwin_cal}}%`],
      ["TB Rủi ro Hoàn", `${{META.avg_pret}}%`],
    ];
    $("kpi-bar").innerHTML = kpis.map(([l, v]) => `
      <div class="p-2 rounded-lg bg-[var(--content)] border border-[var(--border)]">
        <div class="text-[var(--muted-foreground)]">${{l}}</div>
        <div class="text-sm font-mono font-semibold mt-0.5">${{v}}</div>
      </div>
    `).join("");

    [...new Set(ROWS.map(r => r.cat))].sort().forEach(c => {{
      const o = document.createElement("option"); o.value = c; o.textContent = c; $("f-cat").appendChild(o);
    }});
    ["f-bucket", "f-cat"].forEach(id => $(id).addEventListener("change", render));

    function render() {{
      const b = $("f-bucket").value, c = $("f-cat").value;
      const list = ROWS.filter(r => (b === "ALL" || r.bucket === b) && (c === "ALL" || r.cat === c));
      $("grid").innerHTML = list.map(r => `
        <article class="bg-[var(--card)] border border-[var(--border)] rounded-xl overflow-hidden flex flex-col">
          <div class="relative aspect-[3/4] bg-[var(--content)] overflow-hidden">
            ${{r.img_b64 ? `<img src="${{r.img_b64}}" alt="${{r.goods_id}}" class="w-full h-full object-cover" />` : `<div class="w-full h-full flex items-center justify-center text-xs text-[var(--muted-foreground)]">No image</div>`}}
            <span class="absolute top-2 left-2 px-2 py-0.5 rounded-md text-xs font-mono font-bold bg-[var(--background)]/90 border border-[var(--border)]">#${{r.rank}}</span>
            <span class="absolute top-2 right-2 px-2 py-0.5 rounded-md text-[11px] font-semibold bg-[var(--primary)] text-[var(--primary-foreground)]">${{r.bucket}}</span>
          </div>
          <div class="p-3 space-y-2 flex-1 flex flex-col justify-between text-xs">
            <div class="space-y-1">
              <div class="flex justify-between text-[var(--muted-foreground)] font-mono">
                <span>${{r.cat}}</span><span>SHEIN $${{r.price.toFixed(2)}}</span>
              </div>
              <a href="${{r.url}}" target="_blank" class="font-medium text-[var(--link)] hover:underline line-clamp-2">${{r.title}}</a>
            </div>
            <div class="grid grid-cols-3 gap-1 pt-2 border-t border-[var(--border)] font-mono text-[11px]">
              <div><div class="text-[var(--muted-foreground)]">Final</div><div class="font-bold text-[var(--primary)]">${{r.final_score.toFixed(3)}}</div></div>
              <div><div class="text-[var(--muted-foreground)]">P_win</div><div class="font-bold text-[var(--success)]">${{(r.pwin_cal*100).toFixed(1)}}%</div></div>
              <div><div class="text-[var(--muted-foreground)]">Lift / Ret</div><div>${{r.seasonal_lift.toFixed(2)}}× · ${{(r.pret*100).toFixed(0)}}%</div></div>
            </div>
            ${{r.top_gt_kw ? `<div class="text-[11px] text-[var(--muted-foreground)] truncate">Trend: ${{r.top_gt_kw}} (sim=${{r.top_gt_sim.toFixed(2)}})</div>` : ""}}
          </div>
        </article>
      `).join("");
    }}
    render();
  </script>
</body>
</html>"""


def is_kw_active_for_month(season_type: str, target_month: int) -> Tuple[bool, float]:
    """Filter & weight Google Trends keywords strictly by target selling month (1..12)."""
    st = str(season_type or "").lower()
    if "evergreen" in st:
        if "valentine" in st:
            return True, (1.25 if target_month in (1, 2) else 0.90)
        return True, 1.00
    if "valentine" in st:
        return (target_month in (1, 2)), (1.35 if target_month in (1, 2) else 0.0)
    if "winter" in st and "spring" in st:
        return (target_month in (1, 2, 3, 4, 11, 12)), (1.15 if target_month in (1, 2, 3) else 0.85)
    if "winter" in st or "christmas" in st or "holiday" in st:
        return (target_month in (11, 12, 1)), (1.20 if target_month in (11, 12) else (0.95 if target_month == 1 else 0.0))
    if "spring" in st or "resort" in st or "easter" in st:
        return (target_month in (2, 3, 4, 5)), (1.20 if target_month in (3, 4) else 0.90)
    if "summer" in st or "beach" in st or "swim" in st:
        return (target_month in (4, 5, 6, 7, 8)), (1.25 if target_month in (5, 6, 7) else 0.85)
    if "fall" in st or "autumn" in st:
        return (target_month in (8, 9, 10, 11)), 1.15
    if "halloween" in st:
        return (target_month in (9, 10)), (1.40 if target_month == 10 else 1.15)
    return True, 0.95


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--as-of", default="2026-12-30", help="Inference/List date YYYY-MM-DD (list = start selling immediately)")
    ap.add_argument("--lead-time-days", type=int, default=0, help="Lead time offset in days (default 0: list = sell immediately)")
    ap.add_argument("--hard-cutoff-days", type=int, default=10, help="Min days before hard holiday for customer delivery")
    ap.add_argument("--bundle", default=str(OUT_DIR / "v5_mm_temporal_bundle.pkl"), help="Path to trained v5 bundle pkl")
    ap.add_argument("--emb-npz", default=str(EMB_NPZ), help="Path to embeddings npz")
    ap.add_argument("--tag", default="v5_mm", help="Output filename tag")
    args = ap.parse_args()

    t0 = time.time()
    as_of_dt = pd.Timestamp(args.as_of)
    win_start = as_of_dt + timedelta(days=args.lead_time_days)
    win_end = win_start + timedelta(days=30)
    target_month = win_start.month

    with Path(args.bundle).open("rb") as f:
        bundle = pickle.load(f)
    npz = np.load(Path(args.emb_npz), allow_pickle=True)

    df = pd.read_csv(INFER_CSV, dtype=str)
    df["goods_id"] = df["goods_id"].astype(str).str.strip()
    id_to_idx = {str(g): i for i, g in enumerate(npz["infer_ids"].tolist())}
    df = df[df["goods_id"].isin(id_to_idx)].drop_duplicates("goods_id").reset_index(drop=True)
    e_idx = np.array([id_to_idx[g] for g in df["goods_id"].tolist()], dtype=np.int32)

    E_mm = npz["infer_mm"][e_idx].astype(np.float32)
    E_txt = npz["infer_txt"][e_idx].astype(np.float32)

    df["title_clean"] = df["title"].fillna("").astype(str).str.strip()
    df["ref_price_usd"] = pd.to_numeric(df["price"], errors="coerce").fillna(12.0)
    df["shein_price"] = pd.to_numeric(df["price"], errors="coerce")
    df["shein_original_price"] = pd.to_numeric(df.get("original_price", np.nan), errors="coerce")
    df["shein_brand"] = df.get("brand", "").fillna("").astype(str)
    df["shein_n_sizes"] = df.get("sizes", "").fillna("").apply(lambda s: len([x for x in str(s).split("|") if x.strip()]) or np.nan)
    df["shein_n_colors"] = df.get("colors", "").fillna("").apply(lambda s: len([x for x in str(s).split("|") if x.strip()]) or np.nan)
    df["shein_n_gallery_imgs"] = df.get("images", "").fillna("").apply(lambda s: len([x for x in str(s).split("|") if x.strip()]) or np.nan)
    df["has_shein_enrich"] = 1
    df["modality_flag"] = npz["infer_has_img"][e_idx].astype(np.int8)
    df["cos_img_txt"] = npz["infer_cos_it"][e_idx].astype(np.float32)
    pil = npz["infer_pil"][e_idx].astype(np.float32)
    df["vis_resolution_mp"] = pil[:, 0]
    df["vis_aspect_ratio"] = pil[:, 1]
    df["vis_brightness_mean"] = pil[:, 2]
    df["vis_bg_clutter_score"] = pil[:, 3]
    df["cat"] = df["title_clean"].map(detect_category_v4)

    # Layer 4: Engine A + Engine B (PA1+PA3 clean-price mode: is_infer=True)
    df["est_fulfill_usd"] = compute_est_fulfill_usd(df, is_infer=True)
    pa = predict_engine_a(bundle["engine_a"], df, E_mm, E_txt, is_infer=True)
    as_of_arr = np.full(len(df), as_of_dt, dtype="datetime64[ns]")
    pb = predict_engine_b(
        bundle["engine_b"], df, E_mm, E_txt, as_of_arr,
        is_backtest=False, lead_time_days=args.lead_time_days, hard_cutoff_days=args.hard_cutoff_days, is_infer=True,
    )

    # Enrich with Time-Conditioned Live Google Trends 52w SigLIP matching (ONLY active keywords for target_month!)
    kw_texts = npz["kw_texts"].tolist()
    kw_emb = npz["kw_emb"].astype(np.float32)
    top_gt_kw = [""] * len(df)
    top_gt_sim = np.zeros(len(df), dtype=np.float32)
    gt_boost = np.zeros(len(df), dtype=np.float32)
    active_kw_list: List[str] = []
    if len(kw_texts) > 0 and TREND_PACK.is_file():
        tp = json.loads(TREND_PACK.read_text(encoding="utf-8"))
        kw_meta = {str(k["keyword"]): k for k in (tp.get("keyword_signals") or [])}
        active_indices: List[int] = []
        active_weights: List[float] = []
        for j, kw in enumerate(kw_texts):
            km = kw_meta.get(kw, {})
            ok_m, w_m = is_kw_active_for_month(km.get("season_type", ""), target_month)
            if ok_m:
                active_indices.append(j)
                active_weights.append(w_m)
                active_kw_list.append(kw)
        if active_indices:
            sub_emb = kw_emb[active_indices]
            sims_kw = E_txt @ sub_emb.T  # Same-modality text-to-text!
            best_local = np.argmax(sims_kw, axis=1)
            best_s = sims_kw[np.arange(len(df)), best_local]
            for i in range(len(df)):
                if best_s[i] >= 0.28:
                    loc_j = int(best_local[i])
                    kw = kw_texts[active_indices[loc_j]]
                    w_m = active_weights[loc_j]
                    top_gt_kw[i] = kw
                    top_gt_sim[i] = float(best_s[i])
                    km = kw_meta.get(kw, {})
                    met = km.get("metrics") or {}
                    yoy_r = float(met.get("gt_yoy_ratio") or 1.0)
                    yoy_fut = float(met.get("yoy_future_demand_ratio") or 1.0)
                    burst = float(met.get("gt_multiscale_burst") or 1.0)
                    lc = str(met.get("lifecycle") or "")
                    if lc in ("RISING_SEASONAL", "EMERGING", "BREAKOUT") or yoy_r >= 1.15 or yoy_fut >= 1.15 or burst >= 1.15:
                        gt_boost[i] = min(
                            0.25,
                            w_m * (0.08 * max(0.0, yoy_r - 0.95) + 0.08 * max(0.0, burst - 0.95) + (0.06 if lc in ("RISING_SEASONAL", "EMERGING") else 0.0)),
                        )

    df["pwin_raw"] = pa["pwin_raw"]
    df["pwin_cal"] = pa["pwin_cal"]
    df["eprof_raw"] = pa["eprof_raw"]
    df["pret_raw"] = pa["pret_raw"]
    df["evergreen_base"] = pa["evergreen_base"]
    df["seasonal_lift"] = np.clip(pb["seasonal_lift"] * (1.0 + gt_boost), 0.10, 2.50) * pb["h_cut"]
    df["final_score"] = df["evergreen_base"] * df["seasonal_lift"]
    df["alpha"] = pb["alpha"]
    df["is_ood"] = pb["is_ood"]
    df["h_cut"] = pb["h_cut"]
    df["off_season"] = pb["off_season"]
    df["top_gt_kw"] = top_gt_kw
    df["top_gt_sim"] = top_gt_sim

    # Layer 3 Gate: drop non-apparel & expired holidays; KEEP <$12 SHEIN prices (ECONOMICS_UNKNOWN)!
    clean = df[(df["cat"] != "Trang trí / quà") & (df["h_cut"] > 0.0) & (df["off_season"] == 0)].copy()
    clean = clean.sort_values("final_score", ascending=False)
    deduped = fuzzy_dedup_top(clean, sim_thr=0.78, price_close=0.22, limit_scan=900)

    # Layer 5 Portfolio Mix with Q1 OOD 75%/25% rollover + diversity cap (max 11/cat)
    is_q1_ood = bool(deduped["is_ood"].mean() > 0.5)
    cap_per_cat = 11
    selected: List[Dict[str, Any]] = []
    cat_counts: Dict[str, int] = {}
    used_ids: set[str] = set()

    def try_pick(sub_df: pd.DataFrame, bucket_name: str, quota: int) -> int:
        picked = 0
        for _, r in sub_df.iterrows():
            if picked >= quota or len(selected) >= 50:
                break
            gid = r["goods_id"]
            if gid in used_ids:
                continue
            c = r["cat"]
            if cat_counts.get(c, 0) >= cap_per_cat:
                continue
            used_ids.add(gid)
            cat_counts[c] = cat_counts.get(c, 0) + 1
            picked += 1
            selected.append({
                "rank": len(selected) + 1,
                "bucket": bucket_name,
                "goods_id": gid,
                "title": r["title_clean"],
                "cat": c,
                "price": round(float(r["ref_price_usd"]), 2),
                "final_score": round(float(r["final_score"]), 4),
                "evergreen_base": round(float(r["evergreen_base"]), 4),
                "seasonal_lift": round(float(r["seasonal_lift"]), 3),
                "pwin_cal": round(float(r["pwin_cal"]), 4),
                "pret": round(float(r["pret_raw"]), 4),
                "has_img": int(r["modality_flag"]),
                "top_gt_kw": r["top_gt_kw"],
                "top_gt_sim": round(float(r["top_gt_sim"]), 3),
                "url": f"https://us.shein.com/product-p-{gid}.html",
                "img_b64": encode_thumb_b64(gid),
            })
        return picked

    # 1. Rising Seasonal (target 18, rollover empty slots 75% Evergreen / 25% Breakout if Q1 OOD)
    rs_cand = deduped[deduped["seasonal_lift"] >= 1.15]
    n_rs = try_pick(rs_cand, "Rising Seasonal", 18)
    roll = max(0, 18 - n_rs)
    q_break = 7 + (int(round(roll * 0.25)) if is_q1_ood else 0)
    q_ever = 50 - n_rs - q_break

    # 2. Breakout Micro-Trend
    br_cand = deduped[(deduped["top_gt_sim"] >= 0.30) & (deduped["pret_raw"] <= 0.285)]
    n_br = try_pick(br_cand, "Breakout Micro-Trend", q_break)

    # 3. Evergreen Core (fill remaining)
    n_ev = try_pick(deduped, "Evergreen Core", 50 - len(selected))

    # Overflow fallback if still < 50
    if len(selected) < 50:
        cap_per_cat = 20
        try_pick(deduped, "Evergreen Core", 50 - len(selected))

    # Re-rank 1..50 by final_score
    selected.sort(key=lambda x: -x["final_score"])
    for idx, x in enumerate(selected, 1):
        x["rank"] = idx

    mix_counts: Dict[str, int] = {}
    for x in selected:
        mix_counts[x["bucket"]] = mix_counts.get(x["bucket"], 0) + 1

    meta = {
        "tag": args.tag,
        "as_of": args.as_of,
        "lead_time_days": args.lead_time_days,
        "window_start": win_start.strftime("%Y-%m-%d"),
        "window_end": win_end.strftime("%Y-%m-%d"),
        "active_keywords_used": len(active_kw_list),
        "pool_total": int(len(df)),
        "pool_clean": int(len(deduped)),
        "is_q1_ood": is_q1_ood,
        "alpha_mean": round(float(deduped["alpha"].mean()), 3),
        "mix": mix_counts,
        "avg_pwin_cal": round(float(np.mean([x["pwin_cal"] for x in selected]) * 100.0), 1),
        "avg_pret": round(float(np.mean([x["pret"] for x in selected]) * 100.0), 1),
        "cats": pd.Series([x["cat"] for x in selected]).value_counts().to_dict(),
    }

    # Save ALL inference outputs cleanly into ONE unified folder: KBTBridgeTrain_v5/infer_outputs/
    df.drop(columns=["shein_brand"], errors="ignore").to_csv(INFER_OUT_DIR / f"infer_{args.tag}_all_scored.csv", index=False, encoding="utf-8-sig")
    (INFER_OUT_DIR / f"infer_{args.tag}_top50.json").write_text(json.dumps({"meta": meta, "top50": [{k: v for k, v in x.items() if k != "img_b64"} for x in selected]}, ensure_ascii=False, indent=2), encoding="utf-8")
    html = render_gallery_html(selected, meta)
    out_html = INFER_OUT_DIR / f"infer_top50_{args.tag}_gallery.html"
    out_html.write_text(html, encoding="utf-8")
    print(
        f"[v5-Infer:{args.tag}] DONE in {time.time()-t0:.1f}s | Window={meta['window_start']}->{meta['window_end']} "
        f"| ActiveKWs={len(active_kw_list)}/{len(kw_texts)} | OOD={is_q1_ood} | Mix={mix_counts} | Cats={meta['cats']} -> {out_html}",
        flush=True,
    )


if __name__ == "__main__":
    main()
