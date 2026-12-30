"""Live v4 Inference on 5,149 SKUs (data_infer.csv) using `KBTBridgeTrain/v4_bridge_bundle.pkl`.

Outputs strictly inside `C:\dataproduct\KBTBridgeTrain\`:
  - infer_all_5149_v4.csv
  - infer_top50_v4.csv
  - infer_top50_v4.json
  - top50_v4_images/<goods_id>.jpg (50 real product photos)
  - infer_top50_v4_gallery.html (standalone base64 HTML gallery)
"""
from __future__ import annotations

import base64
import concurrent.futures
import io
import json
import pickle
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
OUT_DIR = ROOT / "KBTBridgeTrain"
IMG_DIR = OUT_DIR / "top50_v4_images"
INFER_CSV = ROOT / "data" / "camoucat_crawl" / "data_infer.csv"
EMB_NPZ = OUT_DIR / "embeddings_fashionsiglip.npz"
BUNDLE_PKL = OUT_DIR / "v4_bridge_bundle.pkl"

if str(ROOT / "Agent") not in sys.path:
    sys.path.insert(0, str(ROOT / "Agent"))
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

from dossier_builder import fuzzy_dedup_candidates
from live_infer_engine import brand_of
from train_kbt_bridge_v4 import batched_dense_knn, extract_tabular_features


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
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    dst = IMG_DIR / f"{gid}.jpg"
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


def build_v4_gallery_html(top50: List[Dict[str, Any]], stats: Dict[str, Any]) -> str:
    rows_js = json.dumps(top50, ensure_ascii=False)
    stats_js = json.dumps(stats, ensure_ascii=False)
    return f"""<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>KBTBridgeTrain v4 (31k SKUs + Marqo-FashionSigLIP) — Top 50 Gallery</title>
  <script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
  <style>
    .prod-card {{ transition: transform 150ms ease, border-color 150ms ease; }}
    .prod-card:hover {{ transform: translateY(-2px); border-color: var(--primary); }}
  </style>
</head>
<body class="bg-[var(--background)] text-[var(--foreground)] antialiased m-0 p-0">
  <div class="max-w-7xl mx-auto px-3 sm:px-6 py-4 sm:py-6 space-y-4">
    <header class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 sm:p-5 space-y-3">
      <div class="flex flex-wrap items-start justify-between gap-3">
        <div class="space-y-1">
          <div class="flex flex-wrap items-center gap-2">
            <span class="px-2.5 py-0.5 rounded-full text-xs font-mono font-semibold bg-[var(--primary)] text-[var(--primary-foreground)]">KBTBridgeTrain v4.0</span>
            <span class="px-2 py-0.5 rounded-full text-xs font-mono border border-[var(--border)] text-[var(--muted-foreground)]">Train 26.8k SKUs · Marqo-FashionSigLIP 768-d</span>
            <span class="px-2 py-0.5 rounded-full text-xs font-mono border border-[var(--success)] text-[var(--success)]">Top 50 / 5,149 SKUs</span>
          </div>
          <h1 class="text-lg sm:text-xl font-semibold">Top 50 Sản Phẩm Đề Xuất Bởi Mô Hình v4 (Train 31k KBT Bridge)</h1>
          <p id="meta" class="text-xs sm:text-sm text-[var(--muted-foreground)]"></p>
        </div>
        <div id="kpis" class="grid grid-cols-2 sm:grid-cols-4 gap-2 text-center"></div>
      </div>
      <div class="flex flex-wrap items-center gap-2 pt-2 border-t border-[var(--border)] text-xs">
        <input id="q" type="text" placeholder="Tìm theo tên, goods_id, danh mục..." class="flex-1 min-w-[200px] px-3 py-1.5 rounded-lg bg-[var(--background)] border border-[var(--border)] text-[var(--foreground)]" />
        <select id="f-cat" class="px-2.5 py-1.5 rounded-lg bg-[var(--background)] border border-[var(--border)] text-[var(--foreground)]"><option value="ALL">Tất cả Danh mục</option></select>
        <select id="f-grp" class="px-2.5 py-1.5 rounded-lg bg-[var(--background)] border border-[var(--border)] text-[var(--foreground)]">
          <option value="ALL">Tất cả Nguồn crawl</option>
          <option value="women_clothing_recommend">Women Clothing (2.396)</option>
          <option value="sweet_sheer_embroidered_bra">Bra / Lingerie (2.753)</option>
        </select>
        <select id="f-sort" class="px-2.5 py-1.5 rounded-lg bg-[var(--background)] border border-[var(--border)] text-[var(--foreground)]">
          <option value="rank">Rank v4 (#1→#50)</option>
          <option value="nw">Xác suất Net Winner cao nhất</option>
          <option value="ret">Hoàn dự báo thấp nhất</option>
          <option value="price_asc">Giá SHEIN tăng dần</option>
        </select>
      </div>
    </header>
    <div id="cnt" class="text-xs text-[var(--muted-foreground)] px-1"></div>
    <main id="grid" class="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-4 xl:grid-cols-5 gap-3.5"></main>
  </div>
  <script>
    const DATA = {rows_js};
    const STATS = {stats_js};
    const $ = id => document.getElementById(id);
    function init() {{
      $("meta").textContent = `Đầu vào: ${{STATS.total_input.toLocaleString()}} SKUs → Khử trùng: -${{STATS.clones_collapsed}} → Top 50 v4 (${{STATS.distinct_cats}} danh mục · Women Clothing: ${{STATS.n_women_clothing}} · Bra: ${{STATS.n_bra}} · Ảnh: ${{STATS.images_ok}}/50)`;
      const kpis = [
        ["Số danh mục", STATS.distinct_cats],
        ["Women Clothing", STATS.n_women_clothing],
        ["TB P(Net Winner)", `${{STATS.avg_p_nw}}%`],
        ["TB Hoàn dự báo", `${{STATS.avg_ret_pct}}%`],
      ];
      $("kpis").innerHTML = kpis.map(([l, v]) => `<div class="px-3 py-1.5 rounded-lg bg-[var(--content)] border border-[var(--border)]"><div class="text-xs text-[var(--muted-foreground)]">${{l}}</div><div class="text-sm font-mono font-semibold">${{v}}</div></div>`).join("");
      [...new Set(DATA.map(x => x.danh_muc))].sort().forEach(c => {{
        const o = document.createElement("option");
        o.value = c; o.textContent = `${{c}} (${{DATA.filter(x => x.danh_muc === c).length}})`;
        $("f-cat").appendChild(o);
      }});
      ["q", "f-cat", "f-grp", "f-sort"].forEach(id => {{ $(id).addEventListener("input", render); $(id).addEventListener("change", render); }});
      render();
    }}
    function render() {{
      const q = $("q").value.trim().toLowerCase(), cat = $("f-cat").value, grp = $("f-grp").value, s = $("f-sort").value;
      let rows = DATA.filter(x => (cat === "ALL" || x.danh_muc === cat) && (grp === "ALL" || x.group === grp) && (!q || `${{x.goods_id}} ${{x.title}} ${{x.danh_muc}} ${{x.top_trend_kw}}`.toLowerCase().includes(q)));
      if (s === "rank") rows.sort((a, b) => a.rank - b.rank);
      else if (s === "nw") rows.sort((a, b) => b.v4_p_nw_pct - a.v4_p_nw_pct);
      else if (s === "ret") rows.sort((a, b) => a.v4_pred_ret_pct - b.v4_pred_ret_pct);
      else if (s === "price_asc") rows.sort((a, b) => a.price_usd - b.price_usd);
      $("cnt").textContent = `Hiển thị ${{rows.length}} / ${{DATA.length}} sản phẩm Top 50 (v4)`;
      $("grid").innerHTML = rows.map(x => `
        <a href="${{x.url}}" target="_blank" rel="noopener noreferrer" class="prod-card bg-[var(--card)] border border-[var(--border)] rounded-xl overflow-hidden flex flex-col no-underline text-inherit">
          <div class="relative aspect-[3/4] bg-[var(--content)] overflow-hidden">
            <img src="${{x.img_b64 || x.main_image}}" alt="" loading="lazy" class="w-full h-full object-cover" />
            <span class="absolute top-2 left-2 px-2 py-0.5 rounded-md text-xs font-mono font-bold bg-[var(--background)]/90 border border-[var(--border)]">#${{x.rank}}</span>
            <span class="absolute top-2 right-2 px-2 py-0.5 rounded-md text-xs font-mono font-bold bg-[var(--primary)] text-[var(--primary-foreground)]">${{x.v4_score_100}}</span>
            <div class="absolute bottom-2 left-2 right-2 flex justify-between gap-1 text-xs font-mono">
              <span class="px-2 py-0.5 rounded-md bg-[var(--background)]/90 border border-[var(--border)]">$${{Number(x.price_usd).toFixed(2)}}</span>
              <span class="px-2 py-0.5 rounded-md bg-[var(--background)]/90 border border-[var(--border)]">${{x.shein_rating ? Number(x.shein_rating).toFixed(2)+'★' : 'N/A'}}</span>
            </div>
          </div>
          <div class="p-3 flex-1 flex flex-col justify-between gap-2 text-xs">
            <div class="space-y-1">
              <div class="flex flex-wrap gap-1">
                <span class="px-1.5 py-0.5 rounded border border-[var(--border)] text-[var(--muted-foreground)]">${{x.danh_muc}}</span>
                <span class="px-1.5 py-0.5 rounded bg-[var(--success)]/15 text-[var(--success)] font-mono">NW ${{x.v4_p_nw_pct}}%</span>
              </div>
              <div class="font-medium leading-snug line-clamp-2">${{x.title}}</div>
            </div>
            <div class="pt-2 border-t border-[var(--border)] space-y-0.5 font-mono text-[var(--muted-foreground)]">
              <div class="flex justify-between"><span>KNN-30 NW: ${{x.emb_knn_nw_pct}}%</span><span>Hoàn: ${{x.v4_pred_ret_pct}}%</span></div>
              <div class="truncate">Trend: ${{x.top_trend_kw}} (${{x.top_trend_cos}})</div>
            </div>
          </div>
        </a>
      `).join("");
    }}
    init();
  </script>
</body>
</html>"""


def main() -> None:
    t0 = time.time()
    with BUNDLE_PKL.open("rb") as f:
        b = pickle.load(f)
    npz = np.load(EMB_NPZ, allow_pickle=True)
    emb_map = {str(g): i for i, g in enumerate(npz["infer_ids"].tolist())}
    E_inf_all = npz["infer_emb"]
    kw_texts = [str(k) for k in npz["kw_texts"].tolist()]
    E_kw = npz["kw_emb"].astype(np.float32)

    df = pd.read_csv(INFER_CSV, dtype=str)
    df["goods_id"] = df["goods_id"].astype(str).str.strip()
    df["fulfill_price"] = df["price"].map(lambda x: max(0.5, _to_float(x) or 15.0))
    valid_idx = [emb_map.get(g, -1) for g in df["goods_id"].tolist()]
    mask = np.array([i >= 0 for i in valid_idx], dtype=bool)
    df = df[mask].reset_index(drop=True)
    E_q = E_inf_all[[i for i in valid_idx if i >= 0]].astype(np.float32)

    feat_df, _ = extract_tabular_features(df)
    feat_df["price_rel_cat"] = [p / max(1.0, b["cat_med_p"].get(dm, b["glob_med_p"])) for p, dm in zip(feat_df["fulfill_price"], feat_df["danh_muc"])]
    feat_df["price_z_cat"] = [(lp - b["cat_mean_lp"].get(dm, b["glob_mean_lp"])) / max(0.15, b["cat_std_lp"].get(dm, 0.4)) for lp, dm in zip(feat_df["log_price"], feat_df["danh_muc"])]

    q_svd = b["svd_emb"].transform(E_q)
    for j in range(32):
        feat_df[f"emb_svd_{j}"] = q_svd[:, j]

    Xtxt_q = sp_hstack([b["tf_word"].transform(feat_df["clean_text"]), b["tf_char"].transform(feat_df["clean_text"])]).tocsr()
    feat_df["brand_eb_nw"] = feat_df["thuong_hieu"].map(lambda x: b["b_map_full"].get(x, b["glob_nw"])).to_numpy()
    feat_df["dmkg_eb_nw"] = feat_df["dm_x_kg"].map(lambda x: b["dk_map_full"].get(x, b["glob_nw"])).to_numpy()
    feat_df["ridge_txt_prof"] = b["rg_txt_prof"].predict(Xtxt_q)
    feat_df["ridge_txt_ret"] = b["rg_txt_ret"].predict(Xtxt_q)
    feat_df["ridge_emb_nw"] = b["rg_emb_nw"].predict(E_q)
    feat_df["ridge_emb_prof"] = b["rg_emb_prof"].predict(E_q)
    feat_df["ridge_emb_ret"] = b["rg_emb_ret"].predict(E_q)

    k_nw, k_pr, k_rt, k_mx = batched_dense_knn(
        E_q, feat_df["log_price"].to_numpy(dtype=np.float32),
        b["ref_emb"].astype(np.float32), b["ref_lp"], b["ref_ynw"], b["ref_yprof"], b["ref_ref_cnt"], b["ref_ord_cnt"],
        b["glob_ret"], k=30,
    )
    feat_df["emb_knn_nw"] = k_nw
    feat_df["emb_knn_prof"] = k_pr
    feat_df["emb_knn_ret"] = k_rt
    feat_df["emb_knn_max_sim"] = k_mx
    feat_df["emb_sim_nw_cent"] = E_q @ b["cent_nw"]
    feat_df["emb_sim_trap_cent"] = E_q @ b["cent_trap"]
    feat_df["emb_cent_margin"] = feat_df["emb_sim_nw_cent"] - feat_df["emb_sim_trap_cent"]

    X_q = feat_df[b["full_cols"]]
    p_cls = b["cb_cls"].predict_proba(X_q)[:, 1]
    p_prof = b["cb_prof"].predict(X_q)
    p_ret = np.clip(b["cb_ret"].predict(X_q), 0.02, 0.70)

    def norm01(v: np.ndarray, q: Tuple[float, float]) -> np.ndarray:
        return np.clip((v - q[0]) / max(1e-9, q[1] - q[0]), 0.0, 1.0)

    raw_s = (0.55 * norm01(p_cls, b["q_cls"]) + 0.45 * norm01(p_prof, b["q_prof"])) * np.clip(1.0 - 0.65 * p_ret, 0.35, 1.0)
    score100 = np.round(norm01(raw_s, b["q_raw"]) * 100.0, 1)

    # Trend keyword cosine match (Marqo-FashionSigLIP 768-d)
    if len(E_kw):
        S_kw = E_q @ E_kw.T
        best_kw_i = np.argmax(S_kw, axis=1)
        best_kw_cos = S_kw[np.arange(len(E_q)), best_kw_i]
        top_kw_list = [kw_texts[int(i)] for i in best_kw_i]
    else:
        best_kw_cos = np.zeros(len(E_q))
        top_kw_list = [""] * len(E_q)

    df["danh_muc"] = feat_df["danh_muc"]
    df["v4_raw_score"] = raw_s
    df["v4_score_100"] = score100
    df["v4_p_nw_pct"] = np.round(p_cls * 100.0, 1)
    df["v4_pred_ret_pct"] = np.round(p_ret * 100.0, 1)
    df["emb_knn_nw_pct"] = np.round(k_nw * 100.0, 1)
    df["top_trend_kw"] = top_kw_list
    df["top_trend_cos"] = np.round(best_kw_cos, 3)

    # Fuzzy dedup
    cands = []
    for idx, r in df.sort_values("v4_raw_score", ascending=False).iterrows():
        cands.append({"id": r["goods_id"], "name": r["title"], "gia_ban_tb": float(r["fulfill_price"]), "brand": brand_of(r["title"]), "row_idx": idx})
    deduped = fuzzy_dedup_candidates(cands, sim_threshold=0.78)
    clones = len(cands) - len(deduped)
    clean_df = df.loc[[c["row_idx"] for c in deduped]].reset_index(drop=True)
    clean_df.to_csv(OUT_DIR / "infer_all_5149_v4.csv", index=False, encoding="utf-8-sig")

    # Select Top 50
    top50_df = clean_df.head(50).copy().reset_index(drop=True)
    top50_rows: List[Dict[str, Any]] = []
    for i, r in top50_df.iterrows():
        top50_rows.append({
            "rank": i + 1,
            "goods_id": str(r["goods_id"]),
            "title": str(r["title"]),
            "group": str(r.get("group") or ""),
            "danh_muc": str(r["danh_muc"]),
            "shein_category": str(r.get("category") or ""),
            "price_usd": float(r["fulfill_price"]),
            "shein_rating": _to_float(r.get("rating")),
            "shein_reviews": _to_int(r.get("review_count")),
            "v4_score_100": float(r["v4_score_100"]),
            "v4_p_nw_pct": float(r["v4_p_nw_pct"]),
            "v4_pred_ret_pct": float(r["v4_pred_ret_pct"]),
            "emb_knn_nw_pct": float(r["emb_knn_nw_pct"]),
            "top_trend_kw": str(r["top_trend_kw"]),
            "top_trend_cos": float(r["top_trend_cos"]),
            "main_image": str(r.get("main_image") or "").strip(),
            "url": str(r.get("url") or "").strip(),
        })

    print(f"[v4-Infer] Downloading 50 real product images...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        img_map = {gid: (lp, b64) for gid, lp, b64 in ex.map(lambda x: _download_thumb(x["goods_id"], x["main_image"]), top50_rows)}
    imgs_ok = 0
    for it in top50_rows:
        lp, b64 = img_map.get(it["goods_id"], (None, None))
        it["img_b64"] = b64
        if b64:
            imgs_ok += 1

    pd.DataFrame([{k: v for k, v in x.items() if k != "img_b64"} for x in top50_rows]).to_csv(
        OUT_DIR / "infer_top50_v4.csv", index=False, encoding="utf-8-sig"
    )
    stats = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "total_input": int(len(df)),
        "clones_collapsed": int(clones),
        "distinct_cats": int(len({x["danh_muc"] for x in top50_rows})),
        "n_women_clothing": int(sum(1 for x in top50_rows if x["group"] == "women_clothing_recommend")),
        "n_bra": int(sum(1 for x in top50_rows if x["group"] == "sweet_sheer_embroidered_bra")),
        "avg_p_nw": round(float(np.mean([x["v4_p_nw_pct"] for x in top50_rows])), 1),
        "avg_ret_pct": round(float(np.mean([x["v4_pred_ret_pct"] for x in top50_rows])), 1),
        "images_ok": imgs_ok,
        "by_cat": {k: sum(1 for x in top50_rows if x["danh_muc"] == k) for k in sorted({x["danh_muc"] for x in top50_rows})},
    }
    (OUT_DIR / "infer_top50_v4.json").write_text(
        json.dumps({"stats": stats, "top50": [{k: v for k, v in x.items() if k != "img_b64"} for x in top50_rows]}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (OUT_DIR / "infer_top50_v4_gallery.html").write_text(build_v4_gallery_html(top50_rows, stats), encoding="utf-8")
    print(f"[v4-Infer] DONE in {time.time()-t0:.1f}s | Stats={stats}")


if __name__ == "__main__":
    main()
