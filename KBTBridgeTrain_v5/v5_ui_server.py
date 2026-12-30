r"""KBT-TrendPulse v5.0 — Interactive Live Inference Web UI Server (Port 8766).

Pre-loads `v5_mm_temporal_bundle.pkl` + `embeddings_v5_multimodal.npz` + `data_infer.csv` (5,149 SKUs)
and caches time-invariant Engine A predictions in RAM so changing Date (`as_of`, default Lead-Time = 0:
list = start selling immediately!), Top K, Category, Bucket, or Price re-ranks all 5,149 SKUs in < 1s!

Run:
  C:\dataproduct\.venv\Scripts\python.exe -u -X utf8 C:\dataproduct\KBTBridgeTrain_v5\v5_ui_server.py
Open:
  http://127.0.0.1:8766
"""
from __future__ import annotations

import csv
import io
import json
import pickle
import subprocess
import sys
import threading
import time
import urllib.parse
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT = Path(r"C:\dataproduct")
OUT_DIR = ROOT / "KBTBridgeTrain_v5"
IMG_DIR = ROOT / "data" / "product_images"
INFER_CSV = ROOT / "data" / "camoucat_crawl" / "data_infer.csv"
TREND_PACK = ROOT / "Agent" / "seasonal_trend_packs.json"
BUNDLE_PKL = OUT_DIR / "v5_1_mm_temporal_bundle.pkl"
if not BUNDLE_PKL.is_file():
    BUNDLE_PKL = OUT_DIR / "v5_mm_temporal_bundle.pkl"
INFER_OUT_DIR = OUT_DIR / "infer_outputs"
INFER_OUT_DIR.mkdir(parents=True, exist_ok=True)
EMB_NPZ = OUT_DIR / "embeddings_v5_multimodal.npz"
UI_HTML = OUT_DIR / "ui_index.html"

if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))
if str(ROOT / "KBTBridgeTrain") not in sys.path:
    sys.path.insert(0, str(ROOT / "KBTBridgeTrain"))
if str(ROOT / "Agent") not in sys.path:
    sys.path.insert(0, str(ROOT / "Agent"))

from infer_v5_top50 import fuzzy_dedup_top, is_kw_active_for_month
from train_kbt_bridge_v4 import detect_category_v4
from train_kbt_v5_temporal import compute_est_fulfill_usd, predict_engine_a, predict_engine_b


class V5LiveEngineState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.refreshing_trends = False
        self.last_refresh_msg = ""
        t0 = time.time()
        print("[v5-UI] Loading Multimodal v5.0 bundle + 5,149 data_infer SKUs...", flush=True)
        with BUNDLE_PKL.open("rb") as f:
            self.bundle = pickle.load(f)
        npz = np.load(EMB_NPZ, allow_pickle=True)

        df = pd.read_csv(INFER_CSV, dtype=str)
        df["goods_id"] = df["goods_id"].astype(str).str.strip()
        id_to_idx = {str(g): i for i, g in enumerate(npz["infer_ids"].tolist())}
        df = df[df["goods_id"].isin(id_to_idx)].drop_duplicates("goods_id").reset_index(drop=True)
        e_idx = np.array([id_to_idx[g] for g in df["goods_id"].tolist()], dtype=np.int32)

        self.E_mm = npz["infer_mm"][e_idx].astype(np.float32)
        self.E_txt = npz["infer_txt"][e_idx].astype(np.float32)
        self.kw_texts = npz["kw_texts"].tolist()
        self.kw_emb = npz["kw_emb"].astype(np.float32)

        df["title_clean"] = df["title"].fillna("").astype(str).str.strip()
        df["shein_price"] = pd.to_numeric(df["price"], errors="coerce")
        df["ref_price_usd"] = df["shein_price"]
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

        # Precompute time-invariant Engine A ONCE (PA1+PA3 clean-price mode: is_infer=True)!
        df["est_fulfill_usd"] = compute_est_fulfill_usd(df, is_infer=True)
        df["price_pct_in_cat"] = df.groupby("cat")["est_fulfill_usd"].rank(pct=True).astype(np.float32)
        pa = predict_engine_a(self.bundle["engine_a"], df, self.E_mm, self.E_txt, is_infer=True)
        df["pwin_raw"] = pa["pwin_raw"]
        df["pwin_cal"] = pa["pwin_cal"]
        df["eprof_raw"] = pa["eprof_raw"]
        df["pret_raw"] = pa["pret_raw"]
        df["evergreen_base"] = pa["evergreen_base"]
        self.df_base = df
        self.categories = sorted(df["cat"].unique().tolist())

        # Precompute text-to-kw cosine matrix (5149 x 26)
        self.sims_kw_all = (self.E_txt @ self.kw_emb.T) if len(self.kw_texts) > 0 else np.zeros((len(df), 0), dtype=np.float32)
        self.eb_cache: Dict[tuple[str, int, int], Dict[str, np.ndarray]] = {}
        self.trend_pack = self._load_trend_pack()
        print(f"[v5-UI] Ready in {time.time()-t0:.1f}s | {len(df):,} SKUs pre-scored with Engine A!", flush=True)

    def _load_trend_pack(self) -> Dict[str, Any]:
        if TREND_PACK.is_file():
            return json.loads(TREND_PACK.read_text(encoding="utf-8"))
        return {}

    def get_meta(self) -> Dict[str, Any]:
        tp = self.trend_pack
        kws = []
        for k in (tp.get("keyword_signals") or []):
            m = k.get("metrics") or {}
            kws.append({
                "keyword": k.get("keyword", ""),
                "category": k.get("category", ""),
                "season_type": k.get("season_type", ""),
                "lifecycle": m.get("lifecycle", ""),
                "gt_recent_4w": round(float(m.get("gt_recent_4w") or 0), 1),
                "gt_yoy_ratio": round(float(m.get("gt_yoy_ratio") or 0), 2),
                "gt_multiscale_burst": round(float(m.get("gt_multiscale_burst") or 0), 2),
            })
        return {
            "model_version": self.bundle.get("version", "v5.0-multimodal-temporal"),
            "trained_at": self.bundle.get("trained_at", ""),
            "pool_total": int(len(self.df_base)),
            "has_img_pct": round(float(self.df_base["modality_flag"].mean() * 100.0), 2),
            "categories": self.categories,
            "trends_updated_at": tp.get("updated_at", ""),
            "trends_as_of": tp.get("as_of", ""),
            "trends_count": len(kws),
            "keywords": kws,
            "refreshing_trends": self.refreshing_trends,
            "last_refresh_msg": self.last_refresh_msg,
        }

    def run_infer(
        self,
        as_of: str = "2026-12-30",
        lead_time: int = 0,
        hard_cutoff: int = 10,
        top_k: int = 50,
        cat_filter: str = "ALL",
        bucket_filter: str = "ALL",
        min_price: float = 0.0,
        max_price: float = 999.0,
        query: str = "",
        use_portfolio_mix: bool = True,
        dedup: bool = True,
    ) -> Dict[str, Any]:
        t0 = time.time()
        as_of_dt = pd.Timestamp(as_of)
        win_start = as_of_dt + timedelta(days=lead_time)
        win_end = win_start + timedelta(days=30)
        target_month = win_start.month

        df = self.df_base.copy()
        cache_key = (as_of, lead_time, hard_cutoff)
        pb = self.eb_cache.get(cache_key)
        if pb is None:
            m_orders = self.bundle["engine_b"]["month_orders_by_num"]
            sparse_q1 = (target_month in (1, 2, 3, 4)) and (float(m_orders.get(target_month, 0)) < 500.0)
            if sparse_q1:
                # Fast-path (<0.1s): Q1 Dual OOD forces alpha=0, so skip 5149x27k Circular KNN matrix!
                from train_kbt_v5_temporal import doy_from_dt, holiday_hard_cutoff, holiday_weights_g
                n = len(df)
                doy_val = doy_from_dt(as_of_dt)
                g_w = holiday_weights_g(doy_val, lead_time_days=lead_time, hard_cutoff_days=hard_cutoff)
                z_raw = (self.E_txt @ self.bundle["engine_b"]["hol_emb"].T) @ g_w
                z_std = max(1e-4, float(np.std(z_raw)))
                p_z = 1.0 / (1.0 + np.exp(-np.clip((z_raw - float(np.mean(z_raw))) / z_std, -6.0, 6.0)))
                h_cut = np.ones(n, dtype=np.float32)
                off_season = np.zeros(n, dtype=np.int8)
                for i, t_str in enumerate(df["title_clean"].tolist()):
                    hc, is_off = holiday_hard_cutoff(t_str, doy_val, hard_cutoff_days=hard_cutoff)
                    h_cut[i] = hc
                    off_season[i] = 1 if is_off else 0
                s_gt = np.where(off_season == 1, 0.15, 0.50).astype(np.float32)
                s_season = np.clip(0.50 * p_z + 0.50 * s_gt, 0.0, 1.0).astype(np.float32)
                s_season = np.where(off_season == 1, np.minimum(s_season, 0.18), s_season)
                lift = np.clip(np.exp(0.60 * (s_season - 0.50)), 0.15, 1.45).astype(np.float32) * h_cut
                lift = np.where(off_season == 1, lift * 0.25, lift).astype(np.float32)
                pb = {
                    "alpha": np.zeros(n, dtype=np.float32),
                    "is_ood": np.ones(n, dtype=np.int8),
                    "h_cut": h_cut,
                    "off_season": off_season,
                    "seasonal_lift": lift,
                }
            else:
                as_of_arr = np.full(len(df), as_of_dt, dtype="datetime64[ns]")
                pb = predict_engine_b(
                    self.bundle["engine_b"], df, self.E_mm, self.E_txt, as_of_arr,
                    is_backtest=False, lead_time_days=lead_time, hard_cutoff_days=hard_cutoff, is_infer=True,
                )
            self.eb_cache[cache_key] = pb

        # Time-conditioned Google Trends 52w keyword matching (ONLY active keywords for target_month)
        kw_meta = {str(k["keyword"]): k for k in (self.trend_pack.get("keyword_signals") or [])}
        active_indices: List[int] = []
        active_weights: List[float] = []
        active_kws_detail: List[Dict[str, Any]] = []
        for j, kw in enumerate(self.kw_texts):
            km = kw_meta.get(kw, {})
            ok_m, w_m = is_kw_active_for_month(km.get("season_type", ""), target_month)
            if ok_m:
                active_indices.append(j)
                active_weights.append(w_m)
                m = km.get("metrics") or {}
                active_kws_detail.append({
                    "keyword": kw,
                    "season_type": km.get("season_type", ""),
                    "lifecycle": m.get("lifecycle", ""),
                    "yoy": round(float(m.get("gt_yoy_ratio") or 1.0), 2),
                    "burst": round(float(m.get("gt_multiscale_burst") or 1.0), 2),
                })

        top_gt_kw = [""] * len(df)
        top_gt_sim = np.zeros(len(df), dtype=np.float32)
        gt_boost = np.zeros(len(df), dtype=np.float32)
        if active_indices and self.sims_kw_all.shape[1] > 0:
            sub_sims = self.sims_kw_all[:, active_indices]
            best_loc = np.argmax(sub_sims, axis=1)
            best_s = sub_sims[np.arange(len(df)), best_loc]
            for i in range(len(df)):
                if best_s[i] >= 0.28:
                    lj = int(best_loc[i])
                    kw = self.kw_texts[active_indices[lj]]
                    w_m = active_weights[lj]
                    top_gt_kw[i] = kw
                    top_gt_sim[i] = float(best_s[i])
                    km = kw_meta.get(kw, {})
                    met = km.get("metrics") or {}
                    yoy_r = float(met.get("gt_yoy_ratio") or 1.0)
                    yoy_fut = float(met.get("yoy_future_demand_ratio") or 1.0)
                    burst = float(met.get("gt_multiscale_burst") or 1.0)
                    lc = str(met.get("lifecycle") or "")
                    if lc in ("RISING_SEASONAL", "EMERGING", "BREAKOUT_TRENDING") or yoy_r >= 1.15 or yoy_fut >= 1.15 or burst >= 1.15:
                        gt_boost[i] = min(
                            0.25,
                            w_m * (0.08 * max(0.0, yoy_r - 0.95) + 0.08 * max(0.0, burst - 0.95) + (0.06 if lc in ("RISING_SEASONAL", "EMERGING", "BREAKOUT_TRENDING") else 0.0)),
                        )

        df["seasonal_lift"] = np.clip(pb["seasonal_lift"] * (1.0 + gt_boost), 0.10, 2.50) * pb["h_cut"]
        df["final_score"] = df["evergreen_base"] * df["seasonal_lift"]
        df["alpha"] = pb["alpha"]
        df["is_ood"] = pb["is_ood"]
        df["h_cut"] = pb["h_cut"]
        df["off_season"] = pb["off_season"]
        df["top_gt_kw"] = top_gt_kw
        df["top_gt_sim"] = top_gt_sim

        # Layer 3 Gate: drop non-apparel & expired/off-season holidays; KEEP <$12 SHEIN prices!
        clean = df[(df["cat"] != "Trang trí / quà") & (df["h_cut"] > 0.0) & (df["off_season"] == 0)].copy()
        if cat_filter and cat_filter != "ALL":
            clean = clean[clean["cat"] == cat_filter]
        if min_price > 0 or max_price < 999:
            p_chk = clean["shein_price"]
            clean = clean[(p_chk.isna() & (min_price == 0)) | ((p_chk >= min_price) & (p_chk <= max_price))]
        q_low = query.strip().lower()
        if q_low:
            clean = clean[
                clean["title_clean"].str.lower().str.contains(q_low, regex=False)
                | clean["goods_id"].str.contains(q_low, regex=False)
                | clean["top_gt_kw"].str.lower().str.contains(q_low, regex=False)
            ]

        clean = clean.sort_values("final_score", ascending=False)
        pool_after_filter = len(clean)
        if dedup and len(clean) > 0:
            clean = fuzzy_dedup_top(clean, sim_thr=0.78, price_close=0.22, limit_scan=min(1000, max(top_k * 8, 500)))

        # Assign bucket + Portfolio Mix
        is_q1_ood = bool(clean["is_ood"].mean() > 0.5) if len(clean) > 0 else False
        selected: List[Dict[str, Any]] = []
        used_ids: set[str] = set()
        cat_counts: Dict[str, int] = {}
        cap_per_cat = max(11, int(round(top_k * 0.25))) if cat_filter == "ALL" else top_k

        def row_to_dict(r: pd.Series, bucket_name: str, rk: int) -> Dict[str, Any]:
            gid = r["goods_id"]
            return {
                "rank": rk,
                "bucket": bucket_name,
                "goods_id": gid,
                "title": r["title_clean"],
                "cat": r["cat"],
                "price": round(float(r["shein_price"]), 2) if pd.notna(r["shein_price"]) else None,
                "orig_price": round(float(r["shein_original_price"]), 2) if pd.notna(r["shein_original_price"]) else None,
                "est_fulfill": round(float(r["est_fulfill_usd"]), 2) if pd.notna(r["shein_price"]) else None,
                "price_pct_cat": round(float(r["price_pct_in_cat"]) * 100.0, 0) if pd.notna(r["shein_price"]) else None,
                "final_score": round(float(r["final_score"]), 4),
                "evergreen_base": round(float(r["evergreen_base"]), 4),
                "seasonal_lift": round(float(r["seasonal_lift"]), 3),
                "pwin_cal": round(float(r["pwin_cal"]), 4),
                "pret": round(float(r["pret_raw"]), 4),
                "has_img": int(r["modality_flag"]),
                "img_url": f"/img/{gid}.jpg" if (IMG_DIR / f"{gid}.jpg").is_file() else "",
                "top_gt_kw": r["top_gt_kw"],
                "top_gt_sim": round(float(r["top_gt_sim"]), 3),
                "url": f"https://us.shein.com/product-p-{gid}.html",
            }

        def try_pick(sub_df: pd.DataFrame, bname: str, quota: int) -> int:
            picked = 0
            for _, r in sub_df.iterrows():
                if picked >= quota or len(selected) >= top_k:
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
                selected.append(row_to_dict(r, bname, len(selected) + 1))
            return picked

        if use_portfolio_mix and bucket_filter == "ALL":
            q_rs = int(round(top_k * 0.36))
            n_rs = try_pick(clean[clean["seasonal_lift"] >= 1.15], "Rising Seasonal", q_rs)
            roll = max(0, q_rs - n_rs)
            q_br = int(round(top_k * 0.14)) + (int(round(roll * 0.25)) if is_q1_ood else 0)
            try_pick(clean[(clean["top_gt_sim"] >= 0.30) & (clean["pret_raw"] <= 0.285)], "Breakout Micro-Trend", q_br)
            try_pick(clean, "Evergreen Core", top_k - len(selected))
            if len(selected) < top_k:
                cap_per_cat = top_k
                try_pick(clean, "Evergreen Core", top_k - len(selected))
        else:
            for _, r in clean.iterrows():
                if len(selected) >= top_k:
                    break
                bname = (
                    "Rising Seasonal"
                    if r["seasonal_lift"] >= 1.15
                    else ("Breakout Micro-Trend" if (r["top_gt_sim"] >= 0.30 and r["pret_raw"] <= 0.285) else "Evergreen Core")
                )
                if bucket_filter != "ALL" and bname != bucket_filter:
                    continue
                selected.append(row_to_dict(r, bname, len(selected) + 1))

        selected.sort(key=lambda x: -x["final_score"])
        for i, x in enumerate(selected, 1):
            x["rank"] = i

        mix_counts: Dict[str, int] = {}
        cat_dist: Dict[str, int] = {}
        for x in selected:
            mix_counts[x["bucket"]] = mix_counts.get(x["bucket"], 0) + 1
            cat_dist[x["cat"]] = cat_dist.get(x["cat"], 0) + 1

        return {
            "elapsed_ms": round((time.time() - t0) * 1000.0, 1),
            "as_of": as_of,
            "lead_time_days": lead_time,
            "hard_cutoff_days": hard_cutoff,
            "window_start": win_start.strftime("%Y-%m-%d"),
            "window_end": win_end.strftime("%Y-%m-%d"),
            "pool_total": int(len(self.df_base)),
            "pool_after_filter": int(pool_after_filter),
            "pool_clean": int(len(clean)),
            "is_q1_ood": is_q1_ood,
            "alpha_mean": round(float(clean["alpha"].mean()), 3) if len(clean) > 0 else 0.0,
            "active_kws_count": len(active_kws_detail),
            "active_kws": active_kws_detail,
            "mix": mix_counts,
            "cat_dist": cat_dist,
            "avg_pwin_cal": round(float(np.mean([x["pwin_cal"] for x in selected]) * 100.0), 1) if selected else 0.0,
            "avg_pret": round(float(np.mean([x["pret"] for x in selected]) * 100.0), 1) if selected else 0.0,
            "items": selected,
        }

    def trigger_refresh_trends(self) -> Dict[str, Any]:
        with self.lock:
            if self.refreshing_trends:
                return {"ok": True, "status": "already_running"}
            self.refreshing_trends = True
            self.last_refresh_msg = "Đang gọi Google Trends US 52w realtime..."

        def _worker() -> None:
            try:
                p = subprocess.run(
                    [str(ROOT / ".venv" / "Scripts" / "python.exe"), "-X", "utf8", str(ROOT / "Agent" / "trend_updater.py"), "--force"],
                    cwd=str(ROOT),
                    capture_output=True,
                    text=True,
                    timeout=300,
                )
                self.trend_pack = self._load_trend_pack()
                if p.returncode == 0:
                    self.last_refresh_msg = f"Đã cập nhật Google Trends lúc {self.trend_pack.get('updated_at', '')}"
                else:
                    self.last_refresh_msg = f"Lỗi cập nhật (exit {p.returncode}): {(p.stderr or p.stdout)[-200:]}"
            except Exception as e:
                self.last_refresh_msg = f"Lỗi: {e}"
            finally:
                with self.lock:
                    self.refreshing_trends = False

        threading.Thread(target=_worker, daemon=True).start()
        return {"ok": True, "status": "started"}


STATE: V5LiveEngineState | None = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def _send_json(self, obj: Any, status: int = 200) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            raw = UI_HTML.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if path.startswith("/img/"):
            fname = Path(path).name
            p = IMG_DIR / fname
            if p.is_file():
                raw = p.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Cache-Control", "public, max-age=86400")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self.send_error(404)
            return

        assert STATE is not None
        if path == "/api/meta":
            self._send_json(STATE.get_meta())
            return

        if path in ("/api/infer", "/api/export_csv"):
            def _g(k: str, d: str) -> str:
                return (qs.get(k) or [d])[0]

            res = STATE.run_infer(
                as_of=_g("as_of", datetime.now().strftime("%Y-%m-%d")),
                lead_time=int(_g("lead_time", "0")),
                hard_cutoff=int(_g("hard_cutoff", "10")),
                top_k=max(10, min(300, int(_g("top_k", "50")))),
                cat_filter=_g("cat", "ALL"),
                bucket_filter=_g("bucket", "ALL"),
                min_price=float(_g("min_price", "0")),
                max_price=float(_g("max_price", "999")),
                query=_g("q", ""),
                use_portfolio_mix=_g("mix", "1") == "1",
                dedup=_g("dedup", "1") == "1",
            )
            if path == "/api/infer":
                self._send_json(res)
                return
            buf = io.StringIO()
            cols = ["rank", "bucket", "goods_id", "cat", "price", "orig_price", "est_fulfill", "price_pct_cat", "final_score", "evergreen_base", "seasonal_lift", "pwin_cal", "pret", "top_gt_kw", "top_gt_sim", "title", "url"]
            w = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for it in res["items"]:
                w.writerow(it)
            raw = ("\ufeff" + buf.getvalue()).encode("utf-8")
            fname_out = f"ui_export_top{len(res['items'])}_{res['as_of']}.csv"
            (INFER_OUT_DIR / fname_out).write_bytes(raw)
            self.send_response(200)
            self.send_header("Content-Type", "text/csv; charset=utf-8")
            self.send_header("Content-Disposition", f'attachment; filename="{fname_out}"')
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        self.send_error(404)

    def do_POST(self) -> None:
        assert STATE is not None
        if self.path == "/api/refresh_trends":
            self._send_json(STATE.trigger_refresh_trends())
            return
        self.send_error(404)


def main() -> None:
    global STATE
    STATE = V5LiveEngineState()
    port = 8766
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"[v5-UI] Server listening on http://127.0.0.1:{port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
