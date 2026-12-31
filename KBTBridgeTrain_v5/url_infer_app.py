r"""KBT-TrendPulse v5.1 — Standalone URL-to-TopK + Optional Layer 3 AI Agent Team Web App (Port 8767).

Workflow:
  Step 1 (Layer 1 + Layer 2 — Always runs):
    - Input: SHEIN Category/Search URL (or quick mode on existing 5,149 `data_infer.csv`), `pages`, `top_k`, `as_of` (Lead-Time = 0: list = sell immediately).
    - If URL provided: runs Camoucat `shein_crawl_infer.py` -> downloads images & encodes `Marqo-FashionSigLIP 768-d` -> runs Layer 1 Gate + Layer 2 Multimodal v5.1 (`v5_1_mm_temporal_bundle.pkl`) -> returns Top-K.
  Step 2 (Layer 3 AI Agent Team — OPTIONAL, only runs when user clicks button!):
    - Runs 3-Agent Debate (`A1 Viral Scout`, `A2 Return Risk & Veto Skeptic`, `A3 Portfolio & Seasonality Chair`)
      via OpenAI-compatible LLM in `.env` (`FPT_BASE_URL` / `FPT_API_KEY` / `FPT_MODEL`) with exact v3.2/v5.0
      consensus formula: `0.40*quant_norm + 0.30*A1 + 0.15*safety_s + 0.15*port_s`, `APPROVE_SCALE / APPROVE_TEST / VETO`.

Run:
  C:\dataproduct\.venv\Scripts\python.exe -u -X utf8 C:\dataproduct\KBTBridgeTrain_v5\url_infer_app.py
Open:
  http://127.0.0.1:8767
"""
from __future__ import annotations

import concurrent.futures
import csv
import io
import json
import os
import pickle
import re
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

ROOT = Path(r"C:\dataproduct")
OUT_DIR = ROOT / "KBTBridgeTrain_v5"
INFER_OUT_DIR = OUT_DIR / "infer_outputs"
INFER_OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR = ROOT / "logs" / "url_infer"
LOG_DIR.mkdir(parents=True, exist_ok=True)
SERVER_LOG = LOG_DIR / "server.log"
IMG_DIR = ROOT / "data" / "product_images"
IMG_DIR.mkdir(parents=True, exist_ok=True)


def _append_log(path: Path, msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}\n"
    try:
        with path.open("a", encoding="utf-8") as f:
            f.write(line)
    except Exception:
        pass
    print(f"[{ts}] {msg}", flush=True)

CAM_ROOT = ROOT / "SHEIN_Camoucat_Lite"
LEGACY_CAM_ROOT = Path(r"C:\SHEIN_Camoucat_Lite")
CAM_CRAWL_SCRIPT = CAM_ROOT / "app" / "tools" / "shein_crawl_infer.py"


def _resolve_cam_runtime() -> tuple[Path, Path, Path]:
    """Resolve crawler python, proxies.json, and profiles dir (prefer repo, fallback to C:\\SHEIN_Camoucat_Lite)."""
    cam_py = CAM_ROOT / ".venv" / "Scripts" / "python.exe"
    if not cam_py.is_file():
        leg_py = LEGACY_CAM_ROOT / ".venv" / "Scripts" / "python.exe"
        cam_py = leg_py if leg_py.is_file() else Path(sys.executable)

    proxy_cfg = CAM_ROOT / "private" / "proxies.json"
    if not proxy_cfg.is_file() and (LEGACY_CAM_ROOT / "private" / "proxies.json").is_file():
        proxy_cfg = LEGACY_CAM_ROOT / "private" / "proxies.json"

    profile_root = CAM_ROOT / "profiles"
    if not profile_root.is_dir() and (LEGACY_CAM_ROOT / "profiles").is_dir():
        profile_root = LEGACY_CAM_ROOT / "profiles"

    return cam_py, proxy_cfg, profile_root

BUNDLE_PKL = OUT_DIR / "v5_2_mm_bundle.pkl" if (OUT_DIR / "v5_2_mm_bundle.pkl").is_file() else (OUT_DIR / "v5_1_mm_temporal_bundle.pkl")
EMB_NPZ = OUT_DIR / "embeddings_v5_multimodal.npz"
INFER_CSV = ROOT / "data" / "camoucat_crawl" / "data_infer.csv"
TREND_PACK = ROOT / "Agent" / "seasonal_trend_packs.json"
UI_HTML = OUT_DIR / "url_infer_ui.html"

if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))
if str(ROOT / "KBTBridgeTrain") not in sys.path:
    sys.path.insert(0, str(ROOT / "KBTBridgeTrain"))
if str(ROOT / "Agent") not in sys.path:
    sys.path.insert(0, str(ROOT / "Agent"))

from infer_v5_top50 import fuzzy_dedup_top
from scoring_core import (
    fit_price_ref_stats,
    load_config_profile,
    predict_engine_a_invariant,
    score_candidates,
    write_decision_ledger,
)
from train_kbt_bridge_v4 import detect_category_v4
from train_kbt_v5_temporal import compute_est_fulfill_usd


def load_env(path: Path = ROOT / ".env") -> Dict[str, str]:
    env: Dict[str, str] = {}
    if not path.is_file():
        return env
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        v = v.strip()
        if len(v) >= 2 and ((v[0] == '"' and v[-1] == '"') or (v[0] == "'" and v[-1] == "'")):
            v = v[1:-1]
        env[k.strip()] = v
    return env


class UrlInferAppState:
    def __init__(self) -> None:
        self.env = load_env()
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self.lock = threading.Lock()

        t0 = time.time()
        print("[URL-Infer-App] Loading v5.1 Multimodal bundle + cached 5,149 SKUs...", flush=True)
        with BUNDLE_PKL.open("rb") as f:
            self.bundle = pickle.load(f)
        npz = np.load(EMB_NPZ, allow_pickle=True)
        self.kw_texts = npz["kw_texts"].tolist()
        self.kw_emb = npz["kw_emb"].astype(np.float32)
        self.trend_pack = json.loads(TREND_PACK.read_text(encoding="utf-8")) if TREND_PACK.is_file() else {}
        self.profile_name, self.profile_cfg, self.config_sha256 = load_config_profile("dropship_listing_v1")

        # Fit train-side price_ref_stats once for 100% batch-invariant PA1 ECDF
        self.price_ref = self.bundle.get("engine_a", {}).get("price_ref_stats")
        master_pq = ROOT / "data" / "master" / "kbt_master_31k.parquet"
        if self.price_ref is None and master_pq.is_file():
            _dm = pd.read_parquet(master_pq, columns=["shein_title", "fulfill_price"])
            _dm["title_clean"] = _dm["shein_title"].fillna("").astype(str).str.strip()
            self.price_ref = fit_price_ref_stats(_dm, is_infer=False)

        # Optional preload of cached 5,149 data_infer.csv (skipped cleanly on fresh clones without data/)
        self.cached_df = None
        self.cached_E_mm = None
        self.cached_E_txt = None
        if INFER_CSV.is_file() and "infer_ids" in npz.files:
            df = pd.read_csv(INFER_CSV, dtype=str)
            df["goods_id"] = df["goods_id"].astype(str).str.strip()
            id_to_idx = {str(g): i for i, g in enumerate(npz["infer_ids"].tolist())}
            df = df[df["goods_id"].isin(id_to_idx)].drop_duplicates("goods_id").reset_index(drop=True)
            e_idx = np.array([id_to_idx[g] for g in df["goods_id"].tolist()], dtype=np.int32)
            self.cached_E_mm = npz["infer_mm"][e_idx].astype(np.float32)
            self.cached_E_txt = npz["infer_txt"][e_idx].astype(np.float32)
            self._prep_df_fields(df, npz["infer_has_img"][e_idx], npz["infer_cos_it"][e_idx], npz["infer_pil"][e_idx])
            pa = predict_engine_a_invariant(self.bundle["engine_a"], df, self.cached_E_mm, self.cached_E_txt, is_infer=True, price_ref=self.price_ref)
            df["pwin_cal"] = pa["pwin_cal"]
            df["pret_raw"] = pa["pret_raw"]
            df["evergreen_base"] = pa["evergreen_base"]
            self.cached_df = df
        print(f"[URL-Infer-App] Ready in {time.time()-t0:.1f}s | profile={self.profile_name} ({self.config_sha256[:8]}) | LLM={self.env.get('FPT_MODEL', 'fallback')}", flush=True)

    def _prep_df_fields(self, df: pd.DataFrame, has_img: np.ndarray, cos_it: np.ndarray, pil: np.ndarray) -> None:
        df["title_clean"] = df["title"].fillna("").astype(str).str.strip()
        raw_price = pd.to_numeric(df.get("price", np.nan), errors="coerce")
        if "currency" in df.columns:
            cur = df["currency"].fillna("").astype(str).str.strip().str.upper()
            raw_price = raw_price.where((cur == "") | (cur == "USD"), np.nan)
        df["shein_price"] = raw_price
        df["ref_price_usd"] = df["shein_price"]
        df["shein_original_price"] = pd.to_numeric(df.get("original_price", np.nan), errors="coerce")
        df["shein_brand"] = df.get("brand", "").fillna("").astype(str)
        df["shein_n_sizes"] = df.get("sizes", "").fillna("").apply(lambda s: len([x for x in str(s).split("|") if x.strip()]) or np.nan)
        df["shein_n_colors"] = df.get("colors", "").fillna("").apply(lambda s: len([x for x in str(s).split("|") if x.strip()]) or np.nan)
        df["shein_n_gallery_imgs"] = df.get("images", "").fillna("").apply(lambda s: len([x for x in str(s).split("|") if x.strip()]) or np.nan)
        df["has_shein_enrich"] = 1
        df["modality_flag"] = has_img.astype(np.int8)
        df["cos_img_txt"] = cos_it.astype(np.float32)
        df["vis_resolution_mp"] = pil[:, 0].astype(np.float32)
        df["vis_aspect_ratio"] = pil[:, 1].astype(np.float32)
        df["vis_brightness_mean"] = pil[:, 2].astype(np.float32)
        df["vis_bg_clutter_score"] = pil[:, 3].astype(np.float32)
        df["cat"] = df["title_clean"].map(detect_category_v4)
        df["est_fulfill_usd"] = compute_est_fulfill_usd(df, is_infer=True)
        df["price_pct_in_cat"] = df.groupby("cat")["est_fulfill_usd"].rank(pct=True).astype(np.float32)

    def _score_and_select_topk(
        self,
        df: pd.DataFrame,
        E_mm: np.ndarray,
        E_txt: np.ndarray,
        as_of: str,
        top_k: int,
        precomputed_a: bool = False,
        run_id: str = "",
        source_url: str = "",
    ) -> Dict[str, Any]:
        as_of_dt = pd.Timestamp(as_of)
        win_start = as_of_dt
        win_end = win_start + timedelta(days=int(self.profile_cfg.get("horizon_days", 30)))

        df = df.copy()
        pre_a = None
        if precomputed_a and "evergreen_base" in df.columns:
            pre_a = {
                "pwin_raw": df["pwin_cal"].to_numpy(dtype=np.float32),
                "pwin_cal": df["pwin_cal"].to_numpy(dtype=np.float32),
                "eprof_raw": np.zeros(len(df), dtype=np.float32),
                "pret_raw": df["pret_raw"].to_numpy(dtype=np.float32),
                "evergreen_base": df["evergreen_base"].to_numpy(dtype=np.float32),
            }

        # Unified pure deterministic scoring_core (default v5.2: gate_and_gt, Circular KNN experimental=OFF)
        sc_mode = "gate_and_gt" if self.profile_cfg.get("gt_replay_enabled", True) else "gate_only"
        sc = score_candidates(
            self.bundle,
            df,
            E_mm,
            E_txt,
            as_of=as_of,
            mode=sc_mode,
            profile_name=self.profile_name,
            is_infer=True,
            trend_pack=self.trend_pack,
            kw_texts=self.kw_texts,
            kw_emb=self.kw_emb,
            price_ref=self.price_ref,
            precomputed_a=pre_a,
        )

        df["pwin_cal"] = sc["pwin_cal"]
        df["pret_raw"] = sc["pret_raw"]
        df["evergreen_base"] = sc["evergreen_base"]
        df["seasonal_lift"] = sc["seasonal_lift"]
        df["final_score"] = sc["final_score"]
        df["off_season"] = sc["off_season"]
        df["h_cut"] = sc["h_cut"]
        df["top_gt_kw"] = sc["top_gt_kw"]
        df["top_gt_sim"] = sc["top_gt_sim"]
        df["uncertainty_flags"] = sc["uncertainty_flags"]

        clean = df[(df["cat"] != "Trang trí / quà") & (df["h_cut"] > 0.0) & (df["off_season"] == 0)].sort_values("final_score", ascending=False)
        deduped = fuzzy_dedup_top(clean, sim_thr=0.78, price_close=0.22, limit_scan=min(1000, max(top_k * 8, 400))) if len(clean) else clean

        selected: List[Dict[str, Any]] = []
        used: set[str] = set()
        cat_cnt: Dict[str, int] = {}
        cap_cat = max(11, int(round(top_k * 0.28)))

        def to_item(r: pd.Series, bname: str) -> Dict[str, Any]:
            gid = r["goods_id"]
            has_p = pd.notna(r["shein_price"])
            return {
                "rank": 0,
                "bucket": bname,
                "goods_id": gid,
                "title": r["title_clean"],
                "cat": r["cat"],
                "price": round(float(r["shein_price"]), 2) if has_p else None,
                "orig_price": round(float(r["shein_original_price"]), 2) if pd.notna(r["shein_original_price"]) else None,
                "est_fulfill": round(float(r["est_fulfill_usd"]), 2) if has_p else None,
                "final_score": round(float(r["final_score"]), 4),
                "evergreen_base": round(float(r["evergreen_base"]), 4),
                "seasonal_lift": round(float(r["seasonal_lift"]), 3),
                "pwin_cal": round(float(r["pwin_cal"]), 4),
                "pret": round(float(r["pret_raw"]), 4),
                "img_url": f"/img/{gid}.jpg" if (IMG_DIR / f"{gid}.jpg").is_file() else str(r.get("main_image") or ""),
                "top_gt_kw": r["top_gt_kw"],
                "top_gt_sim": round(float(r["top_gt_sim"]), 3),
                "uncertainty_flags": list(r["uncertainty_flags"]) if isinstance(r["uncertainty_flags"], list) else [],
                "url": f"https://us.shein.com/product-p-{gid}.html",
            }

        def pick(sub: pd.DataFrame, bname: str, quota: int) -> None:
            got = 0
            for _, r in sub.iterrows():
                if got >= quota or len(selected) >= top_k:
                    break
                gid = r["goods_id"]
                if gid in used or cat_cnt.get(r["cat"], 0) >= cap_cat:
                    continue
                used.add(gid)
                cat_cnt[r["cat"]] = cat_cnt.get(r["cat"], 0) + 1
                got += 1
                selected.append(to_item(r, bname))

        pick(deduped[deduped["seasonal_lift"] >= 1.15], "Rising Seasonal", int(round(top_k * 0.36)))
        pick(deduped[(deduped["top_gt_sim"] >= 0.30) & (deduped["pret_raw"] <= 0.285)], "Breakout Micro-Trend", int(round(top_k * 0.14)))
        pick(deduped, "Evergreen Core", top_k - len(selected))
        if len(selected) < top_k:
            cap_cat = top_k
            pick(deduped, "Evergreen Core", top_k - len(selected))

        selected.sort(key=lambda x: -x["final_score"])
        sel_rank_map: Dict[str, int] = {}
        for i, it in enumerate(selected, 1):
            it["rank"] = i
            sel_rank_map[it["goods_id"]] = i

        # Write Full-Pool Decision Ledger (eligible + selected + excluded) for prospective 30d tracking
        ledger_path = ""
        if run_id:
            pool_records: List[Dict[str, Any]] = []
            for _, r in df.iterrows():
                gid = r["goods_id"]
                if gid in sel_rank_map:
                    d_status, ex_reason = "selected_topk", ""
                elif r["cat"] == "Trang trí / quà":
                    d_status, ex_reason = "excluded", "non_apparel_decor"
                elif float(r["h_cut"]) <= 0.0:
                    d_status, ex_reason = "excluded", "holiday_hard_cutoff"
                elif int(r["off_season"]) == 1:
                    d_status, ex_reason = "excluded", "off_season_gate"
                else:
                    d_status, ex_reason = "eligible_not_selected", "below_topk_or_dedup_cap"
                pool_records.append({
                    "goods_id": gid,
                    "cat": r["cat"],
                    "price_usd": round(float(r["shein_price"]), 2) if pd.notna(r["shein_price"]) else None,
                    "decision_status": d_status,
                    "exclusion_reason": ex_reason,
                    "topk_rank": sel_rank_map.get(gid),
                    "final_score": round(float(r["final_score"]), 4),
                    "evergreen_base": round(float(r["evergreen_base"]), 4),
                    "seasonal_lift": round(float(r["seasonal_lift"]), 3),
                    "pwin_cal": round(float(r["pwin_cal"]), 4),
                    "pret": round(float(r["pret_raw"]), 4),
                    "uncertainty_flags": list(r["uncertainty_flags"]) if isinstance(r["uncertainty_flags"], list) else [],
                })
            ledger_path = str(write_decision_ledger(run_id, as_of, source_url, sc, pool_records))

        return {
            "as_of": as_of,
            "window": f"{win_start.strftime('%Y-%m-%d')} -> {win_end.strftime('%Y-%m-%d')}",
            "config_profile": sc["profile_name"],
            "config_sha256": sc["config_sha256"],
            "scoring_mode": sc["mode"],
            "ledger_path": ledger_path,
            "pool_total": int(len(df)),
            "pool_clean": int(len(deduped)),
            "active_kws": sc["active_kws"],
            "avg_pwin": round(float(np.mean([x["pwin_cal"] for x in selected]) * 100.0), 1) if selected else 0.0,
            "avg_pret": round(float(np.mean([x["pret"] for x in selected]) * 100.0), 1) if selected else 0.0,
            "items": selected,
        }

    def start_url_job(self, url: str, pages: int, top_k: int, as_of: str, use_existing: bool) -> str:
        jid = uuid.uuid4().hex[:10]
        job_log = LOG_DIR / f"job_{jid}.log"
        self.jobs[jid] = {
            "job_id": jid,
            "status": "running",
            "stage": "Khởi tạo...",
            "url": url,
            "pages": pages,
            "top_k": top_k,
            "as_of": as_of,
            "use_existing": use_existing,
            "log_file": str(job_log),
            "l2_result": None,
            "l3_status": "idle",
            "l3_result": None,
            "error": "",
        }
        _append_log(SERVER_LOG, f"START job={jid} use_existing={use_existing} pages={pages} top_k={top_k} as_of={as_of} url={url[:120]}")
        _append_log(job_log, f"START job={jid} use_existing={use_existing} pages={pages} top_k={top_k} as_of={as_of} url={url}")
        threading.Thread(target=self._run_url_worker, args=(jid,), daemon=True).start()
        return jid

    def _run_url_worker(self, jid: str) -> None:
        job = self.jobs[jid]
        job_log = Path(job["log_file"])
        try:
            if job["use_existing"] or not job["url"].strip():
                job["stage"] = "Chạy Tầng 1 + Tầng 2 trên 5.149 SP đã cào..."
                _append_log(job_log, job["stage"])
                res = self._score_and_select_topk(self.cached_df, self.cached_E_mm, self.cached_E_txt, job["as_of"], job["top_k"], precomputed_a=True, run_id=jid, source_url="cached_5149")
                job["l2_result"] = res
                job["status"] = "done"
                job["stage"] = f"Hoàn tất Tầng 1+2: Chọn Top {len(res['items'])} từ {res['pool_total']:,} SP."
                _append_log(job_log, job["stage"])
                _append_log(SERVER_LOG, f"DONE job={jid} (existing) items={len(res['items'])}")
                return

            # 1. Crawl URL via Camoucat shein_crawl_infer.py
            max_p = max(1, min(20, int(job["pages"])))
            job["stage"] = f"Bước 1/3: Đang cào {max_p} trang từ URL SHEIN (Camoucat)..."
            _append_log(job_log, job["stage"])
            work_dir = Path(tempfile.gettempdir()) / f"kbt_url_job_{jid}"
            work_dir.mkdir(parents=True, exist_ok=True)
            cfg_path = work_dir / "crawl_cfg.json"
            out_csv_name = f"url_crawl_{jid}.csv"
            cfg = {
                "profile": 1,
                "output_dir": str(work_dir),
                "output_file": out_csv_name,
                "delay_seconds": 2.5,
                "categories": [
                    {
                        "name": "url_job",
                        "url": job["url"].strip(),
                        "enabled": True,
                        "max_pages": max_p,
                    }
                ],
            }
            cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
            cam_py, proxy_cfg, profile_root = _resolve_cam_runtime()
            cmd1 = [
                str(cam_py), "-u", "-X", "utf8", str(CAM_CRAWL_SCRIPT),
                "--config", str(cfg_path),
                "--proxy-config", str(proxy_cfg),
                "--profile-root", str(profile_root),
            ]
            _append_log(job_log, f"CMD1: {' '.join(cmd1)}")
            p1 = subprocess.run(
                cmd1,
                cwd=str(CAM_ROOT),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=600,
            )
            _append_log(job_log, f"CMD1 exit={p1.returncode}\n--- STDOUT ---\n{p1.stdout}\n--- STDERR ---\n{p1.stderr}")
            crawled_csv = work_dir / out_csv_name
            if not crawled_csv.is_file() or crawled_csv.stat().st_size < 100:
                raise RuntimeError(f"Crawl không thu được dữ liệu (exit {p1.returncode}): {(p1.stderr or p1.stdout)[-400:]}")
            with crawled_csv.open("r", encoding="utf-8-sig", newline="") as f_chk:
                n_crawled_rows = sum(1 for r in csv.DictReader(f_chk) if str(r.get("goods_id") or "").strip())
            if n_crawled_rows == 0:
                raise RuntimeError(
                    f"Crawl thu được 0 sản phẩm từ URL này (trang SHEIN có thể bị OOPS, redirect sang /risk/ hoặc không có sản phẩm khớp). "
                    f"Xem log chi tiết tại: {job_log}"
                )

            # 2. Extract Marqo-FashionSigLIP 768-d Multimodal embeddings for crawled CSV
            job["stage"] = "Bước 2/3: Đang tải ảnh & mã hóa Marqo-FashionSigLIP 768-d..."
            _append_log(job_log, job["stage"])
            emb_out = work_dir / f"emb_{jid}.npz"
            helper_py = work_dir / "encode_url_batch.py"
            helper_py.write_text(
                f"""import csv, sys, concurrent.futures
from pathlib import Path
import numpy as np, open_clip, torch
sys.path.insert(0, r'C:\\dataproduct\\KBTBridgeTrain_v5')
from download_and_extract_multimodal_v5 import clean_text_for_siglip, pick_best_img_url, download_one_image, encode_texts, encode_images_with_ckpt, fuse_multimodal, MODEL_ID

rows = list(csv.DictReader(open(r'{crawled_csv}', encoding='utf-8-sig')))
gids, texts, dl = [], [], {{}}
for r in rows:
    g = str(r.get('goods_id') or '').strip()
    t = str(r.get('title') or '').strip()
    if g and t:
        gids.append(g)
        texts.append(clean_text_for_siglip(t, t, r.get('description',''), r.get('category','')))
        u = pick_best_img_url(r.get('main_image',''), r.get('images',''))
        if u: dl[g] = u
with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:
    list(ex.map(download_one_image, list(dl.items())))
model, _, preprocess = open_clip.create_model_and_transforms(MODEL_ID)
model.eval()
tok = open_clip.get_tokenizer(MODEL_ID)
e_txt = encode_texts(model, tok, texts, batch_size=128, label='URL-TXT')
emb_map, pil_map = encode_images_with_ckpt(model, preprocess, gids, batch_size=32, label='URL-IMG', ckpt_path=None)
e_img, e_mm, has_img, cos_it, pil_arr = fuse_multimodal(gids, e_txt, emb_map, pil_map)
np.savez_compressed(r'{emb_out}', gids=np.array(gids, dtype=object), e_txt=e_txt, e_mm=e_mm, has_img=has_img, cos_it=cos_it, pil=pil_arr)
""",
                encoding="utf-8",
            )
            cmd2 = [str(cam_py), "-u", "-X", "utf8", str(helper_py)]
            _append_log(job_log, f"CMD2: {' '.join(cmd2)}")
            p2 = subprocess.run(cmd2, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900)
            _append_log(job_log, f"CMD2 exit={p2.returncode}\n--- STDOUT ---\n{p2.stdout}\n--- STDERR ---\n{p2.stderr}")
            if p2.returncode != 0 or not emb_out.is_file():
                raise RuntimeError(f"Encode SigLIP lỗi (exit {p2.returncode}): {(p2.stderr or p2.stdout)[-400:]}")

            # 3. Score with Layer 1 + Layer 2 Multimodal v5.1
            job["stage"] = "Bước 3/3: Đang chấm điểm Multimodal v5.1 & chọn Top-K..."
            _append_log(job_log, job["stage"])
            df_u = pd.read_csv(crawled_csv, dtype=str).drop_duplicates("goods_id").reset_index(drop=True)
            ez = np.load(emb_out, allow_pickle=True)
            gid_map = {str(g): i for i, g in enumerate(ez["gids"].tolist())}
            df_u["goods_id"] = df_u["goods_id"].astype(str).str.strip()
            df_u = df_u[df_u["goods_id"].isin(gid_map)].reset_index(drop=True)
            idx = np.array([gid_map[g] for g in df_u["goods_id"].tolist()], dtype=np.int32)
            self._prep_df_fields(df_u, ez["has_img"][idx], ez["cos_it"][idx], ez["pil"][idx])
            res = self._score_and_select_topk(df_u, ez["e_mm"][idx].astype(np.float32), ez["e_txt"][idx].astype(np.float32), job["as_of"], job["top_k"], precomputed_a=False, run_id=jid, source_url=job["url"].strip())
            job["l2_result"] = res
            job["status"] = "done"
            job["stage"] = f"Hoàn tất Tầng 1+2: Cào {len(df_u):,} SP → chọn Top {len(res['items'])}."
            _append_log(job_log, job["stage"])
            _append_log(SERVER_LOG, f"DONE job={jid} crawled={len(df_u)} top_k={len(res['items'])}")
        except Exception as e:
            import traceback
            tb = traceback.format_exc()
            job["status"] = "error"
            job["error"] = str(e)
            job["stage"] = f"Lỗi: {e}"
            _append_log(job_log, f"ERROR: {e}\n{tb}")
            _append_log(SERVER_LOG, f"ERROR job={jid}: {e} (see {job_log})")

    def start_layer3_debate(self, jid: str, keep_n: int) -> Dict[str, Any]:
        job = self.jobs.get(jid)
        if not job or not job.get("l2_result"):
            return {"ok": False, "error": "Chưa có kết quả Tầng 1+2"}
        if job.get("l3_status") == "running":
            return {"ok": True, "status": "already_running"}
        job["l3_status"] = "running"
        job["l3_keep_n"] = keep_n
        job["l3_stage"] = "AI Agent Team (A1 Viral · A2 Risk Skeptic · A3 Portfolio Chair) đang phản biện..."
        threading.Thread(target=self._run_layer3_worker, args=(jid, keep_n), daemon=True).start()
        return {"ok": True, "status": "started"}

    def _call_llm_debate_batch(self, items: List[Dict[str, Any]], as_of: str) -> Dict[str, Dict[str, Any]]:
        base_url = self.env.get("FPT_BASE_URL", "").rstrip("/")
        api_key = self.env.get("FPT_API_KEY", "")
        model = self.env.get("FPT_MODEL", "")
        if not (base_url and api_key and model):
            return {}
        endpoint = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"

        compact = [
            {
                "goods_id": x["goods_id"],
                "title": x["title"][:120],
                "cat": x["cat"],
                "price_usd": x["price"],
                "pwin_pct": round(x["pwin_cal"] * 100, 1),
                "pret_pct": round(x["pret"] * 100, 1),
                "lift": x["seasonal_lift"],
                "trend": x["top_gt_kw"],
                "bucket": x["bucket"],
            }
            for x in items
        ]
        prompt = (
            f"Bạn là Hội đồng 3 AI Agent đánh giá sản phẩm thời trang nữ TikTok Shop US tại ngày bán {as_of} (bán ngay trong 30 ngày tới):\n"
            "- A1 (Viral Scout): chấm a1_viral_score (0..100) về sức hút video TikTok & độ khớp trend.\n"
            "- A2 (Return Risk Skeptic): chấm a2_risk_delta (-18..+10) và a2_veto (true/false, true CHỈ KHI có rủi ro hoàn cực nặng, lỗi mùa rõ rệt hoặc sản phẩm rác/không phải thời trang).\n"
            "- A3 (Portfolio Chair): chấm a3_portfolio_delta (-10..+10) về độ hợp mùa và tính dễ bán.\n"
            "Trả về DUY NHẤT một JSON array gồm các object có đúng các key: "
            '{"goods_id":"...", "a1_viral_score": 80, "a2_risk_delta": 0, "a2_veto": false, "a3_portfolio_delta": 2, "reason_vi": "1 câu tiếng Việt ngắn gọn"}.\n'
            f"Danh sách sản phẩm:\n{json.dumps(compact, ensure_ascii=False)}"
        )
        payload = {
            "model": model,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": "Respond with valid JSON array only, no markdown fences."},
                {"role": "user", "content": prompt},
            ],
        }
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        ctx = ssl.create_default_context()
        try:
            with urllib.request.urlopen(req, context=ctx, timeout=45) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            txt = body["choices"][0]["message"]["content"].strip()
            m = re.search(r"\[[\s\S]*\]", txt)
            arr = json.loads(m.group(0) if m else txt)
            return {str(o["goods_id"]): o for o in arr if isinstance(o, dict) and o.get("goods_id")}
        except Exception as e:
            print(f"[Layer3-LLM] Fallback due to: {e}", flush=True)
            return {}

    def _run_layer3_worker(self, jid: str, keep_n: int) -> None:
        job = self.jobs[jid]
        try:
            items = [dict(x) for x in job["l2_result"]["items"]]
            as_of = job["as_of"]
            scores = [x["final_score"] for x in items]
            rk_min, rk_max = min(scores), max(scores)

            # Call LLM in parallel batches of 10
            batches = [items[i : i + 10] for i in range(0, len(items), 10)]
            votes: Dict[str, Dict[str, Any]] = {}
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                for res_map in ex.map(lambda b: self._call_llm_debate_batch(b, as_of), batches):
                    votes.update(res_map)

            used_llm = len(votes) > 0
            evaluated: List[Dict[str, Any]] = []
            for x in items:
                q_norm = 55.0 + 40.0 * (x["final_score"] - rk_min) / max(1e-9, rk_max - rk_min)
                v = votes.get(x["goods_id"])
                if v:
                    a1 = float(np.clip(float(v.get("a1_viral_score", 72)), 0, 100))
                    a2_d = float(np.clip(float(v.get("a2_risk_delta", 0)), -18, 10))
                    a2_veto = bool(v.get("a2_veto", False))
                    a3_d = float(np.clip(float(v.get("a3_portfolio_delta", 0)), -10, 10))
                    reason = str(v.get("reason_vi") or "").strip()
                else:
                    # Deterministic fallback if LLM unavailable
                    a1 = min(95.0, 62.0 + x["pwin_cal"] * 28.0 + (8.0 if x["top_gt_kw"] else 0.0))
                    a2_d = float(np.clip((0.16 - x["pret"]) * 40.0, -15.0, 8.0))
                    a2_veto = x["pret"] >= 0.30
                    a3_d = 4.0 if x["seasonal_lift"] >= 1.15 else 1.0
                    reason = f"P(Win)={x['pwin_cal']*100:.0f}%, hoàn={x['pret']*100:.1f}%, Lift={x['seasonal_lift']:.2f}×"

                safety_s = float(np.clip(75.0 + 2.5 * a2_d, 12.5, 100.0))
                port_s = float(np.clip(65.0 + 2.33 * a3_d, 40.0, 100.0))
                cons = round(0.40 * q_norm + 0.30 * a1 + 0.15 * safety_s + 0.15 * port_s, 2)

                if a2_veto:
                    verdict = "VETO"
                elif cons >= 83.0 and a2_d >= 0:
                    verdict = "APPROVE_SCALE"
                elif cons >= 75.0 and a2_d >= -6:
                    verdict = "APPROVE_TEST"
                else:
                    verdict = "TEST_WITH_SIZE_GUARD"

                x.update({
                    "quant_norm": round(q_norm, 1),
                    "a1_viral": round(a1, 1),
                    "a2_risk_delta": round(a2_d, 1),
                    "a2_veto": a2_veto,
                    "a3_port_delta": round(a3_d, 1),
                    "consensus_score": cons,
                    "verdict": verdict,
                    "reason_vi": reason,
                })
                evaluated.append(x)

            approved = [x for x in evaluated if not x["a2_veto"]]
            vetoed = [x for x in evaluated if x["a2_veto"]]
            approved.sort(key=lambda x: -x["consensus_score"])
            kept = approved[:keep_n]
            dropped = approved[keep_n:]
            for i, x in enumerate(kept, 1):
                x["l3_rank"] = i
            for x in dropped:
                x["verdict"] = "DROPPED_CUTOFF"

            # Save final L3 output to infer_outputs/
            out_json = INFER_OUT_DIR / f"url_l3_top{len(kept)}_{as_of}_{jid}.json"
            out_json.write_text(json.dumps({"kept": kept, "vetoed": vetoed, "dropped": dropped}, ensure_ascii=False, indent=2), encoding="utf-8")

            job["l3_result"] = {
                "backend": self.env.get("FPT_MODEL", "rule_fallback") if used_llm else "rule_fallback",
                "kept_count": len(kept),
                "vetoed_count": len(vetoed),
                "dropped_count": len(dropped),
                "kept": kept,
                "vetoed": vetoed,
                "dropped": dropped,
                "saved_path": str(out_json),
            }
            job["l3_status"] = "done"
            job["l3_stage"] = f"Tầng 3 hoàn tất ({job['l3_result']['backend']}): Duyệt {len(kept)} · VETO {len(vetoed)} · Loại cutoff {len(dropped)}."
        except Exception as e:
            job["l3_status"] = "error"
            job["l3_stage"] = f"Lỗi Tầng 3: {e}"


STATE: Optional[UrlInferAppState] = None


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
            p = IMG_DIR / Path(path).name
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
        if path.startswith("/api/job/"):
            jid = path.split("/")[-1]
            job = STATE.jobs.get(jid)
            if not job:
                self._send_json({"error": "Job not found"}, 404)
                return
            self._send_json(job)
            return

        if path.startswith("/api/export/"):
            jid = path.split("/")[-1]
            stage = (qs.get("stage") or ["l2"])[0]
            job = STATE.jobs.get(jid)
            if not job:
                self.send_error(404)
                return
            items = (job["l3_result"]["kept"] if (stage == "l3" and job.get("l3_result")) else (job["l2_result"]["items"] if job.get("l2_result") else []))
            buf = io.StringIO()
            cols = ["rank", "l3_rank", "verdict", "consensus_score", "bucket", "goods_id", "cat", "price", "final_score", "pwin_cal", "pret", "seasonal_lift", "a1_viral", "a2_risk_delta", "a3_port_delta", "reason_vi", "top_gt_kw", "title", "url"]
            w = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for it in items:
                w.writerow(it)
            raw = ("\ufeff" + buf.getvalue()).encode("utf-8")
            fname = f"kbt_url_{stage}_top{len(items)}_{job['as_of']}.csv"
            (INFER_OUT_DIR / fname).write_bytes(raw)
            self.send_response(200)
            self.send_header("Content-Type", "text/csv; charset=utf-8")
            self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        self.send_error(404)

    def do_POST(self) -> None:
        assert STATE is not None
        length = int(self.headers.get("Content-Length", "0") or 0)
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}

        if self.path == "/api/run_url_infer":
            jid = STATE.start_url_job(
                url=str(body.get("url") or ""),
                pages=int(body.get("pages") or 3),
                top_k=max(5, min(200, int(body.get("top_k") or 50))),
                as_of=str(body.get("as_of") or datetime.now().strftime("%Y-%m-%d")),
                use_existing=bool(body.get("use_existing", False)),
            )
            self._send_json({"ok": True, "job_id": jid})
            return

        if self.path == "/api/run_layer3_debate":
            res = STATE.start_layer3_debate(
                jid=str(body.get("job_id") or ""),
                keep_n=max(5, min(100, int(body.get("keep_n") or 20))),
            )
            self._send_json(res)
            return

        self.send_error(404)


def main() -> None:
    global STATE
    STATE = UrlInferAppState()
    port = 8767
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"[URL-Infer-App] Listening on http://127.0.0.1:{port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
