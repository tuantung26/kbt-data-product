r"""KBT-TrendPulse v5.0 — Layer 2 Multimodal Embedding & PIL Feature Extractor.

Implements `time_method.md` Layer 2 verbatim using `hf-hub:Marqo/marqo-fashionSigLIP` (768-d):
  1. Text Cleaning:
     - `title_clean = coalesce(shein_title, title)`
     - Strip SHEIN boilerplate prefix/suffix + deduplicate `title_clean` from `shein_description`
       so 97.8% of prompts fit inside SigLIP's 64-token context window.
     - Encode `e_txt` (768-d, L2-normalized) for:
         * All canonical `norm_name` designs in `kbt_master_31k.parquet` (~28,483)
         * All 5,149 `data_infer.csv` SKUs
         * All 26 Google Trends keywords (`Agent/seasonal_trend_packs.json`)
         * All 10 US Holiday/Season prompts (`HOLIDAY_PROMPTS`) for same-modality `z_align_txt`
  2. Parallel Image Download & PIL Feature Extraction (Resumable):
     - Downloads `shein_main_image` (fallback: first valid URL in `shein_images`) to
       `C:\dataproduct\data\product_images\<goods_id>.jpg` (RGB JPEG).
     - Computes 4 lightweight PIL features (`vis_resolution_mp`, `vis_aspect_ratio`,
       `vis_brightness_mean`, `vis_bg_clutter_score`) + `has_image`.
  3. Multimodal Image Encoding & Fusion:
     - Encodes all available images via `Marqo-FashionSigLIP` visual encoder -> `e_img` (768-d).
     - Fuses `e_mm = L2Norm(0.65 * e_img + 0.35 * e_txt)` when `has_image == 1`,
       else fallback `e_mm = e_txt`, `modality_flag = 0`, `vis_* = np.nan`.
     - Computes `cos_img_txt = dot(e_img, e_txt)` (NaN when missing image).

Run with:
  C:\SHEIN_Camoucat_Lite\.venv\Scripts\python.exe -u C:\dataproduct\KBTBridgeTrain_v5\download_and_extract_multimodal_v5.py
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import io
import json
import re
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import open_clip
import torch
from PIL import Image, ImageStat

ROOT = Path(r"C:\dataproduct")
OUT_DIR = ROOT / "KBTBridgeTrain_v5"
OUT_DIR.mkdir(parents=True, exist_ok=True)
IMG_DIR = ROOT / "data" / "product_images"
IMG_DIR.mkdir(parents=True, exist_ok=True)

MASTER_CSV = ROOT / "data" / "master" / "kbt_master_31k.csv"
INFER_CSV = ROOT / "data" / "camoucat_crawl" / "data_infer.csv"
TREND_PACK = ROOT / "Agent" / "seasonal_trend_packs.json"
OUT_NPZ = OUT_DIR / "embeddings_v5_multimodal.npz"
OUT_META = OUT_DIR / "embeddings_v5_multimodal_meta.json"
IMG_CKPT = OUT_DIR / "img_emb_ckpt.npz"

MODEL_ID = "hf-hub:Marqo/marqo-fashionSigLIP"

RE_BOILER_PREFIX = re.compile(r"^Free Returns[^.\n]*Free Shipping[^.\n]*\.\s*", re.IGNORECASE)
RE_BOILER_SUFFIX = re.compile(r"\s*-\s*[^-]+ at SHEIN\.?$", re.IGNORECASE)

# 10 US Retail Calendar Holiday/Season prompts (same-modality `z_align_txt`)
HOLIDAY_CALENDAR: List[Dict[str, Any]] = [
    {"id": "new_year", "doy": 1, "sigma": 14.0, "prompt": "new year eve sequin glitter party bodycon dress cocktail clubwear"},
    {"id": "valentine", "doy": 45, "sigma": 16.0, "prompt": "valentine day red pink heart lace romantic lingerie babydoll date night dress"},
    {"id": "st_patrick", "doy": 76, "sigma": 12.0, "prompt": "st patrick day emerald green shamrock clover casual party top outfit"},
    {"id": "spring_easter", "doy": 100, "sigma": 22.0, "prompt": "spring break easter pastel floral sundress resort vacation beachwear midi dress"},
    {"id": "prom_grad", "doy": 135, "sigma": 20.0, "prompt": "prom graduation formal satin evening gown maxi dress elegant cocktail"},
    {"id": "memorial_summer", "doy": 165, "sigma": 28.0, "prompt": "summer beach vacation bikini swimsuit tankini halter crop top denim shorts"},
    {"id": "fourth_july", "doy": 185, "sigma": 14.0, "prompt": "fourth of july independence day red white blue star stripe american flag outfit"},
    {"id": "back_to_school", "doy": 230, "sigma": 20.0, "prompt": "back to school early fall casual knit cardigan pleated skirt everyday top"},
    {"id": "halloween", "doy": 304, "sigma": 18.0, "prompt": "halloween cosplay costume police nurse bunny spider web gothic roleplay outfit"},
    {"id": "bfcm_christmas", "doy": 359, "sigma": 22.0, "prompt": "christmas holiday winter velvet fleece sweater red bow pajamas festive dress"},
]


def norm_name(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "").strip().lower())


def clean_text_for_siglip(title: str, shein_title: str, shein_desc: str, shein_cat: str) -> str:
    """Exact `time_method.md` Layer 2 text cleaning for 64-token SigLIP window."""
    t_clean = str(shein_title or "").strip() or str(title or "").strip()
    desc = str(shein_desc or "").strip()
    if desc:
        desc = RE_BOILER_PREFIX.sub("", desc).strip()
        desc = RE_BOILER_SUFFIX.sub("", desc).strip()
        # Deduplicate leading title_clean from desc
        low_d = desc.lower()
        low_t = t_clean.lower()
        if low_t and low_d.startswith(low_t):
            desc = desc[len(t_clean) :].lstrip(" .,;:-–—|")
        elif low_t and len(low_t) >= 20 and low_t[:25] in low_d[:40]:
            idx = low_d.find(low_t[:25])
            if idx >= 0:
                desc = desc[idx + len(t_clean) :].lstrip(" .,;:-–—|")
    cat_str = str(shein_cat or "").strip()
    leaf_cat = ""
    if cat_str:
        parts = [p.strip() for p in re.split(r"[>/|]", cat_str) if p.strip()]
        leaf_cat = " > ".join(parts[-2:]) if len(parts) >= 2 else (parts[-1] if parts else "")

    base = f"{leaf_cat}: {t_clean}" if leaf_cat else t_clean
    if desc and len(desc) >= 6:
        return f"{base}. {desc[:180]}"
    return base


def normalize_img_url(u: str) -> str:
    s = str(u or "").strip()
    if not s or s.lower() == "nan":
        return ""
    if s.startswith("//"):
        return "https:" + s
    if s.startswith("http://") or s.startswith("https://"):
        return s
    return ""


def pick_best_img_url(main_url: str, gallery_pipe: str) -> str:
    u = normalize_img_url(main_url)
    if u:
        return u
    for part in str(gallery_pipe or "").split("|"):
        u2 = normalize_img_url(part)
        if u2:
            return u2
    return ""


def download_one_image(task: Tuple[str, str]) -> Tuple[str, bool]:
    gid, url = task
    out_p = IMG_DIR / f"{gid}.jpg"
    if out_p.is_file() and out_p.stat().st_size > 1200:
        return gid, True
    if not url:
        return gid, False
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126.0 Safari/537.36",
            "Referer": "https://us.shein.com/",
            "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            raw = resp.read()
        if len(raw) < 800:
            return gid, False
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        # Resize very large images down to max 512px to keep disk & decode fast
        if max(img.size) > 512:
            img.thumbnail((512, 512), Image.Resampling.BILINEAR)
        img.save(out_p, format="JPEG", quality=88)
        return gid, True
    except Exception:
        return gid, False


def extract_pil_features(img: Image.Image) -> Tuple[float, float, float, float]:
    w, h = img.size
    res_mp = round((w * h) / 1_000_000.0, 4)
    aspect = round(w / max(1, h), 4)
    gray = img.convert("L")
    stat = ImageStat.Stat(gray)
    bright = round(float(stat.mean[0]) / 255.0, 4)
    # Background clutter proxy: std of outer border pixels
    arr = np.asarray(gray.resize((64, 64)), dtype=np.float32) / 255.0
    border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    clutter = round(float(np.std(border)), 4)
    return res_mp, aspect, bright, clutter


def encode_texts(model, tokenizer, texts: List[str], batch_size: int = 256, label: str = "") -> np.ndarray:
    t0 = time.time()
    n = len(texts)
    chunks: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, n, batch_size):
            batch = texts[start : start + batch_size]
            toks = tokenizer(batch)
            feats = model.encode_text(toks)
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-9)
            chunks.append(feats.cpu().numpy().astype(np.float16))
            done = min(n, start + batch_size)
            if done % 4096 == 0 or done == n:
                el = time.time() - t0
                print(f"  [TXT:{label}] {done:,}/{n:,} ({done/n*100:.1f}%) | {el:.1f}s ({done/max(0.1,el):.0f}/s)", flush=True)
    return np.vstack(chunks) if chunks else np.zeros((0, 768), dtype=np.float16)


def encode_images_with_ckpt(
    model,
    preprocess,
    gids: List[str],
    batch_size: int = 64,
    label: str = "ALL",
    ckpt_path: Optional[Path] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Tuple[float, float, float, float]]]:
    """Encode all locally downloaded images with periodic checkpointing (100% resumable)."""
    emb_map: Dict[str, np.ndarray] = {}
    pil_map: Dict[str, Tuple[float, float, float, float]] = {}

    if ckpt_path and ckpt_path.is_file():
        ck = np.load(ckpt_path, allow_pickle=True)
        ck_ids = ck["gids"].tolist()
        ck_embs = ck["embs"]
        ck_pils = ck["pils"]
        for i, g in enumerate(ck_ids):
            emb_map[str(g)] = ck_embs[i]
            pil_map[str(g)] = tuple(float(x) for x in ck_pils[i])
        print(f"  [IMG:{label}] Loaded checkpoint: {len(emb_map):,} already encoded", flush=True)

    todo = [g for g in dict.fromkeys(gids) if g not in emb_map and (IMG_DIR / f"{g}.jpg").is_file()]
    print(f"  [IMG:{label}] Remaining to encode: {len(todo):,} images (batch={batch_size})", flush=True)
    if not todo:
        return emb_map, pil_map

    t0 = time.time()
    buf_ids: List[str] = []
    buf_tensors: List[torch.Tensor] = []
    processed = 0

    def flush_batch() -> None:
        nonlocal processed
        if not buf_tensors:
            return
        x = torch.stack(buf_tensors, dim=0)
        with torch.no_grad():
            feats = model.encode_image(x)
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        arr = feats.cpu().numpy().astype(np.float16)
        for i, g in enumerate(buf_ids):
            emb_map[g] = arr[i]
        processed += len(buf_ids)
        buf_ids.clear()
        buf_tensors.clear()

    def save_ckpt() -> None:
        if not ckpt_path or not emb_map:
            return
        keys = list(emb_map.keys())
        np.savez_compressed(
            ckpt_path,
            gids=np.array(keys, dtype=object),
            embs=np.vstack([emb_map[k] for k in keys]).astype(np.float16),
            pils=np.array([pil_map[k] for k in keys], dtype=np.float32),
        )

    for g in todo:
        p = IMG_DIR / f"{g}.jpg"
        try:
            with Image.open(p) as im:
                rgb = im.convert("RGB")
                pil_map[g] = extract_pil_features(rgb)
                buf_tensors.append(preprocess(rgb))
                buf_ids.append(g)
        except Exception:
            continue

        if len(buf_tensors) >= batch_size:
            flush_batch()
            if processed % 1024 == 0 or processed == len(todo):
                el = time.time() - t0
                rate = processed / max(0.1, el)
                eta = (len(todo) - processed) / max(0.1, rate)
                print(
                    f"  [IMG:{label}] {processed:,}/{len(todo):,} ({processed/len(todo)*100:.1f}%) "
                    f"| {el:.1f}s ({rate:.1f} img/s, ETA {eta/60:.1f}m)",
                    flush=True,
                )
            if processed % 4096 == 0:
                save_ckpt()

    flush_batch()
    save_ckpt()
    print(f"  [IMG:{label}] Finished encoding {processed:,} new images | Total cached: {len(emb_map):,}", flush=True)
    return emb_map, pil_map


def fuse_multimodal(
    gids: List[str],
    e_txt: np.ndarray,
    emb_map: Dict[str, np.ndarray],
    pil_map: Dict[str, Tuple[float, float, float, float]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n, d = e_txt.shape
    e_img = np.zeros((n, d), dtype=np.float16)
    e_mm = np.zeros((n, d), dtype=np.float16)
    has_img = np.zeros(n, dtype=np.int8)
    cos_it = np.full(n, np.nan, dtype=np.float32)
    pil_arr = np.full((n, 4), np.nan, dtype=np.float32)

    for i, g in enumerate(gids):
        t_vec = e_txt[i].astype(np.float32)
        im_vec = emb_map.get(g)
        if im_vec is not None:
            iv = im_vec.astype(np.float32)
            has_img[i] = 1
            e_img[i] = im_vec
            cos_it[i] = float(np.dot(iv, t_vec))
            mm = 0.65 * iv + 0.35 * t_vec
            mm /= max(1e-9, float(np.linalg.norm(mm)))
            e_mm[i] = mm.astype(np.float16)
            pil_arr[i] = pil_map[g]
        else:
            e_mm[i] = e_txt[i]
    return e_img, e_mm, has_img, cos_it, pil_arr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--skip-images", action="store_true", help="Text-only fast mode")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--img-batch", type=int, default=64)
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(max(1, (torch.get_num_threads() or 4)))

    # 1. Load Master 31K CSV -> canonical `norm_name` designs (keep highest-order rep, preferring one with image)
    raw_rows: List[Dict[str, str]] = []
    with MASTER_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            raw_rows.append(r)

    def _ord_key(r: Dict[str, str]) -> Tuple[int, int]:
        try:
            o = int(float(r.get("orders") or 0))
        except Exception:
            o = 0
        has_u = 1 if str(r.get("shein_main_image") or "").strip() not in ("", "nan") else 0
        return (-o, -has_u)

    raw_rows.sort(key=_ord_key)

    seen: set[str] = set()
    bridge_norms: List[str] = []
    bridge_gids: List[str] = []
    bridge_texts: List[str] = []
    dl_tasks: Dict[str, str] = {}

    for r in raw_rows:
        nn = norm_name(r.get("title", ""))
        if not nn or nn in seen:
            continue
        seen.add(nn)
        gid = str(r.get("goods_id") or "").strip()
        if not gid:
            continue
        bridge_norms.append(nn)
        bridge_gids.append(gid)
        bridge_texts.append(
            clean_text_for_siglip(
                r.get("title", ""),
                r.get("shein_title", ""),
                r.get("shein_description", ""),
                r.get("shein_category", ""),
            )
        )
        u = pick_best_img_url(r.get("shein_main_image", ""), r.get("shein_images", ""))
        if u:
            dl_tasks[gid] = u

    # 2. Load 5,149 data_infer.csv
    infer_ids: List[str] = []
    infer_texts: List[str] = []
    with INFER_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            gid = str(r.get("goods_id") or "").strip()
            t = str(r.get("title") or "").strip()
            if gid and t:
                infer_ids.append(gid)
                infer_texts.append(clean_text_for_siglip(t, t, r.get("description", ""), r.get("category", "")))
                u = pick_best_img_url(r.get("main_image", ""), r.get("images", ""))
                if u and gid not in dl_tasks:
                    dl_tasks[gid] = u

    # 3. Load trend keywords + holiday prompts
    kw_texts: List[str] = []
    if TREND_PACK.is_file():
        tp = json.loads(TREND_PACK.read_text(encoding="utf-8"))
        kw_texts = [str(k["keyword"]) for k in (tp.get("keyword_signals") or [])]
    hol_ids = [h["id"] for h in HOLIDAY_CALENDAR]
    hol_prompts = [h["prompt"] for h in HOLIDAY_CALENDAR]

    print(
        f"[v5-MM] Canonical Bridge={len(bridge_norms):,} | data_infer={len(infer_ids):,} "
        f"| Unique image URLs={len(dl_tasks):,} | Trend KWs={len(kw_texts)} | Holidays={len(hol_ids)}",
        flush=True,
    )

    # 4. Download missing images concurrently
    if not args.skip_download and not args.skip_images:
        need_dl = [(g, u) for g, u in dl_tasks.items() if not ((IMG_DIR / f"{g}.jpg").is_file() and (IMG_DIR / f"{g}.jpg").stat().st_size > 1200)]
        already = len(dl_tasks) - len(need_dl)
        print(f"[v5-MM] Image cache: {already:,} already on disk | Downloading {len(need_dl):,} images ({args.workers} threads)...", flush=True)
        if need_dl:
            td = time.time()
            ok_cnt = 0
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
                for i, (_, ok) in enumerate(ex.map(download_one_image, need_dl), 1):
                    if ok:
                        ok_cnt += 1
                    if i % 3000 == 0 or i == len(need_dl):
                        el = time.time() - td
                        print(
                            f"  [DL] {i:,}/{len(need_dl):,} | ok={ok_cnt:,} ({ok_cnt/i*100:.1f}%) | {el:.1f}s ({i/max(0.1,el):.0f} img/s)",
                            flush=True,
                        )

    # 5. Load Marqo-FashionSigLIP
    tm = time.time()
    print(f"[v5-MM] Loading {MODEL_ID} on CPU (threads={torch.get_num_threads()})...", flush=True)
    model, _, preprocess = open_clip.create_model_and_transforms(MODEL_ID)
    model.eval()
    tokenizer = open_clip.get_tokenizer(MODEL_ID)
    print(f"[v5-MM] Model loaded in {time.time()-tm:.1f}s", flush=True)

    # 6. Encode texts
    b_txt = encode_texts(model, tokenizer, bridge_texts, batch_size=256, label="Bridge-28k")
    i_txt = encode_texts(model, tokenizer, infer_texts, batch_size=256, label="Infer-5k")
    kw_emb = encode_texts(model, tokenizer, kw_texts, batch_size=64, label="Trend-KW") if kw_texts else np.zeros((0, 768), dtype=np.float16)
    hol_emb = encode_texts(model, tokenizer, hol_prompts, batch_size=32, label="Holidays-10")

    # 7. Encode images & fuse
    if args.skip_images:
        emb_map, pil_map = {}, {}
    else:
        all_gids = list(dict.fromkeys(bridge_gids + infer_ids))
        emb_map, pil_map = encode_images_with_ckpt(model, preprocess, all_gids, batch_size=args.img_batch, label="Bridge+Infer", ckpt_path=IMG_CKPT)

    b_img, b_mm, b_has_img, b_cos_it, b_pil = fuse_multimodal(bridge_gids, b_txt, emb_map, pil_map)
    i_img, i_mm, i_has_img, i_cos_it, i_pil = fuse_multimodal(infer_ids, i_txt, emb_map, pil_map)

    np.savez_compressed(
        OUT_NPZ,
        bridge_norms=np.array(bridge_norms, dtype=object),
        bridge_gids=np.array(bridge_gids, dtype=object),
        bridge_txt=b_txt,
        bridge_img=b_img,
        bridge_mm=b_mm,
        bridge_has_img=b_has_img,
        bridge_cos_it=b_cos_it,
        bridge_pil=b_pil,
        infer_ids=np.array(infer_ids, dtype=object),
        infer_txt=i_txt,
        infer_img=i_img,
        infer_mm=i_mm,
        infer_has_img=i_has_img,
        infer_cos_it=i_cos_it,
        infer_pil=i_pil,
        kw_texts=np.array(kw_texts, dtype=object),
        kw_emb=kw_emb,
        hol_ids=np.array(hol_ids, dtype=object),
        hol_emb=hol_emb,
    )

    meta = {
        "model_id": MODEL_ID,
        "dim": 768,
        "n_bridge_canonical": int(len(bridge_norms)),
        "bridge_has_img": int(b_has_img.sum()),
        "bridge_has_img_pct": round(float(b_has_img.mean()) * 100.0, 2),
        "n_infer": int(len(infer_ids)),
        "infer_has_img": int(i_has_img.sum()),
        "infer_has_img_pct": round(float(i_has_img.mean()) * 100.0, 2),
        "n_trend_kw": int(len(kw_texts)),
        "n_holidays": int(len(hol_ids)),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    OUT_META.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[v5-MM] ALL DONE in {meta['elapsed_sec']}s | Bridge img={meta['bridge_has_img']:,} ({meta['bridge_has_img_pct']}%) | Infer img={meta['infer_has_img']:,} ({meta['infer_has_img_pct']}%) -> {OUT_NPZ}", flush=True)


if __name__ == "__main__":
    main()
