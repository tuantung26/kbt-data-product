"""Extract L2-normalized Marqo-FashionSigLIP (768-d) text embeddings for:
  1. All canonical KBT Bridge designs (~28,380 unique titles from 31,027 SKUs)
  2. All 5,149 data_infer.csv titles (for instant zero-skew v4 inference)
  3. All 26 Google Trends keywords in Agent/seasonal_trend_packs.json

Saves compressed float16 embeddings into `C:\dataproduct\KBTBridgeTrain\embeddings_fashionsiglip.npz`
using `C:\SHEIN_Camoucat_Lite\.venv\Scripts\python.exe` (open_clip 4.3.0).
"""
from __future__ import annotations

import csv
import json
import re
import time
from pathlib import Path

import numpy as np
import open_clip
import torch

ROOT = Path(r"C:\dataproduct")
OUT_DIR = ROOT / "KBTBridgeTrain"
OUT_DIR.mkdir(parents=True, exist_ok=True)
BRIDGE_JSON = ROOT / "data" / "kbt_bridge" / "sku_performance_all.json"
INFER_CSV = ROOT / "data" / "camoucat_crawl" / "data_infer.csv"
TREND_PACK = ROOT / "Agent" / "seasonal_trend_packs.json"
OUT_NPZ = OUT_DIR / "embeddings_fashionsiglip.npz"
OUT_META = OUT_DIR / "embeddings_fashionsiglip_meta.json"

MODEL_ID = "hf-hub:Marqo/marqo-fashionSigLIP"


def norm_name(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "").strip().lower())


def encode_batched(model, tokenizer, texts: list[str], batch_size: int = 256, label: str = "") -> np.ndarray:
    t0 = time.time()
    n = len(texts)
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, n, batch_size):
            batch = texts[start : start + batch_size]
            toks = tokenizer(batch)
            feats = model.encode_text(toks)
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-9)
            chunks.append(feats.cpu().numpy().astype(np.float16))
            done = min(n, start + batch_size)
            if done % 4096 == 0 or done == n:
                elapsed = time.time() - t0
                rate = done / max(0.1, elapsed)
                print(f"  [{label}] {done:,}/{n:,} ({done/n*100:.1f}%) | {elapsed:.1f}s ({rate:.0f} titles/s)", flush=True)
    return np.vstack(chunks) if chunks else np.zeros((0, 768), dtype=np.float16)


def main() -> None:
    t0 = time.time()
    torch.set_num_threads(max(1, (torch.get_num_threads() or 4)))
    print(f"[FashionSigLIP] Loading {MODEL_ID} on CPU (threads={torch.get_num_threads()})...", flush=True)
    model, _, _ = open_clip.create_model_and_transforms(MODEL_ID)
    model.eval()
    tokenizer = open_clip.get_tokenizer(MODEL_ID)
    print(f"[FashionSigLIP] Model loaded in {time.time()-t0:.1f}s", flush=True)

    # 1. Deduplicate 31,027 KBT Bridge SKUs by normalized title (keep highest-order rep)
    raw = json.loads(BRIDGE_JSON.read_text(encoding="utf-8"))["rows"]
    raw.sort(key=lambda r: -int(r.get("orders") or 0))
    seen: set[str] = set()
    bridge_norms: list[str] = []
    bridge_titles: list[str] = []
    for r in raw:
        t = str(r.get("title") or "").strip()
        nn = norm_name(t)
        if not nn or nn in seen:
            continue
        seen.add(nn)
        bridge_norms.append(nn)
        bridge_titles.append(t)

    # 2. Load 5,149 data_infer.csv titles
    infer_ids: list[str] = []
    infer_titles: list[str] = []
    with INFER_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            gid = str(r.get("goods_id") or "").strip()
            t = str(r.get("title") or "").strip()
            if gid and t:
                infer_ids.append(gid)
                infer_titles.append(t)

    # 3. Load trend keywords
    kw_texts: list[str] = []
    if TREND_PACK.is_file():
        tp = json.loads(TREND_PACK.read_text(encoding="utf-8"))
        kw_texts = [str(k["keyword"]) for k in (tp.get("keyword_signals") or [])]

    print(
        f"[FashionSigLIP] Encoding {len(bridge_titles):,} Bridge designs + {len(infer_titles):,} data_infer + {len(kw_texts)} trend kws...",
        flush=True,
    )
    emb_bridge = encode_batched(model, tokenizer, bridge_titles, batch_size=256, label="Bridge-28k")
    emb_infer = encode_batched(model, tokenizer, infer_titles, batch_size=256, label="Infer-5k")
    emb_kw = encode_batched(model, tokenizer, kw_texts, batch_size=64, label="Trend-KW") if kw_texts else np.zeros((0, emb_bridge.shape[1]), dtype=np.float16)

    np.savez_compressed(
        OUT_NPZ,
        bridge_norms=np.array(bridge_norms, dtype=object),
        bridge_emb=emb_bridge,
        infer_ids=np.array(infer_ids, dtype=object),
        infer_emb=emb_infer,
        kw_texts=np.array(kw_texts, dtype=object),
        kw_emb=emb_kw,
    )
    meta = {
        "model_id": MODEL_ID,
        "dim": int(emb_bridge.shape[1]),
        "n_bridge_canonical": int(len(bridge_norms)),
        "n_infer": int(len(infer_ids)),
        "n_trend_kw": int(len(kw_texts)),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    OUT_META.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[FashionSigLIP] DONE in {meta['elapsed_sec']}s | dim={meta['dim']} -> {OUT_NPZ}", flush=True)


if __name__ == "__main__":
    main()
