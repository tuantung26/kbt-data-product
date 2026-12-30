"""1-Command Refresher: Cập nhật Trend (Google Trends US + Reddit + Web + KBT MCP) & OpenCLIP Embeddings.

Chạy định kỳ (hàng tuần hoặc trước mỗi đợt infer mới):
  C:\\dataproduct\\.venv\\Scripts\\python.exe -u Agent\\refresh_trend_and_embeddings.py
  C:\\dataproduct\\.venv\\Scripts\\python.exe -u Agent\\refresh_trend_and_embeddings.py --as-of 2026-12-28 --reembed-images

Luồng tự động:
  1. Gọi `Agent/trend_updater.py` cập nhật Google Trends 52w (SerpAPI), thảo luận Reddit US
     (public JSON + SerpAPI `site:reddit.com` fallback), bài viết Web, KBT MCP -> `Agent/seasonal_trend_packs.json`.
  2. Gọi OpenCLIP ViT-B-32 Text Encoder (tự động chọn Python venv có `torch` + `open_clip`) để embed toàn bộ
     từ khóa Trend + tiêu đề Reddit -> lưu vào `Agent/cache/trend_keyword_embeddings.npz` & `_meta.json`.
  3. (Tùy chọn `--reembed-images`) Quét và cập nhật OpenCLIP Image Embeddings cho ảnh mới trong `data/product_images/`.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(r"C:\dataproduct")
AGENT_DIR = ROOT / "Agent"
CACHE_DIR = AGENT_DIR / "cache"
PACK_PATH = AGENT_DIR / "seasonal_trend_packs.json"
KW_EMB_NPZ = CACHE_DIR / "trend_keyword_embeddings.npz"
KW_EMB_META = CACHE_DIR / "trend_keyword_embeddings_meta.json"

CLIP_PYTHON_CANDIDATES = [
    Path(r"C:\SHEIN_Camoucat_Lite\.venv\Scripts\python.exe"),
    Path(sys.executable),
]


def _pick_clip_python() -> Path:
    for py in CLIP_PYTHON_CANDIDATES:
        if not py.exists():
            continue
        chk = subprocess.run(
            [str(py), "-c", "import torch, open_clip"],
            capture_output=True,
            text=True,
        )
        if chk.returncode == 0:
            return py
    raise RuntimeError(
        "Không tìm thấy Python venv nào có `torch` + `open_clip`. "
        "Kiểm tra C:\\SHEIN_Camoucat_Lite\\.venv hoặc cài `open_clip_torch`."
    )


def _run_trend_update(as_of: str, no_llm: bool = False) -> dict:
    cmd = [sys.executable, "-u", str(AGENT_DIR / "trend_updater.py"), "--as-of", as_of]
    if no_llm:
        cmd.append("--no-llm")
    print(f"[1/3] Đang cập nhật Trend (Google Trends US + Reddit + Web + KBT MCP) as_of={as_of}...", flush=True)
    res = subprocess.run(cmd, cwd=str(ROOT))
    if res.returncode != 0:
        raise RuntimeError(f"trend_updater.py thất bại với exit code {res.returncode}")
    pack = json.loads(PACK_PATH.read_text(encoding="utf-8"))
    ss = pack.get("sources_summary") or {}
    print(
        f"      -> OK | GT: {ss.get('google_trends')} | Reddit: {ss.get('reddit_discussions_fetched', 0)} bài "
        f"| Web: {ss.get('web_articles_fetched', 0)} bài | Compiler: {ss.get('compiler_backend')}",
        flush=True,
    )
    return pack


def _embed_trend_keywords(clip_py: Path, pack: dict) -> dict:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    kws = pack.get("keyword_signals") or []
    kw_texts = [str(k["keyword"]) for k in kws]
    kw_cats = [str(k["category"]) for k in kws]

    print(f"[2/3] Đang chạy OpenCLIP ViT-B-32 Text Embedding cho {len(kw_texts)} từ khóa Trend (via {clip_py})...", flush=True)
    helper_code = r"""
import json, sys, numpy as np, torch, open_clip
pack_path, out_npz, out_meta = sys.argv[1], sys.argv[2], sys.argv[3]
pack = json.loads(open(pack_path, encoding='utf-8').read())
kws = pack.get('keyword_signals') or []
texts = [str(k['keyword']) for k in kws]
cats = [str(k['category']) for k in kws]

model, _, _ = open_clip.create_model_and_transforms('ViT-B-32', pretrained='laion2b_s34b_b79k')
model.eval()
tok = open_clip.get_tokenizer('ViT-B-32')
with torch.no_grad():
    v = model.encode_text(tok(texts))
    v = (v / v.norm(dim=-1, keepdim=True)).cpu().numpy().astype(np.float32)

np.savez_compressed(out_npz, embeddings=v, keywords=np.array(texts, dtype=object), categories=np.array(cats, dtype=object))
meta = {
    'model': 'OpenCLIP ViT-B-32 (laion2b_s34b_b79k)',
    'as_of': pack.get('as_of'),
    'updated_at': pack.get('updated_at'),
    'count': int(len(texts)),
    'dim': int(v.shape[1]),
    'keywords': texts,
    'categories': cats,
}
open(out_meta, 'w', encoding='utf-8').write(json.dumps(meta, ensure_ascii=False, indent=2))
print(f'      -> Saved {out_npz} | shape={v.shape}')
"""
    res = subprocess.run(
        [str(clip_py), "-c", helper_code, str(PACK_PATH), str(KW_EMB_NPZ), str(KW_EMB_META)],
        cwd=str(ROOT),
    )
    if res.returncode != 0:
        raise RuntimeError(f"OpenCLIP text embedding thất bại (exit {res.returncode})")
    return json.loads(KW_EMB_META.read_text(encoding="utf-8"))


def _reembed_images_if_needed(clip_py: Path, force: bool = False) -> None:
    img_dir = ROOT / "data" / "product_images"
    parquet_path = CACHE_DIR / "visual_embeddings.parquet"
    n_imgs = len(list(img_dir.glob("*.jpg"))) + len(list(img_dir.glob("*.png"))) + len(list(img_dir.glob("*.webp"))) if img_dir.exists() else 0
    if not force:
        print(f"[3/3] Visual Image Embeddings: hiện có {n_imgs} ảnh trong data/product_images/ (truyền --reembed-images nếu mới bổ sung ảnh mới).", flush=True)
        return
    print(f"[3/3] Đang re-embed toàn bộ {n_imgs} ảnh sản phẩm bằng OpenCLIP ViT-B-32...", flush=True)
    res = subprocess.run(
        [str(clip_py), "-u", str(AGENT_DIR / "visual_feature_extractor.py")],
        cwd=str(ROOT),
    )
    if res.returncode != 0:
        print(f"      [WARN] visual_feature_extractor exit {res.returncode} (giữ nguyên cache cũ {parquet_path.name}).", flush=True)


def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser(description="Cập nhật Trend (Google Trends + Reddit + Web + MCP) & OpenCLIP Embeddings")
    ap.add_argument("--as-of", default=datetime.now().strftime("%Y-%m-%d"), help="Ngày mốc cập nhật (YYYY-MM-DD)")
    ap.add_argument("--no-llm", action="store_true", help="Bỏ qua LLM compiler (dùng deterministic compiler)")
    ap.add_argument("--reembed-images", action="store_true", help="Chạy lại OpenCLIP Image Embedding cho ảnh sản phẩm")
    args = ap.parse_args()

    pack = _run_trend_update(args.as_of, no_llm=args.no_llm)
    clip_py = _pick_clip_python()
    meta = _embed_trend_keywords(clip_py, pack)
    _reembed_images_if_needed(clip_py, force=args.reembed_images)
    print(
        f"\n[Refresh-Trend-Emb] HOÀN TẤT trong {time.time() - t0:.1f}s | "
        f"as_of={args.as_of} | TrendPack={PACK_PATH.name} | KwEmb={meta['count']}x{meta['dim']} ({KW_EMB_NPZ.name})",
        flush=True,
    )


if __name__ == "__main__":
    main()
