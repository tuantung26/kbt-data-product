"""Add local DINOv3 visual embeddings to the SHEIN product master CSV.

This is a post-crawl enrichment step. It does not overwrite source SHEIN fields;
it adds ai_visual_* columns and stores vectors in runs/visual_ai/dinov3_embeddings.npz.

The model is an image representation model, not a sales predictor or a calibrated
fashion classifier. Missing/failed images remain explicitly marked.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CSV = ROOT / "data_crawl.csv"
DEFAULT_OUT = ROOT / "runs" / "visual_ai"
DEFAULT_IMAGES = DEFAULT_OUT / "images"
MODEL_NAME = "hf-hub:timm/vit_small_patch16_dinov3.lvd1689m"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def safe_image_name(goods_id: str, image_url: str) -> str:
    ext = Path(image_url.split("?", 1)[0]).suffix.lower()
    if ext not in {".jpg", ".jpeg", ".png", ".webp"}:
        ext = ".img"
    return f"{goods_id}{ext}"


def download_image(goods_id: str, url: str, image_dir: Path, timeout: int) -> tuple[str, str, str, str]:
    """Return goods_id, status, local_path, sha256."""
    if not url:
        return goods_id, "missing_url", "", ""
    image_dir.mkdir(parents=True, exist_ok=True)
    dst = image_dir / safe_image_name(goods_id, url)
    try:
        if dst.exists() and dst.stat().st_size > 500:
            data = dst.read_bytes()
        else:
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "KBT-Camoucat-Visual-Enricher/1.0",
                    "Referer": "https://us.shein.com/",
                },
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            if len(data) < 500:
                return goods_id, "download_too_small", "", ""
            dst.write_bytes(data)
        with Image.open(dst) as im:
            im.verify()
        return goods_id, "ok", str(dst), sha256_bytes(data)
    except Exception as exc:
        return goods_id, f"image_error:{type(exc).__name__}", "", ""


def load_model():
    import timm
    import torch
    from timm.data import create_transform, resolve_model_data_config

    model = timm.create_model(MODEL_NAME, pretrained=True).eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device=device, dtype=torch.float32)
    transform = create_transform(**resolve_model_data_config(model), is_training=False)
    return torch, model, transform, device


def encode_batch(torch, model, transform, device: str, paths: list[str]) -> np.ndarray:
    images = []
    for path in paths:
        with Image.open(path) as im:
            images.append(transform(im.convert("RGB")))
    batch = torch.stack(images).to(device=device, dtype=torch.float32)
    with torch.inference_mode():
        features = model.forward_features(batch)
        if features.ndim == 3:
            features = features.mean(dim=1)
        elif features.ndim == 4:
            features = features.mean(dim=(2, 3))
        features = torch.nn.functional.normalize(features.float(), dim=1)
    return features.cpu().numpy().astype(np.float32)


def atomic_write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=path.stem + "_", suffix=".csv.tmp", dir=path.parent)
    os.close(fd)
    temp = Path(temp_name)
    try:
        with temp.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", default=str(DEFAULT_CSV))
    ap.add_argument("--output", default=str(DEFAULT_OUT))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--timeout", type=int, default=20)
    ap.add_argument("--force", action="store_true", help="Recompute rows that already have ai_visual_status=ok")
    args = ap.parse_args()

    csv_path = Path(args.csv).resolve()
    out_dir = Path(args.output).resolve()
    image_dir = out_dir / "images"
    emb_path = out_dir / "dinov3_embeddings.npz"
    meta_path = out_dir / "dinov3_embeddings_meta.json"
    out_dir.mkdir(parents=True, exist_ok=True)

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    if not rows or "goods_id" not in fieldnames:
        raise RuntimeError(f"CSV không có dữ liệu hoặc thiếu goods_id: {csv_path}")

    added = [
        "ai_visual_model", "ai_visual_status", "ai_visual_image_sha256",
        "ai_visual_image_path", "ai_visual_embedding_key", "ai_visual_embedding_dim",
    ]
    for name in added:
        if name not in fieldnames:
            fieldnames.append(name)

    candidates = []
    for idx, row in enumerate(rows):
        gid = str(row.get("goods_id") or "").strip()
        url = str(row.get("shein_main_image") or "").strip()
        old_status = str(row.get("ai_visual_status") or "").strip()
        if not gid or not url:
            row["ai_visual_model"] = MODEL_NAME
            row["ai_visual_status"] = "missing_url"
            continue
        if old_status == "ok" and not args.force:
            continue
        candidates.append((idx, gid, url))

    download_results: dict[str, tuple[str, str, str]] = {}
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {
            pool.submit(download_image, gid, url, image_dir, args.timeout): (idx, gid)
            for idx, gid, url in candidates
        }
        for future in as_completed(futures):
            idx, gid = futures[future]
            _, status, local_path, digest = future.result()
            download_results[gid] = (status, local_path, digest)
            row = rows[idx]
            row["ai_visual_model"] = MODEL_NAME
            row["ai_visual_status"] = status
            row["ai_visual_image_sha256"] = digest
            row["ai_visual_image_path"] = local_path
            row["ai_visual_embedding_key"] = ""
            row["ai_visual_embedding_dim"] = ""

    torch, model, transform, device = load_model()
    vectors: dict[str, np.ndarray] = {}
    pending = []
    for idx, row in enumerate(rows):
        gid = str(row.get("goods_id") or "").strip()
        status = str(row.get("ai_visual_status") or "").strip()
        local_path = str(row.get("ai_visual_image_path") or "").strip()
        if status == "ok" and local_path:
            pending.append((idx, gid, local_path))

    for start in range(0, len(pending), max(1, args.batch_size)):
        batch = pending[start:start + max(1, args.batch_size)]
        paths = [x[2] for x in batch]
        try:
            encoded = encode_batch(torch, model, transform, device, paths)
            for (idx, gid, _), vector in zip(batch, encoded):
                vectors[gid] = vector
                rows[idx]["ai_visual_status"] = "ok"
                rows[idx]["ai_visual_embedding_key"] = gid
                rows[idx]["ai_visual_embedding_dim"] = str(int(vector.shape[0]))
        except Exception as exc:
            for idx, _, _ in batch:
                rows[idx]["ai_visual_status"] = f"encode_error:{type(exc).__name__}"

    if vectors:
        keys = sorted(vectors)
        matrix = np.stack([vectors[k] for k in keys]).astype(np.float32)
        np.savez_compressed(emb_path, goods_id=np.array(keys), embeddings=matrix)
        meta = {
            "model": MODEL_NAME,
            "device": device,
            "dim": int(matrix.shape[1]),
            "count": int(matrix.shape[0]),
            "normalized": True,
            "source_csv": str(csv_path),
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    atomic_write_csv(csv_path, fieldnames, rows)

    statuses: dict[str, int] = {}
    for row in rows:
        status = str(row.get("ai_visual_status") or "")
        statuses[status] = statuses.get(status, 0) + 1
    print(json.dumps({
        "csv": str(csv_path), "model": MODEL_NAME, "device": device,
        "vectors": len(vectors), "embedding_file": str(emb_path),
        "statuses": statuses,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
