"""
Visual Feature Extractor (v3.0) — Sẵn sàng xóa mù ảnh trước khi có pipeline crawler.

Thiết kế 2 tầng an toàn:
  - Tầng 1 (Không train backbone):
      + Nhánh nhẹ mặc định (0 dependency nặng, chỉ dùng PIL + numpy + pyarrow):
        has_image, sha256, dhash_64 (clone dedup), vis_resolution_mp,
        vis_aspect_ratio, vis_brightness_mean, vis_bg_clutter_score.
      + Nhánh Full Visual (tự kích hoạt khi có `torch` + `open_clip_torch`):
        6 Zero-Shot Contrastive Probes + embedding vector chuẩn hóa L2
        (ưu tiên OpenCLIP ViT-B-32 hoặc Marqo-FashionSigLIP, chạy CPU-only an toàn).
  - Tầng 2 (Train-Only Similarity — 0% Test Leakage):
      + vis_sim_nw_centroid & vis_knn5_nw_prob tính strict trên train_idx / OOF fold.
  - Missingness-Safe:
      + Khi thiếu ảnh (has_image == 0): TẤT CẢ cột `vis_*` BẮT BUỘC là `np.nan`
        (tuyệt đối KHÔNG điền 0.0).
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None

BASE_DIR = Path(__file__).resolve().parent.parent
PRIMARY_IMAGES_DIR = BASE_DIR / "data" / "product_images"
LEGACY_IMAGES_DIR = BASE_DIR / "Agent" / "images"
CACHE_DIR = BASE_DIR / "Agent" / "cache"
CACHE_PARQUET_PATH = CACHE_DIR / "visual_embeddings.parquet"

SUPPORTED_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")

# 6 cặp prompt đối lập cho Zero-Shot Contrastive Probes
ZERO_SHOT_PROBE_PAIRS: Dict[str, Tuple[str, str]] = {
    "vis_probe_fabric_quality": (
        "thick structured luxury fashion fabric, crisp tailoring and stitching",
        "thin cheap flimsy wrinkled fabric, poor stitching quality",
    ),
    "vis_probe_tiktok_appeal": (
        "eye-catching vibrant studio fashion photo, high contrast flattering lighting",
        "dull flat low-resolution product photo, boring lighting",
    ),
    "vis_probe_flattering_fit": (
        "flattering tailored silhouette, clean waist definition on model",
        "baggy shapeless ill-fitting garment, awkward silhouette",
    ),
    "vis_probe_sheer_risk": (
        "see-through sheer thin mesh fabric, unlined transparent garment",
        "opaque thick lined non-sheer structured garment",
    ),
    "vis_probe_expectation_gap": (
        "heavily edited glossy studio glamour shot with unrealistic glow",
        "natural lighting realistic garment texture true to life",
    ),
    "vis_probe_seasonal_vibe": (
        "festive party velvet sequin cozy winter evening fashion outfit",
        "lightweight beach resort summer floral casual outfit",
    ),
}

PIL_FEATURE_COLS = [
    "vis_resolution_mp",
    "vis_aspect_ratio",
    "vis_brightness_mean",
    "vis_bg_clutter_score",
]
PROBE_FEATURE_COLS = list(ZERO_SHOT_PROBE_PAIRS.keys())
SIM_FEATURE_COLS = [
    "vis_sim_nw_centroid",
    "vis_knn5_nw_prob",
    "vis_sim_hot_shein_30d",
]
ALL_VISUAL_NUMERIC_COLS = PIL_FEATURE_COLS + PROBE_FEATURE_COLS + SIM_FEATURE_COLS
ALL_VISUAL_FEATURE_COLS = ["has_image"] + ALL_VISUAL_NUMERIC_COLS

MIN_TRAIN_IMAGES_FOR_ML = int(os.environ.get("KBT_MIN_TRAIN_IMAGES_FOR_ML", "200"))


def get_image_search_dirs(extra_dirs: Optional[Sequence[Path]] = None) -> List[Path]:
    """Trả về thứ tự ưu tiên thư mục ảnh: data/product_images/ -> Agent/images/."""
    dirs: List[Path] = []
    if extra_dirs:
        for d in extra_dirs:
            if d is not None:
                dirs.append(Path(d))
    dirs.extend([PRIMARY_IMAGES_DIR, LEGACY_IMAGES_DIR])
    dedup: List[Path] = []
    seen = set()
    for d in dirs:
        key = str(d.resolve()) if d.exists() else str(d)
        if key not in seen:
            seen.add(key)
            dedup.append(d)
    return dedup


def resolve_product_image_path(
    ma_shein: Any,
    search_dirs: Optional[Sequence[Path]] = None,
) -> Optional[Path]:
    """Tìm ảnh sản phẩm theo <ma_shein>.{jpg,jpeg,png,webp} theo thứ tự ưu tiên."""
    code = str(ma_shein or "").strip()
    if not code:
        return None
    for d in get_image_search_dirs(search_dirs):
        if not d.exists():
            continue
        for ext in SUPPORTED_IMAGE_EXTS:
            cand = d / f"{code}{ext}"
            if cand.exists() and cand.is_file():
                return cand
    return None


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash_64(img: "Image.Image") -> str:
    """Tính perceptual dHash-64 thuần bằng PIL + numpy (không cần thư viện imagehash)."""
    gray = img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = diff.flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return f"{val:016x}"


def hamming_distance_hex64(h1: Optional[str], h2: Optional[str]) -> int:
    if not h1 or not h2:
        return 64
    try:
        x = int(str(h1), 16) ^ int(str(h2), 16)
        return x.bit_count()
    except Exception:
        return 64


def extract_pil_features(img_path: Path) -> Dict[str, Any]:
    """Trích metadata chất lượng ảnh + dHash-64 thuần PIL/numpy (chạy 0 GPU)."""
    out: Dict[str, Any] = {
        "has_image": 0,
        "sha256": None,
        "dhash_64": None,
        "vis_resolution_mp": np.nan,
        "vis_aspect_ratio": np.nan,
        "vis_brightness_mean": np.nan,
        "vis_bg_clutter_score": np.nan,
    }
    if Image is None or not img_path.exists():
        return out
    try:
        sha = compute_file_sha256(img_path)
        with Image.open(img_path) as raw:
            rgb = raw.convert("RGB")
            w, h = rgb.size
            if w <= 0 or h <= 0:
                return out
            dhash = compute_dhash_64(rgb)
            # Resize nhỏ để đo độ sáng & độ rối viền nhanh, ổn định
            small = rgb.resize((128, 128), Image.Resampling.BILINEAR)
            gray = np.asarray(small.convert("L"), dtype=np.float32) / 255.0
            brightness = float(np.mean(gray))
            # Gradient ở viền 15% ảnh (nền studio sạch -> clutter thấp)
            b = max(4, int(128 * 0.15))
            border_mask = np.zeros_like(gray, dtype=bool)
            border_mask[:b, :] = True
            border_mask[-b:, :] = True
            border_mask[:, :b] = True
            border_mask[:, -b:] = True
            gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
            gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
            grad = gx + gy
            clutter = float(np.mean(grad[border_mask]))
            out.update(
                {
                    "has_image": 1,
                    "sha256": sha,
                    "dhash_64": dhash,
                    "vis_resolution_mp": round((w * h) / 1_000_000.0, 4),
                    "vis_aspect_ratio": round(w / max(1.0, float(h)), 4),
                    "vis_brightness_mean": round(brightness, 4),
                    "vis_bg_clutter_score": round(clutter, 4),
                }
            )
    except Exception:
        return out
    return out


class OptionalClipEncoder:
    """
    Lazy loader cho OpenCLIP / Marqo-FashionSigLIP (CPU-only an toàn).
    Nếu chưa cài `torch` hoặc `open_clip_torch`, trả về available=False mà không crash.
    """

    def __init__(self, model_name: Optional[str] = None, pretrained: Optional[str] = None):
        self.model_name = model_name or os.environ.get("KBT_CLIP_MODEL", "ViT-B-32")
        self.pretrained = pretrained or os.environ.get("KBT_CLIP_PRETRAINED", "laion2b_s34b_b79k")
        self.available = False
        self._model = None
        self._preprocess = None
        self._tokenizer = None
        self._probe_text_embs: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self._init_error: Optional[str] = None

    def try_load(self) -> bool:
        if self.available:
            return True
        if self._init_error is not None:
            return False
        if os.environ.get("KBT_DISABLE_CLIP", "0") == "1":
            self._init_error = "disabled_by_env"
            return False
        try:
            import torch
            import open_clip

            torch.set_num_threads(max(1, min(6, os.cpu_count() or 4)))
            model, _, preprocess = open_clip.create_model_and_transforms(
                self.model_name, pretrained=self.pretrained, device="cpu"
            )
            model.eval()
            tokenizer = open_clip.get_tokenizer(self.model_name)
            self._model = model
            self._preprocess = preprocess
            self._tokenizer = tokenizer
            self._encode_probe_texts(torch)
            self.available = True
            return True
        except Exception as exc:
            self._init_error = str(exc)
            self.available = False
            return False

    def _encode_probe_texts(self, torch_mod: Any) -> None:
        self._probe_text_embs = {}
        with torch_mod.no_grad():
            for key, (pos_txt, neg_txt) in ZERO_SHOT_PROBE_PAIRS.items():
                toks = self._tokenizer([pos_txt, neg_txt])
                feats = self._model.encode_text(toks)
                feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                arr = feats.cpu().numpy().astype(np.float32)
                self._probe_text_embs[key] = (arr[0], arr[1])

    def encode_image_and_probes(self, img_path: Path) -> Tuple[Optional[np.ndarray], Dict[str, float]]:
        probes = {k: np.nan for k in PROBE_FEATURE_COLS}
        if not self.try_load() or Image is None or not img_path.exists():
            return None, probes
        try:
            import torch

            with Image.open(img_path) as raw:
                tensor = self._preprocess(raw.convert("RGB")).unsqueeze(0)
            with torch.no_grad():
                feat = self._model.encode_image(tensor)
                feat = feat / feat.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                vec = feat[0].cpu().numpy().astype(np.float32)
            for key, (pos_v, neg_v) in self._probe_text_embs.items():
                probes[key] = round(float(np.dot(vec, pos_v) - np.dot(vec, neg_v)), 5)
            return vec, probes
        except Exception:
            return None, probes


def load_visual_cache(cache_path: Path = CACHE_PARQUET_PATH) -> pd.DataFrame:
    if cache_path.exists():
        try:
            df = pd.read_parquet(cache_path)
            if "ma_shein" in df.columns:
                df["ma_shein"] = df["ma_shein"].astype(str)
                return df
        except Exception:
            pass
    return pd.DataFrame(
        columns=["ma_shein", "sha256", "model_id", "has_image", "dhash_64"]
        + PIL_FEATURE_COLS
        + PROBE_FEATURE_COLS
        + ["embedding"]
    )


def save_visual_cache(df: pd.DataFrame, cache_path: Path = CACHE_PARQUET_PATH) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache_path, index=False)


def build_visual_feature_table(
    ma_shein_list: Iterable[Any],
    search_dirs: Optional[Sequence[Path]] = None,
    cache_path: Path = CACHE_PARQUET_PATH,
    use_clip: bool = True,
    persist_cache: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Optional[np.ndarray]]]:
    """
    Trích bảng đặc trưng ảnh Missingness-Safe cho danh sách mã SHEIN.
    - Nếu không có ảnh: has_image = 0 và TẤT CẢ cột `vis_*` là `np.nan`.
    - Nếu có ảnh: tự đọc cache incremental theo (ma_shein, sha256); chỉ tính mới phần thay đổi.
    """
    codes = [str(x).strip() for x in ma_shein_list]
    cache_df = load_visual_cache(cache_path)
    cache_index: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if not cache_df.empty and "ma_shein" in cache_df.columns and "sha256" in cache_df.columns:
        for rec in cache_df.to_dict(orient="records"):
            k = (str(rec.get("ma_shein") or ""), str(rec.get("sha256") or ""))
            cache_index[k] = rec

    encoder = OptionalClipEncoder() if use_clip else None
    rows: List[Dict[str, Any]] = []
    embeddings: Dict[str, Optional[np.ndarray]] = {}
    new_cache_records: List[Dict[str, Any]] = []
    cache_dirty = False

    for code in codes:
        row: Dict[str, Any] = {
            "ma_shein": code,
            "has_image": 0,
            "sha256": None,
            "dhash_64": None,
            "image_path": None,
        }
        for col in ALL_VISUAL_NUMERIC_COLS:
            row[col] = np.nan

        img_path = resolve_product_image_path(code, search_dirs=search_dirs)
        if img_path is None:
            embeddings[code] = None
            rows.append(row)
            continue

        sha = compute_file_sha256(img_path)
        cached = cache_index.get((code, sha))
        if cached is not None and int(cached.get("has_image") or 0) == 1:
            row["has_image"] = 1
            row["sha256"] = sha
            row["dhash_64"] = cached.get("dhash_64")
            row["image_path"] = str(img_path)
            for col in PIL_FEATURE_COLS + PROBE_FEATURE_COLS:
                val = cached.get(col)
                row[col] = np.nan if val is None or (isinstance(val, float) and np.isnan(val)) else float(val)
            emb_raw = cached.get("embedding")
            if emb_raw is not None and len(emb_raw) > 0:
                embeddings[code] = np.asarray(emb_raw, dtype=np.float32)
            else:
                embeddings[code] = None
            rows.append(row)
            continue

        pil_feat = extract_pil_features(img_path)
        if int(pil_feat.get("has_image") or 0) == 0:
            embeddings[code] = None
            rows.append(row)
            continue

        row.update(pil_feat)
        row["image_path"] = str(img_path)
        vec = None
        if encoder is not None:
            vec, probes = encoder.encode_image_and_probes(img_path)
            for k, v in probes.items():
                row[k] = v
        embeddings[code] = vec

        cache_rec = {
            "ma_shein": code,
            "sha256": sha,
            "model_id": encoder.model_name if (encoder is not None and encoder.available) else "pil_only",
            "has_image": 1,
            "dhash_64": row["dhash_64"],
            "embedding": vec.tolist() if vec is not None else None,
        }
        for col in PIL_FEATURE_COLS + PROBE_FEATURE_COLS:
            cache_rec[col] = row[col]
        new_cache_records.append(cache_rec)
        cache_dirty = True
        rows.append(row)

    if cache_dirty and persist_cache and new_cache_records:
        new_df = pd.DataFrame(new_cache_records)
        if cache_df.empty:
            merged = new_df
        else:
            merged = pd.concat([cache_df, new_df], ignore_index=True)
            merged = merged.drop_duplicates(subset=["ma_shein", "sha256"], keep="last")
        save_visual_cache(merged, cache_path)

    return pd.DataFrame(rows), embeddings


def compute_train_only_visual_similarity(
    ma_shein_series: Sequence[str],
    embeddings: Dict[str, Optional[np.ndarray]],
    train_mask: np.ndarray,
    y_train_binary: np.ndarray,
    cv_folds: Optional[np.ndarray] = None,
    k: int = 5,
    hot_reference_embeddings: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """
    Tính `vis_sim_nw_centroid`, `vis_knn5_nw_prob`, `vis_sim_hot_shein_30d`
    TUYỆT ĐỐI CHỈ DÙNG TẬP TRAIN (và OOF leave-one-fold-out nếu có `cv_folds`),
    đảm bảo 0% leakage từ tập Test. Mẫu thiếu ảnh hoặc thiếu embedding giữ `np.nan`.
    """
    n = len(ma_shein_series)
    sim_centroid = np.full(n, np.nan, dtype=float)
    knn_prob = np.full(n, np.nan, dtype=float)
    sim_hot = np.full(n, np.nan, dtype=float)

    train_mask = np.asarray(train_mask, dtype=bool)
    y_arr = np.asarray(y_train_binary, dtype=float)

    # Chuẩn hóa hot reference centroid nếu có
    hot_centroid = None
    if hot_reference_embeddings is not None and len(hot_reference_embeddings) > 0:
        hc = np.mean(np.asarray(hot_reference_embeddings, dtype=np.float32), axis=0)
        nrm = float(np.linalg.norm(hc))
        if nrm > 1e-8:
            hot_centroid = hc / nrm

    valid_vecs: Dict[int, np.ndarray] = {}
    for i, code in enumerate(ma_shein_series):
        v = embeddings.get(str(code).strip())
        if v is not None and len(v) > 0:
            nrm = float(np.linalg.norm(v))
            if nrm > 1e-8:
                valid_vecs[i] = (v / nrm).astype(np.float32)

    if not valid_vecs:
        return pd.DataFrame(
            {
                "vis_sim_nw_centroid": sim_centroid,
                "vis_knn5_nw_prob": knn_prob,
                "vis_sim_hot_shein_30d": sim_hot,
            }
        )

    def _score_against_pool(idx_target: int, pool_indices: List[int]) -> Tuple[float, float]:
        if not pool_indices:
            return np.nan, np.nan
        v_t = valid_vecs[idx_target]
        pool_vecs = np.stack([valid_vecs[j] for j in pool_indices], axis=0)
        pool_y = np.array([y_arr[j] for j in pool_indices], dtype=float)

        # Centroid của Net Winner trong pool
        pos_vecs = pool_vecs[pool_y >= 0.5]
        c_sim = np.nan
        if len(pos_vecs) > 0:
            cent = np.mean(pos_vecs, axis=0)
            cn = float(np.linalg.norm(cent))
            if cn > 1e-8:
                c_sim = float(np.dot(v_t, cent / cn))

        # Top-k nearest neighbors trong pool
        sims = pool_vecs @ v_t
        top_k = min(k, len(pool_indices))
        order = np.argsort(sims)[::-1][:top_k]
        weights = np.clip(sims[order], 0.0, 1.0) + 1e-6
        k_prob = float(np.average(pool_y[order], weights=weights))
        return round(c_sim, 5) if not np.isnan(c_sim) else np.nan, round(k_prob, 5)

    all_train_valid = [i for i in range(n) if train_mask[i] and i in valid_vecs]

    for i in range(n):
        if i not in valid_vecs:
            continue
        if hot_centroid is not None:
            sim_hot[i] = round(float(np.dot(valid_vecs[i], hot_centroid)), 5)
        if train_mask[i]:
            if cv_folds is not None:
                f_i = cv_folds[i]
                pool = [j for j in all_train_valid if j != i and cv_folds[j] != f_i]
            else:
                pool = [j for j in all_train_valid if j != i]
        else:
            pool = all_train_valid
        c_sim, k_prob = _score_against_pool(i, pool)
        sim_centroid[i] = c_sim
        knn_prob[i] = k_prob

    return pd.DataFrame(
        {
            "vis_sim_nw_centroid": sim_centroid,
            "vis_knn5_nw_prob": knn_prob,
            "vis_sim_hot_shein_30d": sim_hot,
        }
    )


def should_enable_visual_ml(
    train_has_image_count: int,
    env_flag: Optional[str] = None,
) -> bool:
    """
    Auto-Gating an toàn:
      - Tự bật khi có đủ >= MIN_TRAIN_IMAGES_FOR_ML (200) ảnh Train (trừ khi KBT_USE_VISUAL_FEATURES=0).
      - Tự động tắt khi < 200 ảnh Train để đóng băng V2 100%.
    """
    flag = env_flag if env_flag is not None else os.environ.get("KBT_USE_VISUAL_FEATURES", "1")
    return str(flag).strip() == "1" and int(train_has_image_count) >= MIN_TRAIN_IMAGES_FOR_ML


if __name__ == "__main__":
    PRIMARY_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    found = []
    for d in get_image_search_dirs():
        if d.exists():
            for p in d.iterdir():
                if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTS:
                    found.append(p.stem)
    found = sorted(set(found))
    df_vis, _ = build_visual_feature_table(found, persist_cache=True)
    print(
        f"[VisualFeatureExtractor] scanned={len(found)} images | "
        f"valid={int(df_vis['has_image'].sum()) if not df_vis.empty else 0} | "
        f"cache={CACHE_PARQUET_PATH}"
    )
