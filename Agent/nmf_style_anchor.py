"""Sprint 3/4 Ablation A4: Train-Only NMF(K=18) Latent Style Embedding Anchor + Season-Aligned KNN (Φ_season, γ_age=0).

Strictly zero Test leakage:
  - Fits TF-IDF + NMF(n_components=18) ONLY on the 883 Train rows (`not is_test`).
  - Projects the 26 canonical Google Trends keywords into the same 18-dim latent style space
    to compute style-level GT burst anchor `nmf_gt_burst_anchor` & `nmf_discovery_bonus`.
  - Computes Season-Aligned KNN multiplier `phi_season` (0.25 conflict / 1.0 evergreen / 1.15 in-season; gamma_age=0.0).
"""
from __future__ import annotations
import os
import re
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix, hstack as sp_hstack
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer

from live_infer_engine import MULTI


def _extract_multi_matrix(titles: list[str]) -> np.ndarray:
    cols = []
    lows = [str(t or "").lower() for t in titles]
    for grp, d in MULTI.items():
        for lab, pat in d.items():
            rx = re.compile(pat)
            cols.append([1.0 if rx.search(lt) else 0.0 for lt in lows])
    return np.column_stack(cols).astype(float) if cols else np.zeros((len(titles), 1), dtype=float)


def compute_phi_season(twin_name: str, target_window_code: str) -> float:
    """Season-Aligned KNN weight Φ_season (γ_age=0 at Level A)."""
    low = str(twin_name or "").lower()
    is_xmas = bool(re.search(r"christmas|xmas|santa|grinch|snowflake|nativity", low))
    is_hall = bool(re.search(r"halloween|witch|pumpkin|skeleton|spooky|vampire", low))
    is_val = bool(re.search(r"valentine|lingerie|babydoll|lace|satin|romantic|date night|burgundy", low))
    is_summer = bool(re.search(r"swimsuit|bikini|beach|cover-up|resort", low))

    if "VALENTINE" in target_window_code or "WINTER" in target_window_code:
        if is_xmas or is_hall or is_summer:
            return 0.25
        if is_val:
            return 1.15
    elif "SPRING" in target_window_code or "SUMMER" in target_window_code:
        if is_xmas or is_hall:
            return 0.25
        if is_summer:
            return 1.15
    return 1.0


class TrainOnlyNMFStyleAnchor:
    """Train-only NMF(K=18) latent style space + Google Trends 52w keyword projection."""

    def __init__(self, train_rows: list[dict[str, Any]], n_components: int = 18, seed: int = 42) -> None:
        # Hard anti-leakage check
        for r in train_rows:
            if bool(r.get("is_test")):
                raise AssertionError("LEAKAGE: Test row passed into TrainOnlyNMFStyleAnchor!")
        if len(train_rows) < 200:
            raise ValueError(f"Expected >= 200 train rows for NMF, got {len(train_rows)}")

        self.n_components = n_components
        self.n_train_fitted = len(train_rows)
        titles = [str(r.get("name") or "") for r in train_rows]
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=800, stop_words="english")
        X_txt = self.tfidf.fit_transform(titles)
        X_attr = csr_matrix(_extract_multi_matrix(titles))
        X_train = sp_hstack([X_attr, X_txt]).tocsr()

        self.nmf = NMF(n_components=n_components, init="nndsvda", random_state=seed, max_iter=300)
        W_tr = self.nmf.fit_transform(X_train)
        self.train_style_dist = W_tr / np.maximum(1e-9, W_tr.sum(axis=1, keepdims=True))
        self.kw_style_burst: np.ndarray | None = None
        self.gt_origin: str = "missing"

    def project_text(self, title: str) -> np.ndarray:
        X_txt = self.tfidf.transform([str(title or "")])
        X_attr = csr_matrix(_extract_multi_matrix([str(title or "")]))
        X_q = sp_hstack([X_attr, X_txt]).tocsr()
        w = self.nmf.transform(X_q)[0]
        s = float(w.sum())
        return (w / s) if s > 1e-9 else np.full(self.n_components, 1.0 / self.n_components)

    def bind_trend_pack(self, trend_pack: dict[str, Any] | None) -> None:
        if not trend_pack:
            self.kw_style_burst = None
            self.gt_origin = "missing"
            return
        kws = trend_pack.get("keyword_signals") or []
        live_cnt = sum(1 for k in kws if str(k.get("data_origin") or "") == "live_google_trends_us_52w")
        self.gt_origin = "live" if (kws and live_cnt / len(kws) >= 0.5) else "seasonal_prior"
        if not kws:
            self.kw_style_burst = None
            return

        # Project 26 canonical GT keywords into the 18-dim latent style space -> compute style-weighted burst
        H_kw = np.vstack([self.project_text(k["keyword"]) for k in kws])  # (26, 18)
        bursts = np.array([float(k["metrics"].get("gt_multiscale_burst") or 1.0) for k in kws], dtype=float)
        col_sum = np.maximum(1e-9, H_kw.sum(axis=0))
        self.kw_style_burst = (H_kw.T @ bursts) / col_sum  # (18,)

    def score_item(self, title: str) -> dict[str, Any]:
        p_style = self.project_text(title)
        top_style_idx = int(np.argmax(p_style))
        # Demoted to research-only by default (gop_y.md §5.1): opt-in via KBT_ENABLE_NMF_ANCHOR=1
        if self.kw_style_burst is None or self.gt_origin != "live" or os.environ.get("KBT_ENABLE_NMF_ANCHOR", "0") != "1":
            return {
                "nmf_top_style_id": top_style_idx,
                "nmf_top_style_weight": round(float(p_style[top_style_idx]), 3),
                "nmf_gt_burst_anchor": None,
                "nmf_discovery_bonus": 0.0,
                "origin": self.gt_origin,
            }
        anchor_burst = float(p_style @ self.kw_style_burst)
        # Centered around neutral burst=1.0, capped strictly in [0.0, 2.5] for discovery-only boost
        bonus = round(float(np.clip((anchor_burst - 1.05) * 1.8, 0.0, 2.5)), 2)
        return {
            "nmf_top_style_id": top_style_idx,
            "nmf_top_style_weight": round(float(p_style[top_style_idx]), 3),
            "nmf_gt_burst_anchor": round(anchor_burst, 3),
            "nmf_discovery_bonus": bonus,
            "origin": self.gt_origin,
        }
