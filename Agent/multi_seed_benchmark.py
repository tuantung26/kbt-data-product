"""5-Seed Rotated Train/Test Stability Benchmark (5 × [933 Train / 50 Test], pinned #522987402).

For each independent seed in [42, 101, 2026, 777, 999]:
  1. Stratified 3-way split into 933 Train / 50 Test (0% name overlap, #522987402 pinned in Test).
  2. Fits ALL components strictly on the 933 Train rows (0% Test leakage):
       - Stage 1 Veto Gate
       - TF-IDF Word/Char + SVD(24) + Ridge(net, ret, size) + Train-only KNN(15)
       - CatBoostClassifier + CatBoostRegressor(net) + CatBoostRegressor(ret) + RuleFit LogisticRegression
       - Train-Only NMF(K=18) Style Embedding Anchor
  3. Evaluates on the 50 unseen Test designs -> extracts Top 10 Recommend for:
       - Pure V2 ML Top 10
       - KBT-TrendPulse v2.0 (A4: Tier 1.5 2-Bucket + G_core + Live GT 26/26 + NMF(K=18) + 3-Tier Policy + Judge)
  4. Exports `prototype_results/multiseed_eval.js` + `Agent/outputs/multiseed_benchmark_5x50.json`
     and logs the run automatically via `run_logger.py`.
"""
from __future__ import annotations
import csv
import glob
import json
import re
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from scipy.sparse import hstack as sp_hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge

warnings.filterwarnings("ignore")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(r"C:\dataproduct")
AGENT_DIR = ROOT / "Agent"
OUT_DIR = AGENT_DIR / "outputs"
PROTO_DIR = ROOT / "prototype_results"
IMAGES_DIR = AGENT_DIR / "images"

if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

from dossier_builder import build_shortlist_dossiers
from eval_trendpulse_test import assert_zero_leakage, extract_title_flags, load_engine_payload
from live_infer_engine import (
    CATEGORY,
    CB_CAT_COLS,
    CB_TEXT_COLS,
    COLORS,
    MULTI,
    brand_of,
    enrich_semantic_text,
    price_band,
)
from multimodal_judge import judge_single_live_dossier, select_diverse_portfolio
from nmf_style_anchor import TrainOnlyNMFStyleAnchor
from run_logger import track_run
from trend_updater import load_trend_pack, match_trend_pulse_for_item

SEEDS = [42, 101, 2026, 777, 999]
N_TEST = 50
PINNED_ID = "522987402"


def load_canonical_designs() -> tuple[pd.DataFrame, list[str]]:
    src_main = Path(sorted(glob.glob(str(ROOT / "data" / "raw" / "KBT_Bao_cao_*.xlsx")))[-1])
    raw_m = pd.read_excel(src_main, sheet_name="5c. Theo mã + tick")
    for c in ["don", "hoan", "huy", "gia_ban_tb", "don_du_han", "hoan_du_han"]:
        raw_m[c] = pd.to_numeric(raw_m[c], errors="coerce").fillna(0)
    raw_m = raw_m[(raw_m.gia_ban_tb > 0) & raw_m.ten.notna()].drop_duplicates("ma_shein").reset_index(drop=True)
    raw_m["id"] = raw_m["ma_shein"].astype(str).str.replace(r"\.0$", "", regex=True)
    raw_m["norm_name"] = raw_m["ten"].astype(str).str.strip().str.lower().str.replace(r"\s+", " ", regex=True)
    raw_m["rev"] = raw_m["don"] * raw_m["gia_ban_tb"]
    raw_m["size_ret"] = pd.to_numeric(raw_m.get("Size nhỏ", 0), errors="coerce").fillna(0) + pd.to_numeric(raw_m.get("Size to", 0), errors="coerce").fillna(0)
    qual_cols = ["Chất liệu / không như mô tả", "Lỗi / hỏng", "Sai / thiếu hàng", "Giao chậm", "Hết hàng"]
    raw_m["qual_ret"] = sum(pd.to_numeric(raw_m.get(c, 0), errors="coerce").fillna(0) for c in qual_cols)

    m = raw_m.sort_values("don", ascending=False).groupby("norm_name", as_index=False).agg(
        id=("id", "first"), ten=("ten", "first"), sku_count=("id", "count"),
        don=("don", "sum"), hoan=("hoan", "sum"), huy=("huy", "sum"),
        don_du_han=("don_du_han", "sum"), hoan_du_han=("hoan_du_han", "sum"),
        rev=("rev", "sum"), size_ret=("size_ret", "sum"), qual_ret=("qual_ret", "sum"),
    ).reset_index(drop=True)
    from shein_feature_enrichment import resolve_shein_reference_prices

    m["kbt_selling_price_usd"] = m["rev"] / np.maximum(1.0, m["don"])
    m["gia_ban_tb"], _n_sh_ms = resolve_shein_reference_prices(m["id"].tolist(), m["kbt_selling_price_usd"].tolist())
    m["don_rong"] = np.maximum(0.0, m["don"] - m["hoan"] - m["huy"])

    low = m["ten"].astype(str).str.lower()
    m["danh_muc"] = "Khác"
    for lab, pat in reversed(CATEGORY):
        m.loc[low.str.contains(pat, regex=True, na=False), "danh_muc"] = lab

    flag_cols: list[str] = []
    for grp, d in MULTI.items():
        for lab, pat in d.items():
            col = f"{grp}::{lab}"
            m[col] = low.str.contains(pat, regex=True, na=False).astype(float)
            flag_cols.append(col)

    m["thuong_hieu"] = m["ten"].map(brand_of)
    m["khoang_gia"] = m["gia_ban_tb"].map(price_band)
    m["mau_trong_ten"] = low.map(lambda t: next((c for c in COLORS if re.search(rf"\b{c}\b", t)), "(không ghi)"))
    m["plus_size"] = low.str.contains(r"plus size|curvy|\bplus\b", regex=True, na=False).astype(float)
    m["so_tu_ten"] = m["ten"].astype(str).str.split().str.len().astype(float)
    m["so_mon"] = low.str.extract(r"(\d+)[- ]?(?:piece|pcs|pc\b)")[0].astype(float).fillna(1.0)
    m["log_price"] = np.log1p(m["gia_ban_tb"])
    m["n_flags"] = m[flag_cols].sum(axis=1)
    m["clean_text"] = m["ten"].map(enrich_semantic_text)

    mat_cols = [c for c in flag_cols if c.startswith("Chất liệu::")]
    dip_cols = [c for c in flag_cols if c.startswith("Dịp sử dụng::")]
    m["main_mat"] = [next((c.split("::")[1] for c in mat_cols if m.loc[i, c] > 0), "none") for i in range(len(m))]
    m["main_dip"] = [next((c.split("::")[1] for c in dip_cols if m.loc[i, c] > 0), "none") for i in range(len(m))]
    m["dm_x_kg"] = m["danh_muc"] + " | " + m["khoang_gia"]
    m["dm_x_mat"] = m["danh_muc"] + " | " + m["main_mat"]
    m["dm_x_dip"] = m["danh_muc"] + " | " + m["main_dip"]

    glob_ret = float(m["hoan_du_han"].sum() / max(1.0, m["don_du_han"].sum()))
    m["ret_eb_all"] = (m["hoan_du_han"] + 5.0 * glob_ret) / (m["don_du_han"] + 5.0)
    m["y_hit3"] = (m["don"] >= 3).astype(int)
    m["y_net_winner"] = ((m["don"] >= 3) & (m["don_rong"] >= 2) & (m["ret_eb_all"] < 0.28)).astype(int)
    m["y_return_trap"] = ((m["don"] >= 3) & (m["y_net_winner"] == 0)).astype(int)
    m["class_3way"] = np.where(
        m["y_net_winner"] == 1, "Net Winner (Bán tốt · Hoàn ổn)",
        np.where(m["y_return_trap"] == 1, "Bẫy hoàn cao (Đơn ≥3 · Hoàn cao)", "Không nên bán (1–2 đơn)"),
    )
    return m, flag_cols


def norm01_arr(arr: np.ndarray, ref_arr: np.ndarray) -> np.ndarray:
    lo, hi = float(np.quantile(ref_arr, 0.02)), float(np.quantile(ref_arr, 0.98))
    return np.clip((arr - lo) / max(1e-9, hi - lo), 0.0, 1.0)


def evaluate_single_seed(
    seed: int,
    m: pd.DataFrame,
    flag_cols: list[str],
    extracted_rules: list[dict[str, Any]],
    formulas: list[dict[str, Any]],
    cat_shift: list[dict[str, Any]],
    trend_pack: dict[str, Any] | None,
    as_of: str = "2026-12-25",
) -> dict[str, Any]:
    t0 = time.time()
    rng = np.random.default_rng(seed)
    N = len(m)
    strata = np.where(m["y_net_winner"] == 1, 2, np.where(m["y_return_trap"] == 1, 1, 0))
    pinned_idx = np.where(m["id"].astype(str) == PINNED_ID)[0]
    test_parts = [pinned_idx] if len(pinned_idx) else []
    rem = N_TEST
    for sv in [2, 1, 0]:
        idx_s = np.where(strata == sv)[0]
        ks = rem if sv == 0 else int(round(N_TEST * len(idx_s) / N))
        rem -= ks
        pin_s = np.intersect1d(idx_s, pinned_idx)
        need_s = max(0, ks - len(pin_s))
        avail_s = np.setdiff1d(idx_s, pinned_idx)
        if need_s > 0:
            test_parts.append(rng.choice(avail_s, size=need_s, replace=False))
    test_idx = np.sort(np.unique(np.concatenate(test_parts)))
    is_test = np.zeros(N, dtype=bool)
    is_test[test_idx] = True
    train_idx = np.where(~is_test)[0]

    tr = m.iloc[train_idx].reset_index(drop=True)
    te = m.iloc[test_idx].reset_index(drop=True)
    tr_nw_rate = float(tr["y_net_winner"].mean())
    tr_net_mean = float(tr["don_rong"].mean())
    tr_glob_ret = float(tr["hoan_du_han"].sum() / max(1.0, tr["don_du_han"].sum()))
    tr_ret_eb = (tr["hoan_du_han"].values + 5.0 * tr_glob_ret) / (tr["don_du_han"].values + 5.0)
    y_tr_prof_log = np.log1p(tr["don_rong"].values * np.where(tr_ret_eb < 0.30, 1.0, 0.25))

    # 1. Stage 1 Veto specs strictly fitted on Train
    veto_specs = []
    for kg in ["< 15", "15–25", "25–35", "35–45", "45–60", "60–80", "≥ 80"]:
        if (tr["khoang_gia"] == kg).sum() >= 10:
            veto_specs.append((f"Giá {kg}", "khoang_gia", kg))
    veto_specs.append(("Giá trung ($25–$45)", "mid_price", None))
    for dm, cnt in tr["danh_muc"].value_counts().items():
        if cnt >= 10:
            veto_specs.append((f"Danh mục {dm}", "danh_muc", dm))
    for th, cnt in tr["thuong_hieu"].value_counts().items():
        if th != "(không có)" and cnt >= 12:
            veto_specs.append((f"Brand {th}", "thuong_hieu", th))
    for c in flag_cols:
        if tr[c].sum() >= 12:
            veto_specs.append((c.split("::")[1], "flag", c))
    veto_specs.append(("Plus size", "plus_size", None))

    def _vf(df_in: pd.DataFrame) -> np.ndarray:
        cols = []
        for _, kind, arg in veto_specs:
            if kind == "khoang_gia": cols.append((df_in["khoang_gia"] == arg).to_numpy(dtype=bool))
            elif kind == "mid_price": cols.append(((df_in["gia_ban_tb"] >= 25.0) & (df_in["gia_ban_tb"] < 45.0)).to_numpy(dtype=bool))
            elif kind == "danh_muc": cols.append((df_in["danh_muc"] == arg).to_numpy(dtype=bool))
            elif kind == "thuong_hieu": cols.append((df_in["thuong_hieu"] == arg).to_numpy(dtype=bool))
            elif kind == "flag": cols.append((df_in[arg] > 0).to_numpy(dtype=bool))
            else: cols.append((df_in["plus_size"] > 0).to_numpy(dtype=bool))
        return np.column_stack(cols)

    vf_tr = _vf(tr)
    vf_te = _vf(te)
    vf_names = [s[0] for s in veto_specs]
    y_nw_tr = tr["y_net_winner"].values

    veto_rules = []
    for j, fn in enumerate(vf_names):
        mk = vf_tr[:, j]
        if int(mk.sum()) >= 19 and int(y_nw_tr[mk].sum()) == 0:
            veto_rules.append((j,))
    freq_v = [j for j in range(len(vf_names)) if vf_tr[:, j].sum() >= 19]
    rf_pairs = []
    for a_i in range(len(freq_v)):
        j1 = freq_v[a_i]
        for b_i in range(a_i + 1, len(freq_v)):
            j2 = freq_v[b_i]
            n1, n2 = vf_names[j1], vf_names[j2]
            mk = vf_tr[:, j1] & vf_tr[:, j2]
            n_c = int(mk.sum())
            if n_c >= 10:
                eb_r = (int(y_nw_tr[mk].sum()) + 8.0 * tr_nw_rate) / (n_c + 8.0)
                if eb_r / tr_nw_rate >= 1.25 or eb_r / tr_nw_rate <= 0.78:
                    rf_pairs.append((j1, j2))
            if (n1.startswith("Danh mục") and n2.startswith("Danh mục")) or (n1.startswith("Giá") and n2.startswith("Giá")) or (n1.startswith("Brand") and n2.startswith("Brand")):
                continue
            if n_c >= 19:
                nw_c = int(y_nw_tr[mk].sum())
                if nw_c == 0 or (n_c >= 45 and nw_c <= 1):
                    veto_rules.append((j1, j2))

    def _apply_veto(vmat: np.ndarray) -> np.ndarray:
        mk = np.zeros(len(vmat), dtype=bool)
        for idxs in veto_rules:
            mk |= vmat[:, idxs[0]] if len(idxs) == 1 else (vmat[:, idxs[0]] & vmat[:, idxs[1]])
        return mk

    veto_tr = _apply_veto(vf_tr)
    veto_te = _apply_veto(vf_te)

    # 2. Text / SVD / Ridge / KNN strictly fitted on Train
    tf_w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=1200, stop_words="english", sublinear_tf=True)
    tf_c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=1500, sublinear_tf=True)
    Xw_tr = tf_w.fit_transform(tr["clean_text"])
    Xc_tr = tf_c.fit_transform(tr["clean_text"])
    Xw_te = tf_w.transform(te["clean_text"])
    Xc_te = tf_c.transform(te["clean_text"])
    Xtxt_tr = sp_hstack([Xw_tr, Xc_tr]).tocsr()
    Xtxt_te = sp_hstack([Xw_te, Xc_te]).tocsr()

    svd = TruncatedSVD(n_components=24, random_state=seed).fit(Xtxt_tr)
    Xsvd_tr = svd.transform(Xtxt_tr)
    Xsvd_te = svd.transform(Xtxt_te)

    rg_net = Ridge(alpha=6.0, random_state=seed).fit(Xtxt_tr, y_tr_prof_log)
    rg_ret = Ridge(alpha=10.0, random_state=seed).fit(Xtxt_tr, tr_ret_eb)
    bmap = {th: float((g["don_rong"].sum() + 8.0 * tr_net_mean) / (len(g) + 8.0)) for th, g in tr.groupby("thuong_hieu")}
    dkmap = {dk: float((g["y_net_winner"].sum() + 8.0 * tr_nw_rate) / (len(g) + 8.0)) for dk, g in tr.groupby("dm_x_kg")}
    cat_med = tr.groupby("danh_muc")["gia_ban_tb"].median().to_dict()
    glob_med = float(tr["gia_ban_tb"].median())

    def _knn_feats(Xw_q, Xc_q, lp_q, dm_q, self_mask: bool):
        S_t = (Xw_q @ Xw_tr.T).toarray() * 0.65 + (Xc_q @ Xc_tr.T).toarray() * 0.35
        p_sim = np.exp(-0.35 * np.abs(lp_q[:, None] - tr["log_price"].to_numpy(dtype=float)[None, :]))
        dm_tr_arr = tr["danh_muc"].to_numpy(dtype=object)
        same_dm = (dm_q[:, None] == dm_tr_arr[None, :]).astype(float)
        S = S_t * (0.70 + 0.20 * p_sim + 0.10 * same_dm)
        if self_mask:
            np.fill_diagonal(S, -1.0)
        n_q = len(lp_q)
        k_log, k_nw, k_ret, k_sim = np.zeros(n_q), np.zeros(n_q), np.zeros(n_q), np.zeros(n_q)
        top2_list = []
        for i in range(n_q):
            tk = np.argpartition(-S[i], 15)[:15]
            tk = tk[np.argsort(-S[i][tk])]
            w = np.maximum(S[i][tk], 0.0)
            ws = float(w.sum())
            if ws > 1e-9:
                k_log[i] = float((w * y_tr_prof_log[tk]).sum() / ws)
                k_nw[i] = float((w * y_nw_tr[tk]).sum() / ws)
                k_ret[i] = float(((w * tr["hoan_du_han"].values[tk]).sum() + 4.0 * tr_glob_ret) / ((w * tr["don_du_han"].values[tk]).sum() + 4.0))
                k_sim[i] = float(w[0])
            else:
                k_log[i], k_nw[i], k_ret[i] = float(y_tr_prof_log.mean()), tr_nw_rate, tr_glob_ret
            t2 = []
            for idx_h in tk[:2]:
                if S[i][idx_h] > 0.05:
                    hr = tr.iloc[idx_h]
                    t2.append({"id": str(hr["id"]), "name": str(hr["ten"]), "don": int(hr["don_rong"]), "ret_eb_pct": round(float(tr_ret_eb[idx_h] * 100.0), 1), "sim": round(float(S[i][idx_h]), 2)})
            top2_list.append(t2)
        return k_log, k_nw, k_ret, k_sim, top2_list

    ktr_log, ktr_nw, ktr_ret, ktr_sim, _ = _knn_feats(Xw_tr, Xc_tr, tr["log_price"].to_numpy(dtype=float), tr["danh_muc"].to_numpy(dtype=object), True)
    kte_log, kte_nw, kte_ret, kte_sim, te_top2 = _knn_feats(Xw_te, Xc_te, te["log_price"].to_numpy(dtype=float), te["danh_muc"].to_numpy(dtype=object), False)

    def _build_X(df_in, Xsvd, Xtxt, veto_mk, k_log, k_nw, k_ret, k_sim):
        X = pd.DataFrame({
            "danh_muc": df_in["danh_muc"].astype(str), "khoang_gia": df_in["khoang_gia"].astype(str),
            "thuong_hieu": df_in["thuong_hieu"].astype(str), "mau_trong_ten": df_in["mau_trong_ten"].astype(str),
            "dm_x_kg": df_in["dm_x_kg"].astype(str), "dm_x_mat": df_in["dm_x_mat"].astype(str),
            "dm_x_dip": df_in["dm_x_dip"].astype(str), "clean_text": df_in["clean_text"].astype(str),
            "gia_ban_tb": df_in["gia_ban_tb"].values, "log_price": df_in["log_price"].values,
            "price_rel_cat": [p / max(1.0, cat_med.get(dm, glob_med)) for p, dm in zip(df_in["gia_ban_tb"], df_in["danh_muc"])],
            "so_tu_ten": df_in["so_tu_ten"].values, "plus_size": df_in["plus_size"].values,
            "so_mon": df_in["so_mon"].values, "n_flags": df_in["n_flags"].values,
            "veto_flag": veto_mk.astype(float),
            "brand_eb_net": [bmap.get(th, tr_net_mean) for th in df_in["thuong_hieu"]],
            "dmkg_eb_nw": [dkmap.get(dk, tr_nw_rate) for dk in df_in["dm_x_kg"]],
            "ridge_net_text": rg_net.predict(Xtxt), "ridge_ret_text": rg_ret.predict(Xtxt),
            "knn_net_logdon": k_log, "knn_nw_prob": k_nw, "knn_ret_eb": k_ret, "knn_sim": k_sim,
        })
        for c in flag_cols:
            X[c] = df_in[c].values
        for j in range(Xsvd.shape[1]):
            X[f"svd_{j}"] = Xsvd[:, j]
        return X

    X_tr = _build_X(tr, Xsvd_tr, Xtxt_tr, veto_tr, ktr_log, ktr_nw, ktr_ret, ktr_sim)
    X_te = _build_X(te, Xsvd_te, Xtxt_te, veto_te, kte_log, kte_nw, kte_ret, kte_sim)

    # v3.1: Add Pre-Sale SHEIN Catalog (5 cols) + Visual ML (14 cols, strictly Train-only similarity)
    from shein_feature_enrichment import SHEIN_PRESALE_COLS, build_shein_presale_feature_frame
    from visual_feature_extractor import (
        ALL_VISUAL_FEATURE_COLS,
        build_visual_feature_table,
        compute_train_only_visual_similarity,
        should_enable_visual_ml,
    )

    sh_tr = build_shein_presale_feature_frame(tr["id"].astype(str).tolist(), tr["gia_ban_tb"].to_numpy(dtype=float))
    sh_te = build_shein_presale_feature_frame(te["id"].astype(str).tolist(), te["gia_ban_tb"].to_numpy(dtype=float))
    for sc in SHEIN_PRESALE_COLS:
        X_tr[sc] = sh_tr[sc].to_numpy(dtype=float)
        X_te[sc] = sh_te[sc].to_numpy(dtype=float)

    all_ids_seed = tr["id"].astype(str).tolist() + te["id"].astype(str).tolist()
    vis_all_df, vis_all_embs = build_visual_feature_table(all_ids_seed, use_clip=False, persist_cache=False)
    n_tr_seed = len(tr)
    tr_mask_seed = np.array([True] * n_tr_seed + [False] * len(te), dtype=bool)
    tr_img_cnt_seed = int(vis_all_df["has_image"].iloc[:n_tr_seed].to_numpy(dtype=int).sum())
    if should_enable_visual_ml(tr_img_cnt_seed):
        y_comb_seed = np.concatenate([y_nw_tr.astype(float), np.zeros(len(te), dtype=float)])
        sim_all_df = compute_train_only_visual_similarity(
            ma_shein_series=all_ids_seed,
            embeddings=vis_all_embs,
            train_mask=tr_mask_seed,
            y_train_binary=y_comb_seed,
        )
        for vc in ALL_VISUAL_FEATURE_COLS:
            src_col = sim_all_df[vc] if vc in sim_all_df.columns else vis_all_df[vc]
            X_tr[vc] = src_col.iloc[:n_tr_seed].to_numpy(dtype=float)
            X_te[vc] = src_col.iloc[n_tr_seed:].to_numpy(dtype=float)

    Xrf_tr = np.hstack([vf_tr.astype(float)] + [(vf_tr[:, j1] & vf_tr[:, j2])[:, None].astype(float) for j1, j2 in rf_pairs])
    Xrf_te = np.hstack([vf_te.astype(float)] + [(vf_te[:, j1] & vf_te[:, j2])[:, None].astype(float) for j1, j2 in rf_pairs])

    nv_tr = ~veto_tr
    cb_cls = CatBoostClassifier(iterations=220, learning_rate=0.04, depth=5, l2_leaf_reg=8.0, auto_class_weights="SqrtBalanced", cat_features=CB_CAT_COLS, text_features=CB_TEXT_COLS, random_seed=seed, verbose=0).fit(X_tr.loc[nv_tr], y_nw_tr[nv_tr])
    cb_reg = CatBoostRegressor(iterations=220, learning_rate=0.04, depth=5, l2_leaf_reg=8.0, cat_features=CB_CAT_COLS, text_features=CB_TEXT_COLS, random_seed=seed + 100, verbose=0).fit(X_tr.loc[nv_tr], y_tr_prof_log[nv_tr])
    cb_ret = CatBoostRegressor(iterations=180, learning_rate=0.04, depth=4, l2_leaf_reg=10.0, cat_features=CB_CAT_COLS, text_features=CB_TEXT_COLS, random_seed=seed + 200, verbose=0).fit(X_tr, tr_ret_eb)
    rf_cls = LogisticRegression(C=0.12, class_weight="balanced", max_iter=400, random_state=seed).fit(Xrf_tr, y_nw_tr)

    p_tr_c, p_te_c = cb_cls.predict_proba(X_tr)[:, 1], cb_cls.predict_proba(X_te)[:, 1]
    p_tr_r, p_te_r = cb_reg.predict(X_tr), cb_reg.predict(X_te)
    p_tr_rf, p_te_rf = rf_cls.predict_proba(Xrf_tr)[:, 1], rf_cls.predict_proba(Xrf_te)[:, 1]
    ret_te = np.clip(0.70 * np.clip(cb_ret.predict(X_te), 0.05, 0.70) + 0.30 * np.clip(rg_ret.predict(Xtxt_te), 0.05, 0.70), 0.05, 0.70)

    head_tr = 0.35 * norm01_arr(p_tr_c, p_tr_c) + 0.25 * norm01_arr(p_tr_r, p_tr_r) + 0.40 * norm01_arr(p_tr_rf, p_tr_rf)
    head_te = 0.35 * norm01_arr(p_te_c, p_tr_c) + 0.25 * norm01_arr(p_te_r, p_tr_r) + 0.40 * norm01_arr(p_te_rf, p_tr_rf)
    raw_tr = head_tr * np.clip(1.0 - 0.75 * tr_ret_eb, 0.30, 1.0) * np.where(veto_tr, 0.18, 1.0)
    raw_te = head_te * np.clip(1.0 - 0.75 * ret_te, 0.30, 1.0) * np.where(veto_te, 0.18, 1.0)
    v2_te_100 = norm01_arr(raw_te, raw_tr) * 100.0

    # Assemble test_pool rows for dossier_builder
    test_pool = []
    for i, r in te.iterrows():
        test_pool.append({
            "id": str(r["id"]), "name": str(r["ten"]), "category": str(r["danh_muc"]),
            "brand": str(r["thuong_hieu"]), "gia_ban_tb": float(r["gia_ban_tb"]),
            "price_band": str(r["khoang_gia"]), "vetoed": bool(veto_te[i]),
            "raw_rank_score": float(raw_te[i]), "lgb_score": round(float(v2_te_100[i]), 1),
            "pred_ret_pct": round(float(ret_te[i] * 100.0), 1), "pred_size_share_pct": 42.0,
            "knn_top2": te_top2[i], "is_test": True,
            "actual_orders": int(r["don"]), "actual_net_orders": int(r["don_rong"]),
            "actual_ret_eb_pct": round(float(r["ret_eb_all"] * 100.0), 1),
            "actual_label": str(r["class_3way"]), "y_net_winner": int(r["y_net_winner"]),
            "y_return_trap": int(r["y_return_trap"]), "y_hit3": int(r["y_hit3"]),
        })

    train_nmf_rows = [{"name": str(r["ten"]), "is_test": False} for _, r in tr.iterrows()]
    nmf_anchor = TrainOnlyNMFStyleAnchor(train_nmf_rows, n_components=18, seed=seed)
    nmf_anchor.bind_trend_pack(trend_pack)

    tot_g = int(te["don"].sum())
    tot_n = int(te["don_rong"].sum())
    tot_nw = int(te["y_net_winner"].sum())
    tot_tr = int(te["y_return_trap"].sum())
    price_by_id = {str(r["id"]): float(r["gia_ban_tb"]) for _, r in te.iterrows()}
    tot_net_rev = round(float(sum(float(r["don_rong"]) * float(r["gia_ban_tb"]) for _, r in te.iterrows())), 2)
    te_ex = te[te["id"].astype(str) != PINNED_ID]
    tot_n_ex = int(te_ex["don_rong"].sum())
    tot_nw_ex = int(te_ex["y_net_winner"].sum())
    tot_net_rev_ex = round(float(sum(float(r["don_rong"]) * float(r["gia_ban_tb"]) for _, r in te_ex.iterrows())), 2)

    def _eval_mode(enable_t15: bool, use_nmf: bool) -> dict[str, Any]:
        dos, outs, fstats = build_shortlist_dossiers(
            pool_rows=test_pool, extracted_rules=extracted_rules, formulas=formulas,
            cat_shift_list=cat_shift, images_dir=IMAGES_DIR, as_of=as_of,
            shortlist_k=25, trend_pack=trend_pack if enable_t15 else None,
            enable_tier15_reranker=enable_t15, m_oof=50, k_core=18,
            extract_flags_fn=extract_title_flags,
            match_trend_fn=match_trend_pulse_for_item if enable_t15 else None,
            nmf_anchor=nmf_anchor if use_nmf else None,
        )
        assert_zero_leakage(dos)
        omap = {o["id"]: o for o in outs}
        if not enable_t15:
            top10_ids = [d["id"] for d in dos[:10]]
            pin_rank = next((idx + 1 for idx, i_s in enumerate(top10_ids) if i_s == PINNED_ID), None)
            cats = len({d["category"] for d in dos[:10]})
        else:
            judged = []
            for d in dos:
                res = judge_single_live_dossier(d, use_llm=False)
                av = res["agent_verdict"]
                v2_100 = float(d["quantitative_signals"]["v2_cascade_score_100"])
                av["_final_rank_key"] = round(v2_100 + float(av["agent_delta"]), 3)
                judged.append(res)
            sel, _ = select_diverse_portfolio(judged, final_k=10, max_per_category=4, max_per_brand=2)
            top10_ids = [it["id"] for it in sel[:10]]
            pin_rank = next((it["final_portfolio_rank"] for it in sel if it["id"] == PINNED_ID), None)
            cats = len({it["category"] for it in sel[:10]})

        sel_outs = [omap[i] for i in top10_ids if i in omap]
        nw = sum(o["y_net_winner"] for o in sel_outs)
        traps = sum(o["y_return_trap"] for o in sel_outs)
        net_o = sum(o["actual_net_orders"] for o in sel_outs)
        gross_o = sum(o["actual_orders"] for o in sel_outs)
        net_rev = round(sum(o["actual_net_orders"] * price_by_id.get(o["id"], 0.0) for o in sel_outs), 2)

        # Dual-View Ex-Hero (excluding #522987402) per gop_y.md evaluation contract
        sel_ex = [o for o in sel_outs if o["id"] != PINNED_ID]
        nw_ex = sum(o["y_net_winner"] for o in sel_ex)
        net_o_ex = sum(o["actual_net_orders"] for o in sel_ex)
        net_rev_ex = round(sum(o["actual_net_orders"] * price_by_id.get(o["id"], 0.0) for o in sel_ex), 2)
        traps_ex = sum(o["y_return_trap"] for o in sel_ex)

        rec25_nw = sum(o["y_net_winner"] for o in outs)
        rescued_26p = sum(
            1 for d, o in zip(dos, outs)
            if int(d.get("v2_base_rank") or d.get("ml_shortlist_rank") or 0) >= 26 and int(o.get("y_net_winner") or 0) == 1
        )
        return {
            "recall25_nw": rec25_nw,
            "recall25_pct": round(rec25_nw / max(1, tot_nw) * 100.0, 1),
            "net_winners_rescued_from_rank_26_plus": rescued_26p,
            "trend_only_candidates": fstats.get("trend_only_candidates", 0),
            "trend_only_candidates_survived_policy": fstats.get("trend_only_candidates_survived_policy", 0),
            "gross_orders": gross_o,
            "gross_share_pct": round(gross_o / max(1, tot_g) * 100.0, 1),
            "gross_lift": round((gross_o / 10.0) / max(1e-9, tot_g / N_TEST), 2),
            "net_orders": net_o,
            "net_revenue_usd": net_rev,
            "net_share_pct": round(net_o / max(1, tot_n) * 100.0, 1),
            "net_lift": round((net_o / 10.0) / max(1e-9, tot_n / N_TEST), 2),
            "net_winners": nw,
            "nw_pct": round(nw / 10.0 * 100.0, 1),
            "nw_lift": round((nw / 10.0) / max(1e-9, tot_nw / N_TEST), 2),
            "return_traps": traps,
            "distinct_categories": cats,
            "pinned_522987402_rank": pin_rank,
            "hard_blocked_tier1": fstats.get("hard_blocked_tier1", 0),
            "with_hero_522987402": {
                "net_orders": net_o,
                "net_revenue_usd": net_rev,
                "net_winners": nw,
                "return_traps": traps,
            },
            "excl_hero_522987402": {
                "net_orders": net_o_ex,
                "net_revenue_usd": net_rev_ex,
                "net_rev_share_pct": round(net_rev_ex / max(1e-9, tot_net_rev_ex) * 100.0, 1),
                "net_winners": nw_ex,
                "return_traps": traps_ex,
                "pool_total_net_orders_ex_hero": tot_n_ex,
                "pool_total_net_rev_ex_hero": tot_net_rev_ex,
                "pool_total_nw_ex_hero": tot_nw_ex,
            },
        }

    # Production benchmark compares A0 (Pure V2) vs A2 (V2 + Policy + Live GT; NMF A4 demoted to research-only)
    ml_res = _eval_mode(enable_t15=False, use_nmf=False)
    tp_res = _eval_mode(enable_t15=True, use_nmf=False)
    dur = round(time.time() - t0, 2)
    print(
        f"[Seed {seed:4d}] ({dur:5.1f}s) | Test(50): {tot_g}g/{tot_n}n (${tot_net_rev:.0f}) | "
        f"ML Top10: {ml_res['net_orders']}n (ex-hero {ml_res['excl_hero_522987402']['net_orders']}n/${ml_res['excl_hero_522987402']['net_revenue_usd']:.0f}) NW={ml_res['net_winners']} Trap={ml_res['return_traps']} | "
        f"TrendPulse A2: {tp_res['net_orders']}n (ex-hero {tp_res['excl_hero_522987402']['net_orders']}n/${tp_res['excl_hero_522987402']['net_revenue_usd']:.0f}) NW={tp_res['net_winners']} Trap={tp_res['return_traps']} Rescued26+={tp_res['net_winners_rescued_from_rank_26_plus']}"
    )
    return {
        "seed": seed,
        "duration_sec": dur,
        "test_total_gross": tot_g,
        "test_total_net": tot_n,
        "test_total_net_rev_usd": tot_net_rev,
        "test_total_nw": tot_nw,
        "test_total_traps": tot_tr,
        "pure_v2_ml": ml_res,
        "trendpulse_a2": tp_res,
        "trendpulse_a4": tp_res,  # backward-compatible key for existing dashboard JS
    }


def main() -> None:
    with track_run("multi_seed_benchmark", params={"seeds": SEEDS, "n_test": N_TEST, "pinned_id": PINNED_ID}) as run_log:
        m, flag_cols = load_canonical_designs()
        eng_data = load_engine_payload(PROTO_DIR / "engine_data.js")
        with (PROTO_DIR / "extracted_rules.csv").open(encoding="utf-8-sig", newline="") as f:
            extracted_rules = list(csv.DictReader(f))
        formulas = eng_data.get("formulas", [])
        cat_shift = eng_data.get("trends", {}).get("cat_shift", [])
        trend_pack = load_trend_pack()

        runs = [evaluate_single_seed(s, m, flag_cols, extracted_rules, formulas, cat_shift, trend_pack) for s in SEEDS]

        def _agg(key: str) -> dict[str, Any]:
            arr = [r[key] for r in runs]
            return {
                "mean_net_share_pct": round(float(np.mean([x["net_share_pct"] for x in arr])), 1),
                "std_net_share_pct": round(float(np.std([x["net_share_pct"] for x in arr])), 1),
                "mean_net_lift": round(float(np.mean([x["net_lift"] for x in arr])), 2),
                "std_net_lift": round(float(np.std([x["net_lift"] for x in arr])), 2),
                "mean_gross_share_pct": round(float(np.mean([x["gross_share_pct"] for x in arr])), 1),
                "mean_net_winners": round(float(np.mean([x["net_winners"] for x in arr])), 2),
                "mean_nw_lift": round(float(np.mean([x["nw_lift"] for x in arr])), 2),
                "mean_return_traps": round(float(np.mean([x["return_traps"] for x in arr])), 2),
                "total_return_traps_5runs": int(sum(x["return_traps"] for x in arr)),
                "mean_recall25_pct": round(float(np.mean([x["recall25_pct"] for x in arr])), 1),
                "mean_distinct_cats": round(float(np.mean([x["distinct_categories"] for x in arr])), 1),
                "mean_net_rev_usd": round(float(np.mean([x["net_revenue_usd"] for x in arr])), 2),
                "mean_ex_hero_net_orders": round(float(np.mean([x["excl_hero_522987402"]["net_orders"] for x in arr])), 2),
                "mean_ex_hero_net_rev_usd": round(float(np.mean([x["excl_hero_522987402"]["net_revenue_usd"] for x in arr])), 2),
                "total_rescued_from_rank_26_plus": int(sum(x["net_winners_rescued_from_rank_26_plus"] for x in arr)),
                "pinned_522987402_in_top10": f"{sum(1 for x in arr if x['pinned_522987402_rank'] is not None)}/{len(arr)}",
            }

        summary = {
            "evaluated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "seeds": SEEDS,
            "n_train": len(m) - N_TEST,
            "n_test": N_TEST,
            "top_k": 10,
            "pinned_id": PINNED_ID,
            "pure_v2_ml_summary": _agg("pure_v2_ml"),
            "trendpulse_a2_summary": _agg("trendpulse_a2"),
            "trendpulse_a4_summary": _agg("trendpulse_a2"),  # alias for dashboard compatibility
            "runs": runs,
            "agent_team_critique": [],
        }

        OUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "multiseed_benchmark_5x50.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        (PROTO_DIR / "multiseed_eval.js").write_text("window.MULTISEED_EVAL = " + json.dumps(summary, ensure_ascii=False) + ";\n", encoding="utf-8")

        run_log.set_metrics(
            ml_mean_net_lift=summary["pure_v2_ml_summary"]["mean_net_lift"],
            tp_mean_net_lift=summary["trendpulse_a4_summary"]["mean_net_lift"],
            ml_total_traps=summary["pure_v2_ml_summary"]["total_return_traps_5runs"],
            tp_total_traps=summary["trendpulse_a4_summary"]["total_return_traps_5runs"],
            pinned_hit=summary["trendpulse_a4_summary"]["pinned_522987402_in_top10"],
        )
        print("\n=== 5-SEED SUMMARY (5 × 50 TEST -> TOP 10) ===")
        print("Pure V2 ML    :", json.dumps(summary["pure_v2_ml_summary"], ensure_ascii=False))
        print("TrendPulse A4 :", json.dumps(summary["trendpulse_a4_summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
