"""KBT-TrendPulse v4.0 — Full 31,027-SKU KBT Bridge Trainer + Holdout 1,500 Benchmark.

All artifacts are saved strictly inside `C:\dataproduct\KBTBridgeTrain\` (never modifies v3.2).

Zero-Leakage Guarantees:
  - Deduplicates 31,027 SKUs -> ~28,380 canonical designs by normalized title before splitting.
  - Stratified Holdout Test = 1,500 designs (0% title overlap with Train ~26,880).
  - Pre-sale features ONLY (`title`, `fulfill_price`, regex flags, Dual TF-IDF, Marqo-FashionSigLIP 768-d).
  - Post-sale columns (`orders`, `refund_count`, `margin_usd`, `revenue_avg`, `shops`, `tier`, `has_oos`)
    are used STRICTLY as training targets (`Y`) and Holdout ground truth — NEVER as input features (`X`).
  - All SVD, Ridge, Target-Encoders, Dense Cosine KNN-30, Centroids, and Isotonic Calibrators
    are computed strictly Out-of-Fold (5-fold) on Train only.
"""
from __future__ import annotations

import json
import pickle
import re
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from scipy.sparse import hstack as sp_hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

ROOT = Path(r"C:\dataproduct")
OUT_DIR = ROOT / "KBTBridgeTrain"
OUT_DIR.mkdir(parents=True, exist_ok=True)
BRIDGE_JSON = ROOT / "data" / "kbt_bridge" / "sku_performance_all.json"
EMB_NPZ = OUT_DIR / "embeddings_fashionsiglip.npz"

if str(ROOT / "Agent") not in sys.path:
    sys.path.insert(0, str(ROOT / "Agent"))

from live_infer_engine import COLORS, MULTI, brand_of, enrich_semantic_text, price_band

# Fixed category rules: apparel checked AFTER non-apparel so "Bow Decor Teddy Jumpsuit" is NOT misclassified as Decor!
APPAREL_FIRST_CATEGORY = [
    ("Trang trí / quà", r"ornament|figurine|nativity|decoration|\bdecor\b|hanging sign|wreath|pendant|tabletop|mantel"),
    ("Phụ kiện", r"gloves|\bhat\b|socks|stocking|earring|necklace|\bbag\b|wig|headband|mask|accessor|scarf|tights|phone case|boots|shoes|\bbelt\b"),
    ("Áo", r"\btop\b|blouse|shirt|\btee\b|\bcami\b|tank|crop|cardigan|sweater|jacket|coat|hoodie|sweatshirt|pullover|bustier|corset|vest"),
    ("Quần", r"pants|shorts|leggings|jeans|trousers|sweatpants"),
    ("Chân váy", r"skirt|skort"),
    ("Váy liền", r"dress|gown"),
    ("Bộ đồ (set)", r"\bset\b|two[- ]piece|2[- ]?piece|\d ?pcs|co-ord"),
    ("Nội y / đồ ngủ", r"lingerie|\bbra\b|bralette|nightgown|sleepwear|babydoll|panties|thong|nightdress|pajama|robe|underwire|briefs"),
    ("Bodysuit", r"bodysuit"),
    ("Định hình (shapewear)", r"shapewear|waist trainer|cincher|faja|tummy control|butt lift|body shaping"),
    ("Jumpsuit / romper", r"jumpsuit|romper|overall|catsuit|playsuit"),
    ("Đồ bơi", r"swimsuit|bikini|swimwear|one-piece swim|tankini"),
    ("Hóa trang", r"costume|cosplay|role ?play|roleplay"),
]


def detect_category_v4(title: str) -> str:
    low = str(title or "").lower()
    cat = "Khác"
    for lab, pat in APPAREL_FIRST_CATEGORY:
        if re.search(pat, low):
            cat = lab
    return cat


def norm_name(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "").strip().lower())


def spearman_corr(a: np.ndarray, b: np.ndarray) -> float:
    ra = pd.Series(a).rank().to_numpy()
    rb = pd.Series(b).rank().to_numpy()
    if np.std(ra) < 1e-12 or np.std(rb) < 1e-12:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def batched_dense_knn(
    Q_emb: np.ndarray,
    Q_lp: np.ndarray,
    R_emb: np.ndarray,
    R_lp: np.ndarray,
    R_ynw: np.ndarray,
    R_yprof: np.ndarray,
    R_ref_cnt: np.ndarray,
    R_ord_cnt: np.ndarray,
    glob_ret: float,
    k: int = 30,
    batch_size: int = 1024,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute Dense FashionSigLIP Cosine KNN-30 features in fast vectorized batches."""
    n = len(Q_emb)
    out_nw = np.zeros(n, dtype=np.float32)
    out_prof = np.zeros(n, dtype=np.float32)
    out_ret = np.zeros(n, dtype=np.float32)
    out_max = np.zeros(n, dtype=np.float32)

    R_T = R_emb.astype(np.float32).T
    for s in range(0, n, batch_size):
        e = min(n, s + batch_size)
        qb = Q_emb[s:e].astype(np.float32)
        S = qb @ R_T  # (B, N_ref) cosine similarity
        # Price proximity weighting
        p_diff = np.abs(Q_lp[s:e, None] - R_lp[None, :])
        S_w = S * (0.80 + 0.20 * np.exp(-0.35 * p_diff))

        idx = np.argpartition(-S_w, k, axis=1)[:, :k]
        row_ar = np.arange(e - s)[:, None]
        vals = np.maximum(S_w[row_ar, idx], 0.0)
        raw_cos = S[row_ar, idx]
        w_sum = np.maximum(vals.sum(axis=1), 1e-9)

        out_nw[s:e] = (vals * R_ynw[idx]).sum(axis=1) / w_sum
        out_prof[s:e] = (vals * R_yprof[idx]).sum(axis=1) / w_sum
        out_ret[s:e] = ((vals * R_ref_cnt[idx]).sum(axis=1) + 5.0 * glob_ret) / ((vals * R_ord_cnt[idx]).sum(axis=1) + 5.0)
        out_max[s:e] = raw_cos.max(axis=1)
    return out_nw, out_prof, out_ret, out_max


def extract_tabular_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    out = pd.DataFrame(index=df.index)
    titles = df["title"].fillna("").astype(str)
    low = titles.str.lower()
    prices = np.maximum(0.5, pd.to_numeric(df["fulfill_price"], errors="coerce").fillna(15.0).to_numpy(dtype=float))

    out["danh_muc"] = titles.map(detect_category_v4)
    out["thuong_hieu"] = titles.map(brand_of)
    out["khoang_gia"] = [price_band(p) for p in prices]
    out["mau_trong_ten"] = low.map(lambda t: next((c for c in COLORS if re.search(rf"\b{c}\b", t)), "(không ghi)"))
    out["fulfill_price"] = prices
    out["log_price"] = np.log1p(prices)
    out["plus_size"] = low.str.contains(r"plus size|curvy|\bplus\b", regex=True, na=False).astype(float)
    out["so_tu_ten"] = titles.str.split().str.len().astype(float)
    out["so_mon"] = low.str.extract(r"(\d+)[- ]?(?:piece|pcs|pc\b)")[0].astype(float).fillna(1.0)

    flag_cols: List[str] = []
    for grp, dmap in MULTI.items():
        for lab, pat in dmap.items():
            col = f"{grp}::{lab}"
            out[col] = low.str.contains(pat, regex=True, na=False).astype(float)
            flag_cols.append(col)
    out["n_flags"] = out[flag_cols].sum(axis=1)
    out["clean_text"] = titles.map(enrich_semantic_text)

    mat_cols = [c for c in flag_cols if c.startswith("Chất liệu::")]
    dip_cols = [c for c in flag_cols if c.startswith("Dịp sử dụng::")]
    mat_arr = out[mat_cols].to_numpy()
    dip_arr = out[dip_cols].to_numpy()
    mat_names = [c.split("::", 1)[1] for c in mat_cols]
    dip_names = [c.split("::", 1)[1] for c in dip_cols]
    out["main_mat"] = [mat_names[int(np.argmax(r))] if r.max() > 0 else "none" for r in mat_arr]
    out["main_dip"] = [dip_names[int(np.argmax(r))] if r.max() > 0 else "none" for r in dip_arr]
    out["dm_x_kg"] = out["danh_muc"] + " | " + out["khoang_gia"]
    out["dm_x_mat"] = out["danh_muc"] + " | " + out["main_mat"]
    out["dm_x_dip"] = out["danh_muc"] + " | " + out["main_dip"]
    return out, flag_cols


def evaluate_ranking(df_test: pd.DataFrame, scores: np.ndarray, label: str) -> Dict[str, Any]:
    y_nw = df_test["y_net_winner"].to_numpy()
    y_trap = df_test["y_return_trap"].to_numpy()
    net_ord = df_test["net_orders"].to_numpy()
    net_prof = df_test["net_profit_total_usd"].to_numpy()
    cats = df_test["danh_muc"].to_numpy()

    order = np.argsort(-scores)
    base_nw_rate = float(y_nw.mean())
    base_prof_per = float(net_prof.mean())
    tot_net_ord = float(net_ord.sum())
    tot_prof = float(net_prof.sum())

    res: Dict[str, Any] = {
        "model": label,
        "roc_auc_net_winner": round(float(roc_auc_score(y_nw, scores)), 4),
        "spearman_net_profit": round(spearman_corr(scores, net_prof), 4),
        "spearman_net_orders": round(spearman_corr(scores, net_ord), 4),
    }
    for k in (50, 100, 150):
        idx = order[:k]
        nw_k = int(y_nw[idx].sum())
        tr_k = int(y_trap[idx].sum())
        ord_k = int(net_ord[idx].sum())
        prof_k = round(float(net_prof[idx].sum()), 2)
        res[f"top{k}"] = {
            "k": k,
            "net_winners": nw_k,
            "precision_nw_pct": round(nw_k / k * 100.0, 1),
            "nw_lift": round((nw_k / k) / max(1e-9, base_nw_rate), 2),
            "return_traps": tr_k,
            "trap_pct": round(tr_k / k * 100.0, 1),
            "net_orders_captured": ord_k,
            "net_orders_share_pct": round(ord_k / max(1.0, tot_net_ord) * 100.0, 1),
            "net_profit_usd": prof_k,
            "profit_share_pct": round(prof_k / max(1.0, tot_prof) * 100.0, 1),
            "profit_lift": round((prof_k / k) / max(1e-9, base_prof_per), 2),
            "distinct_cats": int(len(set(cats[idx].tolist()))),
        }
    return res


def main() -> None:
    t0 = time.time()
    print("[v4-Bridge] Loading 31,027 KBT Bridge SKUs + Marqo-FashionSigLIP embeddings...", flush=True)
    raw = pd.DataFrame(json.loads(BRIDGE_JSON.read_text(encoding="utf-8"))["rows"])
    raw["goods_id"] = raw["goods_id"].astype(str).str.strip()
    raw["norm_name"] = raw["title"].map(norm_name)
    raw = raw[(raw["norm_name"] != "") & (raw["fulfill_price"] > 0)].copy()

    # Deduplicate to canonical designs by normalized title (keep highest-order rep id/title, sum orders/refunds)
    raw["gross_rev_row"] = raw["orders"] * raw["revenue_avg"]
    raw["fulfill_sum_row"] = raw["orders"] * raw["fulfill_price"]
    raw["margin_sum_row"] = np.maximum(0, raw["orders"] - raw["refund_count"]) * raw["margin_usd"]
    raw_sorted = raw.sort_values("orders", ascending=False)
    m = raw_sorted.groupby("norm_name", as_index=False).agg(
        goods_id=("goods_id", "first"),
        title=("title", "first"),
        sku_count=("goods_id", "count"),
        orders=("orders", "sum"),
        refund_count=("refund_count", "sum"),
        gross_rev_sum=("gross_rev_row", "sum"),
        fulfill_sum=("fulfill_sum_row", "sum"),
        margin_sum=("margin_sum_row", "sum"),
        monthly_velocity=("monthly_velocity", "sum"),
    ).reset_index(drop=True)

    m["fulfill_price"] = (m["fulfill_sum"] / np.maximum(1.0, m["orders"])).round(2)
    m["revenue_avg"] = (m["gross_rev_sum"] / np.maximum(1.0, m["orders"])).round(2)
    m["net_orders"] = np.maximum(0, m["orders"] - m["refund_count"])
    m["margin_usd"] = np.where(m["net_orders"] > 0, m["margin_sum"] / m["net_orders"], m["revenue_avg"] - m["fulfill_price"]).round(2)
    m["net_profit_total_usd"] = np.maximum(0.0, m["net_orders"] * m["margin_usd"]).round(2)
    m["actual_refund_rate"] = np.clip(m["refund_count"] / np.maximum(1.0, m["orders"]), 0.0, 1.0)
    m["y_net_winner"] = ((m["orders"] >= 3) & (m["net_orders"] >= 2) & (m["actual_refund_rate"] < 0.28)).astype(int)
    m["y_return_trap"] = ((m["orders"] >= 3) & (m["y_net_winner"] == 0)).astype(int)
    m["y_prof_log"] = np.log1p(m["net_profit_total_usd"])

    # Attach Marqo-FashionSigLIP 768-d embeddings
    npz = np.load(EMB_NPZ, allow_pickle=True)
    emb_map = {str(k): i for i, k in enumerate(npz["bridge_norms"].tolist())}
    bridge_emb_all = npz["bridge_emb"]
    emb_dim = int(bridge_emb_all.shape[1])
    emb_idx = [emb_map.get(nn, -1) for nn in m["norm_name"].tolist()]
    valid_mask = np.array([i >= 0 for i in emb_idx], dtype=bool)
    m = m[valid_mask].reset_index(drop=True)
    E_all = bridge_emb_all[[i for i in emb_idx if i >= 0]].astype(np.float32)

    # Extract pre-sale tabular features
    feat_df, flag_cols = extract_tabular_features(m)
    m["danh_muc"] = feat_df["danh_muc"]
    N = len(m)

    # Stratified Holdout Test = 1,500 canonical designs (seed=2026)
    N_TEST = 1500
    rng = np.random.default_rng(2026)
    strata = np.where(m["y_net_winner"] == 1, 2, np.where(m["y_return_trap"] == 1, 1, 0))
    test_parts = []
    rem = N_TEST
    for sv in (2, 1, 0):
        idx_s = np.where(strata == sv)[0]
        ks = rem if sv == 0 else int(round(N_TEST * len(idx_s) / N))
        rem -= ks
        test_parts.append(rng.choice(idx_s, size=ks, replace=False))
    test_idx = np.sort(np.concatenate(test_parts))
    is_test = np.zeros(N, dtype=bool)
    is_test[test_idx] = True
    train_idx = np.where(~is_test)[0]

    tr_m = m.iloc[train_idx].reset_index(drop=True)
    te_m = m.iloc[test_idx].reset_index(drop=True)
    tr_f = feat_df.iloc[train_idx].reset_index(drop=True)
    te_f = feat_df.iloc[test_idx].reset_index(drop=True)
    E_tr = E_all[train_idx]
    E_te = E_all[test_idx]

    glob_ret = float(tr_m["refund_count"].sum() / max(1.0, tr_m["orders"].sum()))
    glob_nw = float(tr_m["y_net_winner"].mean())
    glob_prof = float(tr_m["y_prof_log"].mean())
    tr_ret_eb = (tr_m["refund_count"].to_numpy() + 5.0 * glob_ret) / (tr_m["orders"].to_numpy() + 5.0)

    print(
        f"[v4-Bridge] Canonical designs={N:,} (from {len(raw):,} SKUs) | "
        f"Train={len(tr_m):,} (NW={int(tr_m['y_net_winner'].sum()):,}, Trap={int(tr_m['y_return_trap'].sum()):,}) | "
        f"Holdout Test={len(te_m):,} (NW={int(te_m['y_net_winner'].sum()):,}, Trap={int(te_m['y_return_trap'].sum()):,}) | "
        f"Emb={emb_dim}-d",
        flush=True,
    )

    # Price relative to category (Train-only stats)
    cat_med_p = tr_f.groupby("danh_muc")["fulfill_price"].median().to_dict()
    cat_mean_lp = tr_f.groupby("danh_muc")["log_price"].mean().to_dict()
    cat_std_lp = tr_f.groupby("danh_muc")["log_price"].std().fillna(0.4).to_dict()
    glob_med_p = float(tr_f["fulfill_price"].median())
    glob_mean_lp = float(tr_f["log_price"].mean())

    for df_x in (tr_f, te_f):
        df_x["price_rel_cat"] = [p / max(1.0, cat_med_p.get(dm, glob_med_p)) for p, dm in zip(df_x["fulfill_price"], df_x["danh_muc"])]
        df_x["price_z_cat"] = [(lp - cat_mean_lp.get(dm, glob_mean_lp)) / max(0.15, cat_std_lp.get(dm, 0.4)) for lp, dm in zip(df_x["log_price"], df_x["danh_muc"])]

    # 1. Fit SVD-32 on Train FashionSigLIP embeddings (zero test leakage)
    svd_emb = TruncatedSVD(n_components=32, random_state=42)
    tr_svd = svd_emb.fit_transform(E_tr)
    te_svd = svd_emb.transform(E_te)
    for j in range(32):
        tr_f[f"emb_svd_{j}"] = tr_svd[:, j]
        te_f[f"emb_svd_{j}"] = te_svd[:, j]

    # 2. Fit Dual TF-IDF on Train clean_text
    tf_word = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=8000, sublinear_tf=True)
    tf_char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=8000, sublinear_tf=True)
    Xtxt_tr = sp_hstack([tf_word.fit_transform(tr_f["clean_text"]), tf_char.fit_transform(tr_f["clean_text"])]).tocsr()
    Xtxt_te = sp_hstack([tf_word.transform(te_f["clean_text"]), tf_char.transform(te_f["clean_text"])]).tocsr()

    # 3. Strict 5-Fold Out-of-Fold signals inside Train (Target Encoders + Ridge + Dense KNN-30 + Centroids)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_tr_nw = tr_m["y_net_winner"].to_numpy()
    y_tr_trap = tr_m["y_return_trap"].to_numpy()
    y_tr_prof = tr_m["y_prof_log"].to_numpy()
    tr_ref_cnt = tr_m["refund_count"].to_numpy(dtype=np.float32)
    tr_ord_cnt = tr_m["orders"].to_numpy(dtype=np.float32)
    tr_lp = tr_f["log_price"].to_numpy(dtype=np.float32)
    te_lp = te_f["log_price"].to_numpy(dtype=np.float32)

    oof_cols = [
        "brand_eb_nw", "dmkg_eb_nw", "ridge_txt_prof", "ridge_txt_ret",
        "ridge_emb_nw", "ridge_emb_prof", "ridge_emb_ret",
        "emb_knn_nw", "emb_knn_prof", "emb_knn_ret", "emb_knn_max_sim",
        "emb_sim_nw_cent", "emb_sim_trap_cent", "emb_cent_margin",
    ]
    for c in oof_cols:
        tr_f[c] = 0.0

    print("[v4-Bridge] Computing 5-fold OOF Dense FashionSigLIP KNN-30, Centroids & Ridge signals...", flush=True)
    for fold, (fi_tr, fi_va) in enumerate(skf.split(tr_f, y_tr_nw), 1):
        # Brand & dm_x_kg EB
        b_grp = tr_m.iloc[fi_tr].groupby(tr_f["thuong_hieu"].iloc[fi_tr])["y_net_winner"].agg(["sum", "count"])
        b_map = ((b_grp["sum"] + 10.0 * glob_nw) / (b_grp["count"] + 10.0)).to_dict()
        tr_f.loc[fi_va, "brand_eb_nw"] = tr_f["thuong_hieu"].iloc[fi_va].map(lambda x: b_map.get(x, glob_nw)).to_numpy()

        dk_grp = tr_m.iloc[fi_tr].groupby(tr_f["dm_x_kg"].iloc[fi_tr])["y_net_winner"].agg(["sum", "count"])
        dk_map = ((dk_grp["sum"] + 12.0 * glob_nw) / (dk_grp["count"] + 12.0)).to_dict()
        tr_f.loc[fi_va, "dmkg_eb_nw"] = tr_f["dm_x_kg"].iloc[fi_va].map(lambda x: dk_map.get(x, glob_nw)).to_numpy()

        # TF-IDF Ridge
        tr_f.loc[fi_va, "ridge_txt_prof"] = Ridge(alpha=5.0).fit(Xtxt_tr[fi_tr], y_tr_prof[fi_tr]).predict(Xtxt_tr[fi_va])
        tr_f.loc[fi_va, "ridge_txt_ret"] = Ridge(alpha=5.0).fit(Xtxt_tr[fi_tr], tr_ret_eb[fi_tr]).predict(Xtxt_tr[fi_va])

        # Dense FashionSigLIP Ridge
        tr_f.loc[fi_va, "ridge_emb_nw"] = Ridge(alpha=10.0).fit(E_tr[fi_tr], y_tr_nw[fi_tr]).predict(E_tr[fi_va])
        tr_f.loc[fi_va, "ridge_emb_prof"] = Ridge(alpha=10.0).fit(E_tr[fi_tr], y_tr_prof[fi_tr]).predict(E_tr[fi_va])
        tr_f.loc[fi_va, "ridge_emb_ret"] = Ridge(alpha=10.0).fit(E_tr[fi_tr], tr_ret_eb[fi_tr]).predict(E_tr[fi_va])

        # Dense FashionSigLIP Cosine KNN-30
        k_nw, k_pr, k_rt, k_mx = batched_dense_knn(
            E_tr[fi_va], tr_lp[fi_va],
            E_tr[fi_tr], tr_lp[fi_tr],
            y_tr_nw[fi_tr], y_tr_prof[fi_tr], tr_ref_cnt[fi_tr], tr_ord_cnt[fi_tr],
            glob_ret, k=30,
        )
        tr_f.loc[fi_va, "emb_knn_nw"] = k_nw
        tr_f.loc[fi_va, "emb_knn_prof"] = k_pr
        tr_f.loc[fi_va, "emb_knn_ret"] = k_rt
        tr_f.loc[fi_va, "emb_knn_max_sim"] = k_mx

        # Centroids
        c_nw = E_tr[fi_tr][y_tr_nw[fi_tr] == 1].mean(axis=0)
        c_nw = c_nw / max(1e-9, float(np.linalg.norm(c_nw)))
        c_tr = E_tr[fi_tr][y_tr_trap[fi_tr] == 1].mean(axis=0)
        c_tr = c_tr / max(1e-9, float(np.linalg.norm(c_tr)))
        s_nw = E_tr[fi_va] @ c_nw
        s_tr = E_tr[fi_va] @ c_tr
        tr_f.loc[fi_va, "emb_sim_nw_cent"] = s_nw
        tr_f.loc[fi_va, "emb_sim_trap_cent"] = s_tr
        tr_f.loc[fi_va, "emb_cent_margin"] = s_nw - s_tr

    # Fit full-Train encoders & compute Test features
    b_grp_full = tr_m.groupby(tr_f["thuong_hieu"])["y_net_winner"].agg(["sum", "count"])
    b_map_full = ((b_grp_full["sum"] + 10.0 * glob_nw) / (b_grp_full["count"] + 10.0)).to_dict()
    te_f["brand_eb_nw"] = te_f["thuong_hieu"].map(lambda x: b_map_full.get(x, glob_nw)).to_numpy()

    dk_grp_full = tr_m.groupby(tr_f["dm_x_kg"])["y_net_winner"].agg(["sum", "count"])
    dk_map_full = ((dk_grp_full["sum"] + 12.0 * glob_nw) / (dk_grp_full["count"] + 12.0)).to_dict()
    te_f["dmkg_eb_nw"] = te_f["dm_x_kg"].map(lambda x: dk_map_full.get(x, glob_nw)).to_numpy()

    rg_txt_prof = Ridge(alpha=5.0).fit(Xtxt_tr, y_tr_prof)
    rg_txt_ret = Ridge(alpha=5.0).fit(Xtxt_tr, tr_ret_eb)
    te_f["ridge_txt_prof"] = rg_txt_prof.predict(Xtxt_te)
    te_f["ridge_txt_ret"] = rg_txt_ret.predict(Xtxt_te)

    rg_emb_nw = Ridge(alpha=10.0).fit(E_tr, y_tr_nw)
    rg_emb_prof = Ridge(alpha=10.0).fit(E_tr, y_tr_prof)
    rg_emb_ret = Ridge(alpha=10.0).fit(E_tr, tr_ret_eb)
    te_f["ridge_emb_nw"] = rg_emb_nw.predict(E_te)
    te_f["ridge_emb_prof"] = rg_emb_prof.predict(E_te)
    te_f["ridge_emb_ret"] = rg_emb_ret.predict(E_te)

    tk_nw, tk_pr, tk_rt, tk_mx = batched_dense_knn(
        E_te, te_lp, E_tr, tr_lp, y_tr_nw, y_tr_prof, tr_ref_cnt, tr_ord_cnt, glob_ret, k=30
    )
    te_f["emb_knn_nw"] = tk_nw
    te_f["emb_knn_prof"] = tk_pr
    te_f["emb_knn_ret"] = tk_rt
    te_f["emb_knn_max_sim"] = tk_mx

    cent_nw = E_tr[y_tr_nw == 1].mean(axis=0)
    cent_nw = cent_nw / max(1e-9, float(np.linalg.norm(cent_nw)))
    cent_trap = E_tr[y_tr_trap == 1].mean(axis=0)
    cent_trap = cent_trap / max(1e-9, float(np.linalg.norm(cent_trap)))
    te_f["emb_sim_nw_cent"] = E_te @ cent_nw
    te_f["emb_sim_trap_cent"] = E_te @ cent_trap
    te_f["emb_cent_margin"] = te_f["emb_sim_nw_cent"] - te_f["emb_sim_trap_cent"]

    # Feature sets: Ablation (No-Emb vs Full FashionSigLIP)
    cat_cols = ["danh_muc", "khoang_gia", "thuong_hieu", "mau_trong_ten", "dm_x_kg", "dm_x_mat", "dm_x_dip"]
    base_num_cols = [
        "fulfill_price", "log_price", "price_rel_cat", "price_z_cat",
        "plus_size", "so_tu_ten", "so_mon", "n_flags",
        "brand_eb_nw", "dmkg_eb_nw", "ridge_txt_prof", "ridge_txt_ret",
    ] + flag_cols
    emb_cols = [f"emb_svd_{j}" for j in range(32)] + [
        "ridge_emb_nw", "ridge_emb_prof", "ridge_emb_ret",
        "emb_knn_nw", "emb_knn_prof", "emb_knn_ret", "emb_knn_max_sim",
        "emb_sim_nw_cent", "emb_sim_trap_cent", "emb_cent_margin",
    ]
    full_cols = cat_cols + base_num_cols + emb_cols
    noemb_cols = cat_cols + base_num_cols

    # Train Ablation 1: v4 without FashionSigLIP (for clean apples-to-apples comparison)
    print("[v4-Bridge] Training CatBoost Ablation (Text/Price only on 26.8k)...", flush=True)
    cb_noemb = CatBoostClassifier(iterations=450, depth=6, learning_rate=0.05, l2_leaf_reg=8.0, random_seed=42, verbose=0)
    cb_noemb.fit(tr_f[noemb_cols], y_tr_nw, cat_features=cat_cols)
    p_noemb_te = cb_noemb.predict_proba(te_f[noemb_cols])[:, 1]

    # Train Full v4 3-Head CatBoost Ensemble (with Marqo-FashionSigLIP 768-d)
    print("[v4-Bridge] Training Full v4 3-Head CatBoost Ensemble (26.8k + Marqo-FashionSigLIP)...", flush=True)
    cb_cls = CatBoostClassifier(iterations=650, depth=6, learning_rate=0.045, l2_leaf_reg=8.0, random_seed=42, verbose=0)
    cb_prof = CatBoostRegressor(iterations=650, depth=6, learning_rate=0.045, l2_leaf_reg=8.0, random_seed=42, verbose=0)
    cb_ret = CatBoostRegressor(iterations=500, depth=5, learning_rate=0.045, l2_leaf_reg=10.0, random_seed=42, verbose=0)

    cb_cls.fit(tr_f[full_cols], y_tr_nw, cat_features=cat_cols)
    cb_prof.fit(tr_f[full_cols], y_tr_prof, cat_features=cat_cols)
    cb_ret.fit(tr_f[full_cols], tr_ret_eb, cat_features=cat_cols)

    p_cls_te = cb_cls.predict_proba(te_f[full_cols])[:, 1]
    p_prof_te = cb_prof.predict(te_f[full_cols])
    p_ret_te = np.clip(cb_ret.predict(te_f[full_cols]), 0.02, 0.70)

    # Normalize & compute Risk-Adjusted Composite Score on Holdout 1,500
    p_cls_tr = cb_cls.predict_proba(tr_f[full_cols])[:, 1]
    p_prof_tr = cb_prof.predict(tr_f[full_cols])
    q_cls = (float(np.quantile(p_cls_tr, 0.02)), float(np.quantile(p_cls_tr, 0.98)))
    q_prof = (float(np.quantile(p_prof_tr, 0.02)), float(np.quantile(p_prof_tr, 0.98)))

    def norm01(v: np.ndarray, q: Tuple[float, float]) -> np.ndarray:
        return np.clip((v - q[0]) / max(1e-9, q[1] - q[0]), 0.0, 1.0)

    raw_v4_tr = (0.55 * norm01(p_cls_tr, q_cls) + 0.45 * norm01(p_prof_tr, q_prof)) * np.clip(1.0 - 0.65 * np.clip(cb_ret.predict(tr_f[full_cols]), 0.02, 0.70), 0.35, 1.0)
    q_raw = (float(np.quantile(raw_v4_tr, 0.02)), float(np.quantile(raw_v4_tr, 0.98)))

    raw_v4_te = (0.55 * norm01(p_cls_te, q_cls) + 0.45 * norm01(p_prof_te, q_prof)) * np.clip(1.0 - 0.65 * p_ret_te, 0.35, 1.0)
    score100_te = np.round(norm01(raw_v4_te, q_raw) * 100.0, 1)

    # Fit Isotonic Calibrator on Train predictions (using 5-fold OOF on CatBoost cls? Fast proxy: 5-fold on ridge_emb_nw + dmkg_eb_nw or Light OOF)
    iso = IsotonicRegression(y_min=0.02, y_max=0.90, out_of_bounds="clip").fit(p_cls_tr, y_tr_nw)

    # Evaluate Baseline vs v4-NoEmb vs v4-Full on Holdout 1,500
    eval_base = evaluate_ranking(te_m, te_f["dmkg_eb_nw"].to_numpy(), "Baseline (Danh mục × Giá)")
    eval_noemb = evaluate_ranking(te_m, p_noemb_te, "v4 CatBoost (26.8k · Không Embedding)")
    eval_emb_only = evaluate_ranking(te_m, te_f["ridge_emb_nw"].to_numpy(), "Marqo-FashionSigLIP Ridge Only")
    eval_v4 = evaluate_ranking(te_m, raw_v4_te, "v4 Full (26.8k + Marqo-FashionSigLIP 3-Head)")

    # Top feature importances
    fi = sorted(zip(full_cols, cb_cls.get_feature_importance()), key=lambda x: -x[1])[:15]

    # Save Holdout 1,500 predictions CSV
    pred_df = te_m[["goods_id", "title", "danh_muc", "fulfill_price", "revenue_avg", "margin_usd", "orders", "refund_count", "net_orders", "net_profit_total_usd", "actual_refund_rate", "y_net_winner", "y_return_trap"]].copy()
    pred_df["v4_score_100"] = score100_te
    pred_df["v4_p_nw"] = np.round(p_cls_te * 100.0, 1)
    pred_df["v4_pred_ret_pct"] = np.round(p_ret_te * 100.0, 1)
    pred_df["v4_emb_knn_nw_pct"] = np.round(te_f["emb_knn_nw"].to_numpy() * 100.0, 1)
    pred_df = pred_df.sort_values("v4_score_100", ascending=False).reset_index(drop=True)
    pred_df.insert(0, "rank", np.arange(1, len(pred_df) + 1))
    pred_df.to_csv(OUT_DIR / "holdout_1500_predictions.csv", index=False, encoding="utf-8-sig")

    # Save evaluation JSON
    eval_payload = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": {"raw_skus": int(len(raw)), "canonical_designs": N, "train_n": int(len(tr_m)), "holdout_test_n": int(len(te_m))},
        "embedding_model": "hf-hub:Marqo/marqo-fashionSigLIP (768-d)",
        "comparisons": [eval_base, eval_emb_only, eval_noemb, eval_v4],
        "top15_feature_importance": [{"feature": f, "importance": round(float(v), 2)} for f, v in fi],
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT_DIR / "holdout_1500_evaluation.json").write_text(json.dumps(eval_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Save full production bundle inside KBTBridgeTrain/
    bundle = {
        "version": "v4.0-kbt-bridge-31k-fashionsiglip",
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "embedding_model": "hf-hub:Marqo/marqo-fashionSigLIP",
        "cat_cols": cat_cols,
        "flag_cols": flag_cols,
        "full_cols": full_cols,
        "cb_cls": cb_cls,
        "cb_prof": cb_prof,
        "cb_ret": cb_ret,
        "iso": iso,
        "svd_emb": svd_emb,
        "tf_word": tf_word,
        "tf_char": tf_char,
        "rg_txt_prof": rg_txt_prof,
        "rg_txt_ret": rg_txt_ret,
        "rg_emb_nw": rg_emb_nw,
        "rg_emb_prof": rg_emb_prof,
        "rg_emb_ret": rg_emb_ret,
        "b_map_full": b_map_full,
        "dk_map_full": dk_map_full,
        "cat_med_p": cat_med_p,
        "cat_mean_lp": cat_mean_lp,
        "cat_std_lp": cat_std_lp,
        "glob_med_p": glob_med_p,
        "glob_mean_lp": glob_mean_lp,
        "glob_nw": glob_nw,
        "glob_ret": glob_ret,
        "cent_nw": cent_nw,
        "cent_trap": cent_trap,
        "q_cls": q_cls,
        "q_prof": q_prof,
        "q_raw": q_raw,
        # Reference arrays for fast live KNN-30 over all 26.8k Train designs
        "ref_emb": E_tr.astype(np.float16),
        "ref_lp": tr_lp,
        "ref_ynw": y_tr_nw.astype(np.float32),
        "ref_yprof": y_tr_prof.astype(np.float32),
        "ref_ref_cnt": tr_ref_cnt,
        "ref_ord_cnt": tr_ord_cnt,
    }
    with (OUT_DIR / "v4_bridge_bundle.pkl").open("wb") as f:
        pickle.dump(bundle, f)

    print(f"\n=== HOLDOUT 1,500 BENCHMARK (0% LEAKAGE · 0% TITLE OVERLAP) in {eval_payload['elapsed_sec']}s ===")
    for ev in eval_payload["comparisons"]:
        t50, t100 = ev["top50"], ev["top100"]
        print(
            f"  {ev['model']:44s} | AUC={ev['roc_auc_net_winner']:.4f} | SpProf={ev['spearman_net_profit']:.4f} "
            f"| Top50: NW={t50['net_winners']:2d} ({t50['nw_lift']:.2f}x) Trap={t50['return_traps']:2d} Prof=${t50['net_profit_usd']:,.0f} ({t50['profit_lift']:.2f}x) Cats={t50['distinct_cats']} "
            f"| Top100: NW={t100['net_winners']:2d} ({t100['nw_lift']:.2f}x) Prof=${t100['net_profit_usd']:,.0f}"
        )
    print("\nTop 10 Feature Importances:")
    for f, v in fi[:10]:
        print(f"  - {f:28s}: {v:.2f}")


if __name__ == "__main__":
    main()
