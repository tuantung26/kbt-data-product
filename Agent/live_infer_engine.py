"""Live Pre-Sale Product Inference Engine V3 (2-Pass VLM + Post-Mortem RAG + Price Sweep + Benchmarks).

Upgrades over V1/V2:
  1. Integrates Step-0 VLM Multimodal Feature Extraction (`vlm_perception` from Image + Title)
     and manual attribute overrides directly into the 96-feature ML vector (`CatBoost + RuleFit + KNN`)
     with strict salience capping to prevent distribution shift.
  2. Return Post-Mortem RAG: indexes all 12 return-reason columns from `Sheet 5c`, high-return
     size hotspots from `Sheet 6b`, and verbatim US customer complaints from `Sổ đối chiếu` (663 rows)
     for the retrieved K=15 / Top-5 KNN Historical Twins.
  3. Counterfactual Price-Sensitivity Sweep: evaluates 5 strategic price points across the item's
     price range (`min`, `p25`, `entered`, `max`, `band_sweetspot`) in ~10ms to detect Veto cliffs
     and recommend optimal pricing.
  4. Category, Color & Size Empirical Benchmarks + Out-of-Distribution Novelty Flag + Unit Economics
     Break-Even Return Rate + Episodic Category Lessons (`lessons_memory.json`).
"""
from __future__ import annotations
import csv
import glob
import json
import os
import pickle
import re
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from scipy.sparse import hstack as sp_hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

ROOT = Path(r"C:\dataproduct")
AGENT_DIR = ROOT / "Agent"
OUT_DIR = AGENT_DIR / "outputs"
PROTO_DIR = ROOT / "prototype_results"
CACHE_PATH = OUT_DIR / "live_engine_bundle_v2.pkl"
CONTEXT_CACHE_PATH = OUT_DIR / "live_context_rag_v3.pkl"
LESSONS_PATH = AGENT_DIR / "lessons_memory.json"

if str(AGENT_DIR) not in os.sys.path:
    os.sys.path.insert(0, str(AGENT_DIR))

from dossier_builder import (
    assess_seasonality,
    compute_unit_economics_guard,
    detect_tight_or_cup_fit,
    evaluate_policy_tier,
    match_formulas_for_row,
    match_rules_for_row,
    strip_brand_tokens,
)
from trend_updater import match_trend_pulse_for_item, run_adaptive_micro_search

CATEGORY = [
    ("Trang trí / quà", r"ornament|figurine|nativity|decoration|\bdecor\b|hanging sign|wreath|pendant|tabletop|mantel"),
    ("Hóa trang", r"costume|cosplay|role ?play|roleplay"),
    ("Đồ bơi", r"swimsuit|bikini|swimwear|one-piece swim|tankini"),
    ("Jumpsuit / romper", r"jumpsuit|romper|overall|catsuit|playsuit"),
    ("Định hình (shapewear)", r"shapewear|waist trainer|cincher|faja|tummy control|butt lift|body shaping"),
    ("Bodysuit", r"bodysuit"),
    ("Nội y / đồ ngủ", r"lingerie|\bbra\b|bralette|nightgown|sleepwear|babydoll|panties|thong|nightdress|pajama|robe|underwire|briefs"),
    ("Bộ đồ (set)", r"\bset\b|two[- ]piece|2[- ]?piece|\d ?pcs|co-ord"),
    ("Váy liền", r"dress|gown"),
    ("Chân váy", r"skirt|skort"),
    ("Quần", r"pants|shorts|leggings|jeans|trousers"),
    ("Áo", r"\btop\b|blouse|shirt|\btee\b|\bcami\b|tank|crop|cardigan|sweater|jacket|coat|hoodie|bustier|corset|vest"),
    ("Phụ kiện", r"gloves|\bhat\b|socks|stocking|earring|necklace|\bbag\b|wig|headband|mask|accessor|scarf|tights|phone case|boots|shoes|\bbelt\b"),
]

MULTI = {
    "Dịp sử dụng": {
        "Halloween": r"halloween|spider|skeleton|witch|vampire|gothic",
        "Giáng sinh / lễ": r"christmas|xmas|holiday|santa|festive|grinch|new year",
        "Tiệc / đi chơi đêm": r"party|club|going out|nightclub|night out|cocktail|clubwear|rave",
        "Trang trọng / cưới": r"formal|wedding|evening|prom|bridesmaid|gown|banquet|dinner",
        "Biển / mùa hè": r"beach|summer|vacation|resort|holiday style|cover-up|bohemian",
        "Hằng ngày": r"casual|everyday|daily|basic|streetwear|office",
        "Hẹn hò": r"date night|\bdate\b|valentine|romantic",
        "Hóa trang / role play": r"costume|cosplay|role ?play|roleplay|police|nurse|maid",
    },
    "Chất liệu": {
        "Satin": r"satin|silk",
        "Ren (lace)": r"\blace\b(?![- ]up)",
        "Kim sa / sequin": r"sequin|glitter|sparkl|rhinestone|beaded|pearl|metallic|shimmer",
        "Nhung": r"velvet",
        "Lưới / xuyên thấu": r"mesh|sheer|see-through|semi-sheer|fishnet",
        "Da / PU": r"leather|\bpu\b|latex|vinyl|crocodile",
        "Len / dệt kim": r"knit|ribbed|sweater",
        "Lông / plush": r"plush|furry|fur\b|faux fur|fleece",
        "Voan / chiffon": r"chiffon|tulle|organza",
        "Denim": r"denim|jean",
    },
    "Phong cách": {
        "Sexy": r"sexy|seductive|hot\b",
        "Thanh lịch": r"elegant|classy|chic",
        "Gothic / dark": r"gothic|goth|dark|punk",
        "Y2K": r"y2k",
        "Boho": r"boho|bohemian",
        "Vintage": r"vintage|retro",
        "Tối giản": r"minimalist|solid|plain|basic",
        "Thời trang đường phố": r"streetwear|street",
        "Cổ tích / nữ tính": r"fairy|princess|romantic|cute|sweet",
    },
    "Dáng / chi tiết": {
        "Ôm (bodycon / fitted)": r"bodycon|fitted|tight|body-hugging|slim",
        "Chữ A / xòe": r"a-line|flowy|umbrella|flared|swing|ruffle",
        "Đuôi cá": r"mermaid|fishtail",
        "Xẻ tà": r"slit|split",
        "Hở lưng": r"backless|open back",
        "Nhún / ruched": r"ruched|pleated|draped",
        "Khoét / cut-out": r"cut-?out|hollow-?out",
        "Dây đan / lace-up": r"lace-up|criss-cross|tie",
        "Khóa kéo": r"zipper|zip",
        "Thắt eo / belt": r"belt|waist-cinched|cinched",
    },
    "Độ dài": {
        "Mini / ngắn": r"\bmini\b|short dress|short skirt",
        "Midi": r"\bmidi\b",
        "Maxi / dài": r"maxi|long (formal )?dress|floor[- ]length|long gown",
    },
    "Tay / cổ áo": {
        "Tay dài": r"long sleeve",
        "Tay lửng / ngắn": r"half sleeve|short sleeve|puff sleeve|cap sleeve",
        "Không tay": r"sleeveless",
        "Quây / cúp ngực": r"strapless|tube|bandeau",
        "Yếm (halter)": r"halter",
        "Hai dây": r"spaghetti|\bcami\b|camisole|\bstraps?\b",
        "Trễ vai": r"off[- ]shoulder|cold shoulder|one shoulder|asymmetric",
        "Cổ V": r"v-neck|v neck|deep v",
        "Cổ cao": r"high neck|mock neck|turtleneck",
        "Cổ vuông": r"square neck",
    },
}

ALL_VALID_FLAGS: set[str] = {f"{grp}::{lab}" for grp, d in MULTI.items() for lab in d}
REASON_COLS = [
    "Size nhỏ", "Size to", "Chất liệu / không như mô tả", "Giao chậm",
    "Khách đổi ý", "Lỗi / hỏng", "Sai / thiếu hàng", "Hết hàng",
    "Không ghi lý do", "Khác", "Mất kiện", "Thanh toán / địa chỉ / rủi ro",
]

SYNONYM_GROUPS = [
    ("sem_sparkle", r"sequin|glitter|sparkl|rhinestone|beaded|pearl|metallic|shimmer"),
    ("sem_party", r"party|club|clubwear|nightclub|clubbing|going out|night out|cocktail|rave"),
    ("sem_bodycon", r"bodycon|body-hugging|tight|fitted|slim"),
    ("sem_costume", r"costume|cosplay|role ?play|roleplay|police|nurse|maid|halloween"),
    ("sem_sheer", r"mesh|sheer|see-through|semi-sheer|fishnet|hollow"),
    ("sem_intimate", r"lingerie|babydoll|bralette|underwire|bustier|corset|garter|bodysuit"),
    ("sem_formal", r"formal|wedding|bridesmaid|prom|evening|gown|banquet"),
    ("sem_knit", r"knit|knitted|ribbed|sweater|cardigan|pullover"),
    ("sem_basic", r"minimalist|basic|plain|solid color|everyday|daily|office"),
]

COLORS = [
    "black", "white", "red", "green", "pink", "brown", "blue", "grey", "gray", "burgundy",
    "purple", "yellow", "beige", "apricot", "navy", "khaki", "silver", "gold", "orange", "champagne",
]
NOT_BRAND = {"WOMEN", "WOMENS", "SEXY", "NEW", "PLUS", "SIZE", "THE", "AND", "FOR", "WITH", "LED"}
CB_CAT_COLS = ["danh_muc", "khoang_gia", "thuong_hieu", "mau_trong_ten", "dm_x_kg", "dm_x_mat", "dm_x_dip"]
CB_TEXT_COLS = ["clean_text"]


def brand_of(title: str) -> str:
    for tok in str(title).split()[:2]:
        tok = tok.strip("\"',.")
        if re.fullmatch(r"[A-Z]{3,}", tok) and tok not in NOT_BRAND:
            return tok
    return "(không có)"


def price_band(p: float) -> str:
    for lo, hi, lab in [
        (0, 15, "< 15"), (15, 25, "15–25"), (25, 35, "25–35"), (35, 45, "35–45"),
        (45, 60, "45–60"), (60, 80, "60–80"), (80, 1e9, "≥ 80"),
    ]:
        if lo <= p < hi:
            return lab
    return "≥ 80"


def detect_category(title: str) -> str:
    low = str(title).lower()
    cat = "Khác"
    for lab, pat in reversed(CATEGORY):
        if re.search(pat, low):
            cat = lab
    return cat


def enrich_semantic_text(title: str, extra_visual_keywords: str = "") -> str:
    combined = f"{title} {extra_visual_keywords}".strip()
    t = re.sub(r"[^a-z0-9\s-]", " ", combined.lower())
    toks = t.split()
    b = brand_of(title).lower()
    if toks and toks[0] == b:
        toks = toks[1:]
    base = " ".join(toks)
    extras = [tag for tag, pat in SYNONYM_GROUPS if re.search(pat, base)]
    return (base + " " + " ".join(extras)).strip()


def norm01_scalar(val: float, q02: float, q98: float) -> float:
    return float(np.clip((val - q02) / max(1e-9, q98 - q02), 0.0, 1.0))


def parse_price_range_from_notes(price_usd: float, notes: str | None) -> tuple[float | None, float | None]:
    if not notes:
        return None, None
    m = re.search(r"\$?\s*(\d+(?:\.\d+)?)\s*[-–—~]\s*\$?\s*(\d+(?:\.\d+)?)", str(notes))
    if m:
        p1, p2 = float(m.group(1)), float(m.group(2))
        lo, hi = min(p1, p2), max(p1, p2)
        if 1.0 <= lo < hi <= 1500.0:
            return round(lo, 2), round(hi, 2)
    return None, None


def load_engine_js_payload() -> dict[str, Any]:
    raw = (PROTO_DIR / "engine_data.js").read_text(encoding="utf-8").strip()
    if raw.startswith("window.ENGINE_DATA ="):
        raw = raw[len("window.ENGINE_DATA ="):].strip()
    if raw.endswith(";"):
        raw = raw[:-1].strip()
    return json.loads(raw)


def load_extracted_rules() -> list[dict[str, Any]]:
    with (PROTO_DIR / "extracted_rules.csv").open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_lessons_memory() -> dict[str, Any]:
    if LESSONS_PATH.exists():
        try:
            return json.loads(LESSONS_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"global_lessons": [], "by_category": {}}


class LiveProductInferEngine:
    """Full-fidelity V3 2-Stage Cascade + Post-Mortem RAG + Price Sweep + 360° Dossier Builder."""

    def __init__(self) -> None:
        self.bundle: dict[str, Any] = {}
        self.context_rag: dict[str, Any] = {}
        self.engine_js: dict[str, Any] = {}
        self.extracted_rules: list[dict[str, Any]] = []
        self.iso_calibrator: list[IsotonicRegression] | None = None
        self.calibrator_meta: dict[str, Any] = {}
        self._load_or_fit()

    def _load_or_fit(self) -> None:
        t0 = time.time()
        self.engine_js = load_engine_js_payload()
        self.extracted_rules = load_extracted_rules()

        src_main = Path(sorted(glob.glob(str(ROOT / "data" / "raw" / "KBT_Bao_cao_*.xlsx")))[-1])
        sig = f"{src_main.name}:{int(src_main.stat().st_mtime)}:{int((PROTO_DIR / 'engine_data.js').stat().st_mtime)}"

        loaded_bundle = False
        if CACHE_PATH.exists():
            try:
                cached = pickle.loads(CACHE_PATH.read_bytes())
                if cached.get("signature") == sig:
                    self.bundle = cached
                    loaded_bundle = True
            except Exception:
                pass

        if not loaded_bundle:
            print("[LiveInferEngine] Fitting V2/V3 Live Inference model bundle on 983 canonical designs...")
            self.bundle = self._fit_bundle(src_main, sig)
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            CACHE_PATH.write_bytes(pickle.dumps(self.bundle))

        # Load or build lightweight V3 Context RAG (Return Post-Mortem + Category/Color/Size Benchmarks)
        loaded_rag = False
        if CONTEXT_CACHE_PATH.exists():
            try:
                rag_c = pickle.loads(CONTEXT_CACHE_PATH.read_bytes())
                if rag_c.get("signature") == sig:
                    self.context_rag = rag_c
                    loaded_rag = True
            except Exception:
                pass

        if not loaded_rag:
            self.context_rag = self._build_context_rag(src_main, sig)
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            CONTEXT_CACHE_PATH.write_bytes(pickle.dumps(self.context_rag))

        # Fit 5-fold Cross-Fitted Train-OOF Isotonic Regression Calibrator (StreetStyle, 0% Test leakage!)
        if os.environ.get("KBT_USE_OOF_ISOTONIC", "1") != "0":
            self.iso_calibrator, self.calibrator_meta = self._fit_isotonic_calibrator()
        else:
            self.iso_calibrator, self.calibrator_meta = None, {"mode": "sigmoid_rollback_flag"}

        print(
            f"[LiveInferEngine] Ready in {time.time() - t0:.2f}s "
            f"(983 designs + Post-Mortem RAG + Price Sweep + TrendPulse + Calibrator={self.calibrator_meta.get('mode')})."
        )

    def _fit_isotonic_calibrator(self) -> tuple[list[IsotonicRegression], dict[str, Any]]:
        """Fit 5-fold Cross-Fitted Isotonic Regression strictly on Train OOF rows (`not is_test`, 0% Test leakage).

        Fail-fast: raises ValueError on schema mismatch instead of silently swallowing exceptions.
        """
        cs = self.engine_js.get("coldstart")
        if not isinstance(cs, list) or len(cs) < 100:
            raise ValueError(f"Expected engine_js['coldstart'] to be a list of >=100 rows, got {type(cs).__name__}")

        train_rows = [r for r in cs if not bool(r.get("is_test"))]
        test_ids = {str(r.get("id")) for r in cs if bool(r.get("is_test"))}
        train_ids = {str(r.get("id")) for r in train_rows}
        if train_ids & test_ids:
            raise ValueError(f"Data leakage detected: {len(train_ids & test_ids)} overlapping IDs between train and test!")
        if len(train_rows) < 500:
            raise ValueError(f"Insufficient Train OOF rows for Isotonic calibration: {len(train_rows)}")

        xs_list, ys_list = [], []
        for r in train_rows:
            sc = r.get("lgb_score")
            y_val = r.get("y_net_winner")
            if sc is None or y_val is None:
                raise ValueError(f"Missing lgb_score/y_net_winner in coldstart Train row id={r.get('id')}")
            xs_list.append(float(sc))
            ys_list.append(float(int(y_val)))

        xs = np.array(xs_list, dtype=float)
        ys = np.array(ys_list, dtype=float)
        if len(set(ys.tolist())) < 2:
            raise ValueError("Train OOF labels have < 2 classes for Isotonic calibration.")

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        models: list[IsotonicRegression] = []
        oof_preds = np.zeros(len(xs), dtype=float)
        for tr_i, va_i in skf.split(xs, ys.astype(int)):
            iso = IsotonicRegression(y_min=0.02, y_max=0.92, out_of_bounds="clip")
            iso.fit(xs[tr_i], ys[tr_i])
            oof_preds[va_i] = iso.predict(xs[va_i])
            models.append(iso)

        sig_preds = 1.0 / (1.0 + np.exp(-0.075 * (xs - 62.0)))
        brier_iso = float(np.mean((oof_preds - ys) ** 2))
        brier_sig = float(np.mean((sig_preds - ys) ** 2))
        meta = {
            "mode": "5fold_train_oof_isotonic",
            "n_train_oof": len(xs),
            "n_test_excluded": len(test_ids),
            "brier_oof_iso": round(brier_iso, 5),
            "brier_sigmoid": round(brier_sig, 5),
            "brier_improved": brier_iso < brier_sig,
        }
        return models, meta

    def calibrate_net_winner_prob(self, v2_score_100: float, raw_cb_prob: float, raw_rf_prob: float) -> float:
        """Return calibrated P(Net Winner) in % using 5-fold Train-OOF Isotonic Ensemble."""
        base_blend = 0.50 * raw_cb_prob + 0.50 * raw_rf_prob
        if self.iso_calibrator:
            iso_p = float(np.mean([m.predict([float(v2_score_100)])[0] for m in self.iso_calibrator]))
            cal_p = 0.78 * iso_p + 0.22 * float(np.clip(base_blend, 0.02, 0.90))
        else:
            cal_p = 1.0 / (1.0 + np.exp(-0.075 * (float(v2_score_100) - 62.0)))
            cal_p = 0.65 * cal_p + 0.35 * float(np.clip(base_blend, 0.02, 0.90))
        return round(float(np.clip(cal_p, 0.02, 0.92)) * 100.0, 1)

    def _build_context_rag(self, src_main: Path, signature: str) -> dict[str, Any]:
        """Index return post-mortems from Sheet 5c, Sổ đối chiếu, Sheet 6/6b/6c, and Category Benchmarks."""
        xl = pd.read_excel(src_main, sheet_name=["5c. Theo mã + tick", "Sổ đối chiếu", "6. Theo size", "6b. Mã x size hoàn cao", "6c. Theo màu"])
        raw_m = xl["5c. Theo mã + tick"].copy()
        for c in ["don", "hoan", "huy", "gia_ban_tb", "don_du_han", "hoan_du_han"] + REASON_COLS:
            if c in raw_m.columns:
                raw_m[c] = pd.to_numeric(raw_m[c], errors="coerce").fillna(0)
            else:
                raw_m[c] = 0.0
        raw_m = raw_m[(raw_m.gia_ban_tb > 0) & raw_m.ten.notna()].drop_duplicates("ma_shein").reset_index(drop=True)
        raw_m["id"] = raw_m["ma_shein"].astype(str).str.replace(r"\.0$", "", regex=True)
        raw_m["norm_name"] = raw_m["ten"].astype(str).str.strip().str.lower().str.replace(r"\s+", " ", regex=True)

        # Map every SKU id -> canonical design representative id
        raw_sorted = raw_m.sort_values("don", ascending=False)
        rep_id_by_norm = raw_sorted.groupby("norm_name")["id"].first().to_dict()
        sku_to_rep: dict[str, str] = {str(r["id"]): rep_id_by_norm[r["norm_name"]] for _, r in raw_m.iterrows()}

        # 1. Aggregate 12 return reason counts per canonical design id
        reasons_by_rep: dict[str, dict[str, int]] = {}
        for norm_n, grp in raw_sorted.groupby("norm_name"):
            rep_id = rep_id_by_norm[norm_n]
            rc = {c: int(grp[c].sum()) for c in REASON_COLS if int(grp[c].sum()) > 0}
            if rc:
                reasons_by_rep[rep_id] = dict(sorted(rc.items(), key=lambda kv: -kv[1]))

        # 2. Index verbatim customer return/cancel records from `Sổ đối chiếu`
        so = xl["Sổ đối chiếu"].copy()
        so["sku_id"] = so["ma_shein"].astype(str).str.replace(r"\.0$", "", regex=True)
        verbatim_by_rep: dict[str, list[dict[str, Any]]] = {}
        for _, r in so.iterrows():
            rep_id = sku_to_rep.get(str(r["sku_id"]), str(r["sku_id"]))
            ly_do = str(r.get("ly_do_khach") or "").strip()
            nhom = str(r.get("nhom_ly_do") or "").strip()
            loai = str(r.get("loai") or "").strip()
            sz = str(r.get("size_mua") or "").strip()
            mau = str(r.get("mau") or "").strip()
            if not ly_do or ly_do.lower() == "nan":
                continue
            verbatim_by_rep.setdefault(rep_id, []).append({
                "type": loai,
                "reason_group": nhom if nhom.lower() != "nan" else "",
                "size": sz if sz.lower() != "nan" else "",
                "color": mau if mau.lower() != "nan" else "",
                "customer_quote": ly_do[:140],
            })

        # 3. High-return SKU x Size hotspots from `6b. Mã x size hoàn cao`
        s6b = xl["6b. Mã x size hoàn cao"].copy()
        size_hotspots_by_rep: dict[str, list[str]] = {}
        for _, r in s6b.iterrows():
            sid = str(r["ma_shein"]).replace(".0", "")
            rep_id = sku_to_rep.get(sid, sid)
            size_hotspots_by_rep.setdefault(rep_id, []).append(
                f"Size {r['size']}: hoàn {int(r['hoan'])}/{int(r['don'])} đơn ({float(r['hoan_%']):.0f}%)"
            )

        # 4. Global Size & Color benchmarks from `6. Theo size` & `6c. Theo màu`
        size_bench = []
        for _, r in xl["6. Theo size"].iterrows():
            g_note = str(r.get("goi_y") or "").strip()
            size_bench.append({
                "size": str(r["size"]),
                "orders": int(r["don"]),
                "return_pct": round(float(r["hoan_%"]), 1),
                "too_small": int(r.get("Size nhỏ", 0) or 0),
                "too_large": int(r.get("Size to", 0) or 0),
                "guide": g_note if g_note.lower() != "nan" else None,
            })

        color_bench: dict[str, dict[str, Any]] = {}
        for _, r in xl["6c. Theo màu"].iterrows():
            cname = re.sub(r"\s+\d+$", "", str(r["mau"]).strip().lower())
            if cname not in color_bench or int(r["don"]) > color_bench[cname]["orders"]:
                color_bench[cname] = {
                    "color_label": str(r["mau"]),
                    "orders": int(r["don"]),
                    "return_pct": round(float(r["hoan_%"]), 1),
                }

        # 5. Category Benchmarks from the 983 canonical designs in self.bundle["hist_records"]
        hdf = pd.DataFrame(self.bundle["hist_records"])
        hdf["price_band"] = hdf["price_usd"].map(price_band)
        cat_benchmarks: dict[str, dict[str, Any]] = {}
        for cat, grp in hdf.groupby("category"):
            band_stats = []
            for pb, g_pb in grp.groupby("price_band"):
                if len(g_pb) >= 4:
                    band_stats.append({
                        "price_band": pb,
                        "n_designs": int(len(g_pb)),
                        "net_winner_pct": round(float(g_pb["y_net_winner"].mean() * 100.0), 1),
                        "avg_net_orders": round(float(g_pb["don_rong"].mean()), 2),
                        "avg_ret_eb_pct": round(float(g_pb["ret_eb_pct"].mean()), 1),
                    })
            band_stats.sort(key=lambda x: (-x["net_winner_pct"], -x["avg_net_orders"]))
            cat_benchmarks[str(cat)] = {
                "category": str(cat),
                "n_historical_designs": int(len(grp)),
                "category_net_winner_rate_pct": round(float(grp["y_net_winner"].mean() * 100.0), 1),
                "category_avg_net_orders": round(float(grp["don_rong"].mean()), 2),
                "category_avg_return_eb_pct": round(float(grp["ret_eb_pct"].mean()), 1),
                "price_p25_usd": round(float(grp["price_usd"].quantile(0.25)), 1),
                "price_median_usd": round(float(grp["price_usd"].median()), 1),
                "price_p75_usd": round(float(grp["price_usd"].quantile(0.75)), 1),
                "best_historical_price_band": band_stats[0] if band_stats else None,
            }

        return {
            "signature": signature,
            "reasons_by_rep": reasons_by_rep,
            "verbatim_by_rep": verbatim_by_rep,
            "size_hotspots_by_rep": size_hotspots_by_rep,
            "size_bench": size_bench,
            "color_bench": color_bench,
            "cat_benchmarks": cat_benchmarks,
        }

    def _fit_bundle(self, src_main: Path, signature: str) -> dict[str, Any]:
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

        raw_sorted = raw_m.sort_values("don", ascending=False)
        m = raw_sorted.groupby("norm_name", as_index=False).agg(
            id=("id", "first"),
            ten=("ten", "first"),
            sku_count=("id", "count"),
            don=("don", "sum"),
            hoan=("hoan", "sum"),
            huy=("huy", "sum"),
            don_du_han=("don_du_han", "sum"),
            hoan_du_han=("hoan_du_han", "sum"),
            rev=("rev", "sum"),
            size_ret=("size_ret", "sum"),
            qual_ret=("qual_ret", "sum"),
        ).reset_index(drop=True)
        from shein_feature_enrichment import resolve_shein_reference_prices

        kbt_fb_prices = (m["rev"] / np.maximum(1.0, m["don"])).tolist()
        m["gia_ban_tb"], _n_sh_p = resolve_shein_reference_prices(m["id"].tolist(), kbt_fb_prices)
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
        m["y_net_winner"] = ((m["don"] >= 3) & (m["don_rong"] >= 2) & (m["ret_eb_all"] < 0.28)).astype(int)
        m["y_return_trap"] = ((m["don"] >= 3) & (m["y_net_winner"] == 0)).astype(int)
        m["class_3way"] = np.where(
            m["y_net_winner"] == 1, "Net Winner (Bán tốt · Hoàn ổn)",
            np.where(m["y_return_trap"] == 1, "Bẫy hoàn cao (Đơn ≥3 · Hoàn cao)", "Không nên bán (1–2 đơn)"),
        )

        rng = np.random.default_rng(2026)
        N = len(m)
        N_TEST = 50
        PINNED_TEST_IDS = {"522987402"}
        strata = np.where(m["y_net_winner"] == 1, 2, np.where(m["y_return_trap"] == 1, 1, 0))
        pinned_idx = np.where(m["id"].astype(str).isin(PINNED_TEST_IDS))[0]
        test_parts = [pinned_idx] if len(pinned_idx) else []
        rem = N_TEST
        for sv in [2, 1, 0]:
            idx_s = np.where(strata == sv)[0]
            ks = rem if sv == 0 else int(round(N_TEST * len(idx_s) / N))
            rem -= ks
            pinned_in_s = np.intersect1d(idx_s, pinned_idx)
            need_s = max(0, ks - len(pinned_in_s))
            avail_s = np.setdiff1d(idx_s, pinned_idx)
            if need_s > 0:
                test_parts.append(rng.choice(avail_s, size=need_s, replace=False))
        test_idx = np.sort(np.unique(np.concatenate(test_parts)))
        is_test = np.zeros(N, dtype=bool)
        is_test[test_idx] = True
        train_idx = np.where(~is_test)[0]
        tr = m.iloc[train_idx]

        global_net_per_ma = float(m["don_rong"].mean())
        global_nw_rate = float(m["y_net_winner"].mean())
        tr_nw_rate = float(tr["y_net_winner"].mean())

        veto_specs: list[tuple[str, str, Any]] = []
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

        def eval_vf_matrix(df_in: pd.DataFrame) -> np.ndarray:
            cols = []
            for _, kind, arg in veto_specs:
                if kind == "khoang_gia":
                    cols.append((df_in["khoang_gia"] == arg).to_numpy(dtype=bool))
                elif kind == "mid_price":
                    cols.append(((df_in["gia_ban_tb"] >= 25.0) & (df_in["gia_ban_tb"] < 45.0)).to_numpy(dtype=bool))
                elif kind == "danh_muc":
                    cols.append((df_in["danh_muc"] == arg).to_numpy(dtype=bool))
                elif kind == "thuong_hieu":
                    cols.append((df_in["thuong_hieu"] == arg).to_numpy(dtype=bool))
                elif kind == "flag":
                    cols.append((df_in[arg] > 0).to_numpy(dtype=bool))
                elif kind == "plus_size":
                    cols.append((df_in["plus_size"] > 0).to_numpy(dtype=bool))
            return np.column_stack(cols)

        vf_all = eval_vf_matrix(m)
        vf_tr = vf_all[train_idx]
        vf_names = [s[0] for s in veto_specs]
        y_nw_tr = tr["y_net_winner"].values

        veto_rule_defs: list[tuple[str, tuple[int, ...], int, int]] = []
        for j, fn in enumerate(vf_names):
            mk = vf_tr[:, j]
            n_c = int(mk.sum())
            if n_c >= 19 and int(y_nw_tr[mk].sum()) == 0:
                veto_rule_defs.append((fn, (j,), n_c, 0))

        freq_v = [j for j in range(len(vf_names)) if vf_tr[:, j].sum() >= 19]
        rf_pair_indices: list[tuple[int, int]] = []
        for a_i in range(len(freq_v)):
            j1 = freq_v[a_i]
            for b_i in range(a_i + 1, len(freq_v)):
                j2 = freq_v[b_i]
                n1, n2 = vf_names[j1], vf_names[j2]
                mk_tr = vf_tr[:, j1] & vf_tr[:, j2]
                n_c = int(mk_tr.sum())
                if n_c >= 10:
                    nw_c = int(y_nw_tr[mk_tr].sum())
                    eb_r = (nw_c + 8.0 * tr_nw_rate) / (n_c + 8.0)
                    if eb_r / tr_nw_rate >= 1.25 or eb_r / tr_nw_rate <= 0.78:
                        rf_pair_indices.append((j1, j2))
                if (n1.startswith("Danh mục") and n2.startswith("Danh mục")) or (n1.startswith("Giá") and n2.startswith("Giá")) or (n1.startswith("Brand") and n2.startswith("Brand")):
                    continue
                if n_c >= 19:
                    nw_c = int(y_nw_tr[mk_tr].sum())
                    if nw_c == 0 or (n_c >= 45 and nw_c <= 1):
                        veto_rule_defs.append((f"{n1} + {n2}", (j1, j2), n_c, nw_c))

        veto_rule_defs.sort(key=lambda x: (x[3] / x[2], -x[2]))
        veto_mask_all = np.zeros(N, dtype=bool)
        for _, idxs, _, _ in veto_rule_defs:
            mk = vf_all[:, idxs[0]] if len(idxs) == 1 else (vf_all[:, idxs[0]] & vf_all[:, idxs[1]])
            veto_mask_all |= mk

        tf_word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=1400, stop_words="english", sublinear_tf=True)
        tf_char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=1800, sublinear_tf=True)
        Xw_all = tf_word.fit_transform(m["clean_text"])
        Xc_all = tf_char.fit_transform(m["clean_text"])
        X_text_all = sp_hstack([Xw_all, Xc_all]).tocsr()
        svd = TruncatedSVD(n_components=24, random_state=42)
        X_svd_all = svd.fit_transform(X_text_all)

        y_all_prof_log = np.log1p(m["don_rong"].values * np.where(m["ret_eb_all"].values < 0.30, 1.0, 0.25))
        y_all_ret_eb = m["ret_eb_all"].values

        S_text = (Xw_all @ Xw_all.T).toarray() * 0.65 + (Xc_all @ Xc_all.T).toarray() * 0.35
        lp = m["log_price"].values
        price_sim = np.exp(-0.35 * np.abs(lp[:, None] - lp[None, :]))
        dm_arr = m["danh_muc"].to_numpy(dtype=object)
        same_dm = (dm_arr[:, None] == dm_arr[None, :]).astype(float)
        S_comb = S_text * (0.70 + 0.20 * price_sim + 0.10 * same_dm)
        np.fill_diagonal(S_comb, -1.0)

        K_NN = 15
        knn_net_logdon, knn_nw_prob, knn_ret_eb, knn_sim = np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N)
        for i in range(N):
            sims = S_comb[i]
            tk = np.argpartition(-sims, K_NN)[:K_NN]
            tk = tk[np.argsort(-sims[tk])]
            w = np.maximum(sims[tk], 0.0)
            ws = float(w.sum())
            if ws > 1e-9:
                knn_net_logdon[i] = float((w * y_all_prof_log[tk]).sum() / ws)
                knn_nw_prob[i] = float((w * m["y_net_winner"].values[tk]).sum() / ws)
                knn_ret_eb[i] = float(((w * m["hoan_du_han"].values[tk]).sum() + 4.0 * glob_ret) / ((w * m["don_du_han"].values[tk]).sum() + 4.0))
                knn_sim[i] = float(w[0])
            else:
                knn_net_logdon[i], knn_nw_prob[i], knn_ret_eb[i] = float(y_all_prof_log.mean()), global_nw_rate, glob_ret

        cat_med_p = m.groupby("danh_muc")["gia_ban_tb"].median().to_dict()
        cat_mean_p = m.groupby("danh_muc")["log_price"].mean().to_dict()
        cat_std_p = m.groupby("danh_muc")["log_price"].std().fillna(0.4).replace(0, 0.4).to_dict()
        glob_med_p = float(m["gia_ban_tb"].median())
        glob_mean_lp = float(m["log_price"].mean())

        price_rel_cat = np.array([p / max(1.0, cat_med_p.get(dm, glob_med_p)) for p, dm in zip(m["gia_ban_tb"], m["danh_muc"])])
        price_z_cat = np.array([(lp_i - cat_mean_p.get(dm, glob_mean_lp)) / max(0.15, cat_std_p.get(dm, 0.4)) for lp_i, dm in zip(m["log_price"], m["danh_muc"])])

        rg_net = Ridge(alpha=6.0, random_state=42).fit(X_text_all, y_all_prof_log)
        rg_ret = Ridge(alpha=10.0, random_state=42).fit(X_text_all, y_all_ret_eb)
        bmap_full = {th: float((g["don_rong"].sum() + 8.0 * global_net_per_ma) / (len(g) + 8.0)) for th, g in m.groupby("thuong_hieu")}
        dkmap_full = {dk: float((g["y_net_winner"].sum() + 8.0 * global_nw_rate) / (len(g) + 8.0)) for dk, g in m.groupby("dm_x_kg")}

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        ridge_net_oof, ridge_ret_oof = np.zeros(N), np.zeros(N)
        brand_oof_net = np.full(N, global_net_per_ma, dtype=float)
        dmkg_oof_nw = np.full(N, global_nw_rate, dtype=float)

        for f_tr, f_va in skf.split(np.arange(N), m["y_net_winner"].values):
            ridge_net_oof[f_va] = Ridge(alpha=6.0, random_state=42).fit(X_text_all[f_tr], y_all_prof_log[f_tr]).predict(X_text_all[f_va])
            ridge_ret_oof[f_va] = Ridge(alpha=10.0, random_state=42).fit(X_text_all[f_tr], y_all_ret_eb[f_tr]).predict(X_text_all[f_va])
            sub_f = m.iloc[f_tr]
            bm_f = float(sub_f["don_rong"].mean())
            bmap_f = {th: float((g["don_rong"].sum() + 8.0 * bm_f) / (len(g) + 8.0)) for th, g in sub_f.groupby("thuong_hieu")}
            brand_oof_net[f_va] = [bmap_f.get(th, bm_f) for th in m.iloc[f_va]["thuong_hieu"]]
            nm_f = float(sub_f["y_net_winner"].mean())
            dkmap_f = {dk: float((g["y_net_winner"].sum() + 8.0 * nm_f) / (len(g) + 8.0)) for dk, g in sub_f.groupby("dm_x_kg")}
            dmkg_oof_nw[f_va] = [dkmap_f.get(dk, nm_f) for dk in m.iloc[f_va]["dm_x_kg"]]

        X_tab = pd.DataFrame({
            "danh_muc": m["danh_muc"].astype(str), "khoang_gia": m["khoang_gia"].astype(str),
            "thuong_hieu": m["thuong_hieu"].astype(str), "mau_trong_ten": m["mau_trong_ten"].astype(str),
            "dm_x_kg": m["dm_x_kg"].astype(str), "dm_x_mat": m["dm_x_mat"].astype(str),
            "dm_x_dip": m["dm_x_dip"].astype(str), "clean_text": m["clean_text"].astype(str),
            "gia_ban_tb": m["gia_ban_tb"].values, "log_price": m["log_price"].values,
            "price_rel_cat": price_rel_cat, "price_z_cat": price_z_cat,
            "so_tu_ten": m["so_tu_ten"].values, "plus_size": m["plus_size"].values,
            "so_mon": m["so_mon"].values, "n_flags": m["n_flags"].values,
            "veto_flag": veto_mask_all.astype(float), "brand_eb_net": brand_oof_net,
            "dmkg_eb_nw": dmkg_oof_nw, "ridge_net_text": ridge_net_oof,
            "ridge_ret_text": ridge_ret_oof, "knn_net_logdon": knn_net_logdon,
            "knn_nw_prob": knn_nw_prob, "knn_ret_eb": knn_ret_eb, "knn_sim": knn_sim,
        })
        for c in flag_cols:
            X_tab[c] = m[c].values
        for j in range(X_svd_all.shape[1]):
            X_tab[f"svd_{j}"] = X_svd_all[:, j]

        # v3.1: Pre-Sale SHEIN Catalog Metadata (5 cols) + Visual ML (14 cols, Missingness-Safe NaN)
        from shein_feature_enrichment import SHEIN_PRESALE_COLS, build_shein_presale_feature_frame, load_unified_shein_catalog
        from visual_feature_extractor import (
            ALL_VISUAL_FEATURE_COLS,
            build_visual_feature_table,
            compute_train_only_visual_similarity,
            should_enable_visual_ml,
        )

        shein_cat_map = load_unified_shein_catalog()
        shein_df = build_shein_presale_feature_frame(m["id"].astype(str).tolist(), m["gia_ban_tb"].to_numpy(dtype=float), catalog_map=shein_cat_map)
        for sc in SHEIN_PRESALE_COLS:
            X_tab[sc] = shein_df[sc].to_numpy(dtype=float)

        vis_df, vis_embs = build_visual_feature_table(m["id"].astype(str).tolist(), use_clip=False, persist_cache=False)
        n_img_all = int(vis_df["has_image"].to_numpy(dtype=int).sum())
        visual_enabled = should_enable_visual_ml(n_img_all)
        if visual_enabled:
            sim_df = compute_train_only_visual_similarity(
                ma_shein_series=m["id"].astype(str).tolist(),
                embeddings=vis_embs,
                train_mask=np.ones(len(m), dtype=bool),
                y_train_binary=m["y_net_winner"].to_numpy(dtype=float),
            )
            for vc in ALL_VISUAL_FEATURE_COLS:
                if vc in sim_df.columns:
                    X_tab[vc] = sim_df[vc].to_numpy(dtype=float)
                elif vc in vis_df.columns:
                    X_tab[vc] = vis_df[vc].to_numpy(dtype=float)

        rf_cols = [vf_all.astype(float)] + [(vf_all[:, j1] & vf_all[:, j2])[:, None].astype(float) for j1, j2 in rf_pair_indices]
        X_rf_mat = np.hstack(rf_cols)

        oof_cb_cls, oof_cb_reg, oof_cb_ret, oof_rf_cls = np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N)
        for fold_i, (f_tr, f_va) in enumerate(skf.split(np.arange(N), m["y_net_winner"].values)):
            nv_tr = f_tr[~veto_mask_all[f_tr]]
            y_reg_f = np.log1p(m.iloc[nv_tr]["don_rong"].values * np.where(m.iloc[nv_tr]["ret_eb_all"].values < 0.30, 1.0, 0.20))
            oof_cb_cls[f_va] = CatBoostClassifier(
                iterations=260, learning_rate=0.038, depth=5, l2_leaf_reg=8.0,
                auto_class_weights="SqrtBalanced", cat_features=CB_CAT_COLS, text_features=CB_TEXT_COLS,
                random_seed=42 + fold_i, verbose=0,
            ).fit(X_tab.iloc[nv_tr], m.iloc[nv_tr]["y_net_winner"].values).predict_proba(X_tab.iloc[f_va])[:, 1]
            oof_cb_reg[f_va] = CatBoostRegressor(
                iterations=260, learning_rate=0.038, depth=5, l2_leaf_reg=8.0,
                cat_features=CB_CAT_COLS, text_features=CB_TEXT_COLS, random_seed=142 + fold_i, verbose=0,
            ).fit(X_tab.iloc[nv_tr], y_reg_f).predict(X_tab.iloc[f_va])
            oof_cb_ret[f_va] = np.clip(CatBoostRegressor(
                iterations=200, learning_rate=0.038, depth=4, l2_leaf_reg=10.0,
                cat_features=CB_CAT_COLS, text_features=CB_TEXT_COLS, random_seed=242 + fold_i, verbose=0,
            ).fit(X_tab.iloc[f_tr], y_all_ret_eb[f_tr]).predict(X_tab.iloc[f_va]), 0.05, 0.70)
            oof_rf_cls[f_va] = LogisticRegression(C=0.12, class_weight="balanced", max_iter=500, random_state=42 + fold_i).fit(
                X_rf_mat[f_tr], m.iloc[f_tr]["y_net_winner"].values
            ).predict_proba(X_rf_mat[f_va])[:, 1]

        non_veto = ~veto_mask_all
        y_reg_nv = np.log1p(m.loc[non_veto, "don_rong"].values * np.where(m.loc[non_veto, "ret_eb_all"].values < 0.30, 1.0, 0.20))
        cb_cls = CatBoostClassifier(
            iterations=320, learning_rate=0.035, depth=5, l2_leaf_reg=8.0,
            auto_class_weights="SqrtBalanced", cat_features=CB_CAT_COLS, text_features=CB_TEXT_COLS, random_seed=42, verbose=0,
        ).fit(X_tab.loc[non_veto], m.loc[non_veto, "y_net_winner"].values)
        cb_reg = CatBoostRegressor(
            iterations=320, learning_rate=0.035, depth=5, l2_leaf_reg=8.0,
            cat_features=CB_CAT_COLS, text_features=CB_TEXT_COLS, random_seed=142, verbose=0,
        ).fit(X_tab.loc[non_veto], y_reg_nv)
        cb_ret = CatBoostRegressor(
            iterations=240, learning_rate=0.035, depth=4, l2_leaf_reg=10.0,
            cat_features=CB_CAT_COLS, text_features=CB_TEXT_COLS, random_seed=242, verbose=0,
        ).fit(X_tab, y_all_ret_eb)
        rf_cls = LogisticRegression(C=0.12, class_weight="balanced", max_iter=500, random_state=42).fit(X_rf_mat, m["y_net_winner"].values)

        glob_size_share = float(m["size_ret"].sum() / max(1.0, m["size_ret"].sum() + m["qual_ret"].sum()))
        has_reason = ((m["size_ret"] + m["qual_ret"]) > 0).to_numpy(dtype=bool)
        y_size_share = (m.loc[has_reason, "size_ret"] + 1.5 * glob_size_share) / (m.loc[has_reason, "size_ret"] + m.loc[has_reason, "qual_ret"] + 1.5)
        rg_size = Ridge(alpha=12.0, random_state=42).fit(X_text_all[has_reason], y_size_share.values)

        q_cb_cls = (float(np.quantile(oof_cb_cls, 0.02)), float(np.quantile(oof_cb_cls, 0.98)))
        q_cb_reg = (float(np.quantile(oof_cb_reg, 0.02)), float(np.quantile(oof_cb_reg, 0.98)))
        q_rf_cls = (float(np.quantile(oof_rf_cls, 0.02)), float(np.quantile(oof_rf_cls, 0.98)))

        head_a_all = (
            0.35 * np.clip((oof_cb_cls - q_cb_cls[0]) / max(1e-9, q_cb_cls[1] - q_cb_cls[0]), 0.0, 1.0)
            + 0.25 * np.clip((oof_cb_reg - q_cb_reg[0]) / max(1e-9, q_cb_reg[1] - q_cb_reg[0]), 0.0, 1.0)
            + 0.40 * np.clip((oof_rf_cls - q_rf_cls[0]) / max(1e-9, q_rf_cls[1] - q_rf_cls[0]), 0.0, 1.0)
        )
        ret_est_all = 0.70 * oof_cb_ret + 0.30 * np.clip(ridge_ret_oof, 0.05, 0.70)
        cascade_raw_all = head_a_all * np.clip(1.0 - 0.75 * ret_est_all, 0.30, 1.0) * np.where(veto_mask_all, 0.18, 1.0)
        q_cascade = (float(np.quantile(cascade_raw_all, 0.02)), float(np.quantile(cascade_raw_all, 0.98)))

        hist_records = []
        for idx_i, r in m.iterrows():
            s_norm, s_toks = strip_brand_tokens(r["ten"])
            hist_records.append({
                "id": str(r["id"]), "name": str(r["ten"]), "norm_name": str(r["norm_name"]),
                "stripped_norm": s_norm, "stripped_toks": s_toks,
                "category": str(r["danh_muc"]), "brand": str(r["thuong_hieu"]),
                "price_usd": round(float(r["gia_ban_tb"]), 2), "don": int(r["don"]),
                "don_rong": int(r["don_rong"]), "don_du_han": float(r["don_du_han"]),
                "hoan_du_han": float(r["hoan_du_han"]), "ret_eb_pct": round(float(r["ret_eb_all"] * 100.0), 1),
                "y_net_winner": int(r["y_net_winner"]), "actual_class": str(r["class_3way"]),
                "log_price": float(r["log_price"]), "y_prof_log": float(y_all_prof_log[idx_i]),
            })

        return {
            "signature": signature, "flag_cols": flag_cols, "veto_specs": veto_specs,
            "veto_rule_defs": veto_rule_defs, "rf_pair_indices": rf_pair_indices,
            "tf_word": tf_word, "tf_char": tf_char, "Xw_all": Xw_all, "Xc_all": Xc_all,
            "svd": svd, "rg_net": rg_net, "rg_ret": rg_ret, "rg_size": rg_size,
            "cb_cls": cb_cls, "cb_reg": cb_reg, "cb_ret": cb_ret, "rf_cls": rf_cls,
            "bmap_full": bmap_full, "dkmap_full": dkmap_full,
            "cat_med_p": cat_med_p, "cat_mean_p": cat_mean_p, "cat_std_p": cat_std_p,
            "glob_med_p": glob_med_p, "glob_mean_lp": glob_mean_lp, "glob_ret": glob_ret,
            "global_net_per_ma": global_net_per_ma, "global_nw_rate": global_nw_rate,
            "q_cb_cls": q_cb_cls, "q_cb_reg": q_cb_reg, "q_rf_cls": q_rf_cls, "q_cascade": q_cascade,
            "hist_raw_scores": np.sort(cascade_raw_all)[::-1], "hist_records": hist_records,
            "feature_columns": list(X_tab.columns),
            "visual_enabled": visual_enabled,
            "shein_catalog_map": shein_cat_map,
        }

    def _score_single_price(
        self,
        price_val: float,
        danh_muc: str,
        thuong_hieu: str,
        mau: str,
        plus_size: float,
        so_tu_ten: float,
        so_mon: float,
        clean_text: str,
        flags_dict: dict[str, float],
        X_svd_q: np.ndarray,
        s_text: np.ndarray,
        ridge_net_val: float,
        ridge_ret_val: float,
        shein_return_adj_pp: float = 0.0,
    ) -> dict[str, Any]:
        """Fast (~2ms) full Stage-1 Veto + Stage-2 CatBoost/RuleFit/KNN scorer at any candidate price."""
        b = self.bundle
        p = max(1.0, float(price_val))
        lp = float(np.log1p(p))
        kg = price_band(p)

        mat_cols = [c for c in b["flag_cols"] if c.startswith("Chất liệu::")]
        dip_cols = [c for c in b["flag_cols"] if c.startswith("Dịp sử dụng::")]
        main_mat = next((c.split("::")[1] for c in mat_cols if flags_dict.get(c, 0) > 0), "none")
        main_dip = next((c.split("::")[1] for c in dip_cols if flags_dict.get(c, 0) > 0), "none")
        dm_x_kg = f"{danh_muc} | {kg}"
        dm_x_mat = f"{danh_muc} | {main_mat}"
        dm_x_dip = f"{danh_muc} | {main_dip}"

        vf_vec = []
        for _, kind, arg in b["veto_specs"]:
            if kind == "khoang_gia":
                vf_vec.append(kg == arg)
            elif kind == "mid_price":
                vf_vec.append(25.0 <= p < 45.0)
            elif kind == "danh_muc":
                vf_vec.append(danh_muc == arg)
            elif kind == "thuong_hieu":
                vf_vec.append(thuong_hieu == arg)
            elif kind == "flag":
                vf_vec.append(flags_dict.get(arg, 0.0) > 0)
            elif kind == "plus_size":
                vf_vec.append(plus_size > 0)
        vf_arr = np.array(vf_vec, dtype=bool)

        vetoed = False
        veto_reasons_hit: list[str] = []
        for rname, idxs, n_c, nw_c in b["veto_rule_defs"]:
            hit = vf_arr[idxs[0]] if len(idxs) == 1 else (vf_arr[idxs[0]] and vf_arr[idxs[1]])
            if hit:
                vetoed = True
                veto_reasons_hit.append(f"Chặn: {rname} (Train {nw_c}/{n_c} Net Winner)")

        hist_recs = b["hist_records"]
        hist_lp = np.array([r["log_price"] for r in hist_recs])
        hist_dm = np.array([r["category"] for r in hist_recs], dtype=object)
        p_sim = np.exp(-0.35 * np.abs(lp - hist_lp))
        same_dm = (danh_muc == hist_dm).astype(float)
        sims = s_text * (0.70 + 0.20 * p_sim + 0.10 * same_dm)

        tk = np.argpartition(-sims, 15)[:15]
        tk = tk[np.argsort(-sims[tk])]
        w = np.maximum(sims[tk], 0.0)
        ws = float(w.sum())
        if ws > 1e-9:
            knn_net_logdon = float(sum(w[k] * hist_recs[tk[k]]["y_prof_log"] for k in range(15)) / ws)
            knn_nw_prob = float(sum(w[k] * hist_recs[tk[k]]["y_net_winner"] for k in range(15)) / ws)
            hdh_w = sum(w[k] * hist_recs[tk[k]]["hoan_du_han"] for k in range(15))
            ddh_w = sum(w[k] * hist_recs[tk[k]]["don_du_han"] for k in range(15))
            knn_ret_eb = float((hdh_w + 4.0 * b["glob_ret"]) / (ddh_w + 4.0))
            knn_sim_top = float(w[0])
        else:
            knn_net_logdon = float(np.mean([r["y_prof_log"] for r in hist_recs]))
            knn_nw_prob = float(b["global_nw_rate"])
            knn_ret_eb = float(b["glob_ret"])
            knn_sim_top = 0.0

        price_rel_cat = p / max(1.0, b["cat_med_p"].get(danh_muc, b["glob_med_p"]))
        price_z_cat = (lp - b["cat_mean_p"].get(danh_muc, b["glob_mean_lp"])) / max(0.15, b["cat_std_p"].get(danh_muc, 0.4))

        row_feat: dict[str, Any] = {
            "danh_muc": str(danh_muc), "khoang_gia": str(kg), "thuong_hieu": str(thuong_hieu),
            "mau_trong_ten": str(mau), "dm_x_kg": str(dm_x_kg), "dm_x_mat": str(dm_x_mat),
            "dm_x_dip": str(dm_x_dip), "clean_text": str(clean_text),
            "gia_ban_tb": p, "log_price": lp, "price_rel_cat": price_rel_cat,
            "price_z_cat": price_z_cat, "so_tu_ten": so_tu_ten, "plus_size": plus_size,
            "so_mon": so_mon, "n_flags": float(sum(flags_dict.values())),
            "veto_flag": 1.0 if vetoed else 0.0,
            "brand_eb_net": float(b["bmap_full"].get(thuong_hieu, b["global_net_per_ma"])),
            "dmkg_eb_nw": float(b["dkmap_full"].get(dm_x_kg, b["global_nw_rate"])),
            "ridge_net_text": ridge_net_val, "ridge_ret_text": ridge_ret_val,
            "knn_net_logdon": knn_net_logdon, "knn_nw_prob": knn_nw_prob,
            "knn_ret_eb": knn_ret_eb, "knn_sim": knn_sim_top,
        }
        for c in b["flag_cols"]:
            row_feat[c] = flags_dict.get(c, 0.0)
        for j in range(len(X_svd_q)):
            row_feat[f"svd_{j}"] = float(X_svd_q[j])

        # v3.1: Fill Pre-Sale SHEIN & Visual columns (strictly NaN when missing for CatBoost native handling)
        from shein_feature_enrichment import SHEIN_PRESALE_COLS, build_single_item_enrichment
        from visual_feature_extractor import ALL_VISUAL_FEATURE_COLS

        sh_enr = build_single_item_enrichment(
            product_code=None, price_usd=p, cost_usd=None, catalog_map=b.get("shein_catalog_map")
        )
        for sc in SHEIN_PRESALE_COLS:
            if sc in b["feature_columns"]:
                row_feat[sc] = sh_enr.get(sc, np.nan)
        for vc in ALL_VISUAL_FEATURE_COLS:
            if vc in b["feature_columns"] and vc not in row_feat:
                row_feat[vc] = 0.0 if vc == "has_image" else np.nan

        X_one = pd.DataFrame([row_feat])[b["feature_columns"]]
        X_rf_one = np.hstack([
            vf_arr.astype(float),
            np.array([float(vf_arr[j1] and vf_arr[j2]) for j1, j2 in b["rf_pair_indices"]], dtype=float),
        ])[None, :]

        p_cb_cls = float(b["cb_cls"].predict_proba(X_one)[0, 1])
        p_cb_reg = float(b["cb_reg"].predict(X_one)[0])
        p_cb_ret = float(np.clip(b["cb_ret"].predict(X_one)[0], 0.05, 0.70))
        p_rf_cls = float(b["rf_cls"].predict_proba(X_rf_one)[0, 1])

        head_a = (
            0.35 * norm01_scalar(p_cb_cls, *b["q_cb_cls"])
            + 0.25 * norm01_scalar(p_cb_reg, *b["q_cb_reg"])
            + 0.40 * norm01_scalar(p_rf_cls, *b["q_rf_cls"])
        )
        ret_est = float(np.clip(0.70 * p_cb_ret + 0.30 * float(np.clip(ridge_ret_val, 0.05, 0.70)) + shein_return_adj_pp / 100.0, 0.05, 0.75))
        raw_rank_score = float(head_a * np.clip(1.0 - 0.75 * ret_est, 0.30, 1.0) * (0.18 if vetoed else 1.0))
        v2_score_100 = round(norm01_scalar(raw_rank_score, *b["q_cascade"]) * 100.0, 1)

        return {
            "price_usd": round(p, 2),
            "price_band": kg,
            "vetoed": vetoed,
            "veto_reasons": veto_reasons_hit,
            "v2_score_100": v2_score_100,
            "raw_rank_score": raw_rank_score,
            "pred_ret_pct": round(ret_est * 100.0, 1),
            "p_cb_cls": p_cb_cls,
            "p_rf_cls": p_rf_cls,
            "knn_nw_prob": knn_nw_prob,
            "knn_sim_top": knn_sim_top,
            "price_rel_cat": price_rel_cat,
            "tk_indices": tk,
            "sims": sims,
        }

    def build_live_dossier(
        self,
        title: str,
        price_usd: float,
        category_override: str | None = None,
        brand_override: str | None = None,
        as_of: str = "2026-12-23",
        target_sell_date: str | None = None,
        image_data_url: str | None = None,
        product_code: str | None = None,
        user_notes: str | None = None,
        vlm_perception: dict[str, Any] | None = None,
        manual_attributes: list[str] | None = None,
        cost_usd: float | None = None,
        shein_rating: float | None = None,
        shein_reviews: int | None = None,
        enable_adaptive_search: bool = False,
    ) -> dict[str, Any]:
        """Build complete V3 360° Pre-Sale Evidence Dossier combining VLM Step-0 features + Post-Mortem RAG + Price Sweep."""
        b = self.bundle
        rag = self.context_rag
        title_clean = str(title or "").strip()
        price = max(0.5, float(price_usd))
        low = title_clean.lower()

        auto_cat = detect_category(title_clean)
        vlm_cat = (vlm_perception or {}).get("detected_category")
        valid_cats = {c[0] for c in CATEGORY} | {"Khác"}
        if category_override and category_override.strip() and category_override != "auto":
            danh_muc = category_override.strip()
        elif auto_cat != "Khác":
            danh_muc = auto_cat
        elif vlm_cat in valid_cats:
            danh_muc = vlm_cat
        else:
            danh_muc = auto_cat

        auto_brand = brand_of(title_clean)
        thuong_hieu = brand_override.strip().upper() if (brand_override and brand_override.strip()) else auto_brand

        title_color = next((c for c in COLORS if re.search(rf"\b{c}\b", low)), None)
        vlm_color = str((vlm_perception or {}).get("primary_color") or "").strip().lower()
        mau = title_color or (vlm_color if vlm_color in COLORS else "(không ghi)")
        color_source = "from_title" if title_color else ("from_vlm_image" if vlm_color in COLORS else "none")

        plus_size = 1.0 if (re.search(r"plus size|curvy|\bplus\b", low) or bool((vlm_perception or {}).get("plus_size"))) else 0.0
        so_tu_ten = float(len(title_clean.split()))
        m_pcs = re.search(r"(\d+)[- ]?(?:piece|pcs|pc\b)", low)
        vlm_pcs = (vlm_perception or {}).get("piece_count")
        so_mon = float(m_pcs.group(1)) if m_pcs else (float(vlm_pcs) if isinstance(vlm_pcs, (int, float)) and vlm_pcs >= 1 else 1.0)

        # 1. Merge attributes from Title + Step-0 VLM Image Perception (capped to prevent n_flags distribution shift!) + Manual
        flags_dict: dict[str, float] = {c: 0.0 for c in b["flag_cols"]}
        attrs_from_title: list[str] = []
        attrs_from_vlm: list[str] = []
        attrs_from_manual: list[str] = []

        for grp, d in MULTI.items():
            for lab, pat in d.items():
                col = f"{grp}::{lab}"
                if re.search(pat, low):
                    flags_dict[col] = 1.0
                    attrs_from_title.append(col.replace("::", ": "))

        if vlm_perception and isinstance(vlm_perception.get("salient_attributes"), list):
            # Cap total added VLM attributes so total n_flags stays realistic (<= 7 salient tags)
            budget = max(0, 7 - len(attrs_from_title))
            added = 0
            for raw_tag in vlm_perception["salient_attributes"]:
                tag_s = str(raw_tag).strip()
                # Normalize "Chất liệu: Satin" -> "Chất liệu::Satin"
                if "::" not in tag_s and ": " in tag_s:
                    tag_s = tag_s.replace(": ", "::", 1)
                if tag_s in ALL_VALID_FLAGS and flags_dict.get(tag_s, 0.0) == 0.0 and added < budget:
                    flags_dict[tag_s] = 1.0
                    attrs_from_vlm.append(tag_s.replace("::", ": "))
                    added += 1

        if manual_attributes:
            for raw_m_tag in manual_attributes:
                tag_s = str(raw_m_tag).strip()
                if "::" not in tag_s and ": " in tag_s:
                    tag_s = tag_s.replace(": ", "::", 1)
                if tag_s in ALL_VALID_FLAGS and flags_dict.get(tag_s, 0.0) == 0.0:
                    flags_dict[tag_s] = 1.0
                    attrs_from_manual.append(tag_s.replace("::", ": "))

        extracted_tags = attrs_from_title + attrs_from_vlm + attrs_from_manual

        # Enrich semantic text with Step-0 VLM visual search keywords so TF-IDF / KNN matches true visual silhouette!
        vis_kw = str((vlm_perception or {}).get("visual_search_keywords") or "").strip()
        clean_text = enrich_semantic_text(title_clean, extra_visual_keywords=vis_kw)

        Xw_q = b["tf_word"].transform([clean_text])
        Xc_q = b["tf_char"].transform([clean_text])
        X_text_q = sp_hstack([Xw_q, Xc_q]).tocsr()
        X_svd_q = b["svd"].transform(X_text_q)[0]
        s_text = (Xw_q @ b["Xw_all"].T).toarray()[0] * 0.65 + (Xc_q @ b["Xc_all"].T).toarray()[0] * 0.35
        ridge_net_val = float(b["rg_net"].predict(X_text_q)[0])
        ridge_ret_val = float(b["rg_ret"].predict(X_text_q)[0])

        # Optional empirical SHEIN rating adjustment on return risk (calibrated from KBT Sheet Ghi chú)
        shein_ret_adj_pp = 0.0
        if shein_rating is not None and 1.0 <= float(shein_rating) <= 5.0:
            r_wt = min(1.0, np.log1p(max(1, int(shein_reviews or 30))) / np.log1p(200))
            shein_ret_adj_pp = float(np.clip((4.78 - float(shein_rating)) * 12.0 * r_wt, -4.5, 8.0))

        # Score at the entered price
        main_sc = self._score_single_price(
            price_val=price, danh_muc=danh_muc, thuong_hieu=thuong_hieu, mau=mau,
            plus_size=plus_size, so_tu_ten=so_tu_ten, so_mon=so_mon, clean_text=clean_text,
            flags_dict=flags_dict, X_svd_q=X_svd_q, s_text=s_text,
            ridge_net_val=ridge_net_val, ridge_ret_val=ridge_ret_val, shein_return_adj_pp=shein_ret_adj_pp,
        )

        # 2. Counterfactual Price-Sensitivity Sweep (5 strategic price points)
        lo_p, hi_p = parse_price_range_from_notes(price, user_notes)
        if lo_p and hi_p:
            cand_prices = sorted({round(lo_p, 2), round(0.75 * lo_p + 0.25 * hi_p, 2), round(price, 2), round(0.25 * lo_p + 0.75 * hi_p, 2), round(hi_p, 2)})
        else:
            cand_prices = sorted({round(max(8.0, price * f), 2) for f in (0.80, 0.90, 1.00, 1.12, 1.25)})
            # Also include $33.9 sweetspot if entered price is in the $35-$46 Veto danger zone
            if 35.0 <= price <= 47.0:
                cand_prices = sorted(set(cand_prices) | {33.90})

        sweep_points = []
        for cp in cand_prices:
            sp_res = main_sc if abs(cp - round(price, 2)) < 1e-3 else self._score_single_price(
                price_val=cp, danh_muc=danh_muc, thuong_hieu=thuong_hieu, mau=mau,
                plus_size=plus_size, so_tu_ten=so_tu_ten, so_mon=so_mon, clean_text=clean_text,
                flags_dict=flags_dict, X_svd_q=X_svd_q, s_text=s_text,
                ridge_net_val=ridge_net_val, ridge_ret_val=ridge_ret_val, shein_return_adj_pp=shein_ret_adj_pp,
            )
            sweep_points.append({
                "price_usd": sp_res["price_usd"],
                "price_band": sp_res["price_band"],
                "is_entered_price": abs(cp - round(price, 2)) < 1e-3,
                "vetoed": sp_res["vetoed"],
                "v2_score_100": sp_res["v2_score_100"],
                "pred_ret_pct": sp_res["pred_ret_pct"],
            })
        best_pt = max(sweep_points, key=lambda x: (not x["vetoed"], x["v2_score_100"], -x["pred_ret_pct"]))

        # 3. KNN Top 5 Twins + Return Post-Mortem RAG across K=15 neighborhood
        hist_recs = b["hist_records"]
        tk = main_sc["tk_indices"]
        sims = main_sc["sims"]

        knn_top5 = []
        neigh_reason_totals: dict[str, int] = {}
        neigh_quotes: list[str] = []
        neigh_size_hotspots: list[str] = []

        for rank_k, idx_h in enumerate(tk[:15]):
            if sims[idx_h] <= 0.05:
                continue
            hr = hist_recs[idx_h]
            hid = hr["id"]
            r_counts = rag["reasons_by_rep"].get(hid, {})
            for r_k, r_v in r_counts.items():
                neigh_reason_totals[r_k] = neigh_reason_totals.get(r_k, 0) + r_v
            for hs in rag["size_hotspots_by_rep"].get(hid, []):
                if len(neigh_size_hotspots) < 4:
                    neigh_size_hotspots.append(f"#{hid} ({hs})")
            for vb in rag["verbatim_by_rep"].get(hid, [])[:2]:
                if len(neigh_quotes) < 5:
                    sz_txt = f" [Size {vb['size']}]" if vb["size"] else ""
                    neigh_quotes.append(f"#{hid}{sz_txt} ({vb['reason_group'] or vb['type']}): \"{vb['customer_quote']}\"")

            if rank_k < 5:
                top_r_str = ", ".join(f"{k} ({v})" for k, v in list(r_counts.items())[:3]) if r_counts else "Chưa phát sinh lỗi hoàn ghi nhận"
                knn_top5.append({
                    "id": hid,
                    "name": hr["name"],
                    "category": hr["category"],
                    "price_usd": hr["price_usd"],
                    "don_gross": hr["don"],
                    "don": hr["don_rong"],
                    "ret_eb_pct": hr["ret_eb_pct"],
                    "actual_class": hr["actual_class"],
                    "sim": round(float(sims[idx_h]), 2),
                    "historical_return_reasons": top_r_str,
                })

        tot_neigh_reasons = sum(neigh_reason_totals.values())
        sorted_neigh_reasons = [
            {"reason": k, "count": v, "share_pct": round(v / max(1, tot_neigh_reasons) * 100.0, 1)}
            for k, v in sorted(neigh_reason_totals.items(), key=lambda kv: -kv[1])[:5]
        ]

        # 4. Out-of-Distribution Novelty Check
        top_sim = float(main_sc["knn_sim_top"])
        if top_sim >= 0.38:
            novelty_level = "HIGH_PRECEDENT"
            novelty_note = f"Có tiền lệ lịch sử rất sát trong kho KBT (độ giống mẫu gần nhất {int(top_sim*100)}%)."
        elif top_sim >= 0.20:
            novelty_level = "MODERATE_PRECEDENT"
            novelty_note = f"Có tiền lệ tương đối trong kho KBT (độ giống mẫu gần nhất {int(top_sim*100)}%)."
        else:
            novelty_level = "NOVEL_NICHE_LOW_PRECEDENT"
            novelty_note = f"Cảnh báo OOD: Mẫu thuộc ngách mới ít tiền lệ trong 983 mẫu cũ (độ giống cao nhất chỉ {int(top_sim*100)}%) — không quá phụ thuộc vào KNN."

        # 5. Duplicate / Clone check
        q_norm = re.sub(r"\s+", " ", title_clean.lower())
        _, q_strip_toks = strip_brand_tokens(title_clean)
        clone_match = None
        for hr in hist_recs:
            if hr["norm_name"] == q_norm:
                clone_match = {"type": "EXACT_TITLE_MATCH", **hr}
                break
            if q_strip_toks and hr["stripped_toks"]:
                jacc = len(q_strip_toks & hr["stripped_toks"]) / max(1, len(q_strip_toks | hr["stripped_toks"]))
                p_close = abs(price - hr["price_usd"]) / max(1.0, max(price, hr["price_usd"])) <= 0.25
                if jacc >= 0.78 and p_close:
                    clone_match = {"type": f"FUZZY_CLONE ({int(jacc*100)}%)", **hr}
                    break

        # 6. Size-issue share & Rule/Formula matching (shared taxonomy with maternity/loungewear exemption)
        size_share = float(np.clip(b["rg_size"].predict(X_text_q)[0], 0.05, 0.90) * 100.0)
        is_tight_fit = detect_tight_or_cup_fit(clean_text, flags_dict)
        if is_tight_fit:
            size_share = max(size_share, 52.0)

        hist_scores = b["hist_raw_scores"]
        equiv_rank = int(np.sum(hist_scores > main_sc["raw_rank_score"])) + 1
        top_pct = round(equiv_rank / len(hist_scores) * 100.0, 1)

        # Synthesize enriched title for rule/formula matching so VLM-detected attributes also trigger IF-THEN rules!
        synth_rule_text = title_clean + " " + vis_kw + " " + " ".join(extracted_tags)
        pseudo_row = {
            "id": product_code or "NEW_ITEM",
            "name": synth_rule_text,
            "category": danh_muc,
            "brand": thuong_hieu,
            "gia_ban_tb": price,
            "price_band": main_sc["price_band"],
        }
        pos_rules, neg_rules = match_rules_for_row(pseudo_row, self.extracted_rules)
        formulas_map = {str(f.get("name")): f for f in self.engine_js.get("formulas", [])}
        matched_formulas = match_formulas_for_row(pseudo_row, formulas_map)
        cat_shift_map = {str(c.get("category")): c for c in self.engine_js.get("trends", {}).get("cat_shift", [])}
        season = assess_seasonality(synth_rule_text, danh_muc, as_of, cat_shift_map, target_sell_date=target_sell_date)

        # 7. Unit Economics & Break-Even Return Rate Guard (shared with batch dossier_builder for 100% parity)
        unit_econ = compute_unit_economics_guard(
            price_usd=price,
            pred_ret_pct=main_sc["pred_ret_pct"],
            cost_usd=cost_usd,
            piece_count=int(so_mon),
        )

        # 8. Category, Color & Episodic Memory Context
        cat_bench = rag["cat_benchmarks"].get(danh_muc, {})
        col_bench = rag["color_bench"].get(mau.lower(), None)
        lessons_mem = load_lessons_memory()
        cat_lessons = lessons_mem.get("by_category", {}).get(danh_muc, [])[:3]

        # 9. KBT-TrendPulse: QAR [A + X] Exogenous Trend & US Customer Pain-Point Matcher + Adaptive Micro-Search
        external_trend_pulse = match_trend_pulse_for_item(
            category=danh_muc,
            extracted_flags=extracted_tags,
            title=title_clean,
            as_of=as_of,
        )
        adaptive_niche_search = None
        if enable_adaptive_search and novelty_level == "NOVEL_NICHE_LOW_PRECEDENT":
            adaptive_niche_search = run_adaptive_micro_search(
                title=title_clean,
                visual_keywords=vis_kw,
                category=danh_muc,
            )

        calibrated_nw_prob_pct = self.calibrate_net_winner_prob(
            v2_score_100=main_sc["v2_score_100"],
            raw_cb_prob=main_sc["p_cb_cls"],
            raw_rf_prob=main_sc["p_rf_cls"],
        )

        # Parse image data URL before policy evaluation
        has_image, mime_type, b64_data, img_kb = False, None, None, 0.0
        if image_data_url and image_data_url.startswith("data:image/"):
            m_img = re.match(r"^data:(image/[a-zA-Z0-9.+-]+);base64,(.+)$", image_data_url.strip(), re.DOTALL)
            if m_img:
                mime_type, b64_data = m_img.group(1), m_img.group(2).strip()
                has_image = True
                img_kb = round(len(b64_data) * 3 / 4 / 1024.0, 1)

        policy_eval = evaluate_policy_tier(
            title=title_clean,
            category=danh_muc,
            price_usd=price,
            piece_count=int(so_mon),
            vetoed=main_sc["vetoed"],
            veto_reasons=main_sc["veto_reasons"],
            unit_economics=unit_econ,
            seasonality=season,
            neg_rules=neg_rules,
            matched_formulas=matched_formulas,
            has_image=has_image,
            external_trend_pulse=external_trend_pulse,
        )
        gt_origin = (external_trend_pulse.get("source_provenance") or {}).get("origin", "missing")
        source_provenance = {
            "gt": external_trend_pulse.get("source_provenance") or {"origin": "missing", "as_of": as_of, "coverage": 0.0, "freshness_days": None, "version": "signal-v1"},
            "vlm": {"origin": "live" if has_image else "missing", "as_of": as_of, "coverage": 1.0 if has_image else 0.0, "freshness_days": 0, "version": "signal-v1"},
            "economics": {"origin": "live" if (cost_usd is not None and float(cost_usd) > 0) else "fallback", "as_of": as_of, "coverage": 1.0 if (cost_usd is not None and float(cost_usd) > 0) else 0.5, "freshness_days": 0, "version": "kbt-us-tiktok-v1"},
            "calibrator": self.calibrator_meta,
        }
        missing_evidence: list[str] = []
        if not has_image:
            missing_evidence.append("MANUAL_VISUAL_CHECK_REQUIRED")
        if unit_econ.get("economics_status") == "ECONOMICS_UNKNOWN":
            missing_evidence.append("ECONOMICS_UNKNOWN")
        if gt_origin in ("seasonal_prior", "fallback", "missing"):
            missing_evidence.append(f"GT_{gt_origin.upper()}")

        pid = str(product_code or "").strip() or "LIVE_NEW"
        geekbi_url = f"https://www.geekbi.com/shein/goods/detail?goodsId={pid}&siteId=2" if pid.isdigit() else None

        return {
            "ml_shortlist_rank": equiv_rank,
            "id": pid,
            "name": title_clean,
            "category": danh_muc,
            "auto_detected_category": auto_cat,
            "brand": thuong_hieu,
            "color": mau,
            "color_source": color_source,
            "price_usd": round(price, 2),
            "price_band": main_sc["price_band"],
            "price_vs_category_median_ratio": round(main_sc["price_rel_cat"], 2),
            "extracted_attributes": extracted_tags,
            "attribute_provenance": {
                "from_title": attrs_from_title,
                "added_by_vlm_image": attrs_from_vlm,
                "added_by_manual_input": attrs_from_manual,
                "visual_search_keywords": vis_kw or None,
                "vlm_step0_note": (vlm_perception or {}).get("visual_perception_note"),
                "vlm_step0_latency_ms": (vlm_perception or {}).get("latency_ms"),
            },
            "plus_size": bool(plus_size > 0),
            "piece_count": int(so_mon),
            "user_notes": (user_notes or "").strip() or None,
            "shein_signals": (
                None if (shein_rating is None and shein_reviews is None) else {
                    "shein_rating": shein_rating,
                    "shein_reviews": shein_reviews,
                    "return_risk_adjustment_pp": round(shein_ret_adj_pp, 2),
                }
            ),
            "stage1_veto": {
                "vetoed": main_sc["vetoed"],
                "reasons": main_sc["veto_reasons"],
            },
            "historical_clone_check": (
                None if not clone_match else {
                    "match_type": clone_match["type"],
                    "matched_id": clone_match["id"],
                    "matched_name": clone_match["name"],
                    "matched_price_usd": clone_match["price_usd"],
                    "historical_gross_orders": clone_match["don"],
                    "historical_net_orders": clone_match["don_rong"],
                    "historical_ret_eb_pct": clone_match["ret_eb_pct"],
                    "historical_class": clone_match["actual_class"],
                }
            ),
            "quantitative_signals": {
                "v2_cascade_score_100": main_sc["v2_score_100"],
                "unclipped_rank_score": round(main_sc["raw_rank_score"], 4),
                "equivalent_catalog_rank": equiv_rank,
                "catalog_total_designs": len(hist_scores),
                "catalog_top_percentile_pct": top_pct,
                "catboost_net_winner_prob_pct": round(main_sc["p_cb_cls"] * 100.0, 1),
                "rulefit_net_winner_prob_pct": round(main_sc["p_rf_cls"] * 100.0, 1),
                "calibrated_net_winner_prob_pct": calibrated_nw_prob_pct,
                "knn_net_winner_prob_pct": round(main_sc["knn_nw_prob"] * 100.0, 1),
                "predicted_return_risk_pct": main_sc["pred_ret_pct"],
                "predicted_size_issue_share_pct": round(size_share, 1),
                "is_tight_or_cup_fit": is_tight_fit,
                "knn_historical_twins": knn_top5,
            },
            "neighborhood_return_post_mortem": {
                "total_historical_return_events_in_k15": tot_neigh_reasons,
                "top_return_causes": sorted_neigh_reasons,
                "size_hotspots_in_similar_items": neigh_size_hotspots,
                "verbatim_us_customer_complaints": neigh_quotes,
            },
            "price_sensitivity_sweep": {
                "detected_range_usd": [lo_p, hi_p] if (lo_p and hi_p) else None,
                "points": sweep_points,
                "optimal_price_point": best_pt,
            },
            "category_and_color_benchmark": {
                "category_benchmark": cat_bench,
                "color_return_benchmark": col_bench,
            },
            "novelty_assessment": {
                "level": novelty_level,
                "top_knn_similarity": round(top_sim, 2),
                "note_vi": novelty_note,
            },
            "unit_economics": unit_econ,
            "episodic_category_lessons": cat_lessons,
            "statistical_evidence": {
                "positive_rules_matched": pos_rules,
                "negative_rules_matched": neg_rules,
                "product_formulas_matched": matched_formulas,
            },
            "seasonality_and_timing": season,
            "external_trend_pulse": external_trend_pulse,
            "adaptive_niche_search": adaptive_niche_search,
            "policy_guard": policy_eval,
            "source_provenance": source_provenance,
            "missing_evidence": missing_evidence,
            "multimodal_visual": {
                "has_image": has_image,
                "visual_status": "image_uploaded" if has_image else "no_image_uploaded",
                "image_path": None,
                "geekbi_reference_url": geekbi_url,
                "image_meta": {"approx_kb": img_kb, "mime": mime_type} if has_image else None,
                "visual_hint": f"Đã đính kèm ảnh sản phẩm ({img_kb} KB) cho VLM trích xuất feature Bước 0 & kiểm định Bước 3." if has_image else "Chưa đính kèm ảnh — chỉ đánh giá trên thuộc tính văn bản.",
                "_mime_type": mime_type,
                "_base64_data": b64_data,
            },
        }
