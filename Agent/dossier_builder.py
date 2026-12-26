"""360° Candidate Evidence Dossier Builder & Brand-Stripped Fuzzy Deduplication.

Assembles strictly pre-sale quantitative evidence (V2 Cascade scores, size-vs-quality
return risk, matched empirical IF-THEN rules, product formulas, KNN historical twins,
5-week category momentum, US Holiday lead-time alignment, and Multimodal Image slots)
WITHOUT ever exposing post-sale outcomes (`actual_orders`, `actual_label`) to the Agent.
"""
from __future__ import annotations
import base64
import csv
import json
import mimetypes
import os
import pickle
import re
from datetime import date, datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

_CONTEXT_RAG_MEM: dict[str, Any] | None = None


def _load_cached_context_rag() -> dict[str, Any]:
    global _CONTEXT_RAG_MEM
    if _CONTEXT_RAG_MEM is not None:
        return _CONTEXT_RAG_MEM
    p = Path(r"C:\dataproduct\Agent\outputs\live_context_rag_v3.pkl")
    if p.exists():
        try:
            _CONTEXT_RAG_MEM = pickle.loads(p.read_bytes())
            return _CONTEXT_RAG_MEM
        except Exception:
            pass
    _CONTEXT_RAG_MEM = {}
    return _CONTEXT_RAG_MEM


def build_batch_post_mortem(knn_twins: list[dict[str, Any]]) -> dict[str, Any]:
    """Attach Return Post-Mortem RAG from cached Sổ đối chiếu & Sheet 5c/6b for full batch/live parity."""
    rag = _load_cached_context_rag()
    reasons_by_rep = rag.get("reasons_by_rep") or {}
    verbatim_by_rep = rag.get("verbatim_by_rep") or {}
    hotspots_by_rep = rag.get("size_hotspots_by_rep") or {}

    totals: dict[str, int] = {}
    quotes: list[str] = []
    hotspots: list[str] = []
    for tw in (knn_twins or []):
        tid = str(tw.get("id") or "")
        for k, v in (reasons_by_rep.get(tid) or {}).items():
            totals[k] = totals.get(k, 0) + int(v)
        for hs in (hotspots_by_rep.get(tid) or []):
            if len(hotspots) < 3:
                hotspots.append(f"#{tid} ({hs})")
        for vb in (verbatim_by_rep.get(tid) or [])[:2]:
            if len(quotes) < 4:
                sz = f" [Size {vb['size']}]" if vb.get("size") else ""
                quotes.append(f"#{tid}{sz} ({vb.get('reason_group') or vb.get('type')}): \"{vb.get('customer_quote')}\"")

    tot_ev = sum(totals.values())
    top_causes = [
        {"reason": k, "count": v, "share_pct": round(v / max(1, tot_ev) * 100.0, 1)}
        for k, v in sorted(totals.items(), key=lambda kv: -kv[1])[:4]
    ]
    return {
        "total_historical_return_events_in_twins": tot_ev,
        "top_return_causes": top_causes,
        "size_hotspots_in_similar_items": hotspots,
        "verbatim_us_customer_complaints": quotes,
    }


def _price_band_str(p: float) -> str:
    for lo, hi, lab in [(0, 15, "< 15"), (15, 25, "15–25"), (25, 35, "25–35"), (35, 45, "35–45"), (45, 60, "45–60"), (60, 80, "60–80"), (80, 1e9, "≥ 80")]:
        if lo <= p < hi:
            return lab
    return "≥ 80"


def build_batch_price_sweep(price_usd: float, pred_ret_pct: float, piece_count: int = 1, v2_score_100: float = 50.0) -> dict[str, Any]:
    """Fast 5-point economics & break-even price sweep with 100% live schema parity (<0.1ms)."""
    pts = []
    for mult in (0.85, 0.92, 1.00, 1.10, 1.20):
        cp = round(max(5.0, float(price_usd) * mult), 2)
        ue = compute_unit_economics_guard(cp, pred_ret_pct, cost_usd=None, piece_count=piece_count)
        pts.append({
            "price_usd": cp,
            "price_band": _price_band_str(cp),
            "is_entered_price": abs(mult - 1.0) < 1e-6,
            "v2_score_100": round(float(v2_score_100), 1),
            "pred_ret_pct": round(float(pred_ret_pct), 1),
            "economics_status": ue["economics_status"],
            "max_safe_cost_usd": ue.get("max_safe_shein_cost_usd_for_5usd_profit"),
        })
    best = max(pts, key=lambda x: (x["economics_status"] != "HARD_FLOOR_NEGATIVE", x["max_safe_cost_usd"] or 0.0))
    return {"points": pts, "optimal_price_point": best}

RELAXED_FIT_EXEMPT_PAT = re.compile(
    r"maternity|loungewear|relaxed|wide[- ]?leg|loose|oversized|pajama|sleepwear|baggy|flowy|sweatpant",
    re.IGNORECASE,
)
TIGHT_OR_CUP_PAT = re.compile(
    r"bodycon|corset|bustier|shapewear|fitted|tight|underwire|\bmini\b|bodysuit",
    re.IGNORECASE,
)
NON_APPAREL_PAT = re.compile(
    r"pillowcase|ornament|figurine|nativity|hanging sign|wreath|tabletop|mantel|wall decor",
    re.IGNORECASE,
)


def detect_tight_or_cup_fit(text: str, flags_dict: dict[str, float] | None = None) -> bool:
    """Detect tight/cup/zipper fit while exempting maternity, loungewear, relaxed, and wide-leg silhouettes."""
    low = str(text or "").lower()
    is_exempt = bool(RELAXED_FIT_EXEMPT_PAT.search(low))
    if flags_dict:
        if flags_dict.get("Dáng / chi tiết::Ôm (bodycon / fitted)", 0) > 0 and not is_exempt:
            return True
        if flags_dict.get("Tay / cổ áo::Quây / cúp ngực", 0) > 0:
            return True
        if flags_dict.get("Dáng / chi tiết::Khóa kéo", 0) > 0 and not is_exempt:
            return True
    if TIGHT_OR_CUP_PAT.search(low):
        return True
    if "jumpsuit" in low and not is_exempt:
        return True
    return False


def compute_unit_economics_guard(
    price_usd: float,
    pred_ret_pct: float,
    cost_usd: float | None = None,
    piece_count: int = 1,
    shipping_cost_usd: float = 0.0,
    ad_cost_usd: float = 0.0,
) -> dict[str, Any]:
    """Shared Unit Economics & Break-Even Return Rate guard (gop_y.md §4.4 schema)."""
    price = max(0.5, float(price_usd))
    fee_rate = 0.10
    platform_fee_usd = round(price * fee_rate, 2)
    ret_loss_usd = 7.50
    ship_usd = round(float(shipping_cost_usd or 0.0), 2)
    ad_usd = round(float(ad_cost_usd or 0.0), 2)
    pred_ret_prob = float(pred_ret_pct) / 100.0
    net_rev_if_kept = price - platform_fee_usd - ship_usd - ad_usd
    hard_floor = 15.0 if int(piece_count or 1) >= 2 else 12.0

    if cost_usd is not None and float(cost_usd) > 0:
        c_val = round(float(cost_usd), 2)
        gross_margin_kept = net_rev_if_kept - c_val
        loss_if_returned = ret_loss_usd + 0.35 * c_val + ship_usd + ad_usd
        breakeven_ret_pct = round(max(0.0, min(95.0, gross_margin_kept / max(0.01, gross_margin_kept + loss_if_returned) * 100.0)), 1)
        exp_profit_per_ord = round((1.0 - pred_ret_prob) * gross_margin_kept - pred_ret_prob * loss_if_returned, 2)
        status = "EXACT_PROFITABLE" if exp_profit_per_ord >= 3.0 else "EXACT_NEGATIVE"
        return {
            "mode": "exact_with_source_cost",
            "cost_assumption_id": "kbt-us-tiktok-v2",
            "economics_status": status,
            "source_cost_usd": c_val,
            "platform_fee_usd": platform_fee_usd,
            "shipping_cost_usd": ship_usd,
            "ad_cost_usd": ad_usd,
            "return_handling_cost_usd": ret_loss_usd,
            "net_profit_per_order": exp_profit_per_ord,
            "assumed_platform_fee_pct": 10.0,
            "gross_margin_if_kept_usd": round(gross_margin_kept, 2),
            "breakeven_return_rate_pct": breakeven_ret_pct,
            "expected_net_profit_per_order_usd": exp_profit_per_ord,
            "is_margin_safe_at_predicted_return": exp_profit_per_ord >= 3.0,
            "note_vi": f"Với giá vốn ${c_val:.2f}, lãi ròng kỳ vọng ${exp_profit_per_ord:.2f}/đơn (hòa vốn hoàn tại {breakeven_ret_pct}%).",
        }

    target_profit = 5.00
    max_cost = ((1.0 - pred_ret_prob) * net_rev_if_kept - pred_ret_prob * ret_loss_usd - target_profit) / max(0.1, (1.0 - 0.65 * pred_ret_prob))
    max_cost_r = round(max(0.0, max_cost), 2)
    status = "HARD_FLOOR_NEGATIVE" if price < hard_floor else "ECONOMICS_UNKNOWN"
    return {
        "mode": "target_cost_ceiling_estimate",
        "cost_assumption_id": "kbt-us-tiktok-v2",
        "economics_status": status,
        "source_cost_usd": None,
        "platform_fee_usd": platform_fee_usd,
        "shipping_cost_usd": ship_usd,
        "ad_cost_usd": ad_usd,
        "return_handling_cost_usd": ret_loss_usd,
        "net_profit_per_order": None,
        "assumed_platform_fee_pct": 10.0,
        "assumed_return_handling_loss_usd": ret_loss_usd,
        "hard_price_floor_usd": hard_floor,
        "max_safe_shein_cost_usd_for_5usd_profit": max_cost_r,
        "note_vi": (
            f"Giá bán ${price:.2f} dưới sàn hòa vốn ${hard_floor:.0f} (cost ceiling estimate: chắc chắn âm biên sau phí sàn & hoàn ${ret_loss_usd:.2f})."
            if status == "HARD_FLOOR_NEGATIVE"
            else f"Thiếu giá vốn (ECONOMICS_UNKNOWN — cost ceiling estimate): ở giá ${price:.2f} (hoàn {pred_ret_pct:.1f}%), trần giá nhập SHEIN tối đa ≈ ${max_cost_r:.2f} để đạt mục tiêu $5/đơn."
        ),
    }


def has_structural_negative_lock(
    neg_rules: list[dict[str, Any]],
    matched_formulas: list[dict[str, Any]],
) -> tuple[bool, str | None]:
    """Category-Structural Negative-Rule Lock (blocks Bodysuit+Ren 0% traps without blocking valid winners)."""
    has_avoid_formula = any(str(f.get("verdict") or "") == "Nên tránh" for f in (matched_formulas or []))
    for r in (neg_rules or []):
        cond = str(r.get("rule_if") or "")
        raw_hit = r.get("hit_rate_train_pct")
        hit_pct = 100.0 if raw_hit is None else float(raw_hit)
        n_tr = int(r.get("n_train") or 0)
        parts = [p.strip() for p in cond.split("  VÀ  ") if p.strip()]
        if len(parts) == 1 and parts[0].startswith("Danh mục") and hit_pct <= 8.0 and n_tr >= 15:
            return True, f"Category Negative Lock: {cond} ({hit_pct}% trên {n_tr} mẫu)"
        if len(parts) == 2 and any(p.startswith("Danh mục") for p in parts) and hit_pct <= 5.0 and n_tr >= 15 and has_avoid_formula:
            return True, f"Category-Material Negative Lock: {cond} ({hit_pct}% trên {n_tr} mẫu + Công thức Nên tránh)"
    return False, None


def evaluate_policy_tier(
    title: str,
    category: str,
    price_usd: float,
    piece_count: int,
    vetoed: bool,
    veto_reasons: list[str],
    unit_economics: dict[str, Any],
    seasonality: dict[str, Any],
    neg_rules: list[dict[str, Any]],
    matched_formulas: list[dict[str, Any]],
    has_image: bool,
    external_trend_pulse: dict[str, Any] | None = None,
    shein_crawlora: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """3-Tier Deterministic Policy Matrix (HARD_BLOCK / RISK_PENALTY / MANUAL_REVIEW / CLEAR). LLM cannot override."""
    hard_reasons: list[str] = []
    risk_reasons: list[str] = []
    review_reasons: list[str] = []

    if vetoed:
        hard_reasons.extend(veto_reasons or ["Vi phạm Chốt 1 Veto Gate"])
    if (shein_crawlora or {}).get("sold_out") is True:
        hard_reasons.append("SHEIN_SOLD_OUT (hết hàng trên SHEIN US theo Crawlora)")
    if category == "Trang trí / quà" or NON_APPAREL_PAT.search(str(title or "")):
        hard_reasons.append("Non-apparel / Trang trí quà tặng (loại khỏi phễu thời trang)")
    h_tag = str((seasonality or {}).get("holiday_tag") or "EVERGREEN")
    w_stat = str((seasonality or {}).get("window_status") or "")
    if h_tag in ("EXPIRED_XMAS_LEADTIME", "OFF_SEASON_HALLOWEEN") or w_stat == "EXPIRED_BEFORE_ARRIVAL":
        hard_reasons.append(f"Calendar Lead-Time Gate: {h_tag}/{w_stat} (< 10 ngày ship US)")
    ec_stat = str((unit_economics or {}).get("economics_status") or "")
    if ec_stat in ("HARD_FLOOR_NEGATIVE", "EXACT_NEGATIVE"):
        hard_reasons.append(str(unit_economics.get("note_vi") or f"Âm biên lợi nhuận (${price_usd:.2f})"))

    neg_locked, neg_msg = has_structural_negative_lock(neg_rules, matched_formulas)
    if neg_locked and neg_msg:
        risk_reasons.append(neg_msg)
    max_cost = (unit_economics or {}).get("max_safe_shein_cost_usd_for_5usd_profit")
    if ec_stat == "ECONOMICS_UNKNOWN" and max_cost is not None and float(max_cost) <= 3.0:
        risk_reasons.append(f"Trần giá vốn SHEIN cực mỏng (≤ ${float(max_cost):.2f})")

    if not has_image:
        review_reasons.append("MANUAL_VISUAL_CHECK_REQUIRED (has_image=false)")
    if ec_stat == "ECONOMICS_UNKNOWN":
        review_reasons.append("ECONOMICS_UNKNOWN (chưa nhập cost_usd)")
    gt_orig = ((external_trend_pulse or {}).get("source_provenance") or {}).get("origin", "missing")
    if gt_orig in ("seasonal_prior", "fallback", "missing"):
        review_reasons.append(f"TREND_NON_LIVE ({gt_orig})")
    tp_phase = (external_trend_pulse or {}).get("trend_phase_eval") or {}
    if tp_phase.get("is_conflict"):
        review_reasons.append(f"TREND_CONFLICT ({tp_phase.get('reason', 'rel_burst<=-1.0')})")
    if tp_phase.get("peak_risk"):
        review_reasons.append("TREND_PEAK_RISK (đang sát đỉnh, không cộng discovery bonus)")

    if hard_reasons:
        tier = "HARD_BLOCK"
    elif risk_reasons:
        tier = "RISK_PENALTY"
    elif review_reasons:
        tier = "MANUAL_REVIEW"
    else:
        tier = "CLEAR"

    return {
        "policy_tier": tier,
        "structural_negative_lock": neg_locked,
        "allow_priority_test": (tier == "CLEAR"),
        "allow_discovery_bucket": (not hard_reasons and not neg_locked and not bool(tp_phase.get("severe_conflict"))),
        "max_llm_delta": (0.0 if hard_reasons else (1.0 if not has_image else 10.0)),
        "hard_block_reasons": hard_reasons,
        "risk_penalty_reasons": risk_reasons,
        "manual_review_reasons": review_reasons,
    }

NOT_BRAND = {"WOMEN", "WOMENS", "SEXY", "NEW", "PLUS", "SIZE", "THE", "AND", "FOR", "WITH", "LED"}
GENERIC_TOKS = {"women", "womens", "woman", "fashion", "style", "outfit", "outfits", "wear", "clothing", "new"}

COLORS = [
    "black", "white", "red", "green", "pink", "brown", "blue", "grey", "gray", "burgundy",
    "purple", "yellow", "beige", "apricot", "navy", "khaki", "silver", "gold", "orange", "champagne",
]

RULE_PATTERNS = {
    "Dịp: Halloween": r"halloween|spider|skeleton|witch|vampire|gothic",
    "Dịp: Giáng sinh / lễ": r"christmas|xmas|holiday|santa|festive|grinch|new year",
    "Dịp: Tiệc / đi chơi đêm": r"party|club|going out|nightclub|night out|cocktail|clubwear",
    "Dịp: Trang trọng / cưới": r"formal|wedding|evening|prom|bridesmaid|gown|banquet|dinner",
    "Dịp: Biển / mùa hè": r"beach|summer|vacation|resort|holiday style|cover-up|bohemian",
    "Dịp: Hằng ngày": r"casual|everyday|daily|basic|streetwear",
    "Dịp: Hẹn hò": r"date night|\bdate\b|valentine|romantic",
    "Dịp: Hóa trang / role play": r"costume|cosplay|role ?play|roleplay|police|nurse|maid",
    "Chất liệu: Satin": r"satin|silk",
    "Chất liệu: Ren (lace)": r"\blace\b(?![- ]up)",
    "Chất liệu: Kim sa / sequin": r"sequin|glitter|sparkl|rhinestone|beaded|pearl",
    "Chất liệu: Nhung": r"velvet",
    "Chất liệu: Lưới / xuyên thấu": r"mesh|sheer|see-through|semi-sheer",
    "Chất liệu: Da / PU": r"leather|\bpu\b|latex|vinyl",
    "Chất liệu: Len / dệt kim": r"knit|ribbed|sweater",
    "Chất liệu: Lông / plush": r"plush|furry|fur\b|faux fur|fleece",
    "Chất liệu: Voan / chiffon": r"chiffon|tulle|organza",
    "Chất liệu: Denim": r"denim|jean",
    "Phong cách: Sexy": r"sexy|seductive|hot\b",
    "Phong cách: Thanh lịch": r"elegant|classy|chic",
    "Phong cách: Gothic / dark": r"gothic|goth|dark|punk",
    "Phong cách: Y2K": r"y2k",
    "Phong cách: Boho": r"boho|bohemian",
    "Phong cách: Vintage": r"vintage|retro",
    "Phong cách: Tối giản": r"minimalist|solid|plain|basic",
    "Phong cách: Đường phố": r"streetwear|street",
    "Phong cách: Cổ tích / nữ tính": r"fairy|princess|romantic|cute|sweet",
    "Dáng: Ôm (bodycon)": r"bodycon|fitted|tight|body-hugging|slim",
    "Dáng: Chữ A / xòe": r"a-line|flowy|umbrella|flared|swing|ruffle",
    "Dáng: Đuôi cá": r"mermaid|fishtail",
    "Dáng: Xẻ tà": r"slit|split",
    "Dáng: Hở lưng": r"backless|open back",
    "Dáng: Nhún / ruched": r"ruched|pleated|draped",
    "Dáng: Khoét / cut-out": r"cut-?out|hollow-?out",
    "Dáng: Dây đan / lace-up": r"lace-up|criss-cross|tie",
    "Dáng: Khóa kéo": r"zipper|zip",
    "Dáng: Thắt eo / belt": r"belt|waist-cinched|cinched",
    "Độ dài: Mini / ngắn": r"\bmini\b|short dress|short skirt",
    "Độ dài: Midi": r"\bmidi\b",
    "Độ dài: Maxi / dài": r"maxi|long (formal )?dress|floor[- ]length|long gown",
    "Tay / cổ: Tay dài": r"long sleeve",
    "Tay / cổ: Tay lửng / ngắn": r"half sleeve|short sleeve|puff sleeve",
    "Tay / cổ: Không tay": r"sleeveless",
    "Tay / cổ: Quây / cúp ngực": r"strapless|tube|bandeau",
    "Tay / cổ: Yếm (halter)": r"halter",
    "Tay / cổ: Hai dây": r"spaghetti|\bcami\b|camisole|\bstraps?\b",
    "Tay / cổ: Trễ vai": r"off[- ]shoulder|cold shoulder|one shoulder|asymmetric",
    "Tay / cổ: Cổ V": r"v-neck|v neck|deep v",
    "Tay / cổ: Cổ cao": r"high neck|mock neck|turtleneck",
    "Tay / cổ: Cổ vuông": r"square neck",
}


def strip_brand_tokens(title: str) -> tuple[str, set[str]]:
    words = str(title).split()
    if words:
        first = words[0].strip("\"',.")
        if re.fullmatch(r"[A-Z]{3,}", first) and first not in NOT_BRAND:
            words = words[1:]
    clean = re.sub(r"[^a-z0-9\s]", " ", " ".join(words).lower())
    toks = [w for w in clean.split() if len(w) >= 2 and w not in GENERIC_TOKS]
    return " ".join(toks), set(toks)


def fuzzy_dedup_candidates(candidates: list[dict[str, Any]], sim_threshold: float = 0.78) -> list[dict[str, Any]]:
    """Collapse near-duplicate clones (e.g. same design under different listing brands)."""
    kept: list[dict[str, Any]] = []
    kept_meta: list[tuple[str, set[str], float]] = []

    for row in candidates:
        s_norm, s_toks = strip_brand_tokens(row.get("name", ""))
        price = float(row.get("gia_ban_tb") or 0.0)
        matched_idx = None

        for idx, (k_norm, k_toks, k_price) in enumerate(kept_meta):
            if not s_toks or not k_toks:
                continue
            price_close = abs(price - k_price) / max(1.0, max(price, k_price)) <= 0.22
            if not price_close:
                continue
            jacc = len(s_toks & k_toks) / max(1, len(s_toks | k_toks))
            if jacc >= sim_threshold or (jacc >= 0.50 and SequenceMatcher(None, s_norm, k_norm).ratio() >= 0.85):
                matched_idx = idx
                break

        if matched_idx is None:
            cp = dict(row)
            cp["fuzzy_clones_merged"] = []
            kept.append(cp)
            kept_meta.append((s_norm, s_toks, price))
        else:
            kept[matched_idx]["fuzzy_clones_merged"].append({
                "id": str(row.get("id")),
                "brand": str(row.get("brand", "")),
                "price_usd": round(price, 2),
            })
    return kept


def eval_single_cond(cond: str, row: dict[str, Any], low_title: str) -> bool:
    cond = cond.strip()
    price = float(row.get("gia_ban_tb") or 0.0)
    if cond.startswith("Danh mục = "):
        return row.get("category") == cond.split("= ", 1)[1]
    if cond.startswith("Brand = "):
        return row.get("brand") == cond.split("= ", 1)[1]
    if cond.startswith("Giá = "):
        return row.get("price_band") == cond.split("= ", 1)[1]
    if cond == "Giá cao (≥ $45)":
        return price >= 45.0
    if cond == "Giá trung ($25–$45)":
        return 25.0 <= price < 45.0
    if cond == "Giá thấp (< $25)":
        return price < 25.0
    if cond.startswith("Màu = "):
        col = cond.split("= ", 1)[1]
        first_col = next((c for c in COLORS if re.search(rf"\b{c}\b", low_title)), None)
        return first_col == col
    if cond == "Plus size":
        return bool(re.search(r"plus size|curvy|\bplus\b", low_title))
    if cond == "Bộ nhiều món (≥2pcs)":
        m = re.search(r"(\d+)[- ]?(?:piece|pcs|pc\b)", low_title)
        return bool(m and float(m.group(1)) >= 2)
    if cond == "Tên dài (≥14 từ)":
        return len(str(row.get("name", "")).split()) >= 14
    pat = RULE_PATTERNS.get(cond)
    if pat:
        return bool(re.search(pat, low_title))
    return False


def match_rules_for_row(row: dict[str, Any], extracted_rules: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    low_title = str(row.get("name", "")).lower()
    pos_hits, neg_hits = [], []
    for r in extracted_rules:
        parts = [p.strip() for p in str(r.get("rule_if", "")).split("  VÀ  ") if p.strip()]
        if parts and all(eval_single_cond(p, row, low_title) for p in parts):
            item = {
                "rule_if": r.get("rule_if"),
                "lift_eb": float(r.get("lift_eb") or 1.0),
                "n_train": int(float(r.get("n_train") or 0)),
                "hit_rate_train_pct": float(r.get("hit_rate_train_pct") or 0.0),
            }
            if str(r.get("direction", "")).startswith("Luật Bán chạy"):
                pos_hits.append(item)
            else:
                neg_hits.append(item)
    pos_hits.sort(key=lambda x: -x["lift_eb"])
    neg_hits.sort(key=lambda x: x["lift_eb"])
    return pos_hits[:3], neg_hits[:2]


def match_formulas_for_row(row: dict[str, Any], formulas_by_name: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    low_title = str(row.get("name", "")).lower()
    cands = [f"{row.get('category')} · giá {row.get('price_band')}"]
    if row.get("brand") and row.get("brand") != "(không có)":
        cands.append(f"Brand {row.get('brand')}")
    for r_key, pat in RULE_PATTERNS.items():
        if re.search(pat, low_title):
            attr_name = r_key.split(": ", 1)[1]
            # Map slight label variants
            if attr_name == "Ôm (bodycon)":
                attr_name = "Ôm (bodycon / fitted)"
            elif attr_name == "Đường phố":
                attr_name = "Thời trang đường phố"
            cands.append(f"{row.get('category')} · {attr_name}")
    hits = []
    for k in dict.fromkeys(cands):
        f = formulas_by_name.get(k)
        if f:
            hits.append({
                "name": k,
                "verdict": f.get("verdict"),
                "score": float(f.get("score") or 0.0),
                "lift": float(f.get("lift") or 1.0),
                "net_per_ma": float(f.get("net_per_ma") or f.get("don_per_ma") or 0.0),
                "ret_eb_pct": float(f.get("ret_eb_pct") or 0.0),
            })
    hits.sort(key=lambda x: -x["score"])
    return hits[:3]


def assess_seasonality(
    title: str,
    category: str,
    as_of_str: str,
    cat_shift_map: dict[str, dict[str, Any]],
    target_sell_date: str | None = None,
) -> dict[str, Any]:
    """Check US Holiday shipping lead-time (~10 days) & 5-week empirical category momentum."""
    try:
        as_of = date.fromisoformat(as_of_str)
    except ValueError:
        as_of = date(2026, 12, 22)

    low = str(title).lower()
    yr = as_of.year

    # Upcoming / recent US retail milestones
    xmas = date(yr, 12, 25)
    valentine = date(yr + 1, 2, 14) if as_of.month >= 11 else date(yr, 2, 14)
    days_to_xmas = (xmas - as_of).days
    days_to_val = (valentine - as_of).days

    holiday_tag = "EVERGREEN"
    holiday_note = "Không bị khóa cứng vào dịp lễ ngắn hạn."
    seasonal_bonus = 0.0

    is_pure_xmas = bool(re.search(r"christmas|xmas|santa|nativity|grinch|reindeer|snowflake", low))
    is_pure_halloween = bool(re.search(r"halloween|skeleton|spooky|witch|vampire|spider web|pumpkin|clown", low))
    is_evergreen_roleplay = bool(re.search(r"police|nurse|maid", low)) and not is_pure_halloween
    is_winter_party = bool(re.search(r"sequin|glitter|sparkl|velvet|metallic|cocktail|evening|nightclub|clubwear|party", low))
    is_valentine_fit = bool(re.search(r"valentine|lingerie|babydoll|bralette|romantic|date night|sweetheart", low)) or (
        bool(re.search(r"\bred\b|\bpink\b|burgundy", low)) and bool(re.search(r"lace|satin|silk|dress|gown|bodysuit|corset|party", low))
    )

    if is_pure_xmas and -5 <= days_to_xmas < 9:
        holiday_tag = "EXPIRED_XMAS_LEADTIME"
        holiday_note = f"Còn {days_to_xmas} ngày tới Giáng sinh (cần ~9–12 ngày xử lý & giao US) → ĐÃ TRỄ hạn nhập/test mùa Noel."
        seasonal_bonus -= 14.0
    elif is_pure_halloween and as_of.month in (11, 12, 1, 2, 3, 4, 5, 6, 7):
        holiday_tag = "OFF_SEASON_HALLOWEEN"
        holiday_note = "Mẫu gắn trực tiếp Halloween đã qua mùa cao điểm tháng 10 → hạ ưu tiên test lúc này."
        seasonal_bonus -= 12.0
    elif is_evergreen_roleplay:
        holiday_tag = "EVERGREEN_ROLEPLAY"
        holiday_note = "Dòng cosplay/roleplay (police/nurse/maid) bán quanh năm ở ngách party/intimate, không phụ thuộc lễ."
        seasonal_bonus += 1.5
    elif is_valentine_fit and 18 <= days_to_val <= 60:
        holiday_tag = "VALENTINE_PREP_WINDOW"
        holiday_note = f"Còn {days_to_val} ngày tới Valentine 14/2 — đúng cửa sổ vàng lên listing & test sớm (lace/satin/lingerie/date-night)."
        seasonal_bonus += 3.5
    elif is_winter_party and as_of.month in (11, 12, 1):
        holiday_tag = "WINTER_PARTY_IN_SEASON"
        holiday_note = "Hợp sóng tiệc cuối năm / New Year & clubwear mùa đông."
        seasonal_bonus += 2.5

    c_info = cat_shift_map.get(category, {})
    diff_pp = float(c_info.get("diff_pp") or 0.0)
    cat_status = c_info.get("status", "Ổn định →")
    if diff_pp >= 5.0:
        seasonal_bonus += 2.0
    elif diff_pp <= -5.0 and holiday_tag == "EVERGREEN":
        seasonal_bonus -= 1.5

    from time_features import compute_target_window_features, compute_holiday_lead_features

    tw = compute_target_window_features(as_of, lead_time_days=16, target_sell_date=target_sell_date)
    hl = compute_holiday_lead_features(title, category, as_of=as_of, lead_time_days=16, target_sell_date=target_sell_date)

    return {
        "as_of": as_of.isoformat(),
        "holiday_tag": holiday_tag,
        "holiday_note": holiday_note,
        "category_trend_status": cat_status,
        "category_trend_diff_pp": round(diff_pp, 1),
        "seasonal_adjustment_hint": round(seasonal_bonus, 2),
        "target_date_mode": tw["target_date_mode"],
        "target_sell_start": tw["target_sell_start"],
        "target_sell_end": tw["target_sell_end"],
        "order_deadline": tw["order_deadline"],
        "days_until_order_deadline": tw["days_until_order_deadline"],
        "target_iso_week": tw["target_iso_week"],
        "target_week_sin": tw["target_week_sin"],
        "target_week_cos": tw["target_week_cos"],
        "matched_holiday_key": hl["matched_holiday_key"],
        "matched_holiday_label": hl["matched_holiday_label"],
        "days_to_next_major_holiday": hl["days_to_next_major_holiday"],
        "sell_window_remaining_days": hl["sell_window_remaining_days"],
        "lead_time_decay_factor": hl["lead_time_decay_factor"],
        "window_status": hl["window_status"],
    }


def inspect_visual_asset(product_id: str, images_dir: Path, image_url: str | None = None) -> dict[str, Any]:
    """Check local multimodal image file prioritizing data/product_images/ -> Agent/images/."""
    from visual_feature_extractor import resolve_product_image_path, extract_pil_features, PRIMARY_IMAGES_DIR

    PRIMARY_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)
    found_path = resolve_product_image_path(product_id, search_dirs=[PRIMARY_IMAGES_DIR, images_dir])

    geekbi_url = f"https://www.geekbi.com/shein/goods/detail?goodsId={product_id}&siteId=2"
    if found_path is None:
        return {
            "has_image": False,
            "visual_status": "no_local_image",
            "image_path": None,
            "image_url": image_url or None,
            "geekbi_reference_url": geekbi_url,
            "mime_type": None,
            "base64_data": None,
            "image_meta": None,
            "dhash_64": None,
            "visual_hint": f"Chưa có file ảnh tại data/product_images/{product_id}.jpg — mở link GeekBI để kiểm tra ảnh thật trước khi duyệt.",
        }

    mime, _ = mimetypes.guess_type(str(found_path))
    mime = mime or "image/jpeg"
    raw_bytes = found_path.read_bytes()
    b64 = base64.b64encode(raw_bytes).decode("ascii")

    meta: dict[str, Any] = {"file_size_kb": round(len(raw_bytes) / 1024.0, 1)}
    pil_feat = extract_pil_features(found_path)
    if pil_feat.get("has_image"):
        meta["sha256"] = pil_feat.get("sha256")
        meta["dhash_64"] = pil_feat.get("dhash_64")
        meta["vis_resolution_mp"] = pil_feat.get("vis_resolution_mp")
        meta["vis_aspect_ratio"] = pil_feat.get("vis_aspect_ratio")
        meta["vis_brightness_mean"] = pil_feat.get("vis_brightness_mean")
        meta["vis_bg_clutter_score"] = pil_feat.get("vis_bg_clutter_score")
    try:
        from PIL import Image
        import io as _io
        with Image.open(_io.BytesIO(raw_bytes)) as im:
            meta["width"], meta["height"] = im.size
            meta["mode"] = im.mode
    except Exception:
        pass

    return {
        "has_image": True,
        "visual_status": "image_loaded",
        "image_path": str(found_path),
        "image_url": image_url or None,
        "geekbi_reference_url": geekbi_url,
        "mime_type": mime,
        "base64_data": b64,
        "image_meta": meta,
        "dhash_64": pil_feat.get("dhash_64"),
        "visual_hint": f"Đã nạp ảnh sản phẩm ({found_path.name}, {meta['file_size_kb']} KB) cho VLM kiểm định thị giác.",
    }


def build_shortlist_dossiers(
    pool_rows: list[dict[str, Any]],
    extracted_rules: list[dict[str, Any]],
    formulas: list[dict[str, Any]],
    cat_shift_list: list[dict[str, Any]],
    images_dir: Path,
    as_of: str = "2026-12-24",
    target_sell_date: str | None = None,
    shortlist_k: int = 25,
    trend_pack: dict[str, Any] | None = None,
    enable_tier15_reranker: bool | None = None,
    m_oof: int = 60,
    k_core: int = 18,
    extract_flags_fn: Any = None,
    match_trend_fn: Any = None,
    enable_mcp_vel: bool = False,
    nmf_anchor: Any = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """Run Funnel Stage 1 + optional Tier 1.5 (2-Bucket Core/Discovery) -> Full-Parity 360° Dossiers (0% outcome leakage)."""
    use_legacy = os.environ.get("KBT_USE_LEGACY_DOSSIER", "0") == "1"
    if enable_tier15_reranker is None:
        enable_tier15_reranker = os.environ.get("KBT_ENABLE_TIER15_RERANKER", "0") == "1"

    total_in = len(pool_rows)
    non_veto = [r for r in pool_rows if not bool(r.get("vetoed"))]
    vetoed_count = total_in - len(non_veto)

    # Sort strictly by unclipped pre-sale rank score (fixes the score==100.0 tie bug!)
    non_veto_sorted = sorted(
        non_veto,
        key=lambda r: (float(r.get("raw_rank_score") or r.get("lgb_score") or 0.0), float(r.get("lgb_score") or 0.0)),
        reverse=True,
    )

    deduped = fuzzy_dedup_candidates(non_veto_sorted, sim_threshold=0.78)
    fuzzy_removed = len(non_veto_sorted) - len(deduped)

    formulas_map = {str(f.get("name")): f for f in formulas}
    cat_shift_map = {str(c.get("category")): c for c in cat_shift_list}

    # Build lightweight pre-sale candidate records for pool[:M_oof] (or [:shortlist_k] in legacy mode)
    try:
        from crawlora_backfill import load_crawlora_catalog
        crawlora_map = load_crawlora_catalog()
    except Exception:
        crawlora_map = {}

    eval_window = deduped[: max(shortlist_k, m_oof)] if enable_tier15_reranker else deduped[:shortlist_k]
    enriched_pool: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    hard_blocked_tier1 = 0

    for base_rank, row in enumerate(eval_window, start=1):
        pid = str(row.get("id"))
        title_s = str(row.get("name") or "")
        cat_s = str(row.get("category") or "Khác")
        price_f = round(float(row.get("gia_ban_tb") or 0.0), 2)
        m_pcs = re.search(r"(\d+)[- ]?(?:piece|pcs|pc\b)", title_s.lower())
        piece_cnt = int(m_pcs.group(1)) if m_pcs else 1

        pos_rules, neg_rules = match_rules_for_row(row, extracted_rules)
        matched_formulas = match_formulas_for_row(row, formulas_map)
        season = assess_seasonality(title_s, cat_s, as_of, cat_shift_map, target_sell_date=target_sell_date)
        vis = inspect_visual_asset(pid, images_dir, row.get("image_url"))

        pred_ret = float(row.get("pred_ret_pct") or 22.0)
        size_share = float(row.get("pred_size_share_pct") or 40.0)
        is_tight_fit = detect_tight_or_cup_fit(title_s)
        if is_tight_fit:
            size_share = max(size_share, 52.0)

        unit_econ = compute_unit_economics_guard(price_f, pred_ret, cost_usd=None, piece_count=piece_cnt)
        ext_tp = None
        flags_list = extract_flags_fn(title_s) if callable(extract_flags_fn) else []
        if callable(match_trend_fn):
            ext_tp = match_trend_fn(
                category=cat_s,
                extracted_flags=flags_list,
                title=title_s,
                as_of=as_of,
                trend_pack=trend_pack,
                price_usd=price_f,
                enable_mcp_vel=enable_mcp_vel,
            )

        crawl_rec = crawlora_map.get(pid)
        shein_crawlora = None
        if crawl_rec and crawl_rec.get("status") == "found":
            shein_crawlora = {
                "shein_us_retail_price_usd": crawl_rec.get("usd_price"),
                "comment_avg": crawl_rec.get("comment_avg"),
                "comment_count": crawl_rec.get("comment_count"),
                "sold_out": crawl_rec.get("sold_out"),
                "on_sale": crawl_rec.get("on_sale"),
                "category_name": crawl_rec.get("category_name"),
                "store_code": crawl_rec.get("store_code"),
                "detail_images_count": crawl_rec.get("detail_images_count"),
                "fetched_at": crawl_rec.get("fetched_at"),
            }

        policy_eval = evaluate_policy_tier(
            title=title_s,
            category=cat_s,
            price_usd=price_f,
            piece_count=piece_cnt,
            vetoed=False,
            veto_reasons=[],
            unit_economics=unit_econ,
            seasonality=season,
            neg_rules=neg_rules,
            matched_formulas=matched_formulas,
            has_image=vis["has_image"],
            external_trend_pulse=ext_tp,
            shein_crawlora=shein_crawlora,
        )

        gt_prov = (ext_tp or {}).get("source_provenance") or {
            "source": "google_trends_us_52w",
            "data_origin": "missing",
            "origin": "missing",
            "observed_at": as_of,
            "as_of": as_of,
            "coverage": 0.0,
            "freshness_days": None,
            "confidence": "low",
            "version": "signal-schema-v1",
        }
        mcp_prov = (ext_tp or {}).get("mcp_provenance") or {
            "source": "kbt_mcp_snapshot",
            "data_origin": "missing",
            "origin": "missing",
            "observed_at": as_of,
            "as_of": as_of,
            "coverage": 0.0,
            "freshness_days": None,
            "confidence": "low",
            "version": "signal-schema-v1",
        }
        fv_prov = (ext_tp or {}).get("fashion_vault_provenance") or {
            "source": "fashion_vault_shein_us",
            "data_origin": "missing",
            "origin": "missing",
            "observed_at": as_of,
            "as_of": as_of,
            "coverage": 0.0,
            "freshness_days": None,
            "confidence": "low",
            "version": "signal-schema-v1",
        }
        source_provenance = {
            "gt": gt_prov,
            "mcp": mcp_prov,
            "fashion_vault": fv_prov,
            "vlm": {
                "source": "local_product_image",
                "data_origin": "live_image" if vis["has_image"] else "missing_image",
                "origin": "live" if vis["has_image"] else "missing",
                "observed_at": as_of,
                "as_of": as_of,
                "coverage": 1.0 if vis["has_image"] else 0.0,
                "freshness_days": 0 if vis["has_image"] else None,
                "confidence": "high" if vis["has_image"] else "low",
                "version": "signal-schema-v1",
            },
            "economics": {
                "source": "kbt_unit_economics",
                "data_origin": unit_econ.get("mode", "target_cost_ceiling_estimate"),
                "origin": "exact" if unit_econ.get("source_cost_usd") is not None else "fallback",
                "observed_at": as_of,
                "as_of": as_of,
                "coverage": 1.0 if unit_econ.get("source_cost_usd") is not None else 0.5,
                "freshness_days": 0,
                "confidence": "high" if unit_econ.get("source_cost_usd") is not None else "low",
                "version": "signal-schema-v1",
            },
        }
        missing_ev: list[str] = []
        if not vis["has_image"]:
            missing_ev.append("MANUAL_VISUAL_CHECK_REQUIRED")
        if unit_econ.get("economics_status") == "ECONOMICS_UNKNOWN":
            missing_ev.append("ECONOMICS_UNKNOWN")
        if gt_prov.get("origin") in ("seasonal_prior", "fallback", "missing"):
            missing_ev.append(f"GT_{str(gt_prov.get('origin')).upper()}")

        dossier_obj: dict[str, Any] = {
            "ml_shortlist_rank": base_rank,
            "v2_base_rank": base_rank,
            "id": pid,
            "name": title_s,
            "category": cat_s,
            "brand": row.get("brand"),
            "price_usd": price_f,
            "price_band": row.get("price_band"),
            "piece_count": piece_cnt,
            "extracted_attributes": flags_list,
            "fuzzy_clones_merged": row.get("fuzzy_clones_merged", []),
            "stage1_veto": {"vetoed": False, "reasons": []},
            "quantitative_signals": {
                "v2_cascade_score_100": round(float(row.get("lgb_score") or 0.0), 1),
                "unclipped_rank_score": round(float(row.get("raw_rank_score") or row.get("lgb_score") or 0.0), 3),
                "predicted_return_risk_pct": round(pred_ret, 1),
                "predicted_size_issue_share_pct": round(size_share, 1),
                "is_tight_or_cup_fit": is_tight_fit,
                "knn_historical_twins": row.get("knn_top2", []),
            },
            "statistical_evidence": {
                "positive_rules_matched": pos_rules,
                "negative_rules_matched": neg_rules,
                "product_formulas_matched": matched_formulas,
            },
            "seasonality_and_timing": season,
            "multimodal_visual": {
                "has_image": vis["has_image"],
                "visual_status": vis["visual_status"],
                "image_path": vis["image_path"],
                "geekbi_reference_url": vis["geekbi_reference_url"],
                "image_meta": vis["image_meta"],
                "visual_hint": vis["visual_hint"],
                "_mime_type": vis["mime_type"],
                "_base64_data": vis["base64_data"],
            },
        }
        if not use_legacy:
            dossier_obj["unit_economics"] = unit_econ
            dossier_obj["price_sensitivity_sweep"] = build_batch_price_sweep(price_f, pred_ret, piece_count=piece_cnt)
            dossier_obj["neighborhood_return_post_mortem"] = build_batch_post_mortem(row.get("knn_top2", []))
            dossier_obj["policy_guard"] = policy_eval
            dossier_obj["source_provenance"] = source_provenance
            dossier_obj["missing_evidence"] = missing_ev
            if ext_tp is not None:
                dossier_obj["external_trend_pulse"] = ext_tp
            if shein_crawlora is not None:
                dossier_obj["shein_crawlora_evidence"] = shein_crawlora
            if nmf_anchor is not None:
                dossier_obj["nmf_style_anchor"] = nmf_anchor.score_item(title_s)

        outcome_obj = {
            "id": pid,
            "is_test": bool(row.get("is_test")),
            "actual_orders": int(row.get("actual_orders") or 0),
            "actual_net_orders": int(row.get("actual_net_orders") or 0),
            "actual_ret_eb_pct": float(row.get("actual_ret_eb_pct") or 0.0),
            "actual_label": row.get("actual_label", ""),
            "y_net_winner": int(row.get("y_net_winner") or 0),
            "y_return_trap": int(row.get("y_return_trap") or 0),
            "y_hit3": int(row.get("y_hit3") or 0),
        }
        enriched_pool.append((dossier_obj, outcome_obj, policy_eval))

    if enable_tier15_reranker:
        # Tier 1 Hard Block Gate (Calendar < 10d, Non-Apparel, Price < $12/$15)
        eligible = []
        for dos, out, pol in enriched_pool:
            if pol["policy_tier"] == "HARD_BLOCK":
                hard_blocked_tier1 += 1
                continue
            eligible.append((dos, out, pol))

        # Bucket 1: K_core (pure frozen V2 quantitative core, penalized only for structural RISK_PENALTY)
        def _core_key(t: tuple[dict[str, Any], dict[str, Any], dict[str, Any]]) -> float:
            d_i, _, p_i = t
            v2_s = float(d_i["quantitative_signals"]["v2_cascade_score_100"])
            pen = 6.0 if p_i["policy_tier"] == "RISK_PENALTY" else 0.0
            return v2_s - pen

        eligible_core_sorted = sorted(eligible, key=_core_key, reverse=True)
        k_c = min(k_core, shortlist_k, len(eligible_core_sorted))
        core_bucket = eligible_core_sorted[:k_c]
        core_ids = {t[0]["id"] for t in core_bucket}
        for t in core_bucket:
            t[0]["funnel_bucket"] = "K_core"

        # Bucket 2: K_discovery (rescue breakout/in-season items from #(k_c+1)..#M_oof)
        # Strict gop_y.md §3.1/§4.1/§4.2: ONLY live GT without CONFLICT/PEAKING may grant positive discovery score!
        k_d_slots = max(0, shortlist_k - len(core_bucket))
        disc_cands = []
        trend_only_candidates = 0
        trend_only_survived_policy = 0
        for d_i, o_i, p_i in eligible_core_sorted[k_c:]:
            gt_o = ((d_i.get("external_trend_pulse") or {}).get("source_provenance") or {}).get("origin", "missing")
            fv_o = ((d_i.get("external_trend_pulse") or {}).get("fashion_vault_provenance") or {}).get("origin", "missing")
            qm = ((d_i.get("external_trend_pulse") or {}).get("qar_metrics") or {})
            t_state = str(qm.get("trend_state") or "")
            tr_disc = max(0.0, float(qm.get("trend_discovery_bonus") or 0.0))
            mcp_disc = max(0.0, float(qm.get("mcp_discovery_bonus") or 0.0)) if enable_mcp_vel else 0.0
            fv_disc = max(0.0, float(qm.get("fv_discovery_bonus") or 0.0)) if fv_o == "live" else 0.0
            nmf_disc = max(0.0, float((d_i.get("nmf_style_anchor") or {}).get("nmf_discovery_bonus") or 0.0)) if nmf_anchor is not None else 0.0
            is_gt_live_valid = (gt_o == "live" and t_state not in ("CONFLICT", "PEAKING", "FALLBACK"))
            is_live_valid = is_gt_live_valid or (fv_o == "live" and fv_disc > 0.0 and t_state != "CONFLICT")
            if (tr_disc > 0.0 and is_gt_live_valid) or (fv_disc > 0.0 and fv_o == "live"):
                trend_only_candidates += 1
            if not p_i["allow_discovery_bucket"]:
                continue
            if float(d_i["quantitative_signals"]["predicted_return_risk_pct"]) > 28.5:
                continue
            if not is_live_valid:
                continue
            decay = float((d_i.get("seasonality_and_timing") or {}).get("lead_time_decay_factor") or 1.0)
            disc_score = ((tr_disc if is_gt_live_valid else 0.0) + fv_disc + mcp_disc + nmf_disc) * decay
            if disc_score > 0.0:
                if tr_disc > 0.0 or fv_disc > 0.0:
                    trend_only_survived_policy += 1
                disc_cands.append((disc_score, float(d_i["quantitative_signals"]["v2_cascade_score_100"]), d_i, o_i, p_i))

        disc_cands.sort(key=lambda x: (-x[0], -x[1]))
        disc_bucket = [(x[2], x[3], x[4]) for x in disc_cands[:k_d_slots]]
        for t in disc_bucket:
            t[0]["funnel_bucket"] = "K_discovery"

        # Fill any remaining slots up to shortlist_k from next-best core
        chosen = list(core_bucket) + list(disc_bucket)
        chosen_ids = {t[0]["id"] for t in chosen}
        for t in eligible_core_sorted:
            if len(chosen) >= shortlist_k:
                break
            if t[0]["id"] not in chosen_ids:
                t[0]["funnel_bucket"] = "K_core_fill"
                chosen.append(t)
                chosen_ids.add(t[0]["id"])

        dossiers = [t[0] for t in chosen]
        eval_outcomes = [t[1] for t in chosen]
    else:
        trend_only_candidates = 0
        trend_only_survived_policy = 0
        for t in enriched_pool:
            t[0]["funnel_bucket"] = "V2_legacy"
        dossiers = [t[0] for t in enriched_pool[:shortlist_k]]
        eval_outcomes = [t[1] for t in enriched_pool[:shortlist_k]]

    funnel_stats = {
        "input_pool": total_in,
        "vetoed_stage1": vetoed_count,
        "passed_stage1": len(non_veto),
        "fuzzy_clones_collapsed": fuzzy_removed,
        "unique_eligible": len(deduped),
        "hard_blocked_tier1": hard_blocked_tier1,
        "tier15_enabled": bool(enable_tier15_reranker),
        "shortlist_sent_to_agent": len(dossiers),
        "trend_only_candidates": trend_only_candidates,
        "trend_only_candidates_survived_policy": trend_only_survived_policy,
    }
    return dossiers, eval_outcomes, funnel_stats
