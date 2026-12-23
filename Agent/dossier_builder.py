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
import re
from datetime import date, datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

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


def assess_seasonality(title: str, category: str, as_of_str: str, cat_shift_map: dict[str, dict[str, Any]]) -> dict[str, Any]:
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

    return {
        "as_of": as_of.isoformat(),
        "holiday_tag": holiday_tag,
        "holiday_note": holiday_note,
        "category_trend_status": cat_status,
        "category_trend_diff_pp": round(diff_pp, 1),
        "seasonal_adjustment_hint": round(seasonal_bonus, 2),
    }


def inspect_visual_asset(product_id: str, images_dir: Path, image_url: str | None = None) -> dict[str, Any]:
    """Check local multimodal image file in Agent/images/<id>.* (or external image_url)."""
    images_dir.mkdir(parents=True, exist_ok=True)
    found_path: Path | None = None
    for ext in (".jpg", ".jpeg", ".png", ".webp"):
        p = images_dir / f"{product_id}{ext}"
        if p.exists() and p.stat().st_size > 0:
            found_path = p
            break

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
            "visual_hint": f"Chưa có file ảnh tại Agent/images/{product_id}.jpg — mở link GeekBI để kiểm tra ảnh thật trước khi duyệt.",
        }

    mime, _ = mimetypes.guess_type(str(found_path))
    mime = mime or "image/jpeg"
    raw_bytes = found_path.read_bytes()
    b64 = base64.b64encode(raw_bytes).decode("ascii")

    meta: dict[str, Any] = {"file_size_kb": round(len(raw_bytes) / 1024.0, 1)}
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
        "visual_hint": f"Đã nạp ảnh sản phẩm ({found_path.name}, {meta['file_size_kb']} KB) cho VLM kiểm định thị giác.",
    }


def build_shortlist_dossiers(
    pool_rows: list[dict[str, Any]],
    extracted_rules: list[dict[str, Any]],
    formulas: list[dict[str, Any]],
    cat_shift_list: list[dict[str, Any]],
    images_dir: Path,
    as_of: str = "2026-12-22",
    shortlist_k: int = 25,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """Run Funnel Stage 1+2 filtering -> Fuzzy Dedup -> Top-K 360° Dossiers (zero outcome leakage)."""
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
    shortlist = deduped[:shortlist_k]

    formulas_map = {str(f.get("name")): f for f in formulas}
    cat_shift_map = {str(c.get("category")): c for c in cat_shift_list}

    dossiers: list[dict[str, Any]] = []
    eval_outcomes: list[dict[str, Any]] = []

    for rank_idx, row in enumerate(shortlist, start=1):
        pid = str(row.get("id"))
        pos_rules, neg_rules = match_rules_for_row(row, extracted_rules)
        matched_formulas = match_formulas_for_row(row, formulas_map)
        season = assess_seasonality(row.get("name", ""), row.get("category", ""), as_of, cat_shift_map)
        vis = inspect_visual_asset(pid, images_dir, row.get("image_url"))

        pred_ret = float(row.get("pred_ret_pct") or 22.0)
        size_share = float(row.get("pred_size_share_pct") or 40.0)
        low_t = str(row.get("name", "")).lower()
        is_tight_fit = bool(re.search(r"bodycon|corset|bustier|shapewear|fitted|tight|underwire|\bmini\b|jumpsuit|bodysuit", low_t))
        if is_tight_fit:
            size_share = max(size_share, 52.0)

        # Pure Pre-Sale Dossier (safe to send to Multimodal LLM/Agent)
        dossiers.append({
            "ml_shortlist_rank": rank_idx,
            "id": pid,
            "name": row.get("name"),
            "category": row.get("category"),
            "brand": row.get("brand"),
            "price_usd": round(float(row.get("gia_ban_tb") or 0.0), 2),
            "price_band": row.get("price_band"),
            "fuzzy_clones_merged": row.get("fuzzy_clones_merged", []),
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
        })

        # Strictly separated outcome record (ONLY used for holdout benchmark scoring AFTER Agent finishes)
        eval_outcomes.append({
            "id": pid,
            "is_test": bool(row.get("is_test")),
            "actual_orders": int(row.get("actual_orders") or 0),
            "actual_net_orders": int(row.get("actual_net_orders") or 0),
            "actual_ret_eb_pct": float(row.get("actual_ret_eb_pct") or 0.0),
            "actual_label": row.get("actual_label", ""),
            "y_net_winner": int(row.get("y_net_winner") or 0),
            "y_return_trap": int(row.get("y_return_trap") or 0),
            "y_hit3": int(row.get("y_hit3") or 0),
        })

    funnel_stats = {
        "input_pool": total_in,
        "vetoed_stage1": vetoed_count,
        "passed_stage1": len(non_veto),
        "fuzzy_clones_collapsed": fuzzy_removed,
        "unique_eligible": len(deduped),
        "shortlist_sent_to_agent": len(dossiers),
    }
    return dossiers, eval_outcomes, funnel_stats
