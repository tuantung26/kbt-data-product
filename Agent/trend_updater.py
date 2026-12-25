"""KBT-TrendPulse: 3-Source Decoupled Trend & Pain-Point Engine.

Combines the best verified mechanisms from our 9-paper synthesis:
  1. Source 1 — Google Trends 52-Week US + Global (`KeyTrend` + `GTM-Transformer` + `Snapchat`):
       - Fetches 52 weeks of weekly interest via SerpApi (if SERPAPI_API_KEY in `.env`) or
         `pytrends` (with certifi SSL + polite rate limiting + multi-sample averaging).
       - Compresses 52w series into 6 compact metrics (NEVER feeding 52 raw cols to GBDT):
           * `gt_recent_4w` (current US heat)
           * `gt_yoy_lead` (GTM-Transformer lag 30-52w / target-wear-window YoY proxy!)
           * `gt_yoy_ratio` (this year vs same window last year)
           * `gt_wow_growth` (week-over-week growth %)
           * `gt_multiscale_burst` (Snapchat Weighted Harmonic Mean over N in {4, 8, 16}w)
           * `gt_entropy` (StreetStyle 12-month Shannon entropy: Evergreen vs Seasonal Spike)
       - Assigns Fashion-Forward lifecycle tag:
           BREAKOUT_TRENDING | RISING_SEASONAL | CLASSIC_EVERGREEN | FADING_STALE | OFF_SEASON
  2. Source 2 — External Market Articles & US Customer Discussions (`Snapchat` + Pain-Point RAG):
       - Reads all drop-in `.md`/`.txt` files in `C:\dataproduct\knowledge_base\`.
       - Queries Tavily (`TAVILY_API_KEY`) or Serper (`SERPER_API_KEY`) if configured in `.env`,
         PLUS Reddit public JSON (`r/femalefashionadvice`, `r/MidsizeFashion`) with zero-key fallback.
       - Compresses into clean 3-column Pain-Point Triplets (`Aspect -> Pain Point -> Check/Hook`)
         and `hot_micro_trends_now` / `fading_or_saturated` / `seasonal_seo_seeds` via LLM.
  3. Source 3 — Internal KBT Style Momentum (`engine_data.js` 5-week category shifts + EXP smoothing).

Outputs:
  - `Agent/seasonal_trend_packs.json` (compact, auditable, consumed in <1ms per SKU by Live/Batch Infer)
  - Also exposes `run_adaptive_micro_search(...)` for Step 2.5 Adaptive RAG on novel OOD products.
"""
from __future__ import annotations
import argparse
import json
import math
import os
import re
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(r"C:\dataproduct")
AGENT_DIR = ROOT / "Agent"
KB_DIR = ROOT / "knowledge_base"
PROTO_DIR = ROOT / "prototype_results"
OUT_DIR = AGENT_DIR / "outputs"
REGISTRY_PATH = AGENT_DIR / "trend_keyword_registry.json"
PACK_PATH = AGENT_DIR / "seasonal_trend_packs.json"

if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

from multimodal_judge import (
    extract_json_object,
    get_ssl_context,
    load_dotenv_vars,
    normalize_chat_endpoint,
    resolve_model_id,
)


# ---------------------------------------------------------------- 1. US Retail & Weather Lead-Time Calendar (12 months)
def compute_us_target_wear_window(as_of_str: str, lead_days: int = 16) -> dict[str, Any]:
    """Shift decision date forward by ~16 days (US shipping + video ramp) to identify the true shopping window."""
    try:
        as_of = date.fromisoformat(as_of_str)
    except ValueError:
        as_of = date.today()
    wear_start = as_of + timedelta(days=lead_days)
    wear_end = wear_start + timedelta(days=30)
    m = wear_start.month
    d = wear_start.day

    if (m == 12 and d >= 26) or m == 1 or (m == 2 and d <= 10):
        window_name = "VALENTINE_PREP_AND_WINTER_LAYERING"
        themes = ["Valentine's Day / Date Night (Feb 14)", "Galentine's Party", "Winter Layering (Mesh/Knit)", "Winter Resort / Cruise Escape"]
        avoid = ["Christmas / Santa / Xmas prints (trễ hạn ship)", "Halloween costumes"]
    elif (m == 2 and d > 10) or m == 3:
        window_name = "SPRING_BREAK_AND_EARLY_SPRING"
        themes = ["Spring Break / Resort / Vacation", "St. Patrick's Day", "Coachella / Festival Prep", "Transitional Floral & Light Layers"]
        avoid = ["Heavy Christmas/Velvet winter party", "Valentine heart-specific prints"]
    elif m in (4, 5):
        window_name = "PROM_WEDDING_GUEST_AND_GRADUATION"
        themes = ["Prom & Graduation Dresses", "Spring Wedding Guest", "Summer Vacation Early Prep", "Pastel / Floral / Satin Midi"]
        avoid = ["Heavy winter sweaters / faux fur"]
    elif m in (6, 7):
        window_name = "PEAK_SUMMER_VACATION_AND_FESTIVAL"
        themes = ["Beach / Swimwear / Resort", "4th of July", "Summer Clubwear & Mini Dresses", "Lightweight Breathable Sets"]
        avoid = ["Long sleeve heavy knits / velvet"]
    elif m == 8 or (m == 9 and d <= 20):
        window_name = "BACK_TO_CAMPUS_FALL_AND_EARLY_HALLOWEEN"
        themes = ["Fall Transition Layering", "Homecoming Dresses", "Early Halloween Costume Prep (Oct 31)"]
        avoid = ["Peak summer beach cover-ups"]
    elif (m == 9 and d > 20) or (m == 10 and d <= 18):
        window_name = "PEAK_HALLOWEEN_AND_FALL_PARTY"
        themes = ["Halloween Costumes & Gothic/Dark", "Fall Going-Out Mesh/Leather", "Early Holiday Party Prep"]
        avoid = ["Summer resort swimwear"]
    else:
        window_name = "BLACK_FRIDAY_HOLIDAY_PARTY_AND_NYE"
        themes = ["Thanksgiving / Black Friday", "Christmas & Holiday Sequin Party", "NYE Clubwear", "Winter Velvet / Plush / Satin"]
        avoid = ["Halloween costumes (đã qua mùa)", "Summer beachwear"]

    return {
        "as_of": as_of.isoformat(),
        "lead_time_days": lead_days,
        "target_wear_start": wear_start.isoformat(),
        "target_wear_end": wear_end.isoformat(),
        "window_code": window_name,
        "active_themes": themes,
        "avoid_themes": avoid,
    }


# ---------------------------------------------------------------- 2. Snapchat Multi-Scale Burst + GTM 52w YoY + StreetStyle Entropy
def compute_6_trend_metrics(weekly_series: list[float], lead_weeks: int = 2, lam: float = 0.08) -> dict[str, Any]:
    """Compress a 52-week weekly series into 6 compact, leak-free metrics (KeyTrend + GTM + Snapchat + StreetStyle)."""
    arr = np.array([max(0.0, float(x)) for x in weekly_series], dtype=float)
    n = len(arr)
    if n < 8 or float(arr.max()) <= 0.0:
        return {
            "gt_recent_4w": 0.0,
            "gt_yoy_lead": 0.0,
            "gt_yoy_ratio": 1.0,
            "gt_wow_growth_pct": 0.0,
            "gt_multiscale_burst": 1.0,
            "gt_entropy": 1.0,
            "lifecycle": "CLASSIC_EVERGREEN",
        }

    recent_4w = float(arr[-4:].mean())
    prev_4w = float(arr[-8:-4].mean()) if n >= 8 else recent_4w
    wow_pct = ((arr[-1] - arr[-2]) / max(5.0, arr[-2])) * 100.0 if n >= 2 else 0.0

    # GTM-Transformer YoY Lead Window: same target wear window 1 year ago (~44-52w ago, shifted by lead_weeks)
    if n >= 48:
        # Target wear window is `lead_weeks` ahead -> 1 year ago corresponds to indices [lead_weeks : lead_weeks+5]
        yoy_slice = arr[lead_weeks : min(n, lead_weeks + 5)]
        same_4w_last_yr = float(arr[:4].mean())
        yoy_lead = float(yoy_slice.mean()) if len(yoy_slice) else same_4w_last_yr
    else:
        same_4w_last_yr = prev_4w
        yoy_lead = recent_4w
    yoy_ratio = (recent_4w + 5.0) / (same_4w_last_yr + 5.0)

    # Snapchat Eq. 1-4: Multi-Scale Burst Detection (Weighted Harmonic Mean across N in {4, 8, 16} weeks)
    u_smooth = np.convolve(arr, np.ones(2) / 2.0, mode="same")
    u_now = float(u_smooth[-1])
    lifts = []
    weights = []
    for win_n in (4, 8, 16):
        if n <= win_n + 2:
            continue
        # Moving max of window win_n ending at each historical step i before t-1
        moving_maxes = [float(u_smooth[max(0, i - win_n + 1) : i + 1].max()) for i in range(n - win_n - 1, n - 1)]
        base_max_avg = float(np.mean(moving_maxes)) if moving_maxes else max(1.0, u_now)
        lift_n = (u_now + 2.0) / (base_max_avg + 2.0)
        lifts.append(max(0.15, lift_n))
        weights.append(math.exp(-lam * win_n))
    if lifts:
        burst_score = float(sum(weights) / sum(w / l for w, l in zip(weights, lifts)))
    else:
        burst_score = 1.0

    # StreetStyle Normalized 12-Month Shannon Entropy in [0, 1]
    bins_12 = np.array_split(arr, min(12, n))
    b_sums = np.array([b.sum() for b in bins_12], dtype=float)
    tot_b = float(b_sums.sum())
    if tot_b > 0 and len(b_sums) > 1:
        probs = b_sums / tot_b
        probs = probs[probs > 0]
        ent = float(-np.sum(probs * np.log(probs)) / math.log(len(b_sums)))
    else:
        ent = 1.0

    # Fashion-Forward Style Lifecycle Classification
    if burst_score >= 1.18 and recent_4w >= 25.0:
        lifecycle = "BREAKOUT_TRENDING"
    elif (burst_score >= 1.04 or yoy_lead >= 55.0) and recent_4w >= 20.0:
        lifecycle = "RISING_SEASONAL"
    elif ent >= 0.88 and recent_4w >= 25.0:
        lifecycle = "CLASSIC_EVERGREEN"
    elif recent_4w < 15.0 and yoy_lead < 20.0:
        lifecycle = "OFF_SEASON"
    elif burst_score < 0.85 and wow_pct < 0.0:
        lifecycle = "FADING_STALE"
    else:
        lifecycle = "CLASSIC_EVERGREEN"

    return {
        "gt_recent_4w": round(recent_4w, 1),
        "gt_yoy_lead": round(yoy_lead, 1),
        "gt_yoy_ratio": round(yoy_ratio, 2),
        "gt_wow_growth_pct": round(wow_pct, 1),
        "gt_multiscale_burst": round(burst_score, 3),
        "gt_entropy": round(ent, 3),
        "lifecycle": lifecycle,
    }


# ---------------------------------------------------------------- 3. Source 1 Fetcher: Google Trends 52w (SerpApi / PyTrends / Fallback)
def fetch_gt_via_serpapi(keyword: str, api_key: str, geo: str = "US") -> list[float] | None:
    params = urllib.parse.urlencode({
        "engine": "google_trends",
        "q": keyword,
        "geo": geo,
        "date": "today 12-m",
        "data_type": "TIMESERIES",
        "api_key": api_key,
    })
    url = f"https://serpapi.com/search.json?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, context=get_ssl_context(), timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        pts = data.get("interest_over_time", {}).get("timeline_data", [])
        vals = [float(p["values"][0]["extracted_value"]) for p in pts if p.get("values")]
        return vals if len(vals) >= 12 else None
    except Exception:
        return None


def fetch_gt_batch_pytrends(keywords: list[str], geo: str = "US", samples: int = 2) -> dict[str, list[float]]:
    """Fetch 52w weekly Google Trends via pytrends with certifi TLS & multi-sample averaging (GTM-Transformer)."""
    results: dict[str, list[list[float]]] = {k: [] for k in keywords}
    try:
        import certifi
        from pytrends.request import TrendReq
    except Exception:
        return {}

    # Batch in groups of 5 (Google Trends API limit)
    for s_idx in range(samples):
        try:
            pytr = TrendReq(
                hl="en-US",
                tz=300,
                timeout=(8, 18),
                requests_args={"verify": certifi.where()},
            )
            for i in range(0, len(keywords), 5):
                chunk = keywords[i : i + 5]
                try:
                    pytr.build_payload(chunk, cat=185, timeframe="today 12-m", geo=geo)  # cat=185 Fashion & Style
                    df = pytr.interest_over_time()
                    if df is not None and not df.empty:
                        for kw in chunk:
                            if kw in df.columns:
                                results[kw].append([float(v) for v in df[kw].values])
                    time.sleep(1.8)
                except Exception as exc:
                    if "429" in str(exc):
                        # Stop politely if Google Trends rate-limits this IP
                        return {k: list(np.mean(v, axis=0)) for k, v in results.items() if v}
                    time.sleep(1.2)
        except Exception:
            break

    averaged: dict[str, list[float]] = {}
    for kw, runs in results.items():
        if runs:
            min_len = min(len(r) for r in runs)
            trimmed = [r[-min_len:] for r in runs]
            averaged[kw] = [round(float(x), 1) for x in np.mean(trimmed, axis=0)]
    return averaged


def fallback_seasonal_series(season_type: str, target_month: int) -> list[float]:
    """Deterministic US fashion seasonal baseline curve (52 weeks) ONLY used if live GT API is rate-limited (HTTP 429)."""
    # Peak months by season_type in US women's fashion
    peak_map = {
        "valentine_peak": (1, 2),
        "evergreen_valentine": (1, 2, 11, 12),
        "winter_spring": (1, 2, 3, 11, 12),
        "valentine_spring": (2, 3, 4, 5),
        "valentine_winter": (1, 2, 11, 12),
        "holiday_party": (11, 12, 1),
        "fall_winter": (9, 10, 11, 12, 1),
        "spring_summer": (3, 4, 5, 6, 7),
        "summer_spring": (4, 5, 6, 7, 8),
        "formal_prom": (3, 4, 5, 6),
        "halloween_only": (9, 10),
        "evergreen_roleplay": (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12),
        "evergreen_party": (1, 2, 5, 6, 10, 11, 12),
        "evergreen_gift": (1, 2, 11, 12),
        "evergreen": (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12),
    }
    peaks = peak_map.get(season_type, (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12))
    # Build 52-week synthetic seasonality curve ending at target_month
    vals = []
    for w in range(52):
        # Map week index 0..51 to calendar month ending at target_month
        m_est = ((target_month - 1 - (51 - w) // 4.33) % 12) + 1
        dist = min(min(abs(m_est - pm), 12 - abs(m_est - pm)) for pm in peaks)
        if len(peaks) >= 10:
            v = 62.0 + 6.0 * math.sin(w / 8.0)
        elif season_type == "halloween_only":
            v = 88.0 * math.exp(-0.7 * dist * dist) + 4.0
        else:
            v = 72.0 * math.exp(-0.28 * dist * dist) + 18.0
        vals.append(round(v, 1))
    return vals


# ---------------------------------------------------------------- 4. Source 2 Fetcher: Knowledge Base + Reddit Public JSON + Tavily/Serper
def read_knowledge_base_files() -> list[dict[str, str]]:
    KB_DIR.mkdir(parents=True, exist_ok=True)
    docs = []
    for p in sorted(KB_DIR.glob("*")):
        if p.is_file() and p.suffix.lower() in (".md", ".txt"):
            txt = p.read_text(encoding="utf-8", errors="replace").strip()
            if txt:
                docs.append({"source": f"knowledge_base/{p.name}", "content": txt[:6000]})
    return docs


def fetch_reddit_us_fashion_snippets(subreddits: tuple[str, ...] = ("femalefashionadvice", "MidsizeFashion")) -> list[dict[str, str]]:
    """Zero-key public Reddit JSON fetcher for real US women's fashion discussions & pain points."""
    snippets: list[dict[str, str]] = []
    for sub in subreddits:
        url = f"https://www.reddit.com/r/{sub}/top.json?t=month&limit=10"
        req = urllib.request.Request(url, headers={"User-Agent": "KBT-TrendPulse/1.0 (fashion research)"})
        try:
            with urllib.request.urlopen(req, context=get_ssl_context(), timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            for child in data.get("data", {}).get("children", []):
                post = child.get("data", {})
                title = str(post.get("title") or "").strip()
                body = str(post.get("selftext") or "").strip()[:300]
                if title and not post.get("stickied"):
                    snippets.append({
                        "source": f"reddit/r/{sub}",
                        "title": title,
                        "snippet": body,
                        "score": int(post.get("score") or 0),
                    })
        except Exception:
            continue
    return snippets[:16]


def fetch_web_search_articles(queries: list[str], env: dict[str, str]) -> list[dict[str, str]]:
    """Fetch clean web articles/discussions via Tavily or Serper if API keys exist in `.env`."""
    tavily_key = env.get("TAVILY_API_KEY")
    serper_key = env.get("SERPER_API_KEY")
    results: list[dict[str, str]] = []

    if tavily_key:
        for q in queries:
            body = json.dumps({"api_key": tavily_key, "query": q, "search_depth": "basic", "max_results": 4}).encode("utf-8")
            req = urllib.request.Request("https://api.tavily.com/search", data=body, headers={"Content-Type": "application/json"}, method="POST")
            try:
                with urllib.request.urlopen(req, context=get_ssl_context(), timeout=15) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                for it in data.get("results", []):
                    results.append({
                        "source": it.get("url", "tavily"),
                        "title": str(it.get("title") or ""),
                        "snippet": str(it.get("content") or "")[:450],
                    })
            except Exception:
                continue
    elif serper_key:
        for q in queries:
            body = json.dumps({"q": q, "gl": "us", "num": 4}).encode("utf-8")
            req = urllib.request.Request(
                "https://google.serper.dev/search",
                data=body,
                headers={"Content-Type": "application/json", "X-API-KEY": serper_key},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, context=get_ssl_context(), timeout=15) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                for it in data.get("organic", []):
                    results.append({
                        "source": it.get("link", "serper"),
                        "title": str(it.get("title") or ""),
                        "snippet": str(it.get("snippet") or "")[:400],
                    })
            except Exception:
                continue
    return results


# ---------------------------------------------------------------- 5. LLM Trend & Pain-Point Compiler Agent (Zero-Noise Compression)
COMPILER_RUBRIC_VI = """Bạn là Trend & Pain-Point Compiler Agent của KBT (thời trang nữ SHEIN US bán trên TikTok Shop US).
Nhiệm vụ: Nén dữ liệu từ (1) Lịch bán lẻ Mỹ có trừ hao ship, (2) Điểm Google Trends 52 tuần, (3) Tài liệu knowledge_base & thảo luận Reddit/Web Mỹ thành gói tri thức SIÊU GỌN cho từng danh mục để các Agent chấm mẫu sử dụng (tuyệt đối không viết dài lan man).

Trả về ĐÚNG 1 ĐỐI TƯỢNG JSON HỢP LỆ theo cấu trúc:
{
  "by_category": {
    "Áo": {
      "hot_micro_trends_now": ["3-4 micro-trend đang lên tại Mỹ cho cửa sổ mục tiêu"],
      "fading_or_saturated": ["2-3 kiểu đã nguội hoặc bão hòa"],
      "pain_point_triplets": [
        {"aspect": "tên chi tiết thiết kế", "pain_point_vi": "nỗi đau thật của khách nữ Mỹ", "visual_check_and_hook_vi": "cần soi gì trên ảnh & hook tiếng Anh hóa giải"}
      ],
      "seasonal_seo_seeds": ["5 cụm từ khóa SEO tiếng Anh bản địa khách Mỹ đang tìm"]
    },
    "Váy liền": { ... },
    "Bộ đồ (set)": { ... },
    "Nội y / đồ ngủ": { ... },
    "Hóa trang": { ... },
    "Jumpsuit / romper": { ... },
    "Bodysuit": { ... }
  }
}"""


def compile_category_packs_with_llm(
    window_info: dict[str, Any],
    kw_metrics: list[dict[str, Any]],
    kb_docs: list[dict[str, str]],
    reddit_posts: list[dict[str, str]],
    web_articles: list[dict[str, str]],
    env: dict[str, str],
) -> tuple[dict[str, Any], str]:
    api_key = env.get("FPT_API_KEY") or env.get("OPENAI_API_KEY")
    if not api_key:
        return build_deterministic_category_packs(window_info, kw_metrics), "deterministic_compiler"

    base_url = env.get("FPT_BASE_URL") if env.get("FPT_API_KEY") else env.get("OPENAI_BASE_URL")
    endpoint = normalize_chat_endpoint(base_url or "https://token-api.fpt.ai/v1/chat/completions")
    req_model = env.get("FPT_MODEL") or env.get("KBT_VLM_MODEL") or "DeepSeek-V4.1-Flash"
    resolved_model, _ = resolve_model_id(req_model, endpoint, api_key)

    compact_input = {
        "target_wear_window": window_info,
        "google_trends_top_signals": [
            {
                "keyword": k["keyword"],
                "category": k["category"],
                "lifecycle": k["metrics"]["lifecycle"],
                "burst": k["metrics"]["gt_multiscale_burst"],
                "yoy_lead": k["metrics"]["gt_yoy_lead"],
                "recent_4w": k["metrics"]["gt_recent_4w"],
            }
            for k in kw_metrics
        ],
        "knowledge_base_excerpts": kb_docs,
        "reddit_us_fashion_discussions": reddit_posts[:12],
        "web_trend_articles": web_articles[:10],
    }

    payload: dict[str, Any] = {
        "model": resolved_model,
        "temperature": 0.15,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": COMPILER_RUBRIC_VI},
            {"role": "user", "content": json.dumps(compact_input, ensure_ascii=False, indent=2)},
        ],
    }
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}", "User-Agent": "Mozilla/5.0"}
    try:
        req = urllib.request.Request(endpoint, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        with urllib.request.urlopen(req, context=get_ssl_context(), timeout=75) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        parsed = extract_json_object(data["choices"][0]["message"]["content"])
        if isinstance(parsed.get("by_category"), dict) and len(parsed["by_category"]) >= 4:
            return parsed["by_category"], f"llm_compiler ({resolved_model})"
    except Exception as exc:
        print(f"[TrendPulse] LLM compiler fallback ({exc})")
    return build_deterministic_category_packs(window_info, kw_metrics), "deterministic_compiler_fallback"


def build_deterministic_category_packs(window_info: dict[str, Any], kw_metrics: list[dict[str, Any]]) -> dict[str, Any]:
    """Structured offline fallback extracted directly from our curated US Women's Fashion knowledge base."""
    return {
        "Áo": {
            "hot_micro_trends_now": ["Floral/Jacquard Mesh Mock-Neck Layering Tops", "Burgundy/Black Satin Lace Trim Going-Out Tops", "Corset/Bustier Date-Night Tops"],
            "fading_or_saturated": ["Basic plain cotton tees", "Heavy Christmas graphic sweaters"],
            "pain_point_triplets": [
                {"aspect": "Chất liệu: Satin / Ren (lace)", "pain_point_vi": "Satin mỏng dễ dính điện tĩnh, nhăn khi ship xa và lộ nội y nếu không có 2 lớp ngực.", "visual_check_and_hook_vi": "Soi ảnh xem có lót ngực/dây tăng đơ; dùng hook 'double-lined silky satin, bra-friendly'."},
                {"aspect": "Chất liệu: Lưới / xuyên thấu + Cổ cao", "pain_point_vi": "Cổ lưới cứng gây ngứa, nách chật form châu Á và quá xuyên thấu khi mặc ban ngày.", "visual_check_and_hook_vi": "Ưu tiên hoa jacquard/bèo che ngực; dùng hook 'soft stretchy non-itchy floral mesh'."},
            ],
            "seasonal_seo_seeds": ["date night satin lace top", "floral mesh layering top", "valentine going out blouse", "draped asymmetrical top", "stretchy mock neck mesh"],
        },
        "Váy liền": {
            "hot_micro_trends_now": ["Ruched Bodycon Mini Dresses (Burgundy/Black)", "Satin Lace Trim Slip Midi for Valentine's", "Long-Sleeve Mesh/Velvet Going-Out Dresses"],
            "fading_or_saturated": ["Plain sleeveless solid mini dresses priced >$38", "Christmas-specific prints"],
            "pain_point_triplets": [
                {"aspect": "Độ dài: Mini / ngắn + Dáng ôm", "pain_point_vi": "Khách Mỹ cao 1m63-1m68 sợ váy mini quá ngắn khi ngồi và vải mỏng lộ bụng dưới.", "visual_check_and_hook_vi": "Ưu tiên nhún eo che bụng (`ruched waist`); bắt buộc ghi chiều dài inch + số đo người mẫu."},
                {"aspect": "Độ dài: Maxi / Xẻ tà / Dự tiệc", "pain_point_vi": "Hoàn 43%-51% do mặc 1 lần đi tiệc rồi trả hoặc dài quệt đất với khách Petite.", "visual_check_and_hook_vi": "Tránh nhập ôm tồn kho; ghi rõ chiều cao phù hợp (Petite vs Regular)."},
            ],
            "seasonal_seo_seeds": ["valentine date night dress", "ruched tummy flattering mini dress", "burgundy satin slip midi", "winter clubbing bodycon dress", "stretchy cocktail mini dress"],
        },
        "Bộ đồ (set)": {
            "hot_micro_trends_now": ["Matching Clubwear Two-Piece Sets ($25-$40)", "Soft Knit Lounge/Travel Two-Piece Sets"],
            "fading_or_saturated": ["Plain minimalist basic skirt sets priced $45-$60 (Veto 0/20)"],
            "pain_point_triplets": [
                {"aspect": "Bộ 2 món Top + Mini Skirt", "pain_point_vi": "Lệch tỷ lệ trên-dưới (áo vừa nhưng váy chật hông/quá ngắn với dáng khách Mỹ).", "visual_check_and_hook_vi": "Bắt buộc tách bảng size inch riêng cho Top và Skirt; ưu tiên cạp chun co giãn."},
            ],
            "seasonal_seo_seeds": ["matching two piece going out set", "cozy knit travel set", "date night skirt set", "stretchy waist two piece outfit", "petite friendly matching set"],
        },
        "Nội y / đồ ngủ": {
            "hot_micro_trends_now": ["Burgundy & Red Satin/Lace Babydoll Sets (Valentine Peak)", "Soft Lace Trim Pajama Gift Sets"],
            "fading_or_saturated": ["Ultra-cheap <$9 thin mesh pieces with poor stitching"],
            "pain_point_triplets": [
                {"aspect": "Cúp ngực & Ren nội y", "pain_point_vi": "Chật vòng ngực/cúp cứng không khớp cup C/D Mỹ và ren thô gây ngứa.", "visual_check_and_hook_vi": "Kiểm tra dây tăng đơ lưng; ghi rõ quy đổi cup A/B/C/D Mỹ."},
            ],
            "seasonal_seo_seeds": ["valentine satin lace lingerie", "romantic burgundy babydoll set", "adjustable strap lace nightgown", "silky bridal pajama set", "plus friendly stretch lace"],
        },
        "Hóa trang": {
            "hot_micro_trends_now": ["Evergreen Roleplay Zipper Outfits (Police/Nurse/Maid)", "Clubwear Cosplay Bodysuits"],
            "fading_or_saturated": ["Pure Halloween pumpkin/witch/skeleton costumes (off-season)"],
            "pain_point_triplets": [
                {"aspect": "Khóa kéo & Độ dài thân (Torso)", "pain_point_vi": "Kẹt khóa kéo ngực và thân bodysuit bị ngắn với người cao >5'6\".", "visual_check_and_hook_vi": "Ghi rõ chiều dài vai-đáy (torso inches) và liệt kê phụ kiện đi kèm."},
            ],
            "seasonal_seo_seeds": ["zipper roleplay party outfit", "stretchy cosplay bodysuit set", "clubwear costume with belt", "valentine roleplay lingerie", "true to US size cosplay"],
        },
        "Jumpsuit / romper": {
            "hot_micro_trends_now": ["Zipper Bodycon Going-Out Jumpsuits", "Sequin/Sparkle Party Jumpsuits"],
            "fading_or_saturated": ["Summer floral beach rompers"],
            "pain_point_triplets": [
                {"aspect": "Chiều dài thân Jumpsuit", "pain_point_vi": "Dễ bị căng đáy (camel toe / short torso) ở khách Mỹ cao.", "visual_check_and_hook_vi": "Ghi rõ inseam + torso length (inch), khuyên lên 1 size nếu lưng dài."},
            ],
            "seasonal_seo_seeds": ["zipper snatched party jumpsuit", "tall friendly bodycon catsuit", "date night club jumpsuit", "stretchy sculpted romper", "winter going out jumpsuit"],
        },
        "Bodysuit": {
            "hot_micro_trends_now": ["Snatched Double-Lined Sculpting Bodysuits"],
            "fading_or_saturated": ["Basic long-sleeve ribbed bodysuits (Veto 0/19)", "Generic low-price lace bodysuits (0/18)"],
            "pain_point_triplets": [
                {"aspect": "Khuy bấm đáy & Độ xuyên thấu", "pain_point_vi": "Khuy bấm đáy dễ bung và vải mỏng nhìn xuyên thấu.", "visual_check_and_hook_vi": "Chỉ chọn nếu có ảnh cận 2 lớp vải dày dặn & khuy kim loại chắc chắn."},
            ],
            "seasonal_seo_seeds": ["double lined sculpting bodysuit", "snatched waist going out bodysuit", "square neck seamless bodysuit", "tummy control shaping bodysuit", "non-sheer layering bodysuit"],
        },
    }


# ---------------------------------------------------------------- 6. Step 2.5 Adaptive On-Demand Micro-Search (for Novel OOD Items)
def run_adaptive_micro_search(title: str, visual_keywords: str, category: str) -> dict[str, Any]:
    """On-demand lightweight micro-search triggered ONLY when KNN similarity < 22% (novel niche)."""
    env = load_dotenv_vars()
    q_seed = (visual_keywords or title).strip()
    short_q = " ".join(q_seed.split()[:6])
    queries = [
        f"{short_q} women fashion review fit issues reddit",
        f"{short_q} TikTok Shop US trend",
    ]
    articles = fetch_web_search_articles(queries, env)
    return {
        "triggered": True,
        "queries_used": queries,
        "articles_found": len(articles),
        "snippets": articles[:4],
        "note_vi": (
            f"Đã tự kích hoạt Adaptive Search tìm thêm {len(articles)} bài viết/thảo luận cho ngách mới."
            if articles
            else "Đã sinh query tìm kiếm cho ngách mới (cần thêm TAVILY_API_KEY hoặc SERPER_API_KEY vào .env để kéo bài viết web tự động)."
        ),
    }


# ---------------------------------------------------------------- 7. Main Orchestrator (`update_trend_packs`)
def update_trend_packs(as_of: str = "2026-12-24", skip_live_gt: bool = False, use_llm_compiler: bool = True) -> dict[str, Any]:
    t0 = time.time()
    env = load_dotenv_vars()
    window_info = compute_us_target_wear_window(as_of, lead_days=16)
    target_month = date.fromisoformat(window_info["target_wear_start"]).month

    registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    kw_defs = registry.get("keywords", [])
    kw_list = [k["keyword"] for k in kw_defs]

    # Source 1: Google Trends 52w US (SerpApi -> PyTrends -> Seasonal Baseline Fallback)
    serpapi_key = env.get("SERPAPI_API_KEY")
    gt_raw_map: dict[str, list[float]] = {}
    gt_source_used = "seasonal_prior_fallback"

    if not skip_live_gt:
        if serpapi_key:
            for kw in kw_list:
                s = fetch_gt_via_serpapi(kw, serpapi_key, geo="US")
                if s:
                    gt_raw_map[kw] = s
            if gt_raw_map:
                gt_source_used = f"serpapi_google_trends_us ({len(gt_raw_map)}/{len(kw_list)} live)"
        else:
            gt_raw_map = fetch_gt_batch_pytrends(kw_list, geo="US", samples=1)
            if gt_raw_map:
                gt_source_used = f"pytrends_google_trends_us ({len(gt_raw_map)}/{len(kw_list)} live)"

    kw_metrics_list: list[dict[str, Any]] = []
    for kdef in kw_defs:
        kw = kdef["keyword"]
        live_series = gt_raw_map.get(kw)
        is_live = bool(live_series and len(live_series) >= 12)
        series_52w = live_series if is_live else fallback_seasonal_series(kdef.get("season_type", "evergreen"), target_month)
        m6 = compute_6_trend_metrics(series_52w, lead_weeks=2)
        kw_metrics_list.append({
            "keyword": kw,
            "category": kdef["category"],
            "attributes": kdef.get("attributes", []),
            "season_type": kdef.get("season_type", "evergreen"),
            "data_origin": "live_google_trends_us_52w" if is_live else "us_retail_seasonal_prior_52w",
            "metrics": m6,
        })

    # Source 2: Knowledge Base + Reddit Public JSON + Optional Tavily/Serper Web Search
    kb_docs = read_knowledge_base_files()
    reddit_posts = fetch_reddit_us_fashion_snippets()
    web_queries = [
        f"US women fashion trends TikTok Shop {window_info['target_wear_start'][:7]}",
        f"Valentine date night dresses tops trends US women fashion",
    ]
    web_articles = fetch_web_search_articles(web_queries, env)

    # Source 3: Internal KBT 5-week Category Momentum from engine_data.js
    internal_cat_shift: dict[str, Any] = {}
    eng_path = PROTO_DIR / "engine_data.js"
    if eng_path.exists():
        raw_e = eng_path.read_text(encoding="utf-8").strip()
        if raw_e.startswith("window.ENGINE_DATA ="):
            raw_e = raw_e[len("window.ENGINE_DATA ="):].strip()
        if raw_e.endswith(";"):
            raw_e = raw_e[:-1].strip()
        eng_data = json.loads(raw_e)
        for c in eng_data.get("trends", {}).get("cat_shift", []):
            internal_cat_shift[str(c["category"])] = c

    # Compile zero-noise Category Packs via LLM Compiler Agent
    if use_llm_compiler:
        by_category, compiler_used = compile_category_packs_with_llm(
            window_info, kw_metrics_list, kb_docs, reddit_posts, web_articles, env
        )
    else:
        by_category, compiler_used = build_deterministic_category_packs(window_info, kw_metrics_list), "deterministic_compiler"

    # Attach top trending pivot keywords per category directly from computed GT Burst scores!
    for cat_name, pack in by_category.items():
        cat_kws = [k for k in kw_metrics_list if k["category"] == cat_name]
        cat_kws.sort(key=lambda x: (x["metrics"]["gt_multiscale_burst"], x["metrics"]["gt_yoy_lead"]), reverse=True)
        pack["top_gt_keywords"] = [
            {
                "keyword": k["keyword"],
                "burst": k["metrics"]["gt_multiscale_burst"],
                "yoy_lead": k["metrics"]["gt_yoy_lead"],
                "recent_4w": k["metrics"]["gt_recent_4w"],
                "lifecycle": k["metrics"]["lifecycle"],
                "origin": k["data_origin"],
            }
            for k in cat_kws[:4]
        ]
        pack["internal_kbt_momentum"] = internal_cat_shift.get(cat_name)

    result_pack = {
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "as_of": as_of,
        "duration_sec": round(time.time() - t0, 2),
        "target_wear_window": window_info,
        "sources_summary": {
            "google_trends": gt_source_used,
            "knowledge_base_files": [d["source"] for d in kb_docs],
            "reddit_discussions_fetched": len(reddit_posts),
            "web_articles_fetched": len(web_articles),
            "compiler_backend": compiler_used,
        },
        "keyword_signals": kw_metrics_list,
        "by_category": by_category,
    }

    PACK_PATH.write_text(json.dumps(result_pack, ensure_ascii=False, indent=2), encoding="utf-8")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "trend_update_log.json").write_text(
        json.dumps(result_pack["sources_summary"] | {"updated_at": result_pack["updated_at"], "as_of": as_of}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[TrendPulse] Updated {PACK_PATH.name} in {result_pack['duration_sec']}s | GT: {gt_source_used} | Reddit: {len(reddit_posts)} | KB: {len(kb_docs)} | Compiler: {compiler_used}")
    return result_pack


def load_trend_pack() -> dict[str, Any] | None:
    if PACK_PATH.exists():
        try:
            return json.loads(PACK_PATH.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


STRUCTURAL_STOPWORDS = {
    "women", "womens", "woman", "top", "tops", "dress", "dresses", "jumpsuit", "jumpsuits",
    "romper", "sleeve", "sleeves", "long", "short", "set", "piece", "two", "for", "with",
    "and", "the", "new", "casual", "party", "winter", "summer", "spring", "fall", "outfit",
}
FOCAL_FABRIC_ATTRS = {
    "Chất liệu::Lưới / xuyên thấu",
    "Chất liệu::Kim sa / sequin",
    "Chất liệu::Nhung",
    "Chất liệu::Da / PU",
    "Chất liệu::Len / dệt kim",
    "Chất liệu::Lông / plush",
    "Chất liệu::Denim",
}
DIRECT_GARMENT_NOUNS = {
    "babydoll", "lingerie", "corset", "bustier", "pajama", "bodysuit", "leggings",
    "cardigan", "maxi", "midi", "cami", "camisole", "blouse", "slip", "shapewear",
    "catsuit", "skirt", "skort", "sweater", "nightgown", "bralette", "costume", "cosplay",
}


def evaluate_g_core_match(
    category: str,
    item_flags_set: set[str],
    title: str,
    kw_obj: dict[str, Any],
    tau_match: float = 0.16,
) -> dict[str, Any]:
    """Canonical G_core Focal-Conflict Guard + Attribute/Token Similarity (blocks false structural matches)."""
    conflicts: list[str] = []
    kw_cat = str(kw_obj.get("category") or "")
    if kw_cat != category:
        conflicts.append(f"category_mismatch:{category}!={kw_cat}")
        return {
            "ok": False, "score": 0.0, "matched_core_attributes": [],
            "conflicts": conflicts, "similarity_components": {"attr_jaccard": 0.0, "token_cos": 0.0},
            "match_rule_version": "gcore-v1",
        }

    k_attrs = set(kw_obj.get("attributes") or [])
    low_t = str(title or "").lower()
    # 1. Focal-Fabric/Motif Conflict Guard
    req_focal = k_attrs & FOCAL_FABRIC_ATTRS
    for fa in req_focal:
        if fa not in item_flags_set:
            conflicts.append(f"missing_focal_fabric:{fa}")

    if conflicts:
        return {
            "ok": False, "score": 0.0, "matched_core_attributes": [],
            "conflicts": conflicts, "similarity_components": {"attr_jaccard": 0.0, "token_cos": 0.0},
            "match_rule_version": "gcore-v1",
        }

    # 2. Require >= 1 core attribute overlap OR >= 1 direct garment noun overlap
    matched_attrs = sorted(item_flags_set & k_attrs)
    t_toks = {w for w in re.findall(r"[a-z]{3,}", low_t) if w not in STRUCTURAL_STOPWORDS}
    k_toks = {w for w in re.findall(r"[a-z]{3,}", str(kw_obj.get("keyword") or "").lower()) if w not in STRUCTURAL_STOPWORDS}
    direct_noun_hits = sorted((t_toks & k_toks) & DIRECT_GARMENT_NOUNS)

    if not matched_attrs and not direct_noun_hits:
        conflicts.append("no_core_attribute_or_garment_noun")
        return {
            "ok": False, "score": 0.0, "matched_core_attributes": [],
            "conflicts": conflicts, "similarity_components": {"attr_jaccard": 0.0, "token_cos": 0.0},
            "match_rule_version": "gcore-v1",
        }

    # 3. Compute Jaccard(attr) + Cosine(non-structural tokens)
    attr_jacc = len(matched_attrs) / max(1, len(item_flags_set | k_attrs)) if (item_flags_set or k_attrs) else 0.0
    tok_cos = len(t_toks & k_toks) / max(1e-9, math.sqrt(max(1, len(t_toks)) * max(1, len(k_toks)))) if (t_toks and k_toks) else 0.0
    sim_score = round(0.55 * attr_jacc + 0.45 * tok_cos, 4)

    ok = sim_score >= tau_match
    if not ok:
        conflicts.append(f"below_tau_match:{sim_score}<{tau_match}")

    return {
        "ok": ok,
        "score": sim_score,
        "matched_core_attributes": matched_attrs + [f"noun:{n}" for n in direct_noun_hits],
        "conflicts": conflicts,
        "similarity_components": {"attr_jaccard": round(attr_jacc, 3), "token_cos": round(tok_cos, 3)},
        "match_rule_version": "gcore-v1",
    }


def match_trend_pulse_for_item(
    category: str,
    extracted_flags: list[str],
    title: str,
    as_of: str,
    trend_pack: dict[str, Any] | None = None,
    tau_match: float = 0.16,
) -> dict[str, Any]:
    """Compute G_core-gated MuQAR QAR [A + X] trend alignment & source-level provenance (<1ms)."""
    pack = trend_pack or load_trend_pack()
    if not pack:
        return {
            "available": False,
            "source_provenance": {"origin": "missing", "as_of": as_of, "coverage": 0.0, "freshness_days": None, "version": "signal-v1"},
            "note_vi": "Chưa chạy cập nhật TrendPulse — bấm nút 'Cập nhật Trend' trên Tab 7 hoặc chạy python Agent/trend_updater.py.",
        }

    flags_set = {f.replace(": ", "::") if "::" not in f else f for f in extracted_flags}
    all_kws = pack.get("keyword_signals", [])
    cat_kws = [k for k in all_kws if k["category"] == category]

    # Source-level provenance for Google Trends
    gt_live_cnt = sum(1 for k in all_kws if str(k.get("data_origin") or "") == "live_google_trends_us_52w")
    gt_cov = round(gt_live_cnt / max(1, len(all_kws)), 3)
    gt_origin = "live" if gt_cov >= 0.5 else "seasonal_prior"
    pack_as_of = str(pack.get("as_of") or as_of)
    try:
        fresh_days = abs((date.fromisoformat(as_of) - date.fromisoformat(pack_as_of)).days)
    except Exception:
        fresh_days = None

    source_prov = {
        "origin": gt_origin,
        "as_of": pack_as_of,
        "coverage": gt_cov,
        "freshness_days": fresh_days,
        "version": "signal-v1",
    }

    # G_core-gated matching -> strictly separates matched [A] vs exogenous [X]
    scored_a: list[tuple[float, dict[str, Any], dict[str, Any]]] = []
    exog_x: list[dict[str, Any]] = []
    rejected_conflicts: list[str] = []
    for k in cat_kws:
        g_res = evaluate_g_core_match(category, flags_set, title, k, tau_match=tau_match)
        if g_res["ok"]:
            scored_a.append((g_res["score"], k, g_res))
        else:
            exog_x.append(k)
            if g_res["conflicts"]:
                rejected_conflicts.append(f"{k['keyword']}:{g_res['conflicts'][0]}")

    scored_a.sort(key=lambda x: -x[0])

    if scored_a:
        w_sum = sum(w for w, _, _ in scored_a[:3])
        item_burst = sum(w * k["metrics"]["gt_multiscale_burst"] for w, k, _ in scored_a[:3]) / w_sum
        item_yoy_lead = sum(w * k["metrics"]["gt_yoy_lead"] for w, k, _ in scored_a[:3]) / w_sum
        item_yoy_ratio = sum(w * k["metrics"]["gt_yoy_ratio"] for w, k, _ in scored_a[:3]) / w_sum
        item_recent = sum(w * k["metrics"]["gt_recent_4w"] for w, k, _ in scored_a[:3]) / w_sum
        item_entropy = sum(w * k["metrics"]["gt_entropy"] for w, k, _ in scored_a[:3]) / w_sum
        top_kw_obj = scored_a[0][1]
        top_g_res = scored_a[0][2]
        lifecycle = top_kw_obj["metrics"]["lifecycle"]
    else:
        item_burst, item_yoy_lead, item_yoy_ratio, item_recent, item_entropy = 1.0, 45.0, 1.0, 45.0, 0.9
        lifecycle = "EVERGREEN_NEUTRAL"
        top_kw_obj = None
        top_g_res = {"ok": False, "score": 0.0, "matched_core_attributes": [], "conflicts": rejected_conflicts[:3], "similarity_components": {"attr_jaccard": 0.0, "token_cos": 0.0}, "match_rule_version": "gcore-v1"}

    # Exogenous [X] average burst in same category (strictly excluding matched [A])
    exog_burst = float(np.mean([k["metrics"]["gt_multiscale_burst"] for k in exog_x])) if exog_x else 1.0
    rel_burst_vs_cat = round(item_burst - exog_burst, 3)

    # Hard rule from evaluate.md + ML Architect:
    # Positive Trend_Discovery bonus MUST be 0.0 when GT origin is seasonal_prior/fallback/missing!
    if top_kw_obj is None:
        trend_disc_bonus = 0.0
        trend_bonus = 0.0
    elif gt_origin != "live":
        trend_disc_bonus = 0.0
        # Keep only negative off-season signal if clearly off-season; never grant positive boost from fallback prior
        trend_bonus = -4.0 if lifecycle == "OFF_SEASON" else 0.0
    else:
        raw_b = 0.0
        if lifecycle == "BREAKOUT_TRENDING":
            raw_b += 4.5
        elif lifecycle == "RISING_SEASONAL":
            raw_b += 2.5
        elif lifecycle == "OFF_SEASON":
            raw_b -= 6.5
        elif lifecycle == "FADING_STALE":
            raw_b -= 3.5
        raw_b += float(np.clip(rel_burst_vs_cat * 4.0, -2.0, 2.0))
        trend_bonus = round(float(np.clip(raw_b, -8.0, 6.0)), 2)
        trend_disc_bonus = round(max(0.0, trend_bonus), 2)

    cat_pack = (pack.get("by_category") or {}).get(category) or {}
    pivot_candidates = [k["keyword"] for k in (cat_pack.get("top_gt_keywords") or []) if k.get("lifecycle") in ("BREAKOUT_TRENDING", "RISING_SEASONAL", "CLASSIC_EVERGREEN")][:3]

    return {
        "available": True,
        "pack_updated_at": pack.get("updated_at"),
        "source_provenance": source_prov,
        "target_wear_window": pack.get("target_wear_window"),
        "matched_trend_keyword": top_kw_obj["keyword"] if top_kw_obj else None,
        "matched_data_origin": top_kw_obj["data_origin"] if top_kw_obj else "unmatched_neutral",
        "g_core_match": top_g_res,
        "qar_metrics": {
            "item_gt_burst_score": round(item_burst, 3),
            "item_gt_yoy_lead_score": round(item_yoy_lead, 1),
            "item_gt_yoy_ratio": round(item_yoy_ratio, 2),
            "item_gt_recent_4w": round(item_recent, 1),
            "item_gt_entropy": round(item_entropy, 3),
            "exog_category_burst_avg": round(exog_burst, 3),
            "relative_burst_vs_category": rel_burst_vs_cat,
            "trend_lifecycle": lifecycle,
            "trend_discovery_bonus": trend_disc_bonus,
            "trend_alignment_bonus": trend_bonus,
        },
        "hot_micro_trends_now": cat_pack.get("hot_micro_trends_now") or [],
        "fading_or_saturated": cat_pack.get("fading_or_saturated") or [],
        "us_customer_pain_points": (cat_pack.get("pain_point_triplets") or [])[:3],
        "seasonal_seo_seeds": cat_pack.get("seasonal_seo_seeds") or [],
        "top_category_pivot_keywords": pivot_candidates,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="KBT-TrendPulse Weekly 3-Source Trend Updater")
    ap.add_argument("--as-of", default=date.today().isoformat(), help="Decision date YYYY-MM-DD")
    ap.add_argument("--skip-live-gt", action="store_true", help="Skip live Google Trends network calls (fast test)")
    ap.add_argument("--no-llm", action="store_true", help="Use deterministic compiler instead of LLM")
    args = ap.parse_args()
    update_trend_packs(as_of=args.as_of, skip_live_gt=args.skip_live_gt, use_llm_compiler=not args.no_llm)


if __name__ == "__main__":
    main()
