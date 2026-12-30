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
MCP_EXPORT_DIR = ROOT / "data" / "kbt_mcp_export"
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
from run_logger import track_run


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

    # Fashion-Forward Style Lifecycle Classification (robust to single-week Black Friday/Xmas spikes)
    if (burst_score >= 1.25 and (recent_4w >= 6.0 or yoy_ratio >= 1.45)) or (burst_score >= 1.18 and recent_4w >= 20.0):
        lifecycle = "BREAKOUT_TRENDING"
    elif (burst_score >= 1.04 or yoy_ratio >= 1.25 or yoy_lead >= 50.0) and recent_4w >= 3.5:
        lifecycle = "RISING_SEASONAL"
    elif recent_4w < 15.0 and yoy_lead < 20.0 and burst_score < 0.85:
        lifecycle = "OFF_SEASON"
    elif burst_score < 0.85 and wow_pct < 0.0:
        lifecycle = "FADING_STALE"
    else:
        lifecycle = "CLASSIC_EVERGREEN"

    from time_features import compute_trajectory_metrics

    traj = compute_trajectory_metrics(arr, lead_weeks=lead_weeks)
    return {
        "gt_recent_4w": round(recent_4w, 1),
        "gt_yoy_lead": round(yoy_lead, 1),
        "gt_yoy_ratio": round(yoy_ratio, 2),
        "gt_wow_growth_pct": round(wow_pct, 1),
        "gt_multiscale_burst": round(burst_score, 3),
        "gt_entropy": round(ent, 3),
        "lifecycle": lifecycle,
        "yoy_future_demand_ratio": traj["yoy_future_demand_ratio"],
        "yoy_future_peak_weeks": traj["yoy_future_peak_weeks"],
        "slope_4w": traj["slope_4w"],
        "slope_8w": traj["slope_8w"],
        "accel_4w_vs_8w": traj["accel_4w_vs_8w"],
    }


# ---------------------------------------------------------------- 3. Source 1 Fetcher: Google Trends 52w (SerpApi Batch-5 / PyTrends / Fallback)
def fetch_gt_batch_serpapi(keywords: list[str], api_key: str, geo: str = "US") -> dict[str, list[float]]:
    """Fetch 52w Google Trends via SerpApi in batches of 5 keywords (~6 calls for 26 keywords)."""
    out: dict[str, list[float]] = {}
    for i in range(0, len(keywords), 5):
        chunk = keywords[i : i + 5]
        params = urllib.parse.urlencode({
            "engine": "google_trends",
            "q": ",".join(chunk),
            "geo": geo,
            "date": "today 12-m",
            "data_type": "TIMESERIES",
            "api_key": api_key,
        })
        url = f"https://serpapi.com/search.json?{params}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(req, context=get_ssl_context(), timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            pts = data.get("interest_over_time", {}).get("timeline_data", [])
            per_kw: dict[str, list[float]] = {k: [] for k in chunk}
            for p in pts:
                for v in p.get("values", []):
                    q_name = str(v.get("query") or "").strip()
                    val = float(v.get("extracted_value") or 0.0)
                    if q_name in per_kw:
                        per_kw[q_name].append(val)
            for k, vals in per_kw.items():
                if len(vals) >= 12:
                    mx = max(vals)
                    out[k] = [round(x / mx * 100.0, 2) for x in vals] if mx > 0 else vals
        except Exception:
            continue
    return out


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


def fetch_reddit_us_fashion_snippets(
    subreddits: tuple[str, ...] = ("femalefashionadvice", "MidsizeFashion"),
    env: dict[str, str] | None = None,
) -> list[dict[str, str]]:
    """Fetch real US women's fashion discussions from Reddit (direct JSON -> SerpAPI site:reddit.com fallback on 403)."""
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

    # Fallback when Reddit blocks unauthenticated .json (HTTP 403): pull live Reddit threads via SerpAPI Google Search
    serp_key = (env or {}).get("SERPAPI_API_KEY") or os.environ.get("SERPAPI_API_KEY")
    if not snippets and serp_key:
        reddit_queries = [
            "site:reddit.com/r/femalefashionadvice trends dress top outfit fit",
            "site:reddit.com/r/MidsizeFashion OR site:reddit.com/r/TikTokShop women clothing haul review",
        ]
        seen_links: set[str] = set()
        for q in reddit_queries:
            params = urllib.parse.urlencode({
                "engine": "google",
                "q": q,
                "gl": "us",
                "hl": "en",
                "tbs": "qdr:m",
                "num": 8,
                "api_key": serp_key,
            })
            url = f"https://serpapi.com/search.json?{params}"
            req = urllib.request.Request(url, headers={"User-Agent": "KBT-TrendPulse/1.0"})
            try:
                with urllib.request.urlopen(req, context=get_ssl_context(), timeout=15) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                for it in data.get("organic_results", []):
                    link = str(it.get("link") or "")
                    title = str(it.get("title") or "").strip()
                    snip = str(it.get("snippet") or "").strip()[:300]
                    if not title or link in seen_links:
                        continue
                    seen_links.add(link)
                    m_sub = re.search(r"reddit\.com/r/([^/]+)", link, re.I)
                    sub_lbl = f"reddit/r/{m_sub.group(1)}" if m_sub else "reddit/serpapi"
                    snippets.append({
                        "source": sub_lbl,
                        "title": title,
                        "snippet": snip,
                        "score": 0,
                        "url": link,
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


# ---------------------------------------------------------------- 4b. Source 4: KBT Live MCP Intelligence (Sprint 3B — Safe Anchor Masks + Stitched 174 Shops)
MCP_CAT_BRIDGE: dict[tuple[str, str], float] = {
    ("Nội y / đồ ngủ", "Nội y"): 0.65,
    ("Nội y / đồ ngủ", "Đồ ngủ"): 0.65,
    ("Váy liền", "Đầm"): 0.65,
    ("Áo", "Áo"): 0.60,
    ("Bộ đồ (set)", "Set đồ"): 0.65,
    ("Jumpsuit / romper", "Jumpsuit"): 0.65,
    ("Bodysuit", "Bodysuit"): 0.60,
    ("Hóa trang", "Costume"): 0.65,
}
MCP_MISTAG_PAT = re.compile(r"christmas|xmas|santa|grinch|halloween|witch|pumpkin|skeleton", re.IGNORECASE)


def load_kbt_mcp_source4() -> dict[str, Any]:
    """Load Source 4 from `data/kbt_mcp_export/` with 5 Safe Anchor Masks & stitched 174+ shops."""
    if not MCP_EXPORT_DIR.exists():
        return {"available": False}

    def _r(fn: str) -> dict[str, Any]:
        p = MCP_EXPORT_DIR / fn
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    gy = _r("trend_goi_y_kbt_all.json")
    sp = _r("trend_san_pham_nen_nhap_all.json")
    dip = _r("trend_du_bao_theo_dip_overview.json")
    ldh = _r("shop_ly_do_hoan.json")
    cbs = _r("shop_canh_bao_som.json")
    tm = _r("shop_tra_ma_all.json")

    # Stitch all shops across grades A/B/C/D (fixes top=100 truncation -> captures all 174+ shops!)
    shop_by_id: dict[str, dict[str, Any]] = {}
    st_file = _r("shop_diem_shop_stitched.json")
    if st_file.get("shop"):
        for s_row in st_file["shop"]:
            mid = str(s_row.get("mall_id") or "").strip()
            if mid:
                shop_by_id[mid] = {"diem": s_row.get("diem"), "hang": s_row.get("hang"), "tick_xau": s_row.get("tick_xau")}
    else:
        for gr in ("A", "B", "C", "D"):
            gd = _r(f"shop_diem_shop_hang_{gr}.json")
            for s_row in (gd.get("shop") or gd.get("danh_sach") or gd.get("ket_qua") or []):
                mid = str(s_row.get("mall_id") or "").strip()
                if mid:
                    shop_by_id[mid] = {"diem": s_row.get("diem"), "hang": s_row.get("hang"), "tick_xau": s_row.get("tick_xau")}

    # Safe Mask on goi_y_kbt: drop "Ít dữ liệu", "Có xu hướng giảm", and da_ban_7_ngay < 3
    kbt_kws = []
    for x in (gy.get("tu_khoa") or []):
        st = str(x.get("trang_thai") or "")
        b7 = int(x.get("da_ban_7_ngay") or 0)
        if st in ("Ít dữ liệu", "Có xu hướng giảm") or b7 < 3:
            continue
        kbt_kws.append({
            "tu_khoa": x.get("tu_khoa"),
            "nhom_hang": x.get("nhom_hang"),
            "trang_thai": st,
            "da_ban_7d": b7,
            "du_bao_dt_7d_usd": float(x.get("du_bao_doanh_thu_7_ngay_usd") or 0.0),
        })

    # Safe Mask on san_pham_nen_nhap: drop gia_usd < $15.0 (socks/tights), drop Red warnings & Grade D shops, drop mistagged Xmas/Halloween
    ew_ids = {str(x.get("ma_shein")): x for x in (cbs.get("ma") or []) if x.get("ma_shein")}
    shein_safe = []
    for x in (sp.get("san_pham") or []):
        pid = str(x.get("ma_shein") or "")
        mid = str(x.get("mall_id") or "")
        price_f = float(x.get("gia_usd") or 0.0)
        ten_s = str(x.get("ten") or "")
        if price_f < 15.0:
            continue
        if pid in ew_ids and "Đỏ" in str(ew_ids[pid].get("muc") or ""):
            continue
        sh_info = shop_by_id.get(mid) or {}
        if str(sh_info.get("hang") or "").startswith("D"):
            continue
        if MCP_MISTAG_PAT.search(ten_s) and str(x.get("dip") or "") in ("Valentine", "Đợt lạnh giữa đông"):
            continue
        shein_safe.append({
            "ma_shein": pid,
            "mall_id": mid,
            "ten": ten_s,
            "gia_usd": price_f,
            "ban_7d": int(x.get("ban_7_ngay") or 0),
            "ban_30d": int(x.get("ban_30_ngay") or 0),
            "nhom_hang": x.get("nhom_hang"),
            "shop_grade": sh_info.get("hang"),
        })

    if not kbt_kws and not shein_safe and not shop_by_id:
        return {"available": False}

    return {
        "available": True,
        "as_of": gy.get("kbt_chot_den") or ldh.get("don_tikcrm_den") or "2026-12-24",
        "du_bao_tuan": f"{gy.get('du_bao_tu', '')} → {gy.get('du_bao_den', '')}".strip(" →"),
        "tikcrm_so_don": ldh.get("so_don_tikcrm") or tm.get("so_don_tikcrm"),
        "stitched_shops_count": len(shop_by_id),
        "safe_kbt_keywords_count": len(kbt_kws),
        "safe_shein_products_count": len(shein_safe),
        "early_warnings_count": len(ew_ids),
        "safe_kbt_keywords": kbt_kws,
        "safe_shein_products": shein_safe,
        "upcoming_holidays": [
            {"ma_dip": d.get("ma_dip"), "ten": d.get("ten"), "con_ngay_toi_han": d.get("con_ngay_toi_han")}
            for d in (dip.get("dip") or [])
        ],
        "shop_by_id": shop_by_id,
        "early_warning_by_id": {k: {"muc": v.get("muc"), "hoan_60n": v.get("hoan_60n"), "don_60n": v.get("don_60n")} for k, v in ew_ids.items()},
    }


def compute_vel_mcp_safe(
    category: str,
    title: str,
    price_usd: float,
    mcp4: dict[str, Any] | None,
    c_vel: float = 3.0,
    as_of: str | None = None,
    max_stale_days: int = 7,
    min_coverage: float = 0.5,
) -> dict[str, Any]:
    """Discovery-only Vel_MCP_safe in [0.0, 3.0] with strict freshness & coverage guards (gop_y.md §5.2)."""
    if not (mcp4 and mcp4.get("available")) or os.environ.get("KBT_ENABLE_MCP_VEL", "1") == "0":
        return {
            "mcp_discovery_bonus": 0.0,
            "matched_kbt_kw": None,
            "matched_shein_id": None,
            "freshness_days": None,
            "coverage": 0.0,
            "fallback_reason": "disabled_or_missing",
        }

    safe_prods = mcp4.get("safe_shein_products") or []
    safe_kws = mcp4.get("safe_kbt_keywords") or []
    cov_raw = mcp4.get("coverage")
    if cov_raw is not None:
        coverage = float(cov_raw)
    else:
        coverage = round(
            0.5 * (1.0 if len(safe_prods) >= 5 else len(safe_prods) / 5.0)
            + 0.5 * (1.0 if len(safe_kws) >= 5 else len(safe_kws) / 5.0),
            3,
        )

    freshness_days: int | None = None
    mcp_as_of = str(mcp4.get("as_of") or "")
    if as_of and mcp_as_of:
        try:
            freshness_days = abs((date.fromisoformat(as_of[:10]) - date.fromisoformat(mcp_as_of[:10])).days)
        except Exception:
            freshness_days = None

    if (freshness_days is not None and freshness_days > max_stale_days) or coverage < min_coverage:
        return {
            "mcp_discovery_bonus": 0.0,
            "matched_kbt_kw": None,
            "matched_shein_id": None,
            "freshness_days": freshness_days,
            "coverage": coverage,
            "fallback_reason": "stale_or_low_coverage",
        }

    low_t = str(title or "").lower()
    t_toks = {w for w in re.findall(r"[a-z]{3,}", low_t) if w not in STRUCTURAL_STOPWORDS}

    # Component 1: safe SHEIN US products (>= $15, price-band close, non-mistagged)
    best_s_val, best_s_id = 0.0, None
    lp_x = math.log1p(max(1.0, float(price_usd or 25.0)))
    for sp in safe_prods:
        if abs(lp_x - math.log1p(max(1.0, float(sp["gia_usd"])))) > 0.65:
            continue
        sp_toks = {w for w in re.findall(r"[a-z]{3,}", sp["ten"].lower()) if w not in STRUCTURAL_STOPWORDS}
        if not (t_toks & sp_toks):
            continue
        cos_sim = len(t_toks & sp_toks) / math.sqrt(max(1, len(t_toks)) * max(1, len(sp_toks)))
        if cos_sim < 0.16:
            continue
        b7, b30 = float(sp.get("ban_7d") or 0), float(sp.get("ban_30d") or 0)
        accel = float(np.clip((b7 / max(1.0, b30 / 4.28)) - 1.0, 0.0, 2.0))
        rho_shop = 0.6 if str(sp.get("shop_grade") or "").startswith("C") else 1.0
        val = rho_shop * cos_sim * math.log1p(b7) / math.log1p(500.0) * (0.5 + 0.5 * accel)
        if val > best_s_val:
            best_s_val, best_s_id = val, sp["ma_shein"]

    # Component 2: safe KBT 7d keywords (using nhom_hang bridge)
    best_k_val, best_k_kw = 0.0, None
    for kw_o in safe_kws:
        kw_s = str(kw_o.get("tu_khoa") or "").lower()
        kw_toks = {w for w in re.findall(r"[a-z]{3,}", kw_s) if w not in STRUCTURAL_STOPWORDS}
        tok_sim = (len(t_toks & kw_toks) / math.sqrt(max(1, len(t_toks)) * max(1, len(kw_toks)))) if (t_toks and kw_toks) else 0.0
        bridge_sim = MCP_CAT_BRIDGE.get((category, str(kw_o.get("nhom_hang") or "")), 0.0)
        sim_k = max(tok_sim, bridge_sim * 0.5)
        if sim_k <= 0.0:
            continue
        hot_mult = 1.35 if kw_o.get("trang_thai") in ("Hot", "Tăng mạnh") else 1.0
        v_kbt = float(np.clip(math.log1p(kw_o["da_ban_7d"]) / math.log1p(50.0), 0.0, 1.0)) * hot_mult
        val = sim_k * v_kbt
        if val > best_k_val:
            best_k_val, best_k_kw = val, kw_o["tu_khoa"]

    raw_vel = 0.6 * best_s_val + 0.4 * best_k_val
    bonus = round(float(np.clip(c_vel * raw_vel, 0.0, 3.0)), 2)
    return {
        "mcp_discovery_bonus": bonus,
        "matched_kbt_kw": best_k_kw,
        "matched_shein_id": best_s_id,
        "freshness_days": freshness_days if freshness_days is not None else 0,
        "coverage": coverage,
        "fallback_reason": None,
    }


def compute_vel_fashion_vault_safe(
    category: str,
    title: str,
    price_usd: float,
    fv_pack: dict[str, Any] | None,
    c_fv: float = 3.0,
    as_of: str | None = None,
    max_stale_days: int = 7,
    min_coverage: float = 0.5,
) -> dict[str, Any]:
    """
    Hot SHEIN US Velocity (từ `data_crawl/` Fashion-Vault, Discovery-only in [0.0, 3.0]):
      - Lọc Safe Mask (price >= $15, non-apparel excluded).
      - Kiểm tra nghiêm ngặt freshness_days <= 7 và coverage >= 0.5 (gop_y.md §5.2).
      - So khớp cùng danh mục + biên độ giá + non-structural token cosine + sold_7d & accel_7d_vs_30d.
    """
    if not (fv_pack and fv_pack.get("available")) or os.environ.get("KBT_ENABLE_FASHION_VAULT_VEL", "1") == "0":
        return {
            "fv_discovery_bonus": 0.0,
            "matched_fv_shein_id": None,
            "matched_fv_sold_7d": 0,
            "matched_fv_accel": 0.0,
            "freshness_days": None,
            "coverage": 0.0,
            "fallback_reason": "disabled_or_missing",
        }

    safe_prods = fv_pack.get("safe_shein_products") or []
    coverage = float(fv_pack.get("coverage") if fv_pack.get("coverage") is not None else min(1.0, len(safe_prods) / 50.0))
    freshness_days: int | None = None
    fv_as_of = str(fv_pack.get("as_of") or "")
    if as_of and fv_as_of:
        try:
            freshness_days = abs((date.fromisoformat(as_of[:10]) - date.fromisoformat(fv_as_of[:10])).days)
        except Exception:
            freshness_days = None

    if (freshness_days is not None and freshness_days > max_stale_days) or coverage < min_coverage:
        return {
            "fv_discovery_bonus": 0.0,
            "matched_fv_shein_id": None,
            "matched_fv_sold_7d": 0,
            "matched_fv_accel": 0.0,
            "freshness_days": freshness_days,
            "coverage": coverage,
            "fallback_reason": "stale_or_low_coverage",
        }

    low_t = str(title or "").lower()
    t_toks = {w for w in re.findall(r"[a-z]{3,}", low_t) if w not in STRUCTURAL_STOPWORDS}
    lp_x = math.log1p(max(1.0, float(price_usd or 25.0)))

    best_val, best_id, best_s7, best_acc = 0.0, None, 0, 0.0
    for sp in safe_prods:
        if sp.get("category") and category and sp.get("category") != category:
            continue
        sp_price = float(sp.get("price_usd") or 0.0)
        if sp_price < 15.0 or abs(lp_x - math.log1p(max(1.0, sp_price))) > 0.65:
            continue
        sp_toks = {w for w in re.findall(r"[a-z]{3,}", str(sp.get("title") or "").lower()) if w not in STRUCTURAL_STOPWORDS}
        if not (t_toks & sp_toks):
            continue
        cos_sim = len(t_toks & sp_toks) / math.sqrt(max(1, len(t_toks)) * max(1, len(sp_toks)))
        if cos_sim < 0.22:
            continue
        b7 = float(sp.get("sold_7d") or 0.0)
        acc = float(np.clip(float(sp.get("accel_7d_vs_30d") or 0.0), -0.5, 2.0))
        val = cos_sim * (math.log1p(b7) / math.log1p(800.0)) * (0.65 + 0.35 * max(0.0, acc))
        if val > best_val:
            best_val = val
            best_id = str(sp.get("code") or "")
            best_s7 = int(b7)
            best_acc = round(acc, 3)

    bonus = round(float(np.clip(c_fv * best_val, 0.0, 3.0)), 2)
    return {
        "fv_discovery_bonus": bonus,
        "matched_fv_shein_id": best_id,
        "matched_fv_sold_7d": best_s7,
        "matched_fv_accel": best_acc,
        "freshness_days": freshness_days if freshness_days is not None else 0,
        "coverage": coverage,
        "fallback_reason": None,
    }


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
    with track_run("trend_updater", params={"as_of": as_of, "skip_live_gt": skip_live_gt, "use_llm_compiler": use_llm_compiler}) as run_log:
        return _update_trend_packs_impl(as_of=as_of, skip_live_gt=skip_live_gt, use_llm_compiler=use_llm_compiler, run_log=run_log)


def _update_trend_packs_impl(as_of: str = "2026-12-24", skip_live_gt: bool = False, use_llm_compiler: bool = True, run_log: Any = None) -> dict[str, Any]:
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

    if not skip_live_gt and os.environ.get("KBT_ENABLE_LIVE_GT", "1") != "0":
        if serpapi_key:
            gt_raw_map = fetch_gt_batch_serpapi(kw_list, serpapi_key, geo="US")
            if gt_raw_map:
                gt_source_used = f"serpapi_google_trends_us_batch5 ({len(gt_raw_map)}/{len(kw_list)} live)"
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
    reddit_posts = fetch_reddit_us_fashion_snippets(env=env)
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

    mcp_source4 = load_kbt_mcp_source4()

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
            "kbt_mcp_source4": (
                f"kbt_mcp_safe ({mcp_source4.get('stitched_shops_count', 0)} shops · {mcp_source4.get('safe_kbt_keywords_count', 0)} safe kw · {mcp_source4.get('safe_shein_products_count', 0)} safe SHEIN)"
                if mcp_source4.get("available") else "unavailable"
            ),
            "compiler_backend": compiler_used,
        },
        "keyword_signals": kw_metrics_list,
        "by_category": by_category,
        "kbt_mcp_intelligence": mcp_source4,
    }

    PACK_PATH.write_text(json.dumps(result_pack, ensure_ascii=False, indent=2), encoding="utf-8")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "trend_update_log.json").write_text(
        json.dumps(result_pack["sources_summary"] | {"updated_at": result_pack["updated_at"], "as_of": as_of}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    # Sprint 4: Archive frozen weekly snapshot for Prospective Shadow Walk-Forward
    snap_dir = ROOT / "data" / "snapshots" / f"as_of={as_of}"
    snap_dir.mkdir(parents=True, exist_ok=True)
    (snap_dir / "seasonal_trend_packs.json").write_text(json.dumps(result_pack, ensure_ascii=False, indent=2), encoding="utf-8")
    (snap_dir / "snapshot_manifest.json").write_text(
        json.dumps({"as_of": as_of, "updated_at": result_pack["updated_at"], "sources_summary": result_pack["sources_summary"]}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if run_log is not None:
        run_log.set_metrics(
            google_trends=gt_source_used,
            web_articles=len(web_articles),
            kb_docs=len(kb_docs),
            kbt_mcp=result_pack["sources_summary"].get("kbt_mcp_source4"),
            compiler=compiler_used,
            snapshot=str(snap_dir),
        )
    print(f"[TrendPulse] Updated {PACK_PATH.name} + snapshot {snap_dir.name} in {result_pack['duration_sec']}s | GT: {gt_source_used} | Reddit: {len(reddit_posts)} | KB: {len(kb_docs)} | Compiler: {compiler_used}")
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
    price_usd: float = 28.0,
    enable_mcp_vel: bool = False,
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

    observed_at = str(pack.get("updated_at") or pack_as_of)
    source_prov = {
        "source": "google_trends_us_52w",
        "data_origin": "live_google_trends_us_52w" if gt_origin == "live" else "seasonal_prior_fallback",
        "origin": gt_origin,
        "observed_at": observed_at,
        "as_of": pack_as_of,
        "coverage": gt_cov,
        "freshness_days": fresh_days,
        "confidence": "high" if (gt_origin == "live" and (fresh_days is None or fresh_days <= 3)) else "low",
        "version": "signal-schema-v1",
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
        item_yoy_fut = sum(w * float(k["metrics"].get("yoy_future_demand_ratio", 1.0)) for w, k, _ in scored_a[:3]) / w_sum
        item_peak_wks = int(round(sum(w * float(k["metrics"].get("yoy_future_peak_weeks", 4)) for w, k, _ in scored_a[:3]) / w_sum))
        item_slope_4w = sum(w * float(k["metrics"].get("slope_4w", 0.0)) for w, k, _ in scored_a[:3]) / w_sum
        item_accel = sum(w * float(k["metrics"].get("accel_4w_vs_8w", 0.0)) for w, k, _ in scored_a[:3]) / w_sum
        top_kw_obj = scored_a[0][1]
        top_g_res = scored_a[0][2]
        lifecycle = top_kw_obj["metrics"]["lifecycle"]
    else:
        item_burst, item_yoy_lead, item_yoy_ratio, item_recent, item_entropy = 1.0, 45.0, 1.0, 45.0, 0.9
        item_yoy_fut, item_peak_wks, item_slope_4w, item_accel = 1.0, 4, 0.0, 0.0
        lifecycle = "EVERGREEN_NEUTRAL"
        top_kw_obj = None
        top_g_res = {"ok": False, "score": 0.0, "matched_core_attributes": [], "conflicts": rejected_conflicts[:3], "similarity_components": {"attr_jaccard": 0.0, "token_cos": 0.0}, "match_rule_version": "gcore-v1"}

    # Exogenous [X] average burst in same category (strictly excluding matched [A])
    exog_burst = float(np.mean([k["metrics"]["gt_multiscale_burst"] for k in exog_x])) if exog_x else 1.0
    rel_burst_vs_cat = round(item_burst - exog_burst, 3)

    from time_features import classify_trend_phase

    traj_agg = {
        "yoy_future_demand_ratio": round(item_yoy_fut, 4),
        "yoy_future_peak_weeks": item_peak_wks,
        "slope_4w": round(item_slope_4w, 4),
        "accel_4w_vs_8w": round(item_accel, 4),
    }
    phase_eval = classify_trend_phase(
        burst=item_burst,
        gt_entropy=item_entropy,
        rel_burst_vs_cat=rel_burst_vs_cat,
        trajectory=traj_agg,
        origin=gt_origin if os.environ.get("KBT_ENABLE_LIVE_GT", "1") != "0" else "fallback",
    )
    trend_state = phase_eval["trend_state"]

    # Hard rules (evaluate.md + gop_y.md §4.1):
    # 1. Non-live GT -> Trend_Discovery = 0.0
    # 2. CONFLICT (rel_burst_vs_cat <= -1.0) -> Trend_Discovery = 0.0, trend_alignment_bonus <= 0.0
    # 3. PEAKING (peak_risk) -> Trend_Discovery = 0.0
    if top_kw_obj is None:
        trend_disc_bonus = 0.0
        trend_bonus = 0.0
    elif gt_origin != "live" or os.environ.get("KBT_ENABLE_LIVE_GT", "1") == "0":
        trend_disc_bonus = 0.0
        trend_bonus = -4.0 if lifecycle == "OFF_SEASON" else 0.0
    elif phase_eval["is_conflict"]:
        trend_disc_bonus = 0.0
        trend_bonus = round(float(np.clip(rel_burst_vs_cat * 1.5, -4.0, 0.0)), 2)
        lifecycle = "CONFLICT"
    elif phase_eval["peak_risk"]:
        trend_disc_bonus = 0.0
        trend_bonus = 0.0
        lifecycle = "PEAKING"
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

    mcp4 = pack.get("kbt_mcp_intelligence") or {}
    mcp_vel_res = (
        compute_vel_mcp_safe(category, title, price_usd, mcp4, as_of=as_of)
        if enable_mcp_vel
        else {
            "mcp_discovery_bonus": 0.0,
            "matched_kbt_kw": None,
            "matched_shein_id": None,
            "freshness_days": None,
            "coverage": 0.0,
            "fallback_reason": "disabled_risk_context_only",
        }
    )
    mcp_as_of = str(mcp4.get("as_of") or as_of)
    try:
        mcp_fresh_days = abs((date.fromisoformat(as_of[:10]) - date.fromisoformat(mcp_as_of[:10])).days) if mcp4.get("available") else None
    except Exception:
        mcp_fresh_days = None
    mcp_cov = float(mcp_vel_res.get("coverage") or (1.0 if mcp4.get("available") else 0.0))
    mcp_prov = {
        "source": "kbt_mcp_snapshot",
        "data_origin": "snapshot_kbt_mcp" if mcp4.get("available") else "missing",
        "origin": "snapshot" if mcp4.get("available") else "missing",
        "observed_at": str(mcp4.get("updated_at") or mcp_as_of),
        "as_of": mcp_as_of,
        "coverage": mcp_cov,
        "freshness_days": mcp_fresh_days,
        "confidence": "medium" if (mcp4.get("available") and (mcp_fresh_days is None or mcp_fresh_days <= 7) and mcp_cov >= 0.5) else "low",
        "version": "signal-schema-v1",
    }

    # Source 5: Fashion-Vault Hot SHEIN US Velocity (from data_crawl/)
    try:
        from fashion_vault_ingestor import load_fashion_vault_cache
        fv_pack = load_fashion_vault_cache()
    except Exception:
        fv_pack = None
    fv_vel_res = compute_vel_fashion_vault_safe(category, title, price_usd, fv_pack, as_of=as_of)
    fv_as_of = str((fv_pack or {}).get("as_of") or as_of)
    fv_fresh = fv_vel_res.get("freshness_days")
    fv_cov = float(fv_vel_res.get("coverage") or 0.0)
    fv_live_ok = bool(fv_pack and fv_pack.get("available") and fv_vel_res.get("fallback_reason") is None)
    fv_prov = {
        "source": "fashion_vault_shein_us",
        "data_origin": "live_fashion_vault_shein_us" if fv_live_ok else "missing_or_stale",
        "origin": "live" if fv_live_ok else "missing",
        "observed_at": str((fv_pack or {}).get("updated_at") or fv_as_of),
        "as_of": fv_as_of,
        "coverage": fv_cov,
        "freshness_days": fv_fresh,
        "confidence": "high" if (fv_live_ok and (fv_fresh is None or fv_fresh <= 3)) else ("medium" if fv_live_ok else "low"),
        "version": "signal-schema-v1",
    }

    cat_pack = (pack.get("by_category") or {}).get(category) or {}
    pivot_candidates = [k["keyword"] for k in (cat_pack.get("top_gt_keywords") or []) if k.get("lifecycle") in ("BREAKOUT_TRENDING", "RISING_SEASONAL", "CLASSIC_EVERGREEN")][:3]

    return {
        "available": True,
        "pack_updated_at": pack.get("updated_at"),
        "source_provenance": source_prov,
        "mcp_provenance": mcp_prov,
        "fashion_vault_provenance": fv_prov,
        "target_wear_window": pack.get("target_wear_window"),
        "matched_trend_keyword": top_kw_obj["keyword"] if top_kw_obj else None,
        "matched_data_origin": top_kw_obj["data_origin"] if top_kw_obj else "unmatched_neutral",
        "g_core_match": top_g_res,
        "trend_phase_eval": phase_eval,
        "qar_metrics": {
            "item_gt_burst_score": round(item_burst, 3),
            "item_gt_yoy_lead_score": round(item_yoy_lead, 1),
            "item_gt_yoy_ratio": round(item_yoy_ratio, 2),
            "item_gt_recent_4w": round(item_recent, 1),
            "item_gt_entropy": round(item_entropy, 3),
            "yoy_future_demand_ratio": traj_agg["yoy_future_demand_ratio"],
            "yoy_future_peak_weeks": traj_agg["yoy_future_peak_weeks"],
            "slope_4w": traj_agg["slope_4w"],
            "accel_4w_vs_8w": traj_agg["accel_4w_vs_8w"],
            "exog_category_burst_avg": round(exog_burst, 3),
            "relative_burst_vs_category": rel_burst_vs_cat,
            "trend_state": trend_state,
            "trend_lifecycle": lifecycle,
            "trend_discovery_bonus": trend_disc_bonus,
            "mcp_discovery_bonus": mcp_vel_res["mcp_discovery_bonus"],
            "fv_discovery_bonus": fv_vel_res["fv_discovery_bonus"],
            "trend_alignment_bonus": trend_bonus,
        },
        "mcp_discovery_match": mcp_vel_res,
        "fashion_vault_match": fv_vel_res,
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
