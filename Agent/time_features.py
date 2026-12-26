"""
Forward-Looking Time Analysis (Tầng A — as_of-strict) cho KBT-TrendPulse v3.0.

Giải quyết bài toán dự báo nhu cầu TƯƠNG LAI tại cửa sổ khách mặc & mua:
    t_target = as_of + lead_time_days  (mặc định 16 ngày ship + ramp video)
    cửa sổ bán mục tiêu = [t_target, t_target + 30 ngày]  (h = 2..6 tuần)

Cung cấp 4 nhóm hàm cốt lõi (100% deterministic, không leakage):
  1. Target-Window Forward Shift & Cyclical Encoding (`sin/cos` của ISO week tại `t_target`).
  2. 12-Month US Retail Holiday Calendar tại `t_target` (`days_to_next_major_holiday`,
     `sell_window_remaining_days`, `lead_time_decay_factor`).
  3. 52w Google Trends YoY Seasonal Lead (`yoy_future_demand_ratio`, `yoy_future_peak_weeks`)
     & Trajectory Slope/Acceleration (`slope_4w`, `slope_8w`, `accel_4w_vs_8w` trên EXP α=0.35).
  4. Bộ phân loại 4 pha vòng đời + khóa `CONFLICT` (`classify_trend_phase`):
     CONFLICT -> EMERGING -> PEAKING -> FADING -> CLASSIC_EVERGREEN.
"""

from __future__ import annotations

import math
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

DEFAULT_LEAD_TIME_DAYS = 16

# 7 cửa sổ retail/lễ chính tại Mỹ phủ đủ 12 tháng
# (key, label, peak_month, peak_day, cutoff_offset_days, keywords)
US_RETAIL_HOLIDAYS: List[Dict[str, Any]] = [
    {
        "key": "valentine",
        "label": "Valentine's Day",
        "month": 2,
        "day": 14,
        "keywords": ["valentine", "heart", "romantic", "date night", "red lace", "sweetheart"],
    },
    {
        "key": "spring_break",
        "label": "Spring Break / Resort",
        "month": 3,
        "day": 25,
        "keywords": ["spring break", "resort", "vacation", "tropical", "floral midi", "pastel"],
    },
    {
        "key": "prom_grad",
        "label": "Prom & Graduation",
        "month": 5,
        "day": 15,
        "keywords": ["prom", "graduation", "formal", "evening gown", "cocktail", "satin maxi", "bridesmaid"],
    },
    {
        "key": "summer_july4",
        "label": "Summer / 4th of July",
        "month": 7,
        "day": 4,
        "keywords": ["summer", "beach", "bikini", "swim", "sundress", "linen", "sleeveless", "halter", "backless"],
    },
    {
        "key": "back_to_campus",
        "label": "Back to Campus / Early Fall",
        "month": 9,
        "day": 1,
        "keywords": ["back to school", "campus", "preppy", "cardigan", "plaid", "knit", "sweater", "autumn", "fall"],
    },
    {
        "key": "halloween",
        "label": "Halloween",
        "month": 10,
        "day": 31,
        "keywords": ["halloween", "costume", "witch", "pumpkin", "goth", "spider", "cosplay", "skeleton"],
    },
    {
        "key": "bfcm_xmas_nye",
        "label": "BFCM / Christmas / NYE",
        "month": 12,
        "day": 25,
        "keywords": [
            "christmas", "xmas", "santa", "reindeer", "snowflake", "holiday",
            "new year", "nye", "sequin", "glitter", "velvet", "winter", "puffer", "fleece", "coat", "trench",
        ],
    },
]


def parse_as_of_date(as_of: Any) -> date:
    if isinstance(as_of, datetime):
        return as_of.date()
    if isinstance(as_of, date):
        return as_of
    s = str(as_of or "").strip()
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%d/%m/%Y"):
        try:
            return datetime.strptime(s[:10], fmt).date()
        except Exception:
            continue
    return date.today()


def compute_target_window_features(
    as_of: Any,
    lead_time_days: int = DEFAULT_LEAD_TIME_DAYS,
    target_sell_date: Any = None,
) -> Dict[str, Any]:
    """
    Dịch cửa sổ đánh giá sang `t_target`:
      - Nếu người dùng tự nhập `target_sell_date`: dùng thẳng làm `t_target` và tính ngược `order_deadline = t_target - lead_time_days`.
      - Nếu bỏ trống: tự động tính `t_target = as_of + lead_time_days`.
    """
    d_as_of = parse_as_of_date(as_of)
    lead_d = int(lead_time_days)
    has_custom_target = target_sell_date is not None and str(target_sell_date).strip() != ""
    if has_custom_target:
        d_target = parse_as_of_date(target_sell_date)
        d_order_deadline = d_target - timedelta(days=lead_d)
        mode = "user_target_sell_date"
    else:
        d_target = d_as_of + timedelta(days=lead_d)
        d_order_deadline = d_as_of
        mode = "auto_as_of_plus_lead"

    iso_week = int(d_target.isocalendar().week)
    angle = 2.0 * math.pi * (iso_week / 52.0)
    return {
        "as_of_date": d_as_of.isoformat(),
        "lead_time_days": lead_d,
        "target_date_mode": mode,
        "target_sell_start": d_target.isoformat(),
        "target_sell_end": (d_target + timedelta(days=30)).isoformat(),
        "order_deadline": d_order_deadline.isoformat(),
        "days_until_order_deadline": int((d_order_deadline - d_as_of).days),
        "target_iso_week": iso_week,
        "target_month": int(d_target.month),
        "target_week_sin": round(math.sin(angle), 5),
        "target_week_cos": round(math.cos(angle), 5),
    }


def _next_occurrence(ref_date: date, month: int, day: int) -> date:
    cand = date(ref_date.year, month, day)
    # Nếu vừa qua lễ quá 7 ngày thì tính mốc năm sau; nếu trong vòng [-7, 0] ngày coi là vừa trễ pha
    if (cand - ref_date).days < -7:
        cand = date(ref_date.year + 1, month, day)
    return cand


def compute_holiday_lead_features(
    title: str,
    category: str = "",
    as_of: Any = None,
    lead_time_days: int = DEFAULT_LEAD_TIME_DAYS,
    gt_entropy: Optional[float] = None,
    target_sell_date: Any = None,
) -> Dict[str, Any]:
    """
    Tính khoảng cách tới dịp lễ khớp với sản phẩm tại `t_target`
    (ưu tiên `target_sell_date` nếu người dùng tự nhập, ngược lại `as_of + lead_time_days`),
    số ngày còn bán được (`sell_window_remaining_days`), và `lead_time_decay_factor`.
    """
    d_as_of = parse_as_of_date(as_of)
    has_custom_target = target_sell_date is not None and str(target_sell_date).strip() != ""
    d_target = parse_as_of_date(target_sell_date) if has_custom_target else (d_as_of + timedelta(days=int(lead_time_days)))
    ref_for_occ = d_target if has_custom_target else d_as_of
    blob = f"{title or ''} {category or ''}".lower()

    matched_holidays: List[Tuple[int, Dict[str, Any], date]] = []
    nearest_any: Optional[Tuple[int, Dict[str, Any], date]] = None

    for h in US_RETAIL_HOLIDAYS:
        h_date = _next_occurrence(ref_for_occ, h["month"], h["day"])
        # Số ngày từ khi hàng bắt đầu bán (t_target) tới ngày lễ (cutoff)
        rem_days = (h_date - d_target).days
        if nearest_any is None or abs(rem_days) < abs(nearest_any[0]):
            nearest_any = (rem_days, h, h_date)
        if any(kw in blob for kw in h["keywords"]):
            matched_holidays.append((rem_days, h, h_date))

    is_seasonal_item = len(matched_holidays) > 0
    if matched_holidays:
        # Chọn dịp lễ gần nhất với ngày hiện tại
        matched_holidays.sort(key=lambda x: abs(x[0]))
        rem_days, h_best, h_date = matched_holidays[0]
        matched_label = h_best["label"]
        matched_key = h_best["key"]
    else:
        rem_days, h_best, h_date = nearest_any  # type: ignore[misc]
        matched_label = f"Evergreen (nearest: {h_best['label']})"
        matched_key = "evergreen"

    days_to_next_major_holiday = int(rem_days)
    # Với hàng mùa vụ cụ thể: sell_window_remaining_days là số ngày bán trước cutoff lễ
    # Với hàng evergreen: không bị đóng cửa sổ ngắn hạn (gán 60 ngày)
    sell_window_remaining_days = int(rem_days) if is_seasonal_item else 60

    is_evergreen_entropy = gt_entropy is not None and float(gt_entropy) >= 0.80
    if (not is_seasonal_item) or is_evergreen_entropy:
        decay = 1.0
    elif sell_window_remaining_days <= 0:
        decay = 0.0
    else:
        decay = round(math.exp(-max(0.0, 14.0 - float(sell_window_remaining_days)) / 7.0), 4)

    # Cảnh báo trái mùa / lỡ hạn ship
    if is_seasonal_item and sell_window_remaining_days <= 0:
        window_status = "EXPIRED_BEFORE_ARRIVAL"
    elif is_seasonal_item and sell_window_remaining_days < 10:
        window_status = "TOO_LATE_TO_SHIP"
    elif is_seasonal_item and sell_window_remaining_days <= 55:
        window_status = "IN_PRIME_LEAD_WINDOW"
    elif is_seasonal_item and sell_window_remaining_days > 110:
        window_status = "OFF_SEASON_HOLD"
    else:
        window_status = "EVERGREEN_OR_NORMAL"

    return {
        "is_seasonal_item": bool(is_seasonal_item),
        "matched_holiday_key": matched_key,
        "matched_holiday_label": matched_label,
        "matched_holiday_date": h_date.isoformat(),
        "days_to_next_major_holiday": days_to_next_major_holiday,
        "sell_window_remaining_days": sell_window_remaining_days,
        "lead_time_decay_factor": float(decay),
        "window_status": window_status,
    }


def _exp_smooth(arr: np.ndarray, alpha: float = 0.35) -> np.ndarray:
    out = np.zeros_like(arr, dtype=float)
    if len(arr) == 0:
        return out
    out[0] = float(arr[0])
    for i in range(1, len(arr)):
        out[i] = alpha * float(arr[i]) + (1.0 - alpha) * out[i - 1]
    return out


def _ols_slope(arr: np.ndarray) -> float:
    n = len(arr)
    if n < 2:
        return 0.0
    x = np.arange(n, dtype=float)
    x_mean = float(np.mean(x))
    y_mean = float(np.mean(arr))
    denom = float(np.sum((x - x_mean) ** 2))
    if denom <= 1e-12:
        return 0.0
    return float(np.sum((x - x_mean) * (arr - y_mean)) / denom)


def compute_trajectory_metrics(
    series_52w: Sequence[float],
    lead_weeks: int = 2,
) -> Dict[str, Any]:
    """
    Tính các đặc trưng chuỗi thời gian hướng tương lai từ chuỗi Google Trends 52 tuần:
      - `yoy_future_demand_ratio`: tỷ số cầu cửa sổ t+3..6w năm ngoái / tuần hiện tại năm ngoái
      - `yoy_future_peak_weeks`: số tuần từ nay tới đỉnh mùa vụ gần nhất theo năm ngoái (0..9)
      - `slope_4w`, `slope_8w`, `accel_4w_vs_8w`: độ dốc & gia tốc bậc 2 trên chuỗi làm mượt EXP(α=0.35)
    """
    arr = np.asarray(series_52w, dtype=float)
    if len(arr) < 12:
        return {
            "yoy_future_demand_ratio": 1.0,
            "yoy_future_peak_weeks": 4,
            "slope_4w": 0.0,
            "slope_8w": 0.0,
            "accel_4w_vs_8w": 0.0,
        }

    u_exp = _exp_smooth(arr, alpha=0.35)

    # Chuẩn hóa độ dốc 4 tuần & 8 tuần gần nhất
    denom_4 = max(10.0, float(np.mean(u_exp[-8:])))
    denom_8 = max(10.0, float(np.mean(u_exp[-12:])))
    slope_4w = _ols_slope(u_exp[-4:]) / denom_4
    slope_8w = _ols_slope(u_exp[-8:]) / denom_8
    accel = slope_4w - slope_8w

    # 52w YoY Seasonal Lead (GTM-Transformer lag 50-52w):
    # Đầu mảng arr[0:3] là cùng kỳ năm ngoái; arr[lead_weeks : lead_weeks+4] là 2..6 tuần tới của năm ngoái
    if len(arr) >= 40:
        lw = max(1, min(4, int(lead_weeks)))
        yoy_now = float(np.mean(arr[0:3])) + 5.0
        yoy_fut = float(np.mean(arr[lw : lw + 4])) + 5.0
        yoy_ratio = yoy_fut / max(1.0, yoy_now)
        lookahead = arr[0 : min(10, len(arr))]
        peak_weeks = int(np.argmax(lookahead))
    else:
        yoy_ratio = 1.0
        peak_weeks = 4

    return {
        "yoy_future_demand_ratio": round(float(yoy_ratio), 4),
        "yoy_future_peak_weeks": int(peak_weeks),
        "slope_4w": round(float(slope_4w), 4),
        "slope_8w": round(float(slope_8w), 4),
        "accel_4w_vs_8w": round(float(accel), 4),
    }


def classify_trend_phase(
    burst: float,
    gt_entropy: float,
    rel_burst_vs_cat: float,
    trajectory: Dict[str, Any],
    origin: str = "live",
) -> Dict[str, Any]:
    """
    Phân loại pha vòng đời xu hướng theo thứ tự ưu tiên cứng (tích hợp khóa CONFLICT của gop_y.md):
      1. FALLBACK  (origin != 'live')          -> allow_positive_bonus = False
      2. CONFLICT  (rel_burst_vs_cat <= -1.0)  -> allow_positive_bonus = False, cap confidence
      3. PEAKING   (burst cao nhưng giảm tốc hoặc YoY sắp rơi / đã sát đỉnh) -> bonus = 0, PEAK_RISK
      4. EMERGING  (đang lên sớm + YoY tương lai ủng hộ) -> mở Discovery bonus
      5. FADING    (đang rơi)                  -> phạt nhẹ / cấm đẩy
      6. CLASSIC_EVERGREEN / STABLE
    """
    slope_4w = float(trajectory.get("slope_4w", 0.0))
    accel = float(trajectory.get("accel_4w_vs_8w", 0.0))
    yoy_ratio = float(trajectory.get("yoy_future_demand_ratio", 1.0))
    peak_weeks = int(trajectory.get("yoy_future_peak_weeks", 4))

    if str(origin or "").lower() != "live":
        return {
            "trend_state": "FALLBACK",
            "allow_positive_bonus": False,
            "is_conflict": False,
            "severe_conflict": False,
            "peak_risk": False,
            "reason": "Non-live fallback trend data; positive discovery bonus locked to 0.",
        }

    # 1. Hard CONFLICT guard (gop_y.md §4.1)
    if float(rel_burst_vs_cat) <= -1.0:
        severe = float(rel_burst_vs_cat) <= -2.0
        return {
            "trend_state": "CONFLICT",
            "allow_positive_bonus": False,
            "is_conflict": True,
            "severe_conflict": severe,
            "peak_risk": False,
            "reason": (
                f"relative_burst_vs_category={rel_burst_vs_cat:.3f} <= -2.0 (severe conflict, warning only)"
                if severe
                else f"relative_burst_vs_category={rel_burst_vs_cat:.3f} <= -1.0 (trend weaker than category)"
            ),
        }

    # 2. PEAKING guard (tránh bẫy mua đúng đỉnh)
    if float(burst) >= 1.25 and (accel < -0.01 or yoy_ratio < 0.90 or peak_weeks <= 1):
        return {
            "trend_state": "PEAKING",
            "allow_positive_bonus": False,
            "is_conflict": False,
            "severe_conflict": False,
            "peak_risk": True,
            "reason": (
                f"PEAK_RISK: burst={burst:.2f} but accel={accel:.3f}, "
                f"yoy_future_ratio={yoy_ratio:.2f}, peak_weeks={peak_weeks}"
            ),
        }

    # 3. EMERGING (lên sớm + tương lai ủng hộ)
    if (
        (slope_4w > 0.03 and accel >= -0.01 and yoy_ratio >= 1.05 and float(burst) >= 1.05 and peak_weeks >= 2)
        or (float(burst) >= 1.25 and accel >= -0.01 and yoy_ratio >= 0.90 and peak_weeks >= 2)
    ):
        return {
            "trend_state": "EMERGING",
            "allow_positive_bonus": True,
            "is_conflict": False,
            "severe_conflict": False,
            "peak_risk": False,
            "reason": (
                f"EMERGING: slope_4w={slope_4w:.3f}, accel={accel:.3f}, "
                f"yoy_future_ratio={yoy_ratio:.2f}, peak_weeks={peak_weeks}"
            ),
        }

    # 4. FADING
    if slope_4w < -0.02 and (float(burst) < 0.90 or yoy_ratio < 0.80):
        return {
            "trend_state": "FADING",
            "allow_positive_bonus": False,
            "is_conflict": False,
            "severe_conflict": False,
            "peak_risk": False,
            "reason": f"FADING: slope_4w={slope_4w:.3f}, burst={burst:.2f}, yoy_future_ratio={yoy_ratio:.2f}",
        }

    # 5. CLASSIC_EVERGREEN / STABLE
    if float(gt_entropy) >= 0.85 and abs(slope_4w) <= 0.03:
        return {
            "trend_state": "CLASSIC_EVERGREEN",
            "allow_positive_bonus": False,
            "is_conflict": False,
            "severe_conflict": False,
            "peak_risk": False,
            "reason": f"CLASSIC_EVERGREEN: entropy={gt_entropy:.2f}, slope_4w={slope_4w:.3f}",
        }

    return {
        "trend_state": "STABLE",
        "allow_positive_bonus": False,
        "is_conflict": False,
        "severe_conflict": False,
        "peak_risk": False,
        "reason": f"STABLE: burst={burst:.2f}, slope_4w={slope_4w:.3f}",
    }
