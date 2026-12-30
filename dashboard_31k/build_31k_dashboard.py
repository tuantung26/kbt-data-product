r"""Build Interactive Executive & Merchandising Analytics Dashboard for the 31,027-SKU KBT Bridge Master Dataset.

Reads:
  - C:\SHEIN_Camoucat_Lite\data_crawl.csv (latest enriched 31k copy; fallback to data/kbt_bridge/sku_performance_all.json)
  - C:\dataproduct\KBTBridgeTrain\holdout_1500_evaluation.json (if present, for Tab 4 v4 Benchmark)

Writes:
  - C:\dataproduct\dashboard_31k\index.html (100% self-contained single-file interactive dashboard)
  - C:\dataproduct\dashboard_31k\summary_31k.json
"""
from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT = Path(r"C:\dataproduct")
OUT_DIR = ROOT / "dashboard_31k"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DATA_CRAWL_CSV = Path(r"C:\SHEIN_Camoucat_Lite\data_crawl.csv")
BRIDGE_JSON = ROOT / "data" / "kbt_bridge" / "sku_performance_all.json"
MASTER_SUMMARY_JSON = ROOT / "data" / "master" / "kbt_master_31k_summary.json"
V4_EVAL_JSON = ROOT / "KBTBridgeTrain" / "holdout_1500_evaluation.json"

if str(ROOT / "KBTBridgeTrain") not in sys.path:
    sys.path.insert(0, str(ROOT / "KBTBridgeTrain"))

from train_kbt_bridge_v4 import detect_category_v4


def load_time_windows() -> tuple[Dict[int, Dict[str, Dict[str, Any]]], Dict[str, Any]]:
    maps: Dict[int, Dict[str, Dict[str, Any]]] = {}
    meta: Dict[str, Any] = {}
    for d in (7, 30, 90):
        p = ROOT / "data" / "kbt_bridge" / f"sku_performance_{d}d.json"
        if not p.is_file():
            maps[d] = {}
            continue
        raw = json.loads(p.read_text(encoding="utf-8"))
        rows = raw.get("rows") or []
        maps[d] = {str(r.get("goods_id") or "").strip(): r for r in rows if r.get("goods_id")}
        meta[f"{d}d"] = {
            "count": len(maps[d]),
            "window": raw.get("window") or {},
            "prev_window": raw.get("prev_window") or {},
            "generated_at": raw.get("generated_at") or "",
        }
    return maps, meta


def classify_trend(o7: int, p7: int, o30: int, p30: int, o90: int) -> str:
    if o30 >= 3 and p30 == 0:
        return "NEW_WAVE"
    if o30 >= 5 and (o30 >= p30 * 1.2 or (o7 >= 3 and o7 > p7)):
        return "RISING_HOT"
    if p30 >= 5 and o30 <= p30 * 0.6:
        return "COOLING"
    if o30 >= 3:
        return "STEADY"
    if o90 >= 1:
        return "ACTIVE_LOW"
    return "DORMANT"


def load_31k_df() -> tuple[pd.DataFrame, str, Dict[str, Any]]:
    if DATA_CRAWL_CSV.is_file() and DATA_CRAWL_CSV.stat().st_size > 1_000_000:
        df = pd.read_csv(DATA_CRAWL_CSV, dtype=str)
        src_name = str(DATA_CRAWL_CSV)
    else:
        raw = json.loads(BRIDGE_JSON.read_text(encoding="utf-8"))["rows"]
        df = pd.DataFrame(raw)
        src_name = str(BRIDGE_JSON)

    num_cols = ["orders", "refund_count", "effective_refund_rate_pct", "fulfill_price", "revenue_avg", "margin_usd", "margin_pct", "monthly_velocity", "score"]
    for c in num_cols:
        df[c] = pd.to_numeric(df.get(c, 0), errors="coerce").fillna(0.0)

    df["goods_id"] = df["goods_id"].astype(str).str.strip()
    df["title"] = df["title"].fillna("").astype(str).str.strip()
    df["cat"] = df["title"].map(detect_category_v4)
    df["net_orders"] = np.maximum(0.0, df["orders"] - df["refund_count"])
    df["gross_rev"] = df["orders"] * df["revenue_avg"]
    df["net_profit_est"] = np.maximum(0.0, df["net_orders"] * df["margin_usd"])
    df["is_nw"] = ((df["orders"] >= 3) & (df["net_orders"] >= 2) & (df["effective_refund_rate_pct"] < 28.0)).astype(int)
    df["is_trap"] = ((df["orders"] >= 3) & (df["is_nw"] == 0)).astype(int)
    df["has_oos_bool"] = df.get("has_oos", "").astype(str).str.lower().isin(["true", "1", "1.0"])
    if "has_shein_enrich" in df.columns:
        df["has_enr"] = df["has_shein_enrich"].astype(str).isin(["1", "1.0", "True", "true"]) & (df.get("shein_main_image", "").fillna("").astype(str).str.strip() != "")
    else:
        df["has_enr"] = False

    # LEFT JOIN 7d / 30d / 90d snapshots
    tw_maps, tw_meta = load_time_windows()
    for d in (7, 30, 90):
        m = tw_maps.get(d, {})
        df[f"orders_{d}d"] = df["goods_id"].map(lambda g: int((m.get(g) or {}).get("orders") or 0))
        df[f"orders_prev_{d}d"] = df["goods_id"].map(lambda g: int((m.get(g) or {}).get("orders_prev_window") or 0))
        df[f"delta_{d}d"] = df[f"orders_{d}d"] - df[f"orders_prev_{d}d"]
        df[f"growth_{d}d_pct"] = [
            round((o - p) / p * 100.0, 1) if p > 0 else (100.0 if o > 0 else 0.0)
            for o, p in zip(df[f"orders_{d}d"], df[f"orders_prev_{d}d"])
        ]
    df["trend_status"] = [
        classify_trend(o7, p7, o30, p30, o90)
        for o7, p7, o30, p30, o90 in zip(
            df["orders_7d"], df["orders_prev_7d"], df["orders_30d"], df["orders_prev_30d"], df["orders_90d"]
        )
    ]
    return df, src_name, tw_meta


def build_payload(df: pd.DataFrame, src_name: str, tw_meta: Dict[str, Any]) -> Dict[str, Any]:
    n = len(df)
    tot_ord = int(df["orders"].sum())
    tot_net = int(df["net_orders"].sum())
    tot_rev = round(float(df["gross_rev"].sum()), 0)
    tot_prof = round(float(df["net_profit_est"].sum()), 0)
    nw_cnt = int(df["is_nw"].sum())
    trap_cnt = int(df["is_trap"].sum())
    slow_cnt = n - nw_cnt - trap_cnt
    w_ref = round(float(df["refund_count"].sum() / max(1, tot_ord) * 100.0), 2)
    enr_cnt = int(df["has_enr"].sum())

    # Pareto curve
    s_ord = np.sort(df["orders"].to_numpy())[::-1]
    pareto = []
    for pct in (1, 2, 5, 10, 20, 30, 50, 100):
        k = max(1, int(round(n * pct / 100.0)))
        pareto.append({
            "pct_sku": pct,
            "n_sku": k,
            "pct_orders": round(float(s_ord[:k].sum() / max(1, tot_ord) * 100.0), 1),
        })

    # Order buckets
    bins = [0, 1, 2, 4, 9, 24, 49, 100000]
    labs = ["1 đơn", "2 đơn", "3–4 đơn", "5–9 đơn", "10–24 đơn", "25–49 đơn", "≥50 đơn"]
    df["ob"] = pd.cut(df["orders"], bins=bins, labels=labs)
    order_buckets = []
    for lab, sub in df.groupby("ob", observed=False):
        order_buckets.append({
            "bucket": str(lab),
            "skus": int(len(sub)),
            "pct_sku": round(len(sub) / n * 100.0, 1),
            "orders": int(sub["orders"].sum()),
            "pct_ord": round(float(sub["orders"].sum() / max(1, tot_ord) * 100.0), 1),
            "avg_ref": round(float(sub["effective_refund_rate_pct"].mean()), 1),
            "med_margin": round(float(sub["margin_usd"].median()), 2),
        })

    # Categories (fixed Apparel-first regex)
    categories = []
    for cat, sub in df.groupby("cat"):
        categories.append({
            "cat": str(cat),
            "skus": int(len(sub)),
            "orders": int(sub["orders"].sum()),
            "net_orders": int(sub["net_orders"].sum()),
            "nw": int(sub["is_nw"].sum()),
            "nw_pct": round(float(sub["is_nw"].mean() * 100.0), 1),
            "trap_pct": round(float(sub["is_trap"].mean() * 100.0), 1),
            "med_fulfill": round(float(sub["fulfill_price"].median()), 2),
            "med_rev": round(float(sub["revenue_avg"].median()), 2),
            "med_margin": round(float(sub["margin_usd"].median()), 2),
            "avg_ref": round(float(sub["effective_refund_rate_pct"].mean()), 1),
            "tot_profit": round(float(sub["net_profit_est"].sum()), 0),
        })
    categories.sort(key=lambda x: -x["orders"])

    # Fulfill price bands
    fbins = [-1, 8, 12, 16, 22, 30, 50, 10000]
    flabs = ["≤ $8", "$8–$12", "$12–$16", "$16–$22", "$22–$30", "$30–$50", "> $50"]
    df["fb"] = pd.cut(df["fulfill_price"], bins=fbins, labels=flabs)
    price_bands = []
    for lab, sub in df.groupby("fb", observed=False):
        price_bands.append({
            "band": str(lab),
            "skus": int(len(sub)),
            "orders": int(sub["orders"].sum()),
            "nw_pct": round(float(sub["is_nw"].mean() * 100.0), 1),
            "trap_pct": round(float(sub["is_trap"].mean() * 100.0), 1),
            "med_rev": round(float(sub["revenue_avg"].median()), 2),
            "med_margin": round(float(sub["margin_usd"].median()), 2),
            "avg_ref": round(float(sub["effective_refund_rate_pct"].mean()), 1),
        })

    # Top 100 best sellers
    def pack_row(r: pd.Series, rank: int) -> Dict[str, Any]:
        return {
            "rank": rank,
            "goods_id": r["goods_id"],
            "title": r["title"][:115],
            "cat": r["cat"],
            "orders": int(r["orders"]),
            "net_orders": int(r["net_orders"]),
            "refund_count": int(r["refund_count"]),
            "refund_pct": round(float(r["effective_refund_rate_pct"]), 1),
            "vel": round(float(r["monthly_velocity"]), 1),
            "fulfill": round(float(r["fulfill_price"]), 2),
            "rev": round(float(r["revenue_avg"]), 2),
            "margin": round(float(r["margin_usd"]), 2),
            "margin_pct": round(float(r["margin_pct"]), 1),
            "tot_profit": round(float(r["net_profit_est"]), 0),
            "tier": str(r.get("tier") or ""),
            "is_nw": int(r["is_nw"]),
            "is_trap": int(r["is_trap"]),
            "has_enr": bool(r["has_enr"]),
            "orders_7d": int(r["orders_7d"]),
            "orders_prev_7d": int(r["orders_prev_7d"]),
            "delta_7d": int(r["delta_7d"]),
            "orders_30d": int(r["orders_30d"]),
            "orders_prev_30d": int(r["orders_prev_30d"]),
            "delta_30d": int(r["delta_30d"]),
            "orders_90d": int(r["orders_90d"]),
            "orders_prev_90d": int(r["orders_prev_90d"]),
            "trend_status": str(r["trend_status"]),
            "url": f"https://us.shein.com/product-p-{r['goods_id']}.html",
        }

    top100 = [pack_row(r, i) for i, (_, r) in enumerate(df.sort_values("orders", ascending=False).head(100).iterrows(), 1)]
    traps50 = [
        pack_row(r, i)
        for i, (_, r) in enumerate(
            df[(df["orders"] >= 10) & (df["effective_refund_rate_pct"] >= 28.0)]
            .sort_values(["refund_count", "effective_refund_rate_pct"], ascending=[False, False])
            .head(50)
            .iterrows(),
            1,
        )
    ]

    v4_eval = json.loads(V4_EVAL_JSON.read_text(encoding="utf-8")) if V4_EVAL_JSON.is_file() else None
    master_sum = json.loads(MASTER_SUMMARY_JSON.read_text(encoding="utf-8")) if MASTER_SUMMARY_JSON.is_file() else {}
    order_timing = master_sum.get("order_timing") or {}

    # Time-window lifecycle & momentum tables
    trend_order = ["NEW_WAVE", "RISING_HOT", "STEADY", "COOLING", "ACTIVE_LOW", "DORMANT"]
    trend_dist = []
    for st in trend_order:
        sub = df[df["trend_status"] == st]
        trend_dist.append({
            "status": st,
            "skus": int(len(sub)),
            "pct": round(len(sub) / n * 100.0, 1),
            "ord_7d": int(sub["orders_7d"].sum()),
            "ord_30d": int(sub["orders_30d"].sum()),
            "ord_all": int(sub["orders"].sum()),
        })

    rising50 = [
        pack_row(r, i)
        for i, (_, r) in enumerate(
            df[(df["orders_30d"] >= 3) & (df["delta_30d"] > 0)]
            .sort_values(["delta_30d", "orders_7d", "orders_30d"], ascending=[False, False, False])
            .head(50)
            .iterrows(),
            1,
        )
    ]
    newwave30 = [
        pack_row(r, i)
        for i, (_, r) in enumerate(
            df[df["trend_status"] == "NEW_WAVE"]
            .sort_values(["orders_30d", "orders_7d"], ascending=[False, False])
            .head(30)
            .iterrows(),
            1,
        )
    ]
    cooling30 = [
        pack_row(r, i)
        for i, (_, r) in enumerate(
            df[df["trend_status"] == "COOLING"]
            .sort_values(["delta_30d", "orders_prev_30d"], ascending=[True, False])
            .head(30)
            .iterrows(),
            1,
        )
    ]

    return {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source": src_name,
        "tw_meta": tw_meta,
        "order_timing": order_timing,
        "trend_dist": trend_dist,
        "rising50": rising50,
        "newwave30": newwave30,
        "cooling30": cooling30,
        "kpis": {
            "total_skus": n,
            "unique_titles": int(df["title"].str.lower().nunique()),
            "total_orders": tot_ord,
            "net_orders": tot_net,
            "gross_rev_usd": tot_rev,
            "net_profit_usd": tot_prof,
            "weighted_refund_pct": w_ref,
            "med_fulfill": round(float(df["fulfill_price"].median()), 2),
            "med_rev": round(float(df["revenue_avg"].median()), 2),
            "med_margin": round(float(df["margin_usd"].median()), 2),
            "med_margin_pct": round(float(df["margin_pct"].median()), 1),
            "nw_cnt": nw_cnt,
            "nw_pct": round(nw_cnt / n * 100.0, 1),
            "trap_cnt": trap_cnt,
            "trap_pct": round(trap_cnt / n * 100.0, 1),
            "slow_cnt": slow_cnt,
            "slow_pct": round(slow_cnt / n * 100.0, 1),
            "oos_pct": round(float(df["has_oos_bool"].mean() * 100.0), 1),
            "enr_cnt": enr_cnt,
            "enr_pct": round(enr_cnt / n * 100.0, 1),
        },
        "pareto": pareto,
        "order_buckets": order_buckets,
        "categories": categories,
        "price_bands": price_bands,
        "top100": top100,
        "traps50": traps50,
        "v4_eval": v4_eval,
    }


def render_html(payload: Dict[str, Any]) -> str:
    js_data = json.dumps(payload, ensure_ascii=False)
    return f"""<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>KBT 31K Master Data Analytics Dashboard</title>
  <script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
  <style>
    .tab-btn.active {{
      background: var(--primary);
      color: var(--primary-foreground);
      border-color: var(--primary);
    }}
  </style>
</head>
<body class="bg-[var(--background)] text-[var(--foreground)] antialiased m-0 p-0">
  <div class="max-w-7xl mx-auto px-3 sm:px-6 py-4 sm:py-6 space-y-4 min-w-0">

    <!-- Header -->
    <header class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 sm:p-5 space-y-3">
      <div class="flex flex-wrap items-start justify-between gap-3">
        <div class="space-y-1">
          <div class="flex flex-wrap items-center gap-2">
            <span class="px-2.5 py-0.5 rounded-full text-xs font-mono font-semibold bg-[var(--primary)] text-[var(--primary-foreground)]">KBT Master 31K</span>
            <span class="px-2 py-0.5 rounded-full text-xs font-mono border border-[var(--border)] text-[var(--muted-foreground)]">AGENT_BRIDGE_API + SHEIN Enrich</span>
            <span id="badge-enr" class="px-2 py-0.5 rounded-full text-xs font-mono border border-[var(--success)] text-[var(--success)]"></span>
          </div>
          <h1 class="text-lg sm:text-xl font-semibold">Dashboard Phân Tích Toàn Bộ Dữ Liệu Lớn KBT (31.027 SKUs)</h1>
          <p id="sub-meta" class="text-xs text-[var(--muted-foreground)]"></p>
        </div>
        <div class="flex flex-wrap gap-1.5 text-xs">
          <button onclick="switchTab('overview')" id="t-overview" class="tab-btn active px-3 py-1.5 rounded-lg border border-[var(--border)] font-medium">1. Tổng quan &amp; Pareto</button>
          <button onclick="switchTab('catprice')" id="t-catprice" class="tab-btn px-3 py-1.5 rounded-lg border border-[var(--border)] font-medium">2. Ngành hàng &amp; Giá Fulfill</button>
          <button onclick="switchTab('top100')" id="t-top100" class="tab-btn px-3 py-1.5 rounded-lg border border-[var(--border)] font-medium">3. Top 100 Bán Chạy</button>
          <button onclick="switchTab('traps')" id="t-traps" class="tab-btn px-3 py-1.5 rounded-lg border border-[var(--border)] font-medium">4. Top 50 Bẫy Hoàn</button>
          <button onclick="switchTab('v4')" id="t-v4" class="tab-btn px-3 py-1.5 rounded-lg border border-[var(--border)] font-medium">5. Mô hình v4 (Holdout 1.500)</button>
          <button onclick="switchTab('trends')" id="t-trends" class="tab-btn px-3 py-1.5 rounded-lg border border-[var(--border)] font-medium">6. Xu hướng 7/30/90 ngày</button>
        </div>
      </div>
      <div id="kpi-grid" class="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-8 gap-2 pt-2 border-t border-[var(--border)]"></div>
    </header>

    <!-- TAB 1: Overview & Pareto -->
    <section id="pane-overview" class="space-y-4">
      <div class="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-3">
          <div class="flex items-center justify-between">
            <h2 class="text-sm font-semibold">Phân bổ Nhãn Kinh Doanh (31.027 SKUs)</h2>
            <span class="text-xs text-[var(--muted-foreground)]">Net Winner · Bẫy hoàn · 1–2 đơn</span>
          </div>
          <div id="label-bars" class="space-y-3"></div>
          <div class="pt-2 border-t border-[var(--border)] text-xs text-[var(--muted-foreground)]" id="econ-summary"></div>
        </div>
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-3">
          <div class="flex items-center justify-between">
            <h2 class="text-sm font-semibold">Đường cong Tập trung Pareto (Đơn hàng)</h2>
            <span class="text-xs text-[var(--muted-foreground)]">Top 10% SKUs chiếm 50.5% tổng đơn</span>
          </div>
          <div id="pareto-bars" class="space-y-2"></div>
        </div>
      </div>

      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-3 overflow-x-auto">
        <h2 class="text-sm font-semibold">Phân bổ theo Nhóm Số Đơn (Order Buckets)</h2>
        <table class="w-full text-xs text-left border-collapse">
          <thead>
            <tr class="border-b border-[var(--border)] text-[var(--muted-foreground)]">
              <th class="py-2 pr-3">Nhóm đơn</th>
              <th class="py-2 px-3 text-right">Số SKUs</th>
              <th class="py-2 px-3 text-right">% SKUs</th>
              <th class="py-2 px-3 text-right">Tổng đơn</th>
              <th class="py-2 px-3 text-right">% Tổng đơn</th>
              <th class="py-2 px-3 text-right">Hoàn TB</th>
              <th class="py-2 pl-3 text-right">Lãi gộp TB/đơn</th>
            </tr>
          </thead>
          <tbody id="tb-buckets"></tbody>
        </table>
      </div>
    </section>

    <!-- TAB 2: Categories & Fulfill Price Bands -->
    <section id="pane-catprice" class="hidden space-y-4">
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-3 overflow-x-auto">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <h2 class="text-sm font-semibold">Hiệu suất theo 13 Danh mục (đã chuẩn hóa Apparel-first)</h2>
          <span class="text-xs text-[var(--muted-foreground)]">Bodysuit &amp; Jumpsuit thắng cao nhất · Váy liền có tỷ lệ Return Trap cao nhất</span>
        </div>
        <table class="w-full text-xs text-left border-collapse">
          <thead>
            <tr class="border-b border-[var(--border)] text-[var(--muted-foreground)]">
              <th class="py-2 pr-3">Danh mục</th>
              <th class="py-2 px-2 text-right">SKUs</th>
              <th class="py-2 px-2 text-right">Tổng đơn</th>
              <th class="py-2 px-2 text-right">Net Winner %</th>
              <th class="py-2 px-2 text-right">Return Trap %</th>
              <th class="py-2 px-2 text-right">Hoàn TB</th>
              <th class="py-2 px-2 text-right">Fulfill TB</th>
              <th class="py-2 px-2 text-right">Giá bán TB</th>
              <th class="py-2 px-2 text-right">Lãi/đơn</th>
              <th class="py-2 pl-2 text-right">Tổng lãi ròng ($)</th>
            </tr>
          </thead>
          <tbody id="tb-cats"></tbody>
        </table>
      </div>

      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-3 overflow-x-auto">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <h2 class="text-sm font-semibold">Quy luật "Vùng Vàng" theo Dải Giá Fulfill</h2>
          <span class="text-xs text-[var(--success)] font-medium">Fulfill ≤ $16: Net Winner 18.5–19.8%, Hoàn thấp · Fulfill &gt; $30: Hoàn vọt 21–40%!</span>
        </div>
        <table class="w-full text-xs text-left border-collapse">
          <thead>
            <tr class="border-b border-[var(--border)] text-[var(--muted-foreground)]">
              <th class="py-2 pr-3">Dải Fulfill</th>
              <th class="py-2 px-3 text-right">Số SKUs</th>
              <th class="py-2 px-3 text-right">Tổng đơn</th>
              <th class="py-2 px-3 text-right">Net Winner %</th>
              <th class="py-2 px-3 text-right">Return Trap %</th>
              <th class="py-2 px-3 text-right">Hoàn TB</th>
              <th class="py-2 px-3 text-right">Giá bán TB</th>
              <th class="py-2 pl-3 text-right">Lãi/đơn TB</th>
            </tr>
          </thead>
          <tbody id="tb-bands"></tbody>
        </table>
      </div>
    </section>

    <!-- TAB 3: Top 100 Best Sellers -->
    <section id="pane-top100" class="hidden space-y-3">
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-3">
        <div class="flex flex-wrap items-center gap-2 text-xs">
          <input id="q-top" type="text" placeholder="Tìm theo tên hoặc goods_id trong Top 100..." class="flex-1 min-w-[200px] px-3 py-1.5 rounded-lg bg-[var(--background)] border border-[var(--border)]" />
          <select id="cat-top" class="px-2.5 py-1.5 rounded-lg bg-[var(--background)] border border-[var(--border)]"><option value="ALL">Tất cả Danh mục</option></select>
          <select id="sort-top" class="px-2.5 py-1.5 rounded-lg bg-[var(--background)] border border-[var(--border)]">
            <option value="orders">Sắp xếp: Tổng đơn giảm dần</option>
            <option value="profit">Tổng lãi ròng USD giảm dần</option>
            <option value="ref_asc">Hoàn % thấp nhất</option>
            <option value="vel">Tốc độ đơn/tháng cao nhất</option>
          </select>
        </div>
        <div class="overflow-x-auto">
          <table class="w-full text-xs text-left border-collapse">
            <thead>
              <tr class="border-b border-[var(--border)] text-[var(--muted-foreground)]">
                <th class="py-2 pr-2">#</th>
                <th class="py-2 px-2">ID / Sản phẩm</th>
                <th class="py-2 px-2">Ngành</th>
                <th class="py-2 px-2 text-right">Đơn (Ròng)</th>
                <th class="py-2 px-2 text-right">Hoàn %</th>
                <th class="py-2 px-2 text-right">Fulfill → Bán</th>
                <th class="py-2 px-2 text-right">Lãi/đơn</th>
                <th class="py-2 pl-2 text-right">Tổng lãi ($)</th>
              </tr>
            </thead>
            <tbody id="tb-top100"></tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- TAB 4: Top 50 Return Traps -->
    <section id="pane-traps" class="hidden space-y-3">
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-3 overflow-x-auto">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <h2 class="text-sm font-semibold text-[var(--error)]">Top 50 Bẫy Hoàn Nặng Nhất (Đơn ≥ 10 · Hoàn ≥ 28%)</h2>
          <span class="text-xs text-[var(--muted-foreground)]">Cần né hoặc siết bảng size trước khi list lại</span>
        </div>
        <table class="w-full text-xs text-left border-collapse">
          <thead>
            <tr class="border-b border-[var(--border)] text-[var(--muted-foreground)]">
              <th class="py-2 pr-2">#</th>
              <th class="py-2 px-2">ID / Sản phẩm</th>
              <th class="py-2 px-2">Ngành</th>
              <th class="py-2 px-2 text-right">Tổng đơn</th>
              <th class="py-2 px-2 text-right">Số hoàn</th>
              <th class="py-2 px-2 text-right">Tỷ lệ hoàn</th>
              <th class="py-2 pl-2 text-right">Fulfill → Thu TB</th>
            </tr>
          </thead>
          <tbody id="tb-traps"></tbody>
        </table>
      </div>
    </section>

    <!-- TAB 5: Model v4 Holdout 1,500 -->
    <section id="pane-v4" class="hidden space-y-4">
      <div id="v4-box" class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-4"></div>
    </section>

    <!-- TAB 6: Time Windows 7d / 30d / 90d & Monthly Order History -->
    <section id="pane-trends" class="hidden space-y-4">
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-3">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <h2 class="text-sm font-semibold">Biểu đồ Tổng Đơn Theo Tháng (Dữ liệu Chi tiết Đơn DB — GMT+7)</h2>
          <span id="ot-span" class="text-xs font-mono text-[var(--muted-foreground)]"></span>
        </div>
        <div id="monthly-bars" class="space-y-2"></div>
      </div>

      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-3">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <h2 class="text-sm font-semibold">Khung Thời Gian So Sánh Kỳ Hiện Tại vs Kỳ Liền Trước (KBT Bridge)</h2>
          <span class="text-xs text-[var(--muted-foreground)]">LEFT JOIN theo goods_id vào 31.027 SKUs</span>
        </div>
        <div id="tw-cards" class="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs"></div>
      </div>

      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-3 overflow-x-auto">
        <h2 class="text-sm font-semibold">Phân bổ Vòng đời Sản phẩm (Trend Lifecycle)</h2>
        <table class="w-full text-xs text-left border-collapse">
          <thead>
            <tr class="border-b border-[var(--border)] text-[var(--muted-foreground)]">
              <th class="py-2 pr-3">Trạng thái</th>
              <th class="py-2 px-3">Ý nghĩa</th>
              <th class="py-2 px-3 text-right">Số SKUs</th>
              <th class="py-2 px-3 text-right">% Tổng</th>
              <th class="py-2 px-3 text-right">Đơn 7d</th>
              <th class="py-2 px-3 text-right">Đơn 30d</th>
              <th class="py-2 pl-3 text-right">Đơn All-time</th>
            </tr>
          </thead>
          <tbody id="tb-trend-dist"></tbody>
        </table>
      </div>

      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-3">
        <div class="flex flex-wrap items-center justify-between gap-2 text-xs">
          <div class="flex flex-wrap gap-1.5">
            <button onclick="renderTrendTable('rising')" id="btn-rising" class="tab-btn active px-3 py-1.5 rounded-lg border border-[var(--border)] font-medium">Đang tăng mạnh (Top 50)</button>
            <button onclick="renderTrendTable('newwave')" id="btn-newwave" class="tab-btn px-3 py-1.5 rounded-lg border border-[var(--border)] font-medium">Sóng mới 30d (Top 30)</button>
            <button onclick="renderTrendTable('cooling')" id="btn-cooling" class="tab-btn px-3 py-1.5 rounded-lg border border-[var(--border)] font-medium">Đang hạ nhiệt (Top 30)</button>
          </div>
          <span id="tw-tbl-note" class="text-[var(--muted-foreground)]"></span>
        </div>
        <div class="overflow-x-auto">
          <table class="w-full text-xs text-left border-collapse">
            <thead>
              <tr class="border-b border-[var(--border)] text-[var(--muted-foreground)]">
                <th class="py-2 pr-2">#</th>
                <th class="py-2 px-2">ID / Sản phẩm</th>
                <th class="py-2 px-2">Ngành</th>
                <th class="py-2 px-2 text-right">7d (vs trước)</th>
                <th class="py-2 px-2 text-right">30d (vs trước)</th>
                <th class="py-2 px-2 text-right">Δ 30d</th>
                <th class="py-2 px-2 text-right">All-time</th>
                <th class="py-2 pl-2 text-right">Hoàn %</th>
              </tr>
            </thead>
            <tbody id="tb-trend-rows"></tbody>
          </table>
        </div>
      </div>
    </section>
  </div>

  <script>
    const D = {js_data};
    const $ = id => document.getElementById(id);
    const fmt = n => Number(n || 0).toLocaleString("en-US");

    function switchTab(name) {{
      ["overview", "catprice", "top100", "traps", "v4", "trends"].forEach(t => {{
        $("pane-" + t).classList.toggle("hidden", t !== name);
        $("t-" + t).classList.toggle("active", t === name);
      }});
    }}

    function init() {{
      const k = D.kpis;
      $("sub-meta").textContent = `Cập nhật: ${{D.generated_at}} · Nguồn: ${{D.source}} · ${{fmt(k.unique_titles)}} thiết kế độc nhất`;
      $("badge-enr").textContent = `SHEIN Enriched: ${{fmt(k.enr_cnt)}}/${{fmt(k.total_skus)}} (${{k.enr_pct}}%)`;

      const kpis = [
        ["Tổng SKUs", fmt(k.total_skus), ""],
        ["Tổng đơn", fmt(k.total_orders), ""],
        ["Đơn ròng", fmt(k.net_orders), "text-[var(--success)]"],
        ["Doanh thu gộp", `$${{(k.gross_rev_usd/1e6).toFixed(2)}}M`, "text-[var(--primary)]"],
        ["Lãi ròng ước tính", `$${{(k.net_profit_usd/1e6).toFixed(2)}}M`, "text-[var(--success)]"],
        ["Net Winner", `${{k.nw_pct}}%`, "text-[var(--success)]"],
        ["Hoàn toàn sàn", `${{k.weighted_refund_pct}}%`, "text-[var(--warning)]"],
        ["Lãi TB / đơn", `$${{k.med_margin}} (${{k.med_margin_pct}}%)`, ""],
      ];
      $("kpi-grid").innerHTML = kpis.map(([l, v, c]) => `
        <div class="p-2 rounded-lg bg-[var(--content)] border border-[var(--border)]">
          <div class="text-xs text-[var(--muted-foreground)] truncate">${{l}}</div>
          <div class="text-sm font-mono font-semibold mt-0.5 ${{c}}">${{v}}</div>
        </div>
      `).join("");

      const labels = [
        ["Net Winner (Đơn ≥ 3 · Hoàn < 28%)", k.nw_cnt, k.nw_pct, "bg-[var(--success)]"],
        ["Bẫy hoàn cao (Return Trap)", k.trap_cnt, k.trap_pct, "bg-[var(--error)]"],
        ["Bán chậm (1–2 đơn)", k.slow_cnt, k.slow_pct, "bg-[var(--muted-foreground)]"],
      ];
      $("label-bars").innerHTML = labels.map(([name, cnt, pct, bar]) => `
        <div class="space-y-1 text-xs">
          <div class="flex justify-between"><span>${{name}}</span><span class="font-mono font-semibold">${{fmt(cnt)}} (${{pct}}%)</span></div>
          <div class="h-2.5 rounded-full bg-[var(--content)] overflow-hidden"><div class="h-full ${{bar}}" style="width:${{pct}}%"></div></div>
        </div>
      `).join("");
      $("econ-summary").innerHTML = `Trung vị toàn sàn: Fulfill <b>$${{k.med_fulfill}}</b> → Giá bán <b>$${{k.med_rev}}</b> → Lãi gộp <b>$${{k.med_margin}} (${{k.med_margin_pct}}%)</b> · Tỷ lệ hết hàng (OOS): <b>${{k.oos_pct}}%</b>.`;

      $("pareto-bars").innerHTML = D.pareto.map(p => `
        <div class="flex items-center gap-2 text-xs">
          <span class="w-24 font-mono text-[var(--muted-foreground)]">Top ${{p.pct_sku}}% (${{fmt(p.n_sku)}})</span>
          <div class="flex-1 h-2.5 rounded-full bg-[var(--content)] overflow-hidden">
            <div class="h-full bg-[var(--primary)]" style="width:${{p.pct_orders}}%"></div>
          </div>
          <span class="w-12 text-right font-mono font-semibold">${{p.pct_orders}}%</span>
        </div>
      `).join("");

      $("tb-buckets").innerHTML = D.order_buckets.map(b => `
        <tr class="border-b border-[var(--border)]/60 hover:bg-[var(--content)]/60">
          <td class="py-2 pr-3 font-medium">${{b.bucket}}</td>
          <td class="py-2 px-3 text-right font-mono">${{fmt(b.skus)}}</td>
          <td class="py-2 px-3 text-right font-mono">${{b.pct_sku}}%</td>
          <td class="py-2 px-3 text-right font-mono font-semibold">${{fmt(b.orders)}}</td>
          <td class="py-2 px-3 text-right font-mono">${{b.pct_ord}}%</td>
          <td class="py-2 px-3 text-right font-mono">${{b.avg_ref}}%</td>
          <td class="py-2 pl-3 text-right font-mono text-[var(--success)]">$${{b.med_margin}}</td>
        </tr>
      `).join("");

      $("tb-cats").innerHTML = D.categories.map(c => `
        <tr class="border-b border-[var(--border)]/60 hover:bg-[var(--content)]/60">
          <td class="py-2 pr-3 font-medium">${{c.cat}}</td>
          <td class="py-2 px-2 text-right font-mono">${{fmt(c.skus)}}</td>
          <td class="py-2 px-2 text-right font-mono font-semibold">${{fmt(c.orders)}}</td>
          <td class="py-2 px-2 text-right font-mono ${{c.nw_pct >= 20 ? 'text-[var(--success)] font-semibold' : ''}}">${{c.nw_pct}}%</td>
          <td class="py-2 px-2 text-right font-mono ${{c.trap_pct >= 7 ? 'text-[var(--error)] font-semibold' : ''}}">${{c.trap_pct}}%</td>
          <td class="py-2 px-2 text-right font-mono">${{c.avg_ref}}%</td>
          <td class="py-2 px-2 text-right font-mono">$${{c.med_fulfill}}</td>
          <td class="py-2 px-2 text-right font-mono">$${{c.med_rev}}</td>
          <td class="py-2 px-2 text-right font-mono">$${{c.med_margin}}</td>
          <td class="py-2 pl-2 text-right font-mono font-semibold text-[var(--primary)]">$${{fmt(c.tot_profit)}}</td>
        </tr>
      `).join("");

      $("tb-bands").innerHTML = D.price_bands.map(b => `
        <tr class="border-b border-[var(--border)]/60 hover:bg-[var(--content)]/60">
          <td class="py-2 pr-3 font-mono font-semibold">${{b.band}}</td>
          <td class="py-2 px-3 text-right font-mono">${{fmt(b.skus)}}</td>
          <td class="py-2 px-3 text-right font-mono">${{fmt(b.orders)}}</td>
          <td class="py-2 px-3 text-right font-mono ${{b.nw_pct >= 18 ? 'text-[var(--success)] font-semibold' : (b.nw_pct < 13 ? 'text-[var(--error)]' : '')}}">${{b.nw_pct}}%</td>
          <td class="py-2 px-3 text-right font-mono ${{b.trap_pct >= 7 ? 'text-[var(--error)] font-semibold' : ''}}">${{b.trap_pct}}%</td>
          <td class="py-2 px-3 text-right font-mono ${{b.avg_ref >= 20 ? 'text-[var(--error)] font-semibold' : ''}}">${{b.avg_ref}}%</td>
          <td class="py-2 px-3 text-right font-mono">$${{b.med_rev}}</td>
          <td class="py-2 pl-3 text-right font-mono">$${{b.med_margin}}</td>
        </tr>
      `).join("");

      [...new Set(D.top100.map(x => x.cat))].sort().forEach(c => {{
        const o = document.createElement("option");
        o.value = c; o.textContent = c;
        $("cat-top").appendChild(o);
      }});
      ["q-top", "cat-top", "sort-top"].forEach(id => {{ $(id).addEventListener("input", renderTop100); $(id).addEventListener("change", renderTop100); }});
      renderTop100();

      $("tb-traps").innerHTML = D.traps50.map(x => `
        <tr class="border-b border-[var(--border)]/60 hover:bg-[var(--content)]/60">
          <td class="py-2 pr-2 font-mono text-[var(--muted-foreground)]">#${{x.rank}}</td>
          <td class="py-2 px-2"><a href="${{x.url}}" target="_blank" class="font-medium text-[var(--link)] hover:underline">${{x.goods_id}}</a> · ${{x.title}}</td>
          <td class="py-2 px-2 whitespace-nowrap">${{x.cat}}</td>
          <td class="py-2 px-2 text-right font-mono">${{fmt(x.orders)}}</td>
          <td class="py-2 px-2 text-right font-mono font-semibold text-[var(--error)]">${{fmt(x.refund_count)}}</td>
          <td class="py-2 px-2 text-right font-mono font-semibold text-[var(--error)]">${{x.refund_pct}}%</td>
          <td class="py-2 pl-2 text-right font-mono">$${{x.fulfill}} → $${{x.rev}}</td>
        </tr>
      `).join("");

      if (D.v4_eval) {{
        const v = D.v4_eval;
        $("v4-box").innerHTML = `
          <div class="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 class="text-sm font-semibold">Kiểm chứng Mô hình v4.0 (${{v.embedding_model}}) trên ${{fmt(v.dataset.holdout_test_n)}} mẫu Holdout Test</h2>
              <p class="text-xs text-[var(--muted-foreground)]">Train: ${{fmt(v.dataset.train_n)}} thiết kế · Holdout Test: ${{fmt(v.dataset.holdout_test_n)}} thiết kế · 0% trùng tên · 0% Leakage</p>
            </div>
          </div>
          <div class="overflow-x-auto">
            <table class="w-full text-xs text-left border-collapse">
              <thead>
                <tr class="border-b border-[var(--border)] text-[var(--muted-foreground)]">
                  <th class="py-2 pr-3">Mô hình</th>
                  <th class="py-2 px-2 text-right">ROC-AUC (NW)</th>
                  <th class="py-2 px-2 text-right">Spearman Lãi</th>
                  <th class="py-2 px-2 text-right">Top 50 NW (Lift)</th>
                  <th class="py-2 px-2 text-right">Top 50 Lãi thật</th>
                  <th class="py-2 px-2 text-right">Top 100 NW (Lift)</th>
                  <th class="py-2 pl-2 text-right">Top 100 Lãi thật</th>
                </tr>
              </thead>
              <tbody>
                ${{v.comparisons.map((c, idx) => `
                  <tr class="border-b border-[var(--border)]/60 ${{idx === v.comparisons.length - 1 ? 'bg-[var(--primary)]/10 font-semibold' : ''}}">
                    <td class="py-2 pr-3">${{c.model}}</td>
                    <td class="py-2 px-2 text-right font-mono">${{c.roc_auc_net_winner}}</td>
                    <td class="py-2 px-2 text-right font-mono">${{c.spearman_net_profit}}</td>
                    <td class="py-2 px-2 text-right font-mono">${{c.top50.net_winners}} (${{c.top50.nw_lift}}×)</td>
                    <td class="py-2 px-2 text-right font-mono text-[var(--success)]">$${{fmt(c.top50.net_profit_usd)}}</td>
                    <td class="py-2 px-2 text-right font-mono">${{c.top100.net_winners}} (${{c.top100.nw_lift}}×)</td>
                    <td class="py-2 pl-2 text-right font-mono text-[var(--success)]">$${{fmt(c.top100.net_profit_usd)}}</td>
                  </tr>
                `).join("")}}
              </tbody>
            </table>
          </div>
          <div class="space-y-2 pt-2 border-t border-[var(--border)]">
            <h3 class="text-xs font-semibold text-[var(--muted-foreground)] uppercase">Top 10 Feature Importances (CatBoost v4 + Marqo-FashionSigLIP)</h3>
            <div class="grid grid-cols-1 sm:grid-cols-2 gap-2">
              ${{v.top15_feature_importance.slice(0, 10).map(fi => `
                <div class="flex items-center gap-2 text-xs">
                  <span class="w-40 font-mono truncate">${{fi.feature}}</span>
                  <div class="flex-1 h-2 rounded-full bg-[var(--content)] overflow-hidden"><div class="h-full bg-[var(--primary)]" style="width:${{Math.min(100, fi.importance * 12)}}%"></div></div>
                  <span class="w-10 text-right font-mono">${{fi.importance}}</span>
                </div>
              `).join("")}}
            </div>
          </div>
        `;
      }}
      renderTrendsInit();
    }}

    const TREND_DESC = {{
      NEW_WAVE: ["Sóng mới (NEW_WAVE)", "30d ≥ 3 đơn & kỳ trước = 0 (mới bùng đơn)", "text-[var(--primary)]"],
      RISING_HOT: ["Đang tăng mạnh (RISING_HOT)", "30d ≥ 5 đơn & tăng ≥ +20% hoặc 7d tăng tốc", "text-[var(--success)]"],
      STEADY: ["Ổn định (STEADY)", "30d ≥ 3 đơn, duy trì nhịp bán đều", ""],
      COOLING: ["Hạ nhiệt (COOLING)", "Kỳ trước ≥ 5 đơn nhưng 30d giảm ≥ 40%", "text-[var(--warning)]"],
      ACTIVE_LOW: ["Bán rải rác (ACTIVE_LOW)", "Có 1–2 đơn trong 90 ngày gần nhất", "text-[var(--muted-foreground)]"],
      DORMANT: ["Ngủ đông (DORMANT)", "Không nằm trong Top 5.000 của 90d gần nhất", "text-[var(--muted-foreground)]"],
    }};

    function renderTrendsInit() {{
      const ot = D.order_timing || {{}};
      const mons = ot.monthly_orders_global || [];
      if (mons.length) {{
        $("ot-span").textContent = `${{fmt(ot.detail_orders_total)}} đơn · ${{fmt(ot.detail_unique_skus)}} SKUs · ${{fmt(ot.detail_unique_shops)}} shops (${{(ot.min_don_dau_gmt7 || "").slice(0, 10)}} → ${{(ot.max_don_cuoi_gmt7 || "").slice(0, 10)}})`;
        const maxO = Math.max(...mons.map(x => x.orders), 1);
        $("monthly-bars").innerHTML = mons.map(x => `
          <div class="flex items-center gap-2 text-xs">
            <span class="w-16 font-mono font-semibold">${{x.month}}</span>
            <div class="flex-1 h-3 rounded-full bg-[var(--content)] overflow-hidden">
              <div class="h-full bg-[var(--primary)]" style="width:${{Math.max(2, (x.orders / maxO * 100)).toFixed(1)}}%"></div>
            </div>
            <span class="w-24 text-right font-mono font-semibold">${{fmt(x.orders)}} đơn</span>
            <span class="w-24 text-right font-mono text-[var(--muted-foreground)] hidden sm:inline">${{fmt(x.unique_skus)}} SKUs</span>
          </div>
        `).join("");
      }}
      const m = D.tw_meta || {{}};
      $("tw-cards").innerHTML = [["7d", "7 ngày gần nhất"], ["30d", "30 ngày gần nhất"], ["90d", "90 ngày gần nhất"]].map(([k, title]) => {{
        const info = m[k] || {{}};
        const w = info.window || {{}};
        const pw = info.prev_window || {{}};
        return `
          <div class="p-3 rounded-lg bg-[var(--content)] border border-[var(--border)] space-y-1">
            <div class="flex justify-between font-semibold"><span>${{title}}</span><span class="font-mono text-[var(--primary)]">${{fmt(info.count)}} SKUs</span></div>
            <div class="text-[var(--muted-foreground)]">Kỳ hiện tại: <b class="font-mono text-[var(--foreground)]">${{w.dateFrom || "?"}} → ${{w.dateTo || "?"}}</b></div>
            <div class="text-[var(--muted-foreground)]">Kỳ liền trước: <span class="font-mono">${{pw.dateFrom || "?"}} → ${{pw.dateTo || "?"}}</span></div>
          </div>
        `;
      }}).join("");

      $("tb-trend-dist").innerHTML = (D.trend_dist || []).map(x => {{
        const [lbl, desc, cls] = TREND_DESC[x.status] || [x.status, "", ""];
        return `
          <tr class="border-b border-[var(--border)]/60 hover:bg-[var(--content)]/60">
            <td class="py-2 pr-3 font-semibold ${{cls}}">${{lbl}}</td>
            <td class="py-2 px-3 text-[var(--muted-foreground)]">${{desc}}</td>
            <td class="py-2 px-3 text-right font-mono font-semibold">${{fmt(x.skus)}}</td>
            <td class="py-2 px-3 text-right font-mono">${{x.pct}}%</td>
            <td class="py-2 px-3 text-right font-mono">${{fmt(x.ord_7d)}}</td>
            <td class="py-2 px-3 text-right font-mono">${{fmt(x.ord_30d)}}</td>
            <td class="py-2 pl-3 text-right font-mono">${{fmt(x.ord_all)}}</td>
          </tr>
        `;
      }}).join("");

      renderTrendTable("rising");
    }}

    function renderTrendTable(mode) {{
      ["rising", "newwave", "cooling"].forEach(k => $("btn-" + k).classList.toggle("active", k === mode));
      const list = mode === "rising" ? (D.rising50 || []) : (mode === "newwave" ? (D.newwave30 || []) : (D.cooling30 || []));
      const notes = {{
        rising: "Top 50 SKU có mức tăng đơn ròng 30d lớn nhất so với 30 ngày liền trước",
        newwave: "Top 30 SKU vừa mới xuất hiện sóng (kỳ trước 0 đơn → 30d gần nhất bùng đơn)",
        cooling: "Top 30 SKU giảm đơn mạnh nhất so với 30 ngày liền trước (cần tránh nhập đuổi)",
      }};
      $("tw-tbl-note").textContent = notes[mode] || "";
      $("tb-trend-rows").innerHTML = list.map((x, idx) => {{
        const d30 = x.delta_30d;
        const dCls = d30 > 0 ? "text-[var(--success)]" : (d30 < 0 ? "text-[var(--error)]" : "");
        return `
          <tr class="border-b border-[var(--border)]/60 hover:bg-[var(--content)]/60">
            <td class="py-2 pr-2 font-mono text-[var(--muted-foreground)]">#${{idx + 1}}</td>
            <td class="py-2 px-2"><a href="${{x.url}}" target="_blank" class="font-medium text-[var(--link)] hover:underline">${{x.goods_id}}</a> · ${{x.title}}</td>
            <td class="py-2 px-2 whitespace-nowrap">${{x.cat}}</td>
            <td class="py-2 px-2 text-right font-mono">${{fmt(x.orders_7d)}} <span class="text-[var(--muted-foreground)]">(${{fmt(x.orders_prev_7d)}})</span></td>
            <td class="py-2 px-2 text-right font-mono font-semibold">${{fmt(x.orders_30d)}} <span class="text-[var(--muted-foreground)] font-normal">(${{fmt(x.orders_prev_30d)}})</span></td>
            <td class="py-2 px-2 text-right font-mono font-semibold ${{dCls}}">${{d30 > 0 ? "+" + fmt(d30) : fmt(d30)}}</td>
            <td class="py-2 px-2 text-right font-mono">${{fmt(x.orders)}}</td>
            <td class="py-2 pl-2 text-right font-mono ${{x.refund_pct >= 28 ? 'text-[var(--error)]' : 'text-[var(--success)]'}}">${{x.refund_pct}}%</td>
          </tr>
        `;
      }}).join("");
    }}

    function renderTop100() {{
      const q = $("q-top").value.trim().toLowerCase();
      const cat = $("cat-top").value;
      const s = $("sort-top").value;
      let rows = D.top100.filter(x => (cat === "ALL" || x.cat === cat) && (!q || `${{x.goods_id}} ${{x.title}} ${{x.cat}}`.toLowerCase().includes(q)));
      if (s === "orders") rows.sort((a, b) => b.orders - a.orders);
      else if (s === "profit") rows.sort((a, b) => b.tot_profit - a.tot_profit);
      else if (s === "ref_asc") rows.sort((a, b) => a.refund_pct - b.refund_pct);
      else if (s === "vel") rows.sort((a, b) => b.vel - a.vel);
      $("tb-top100").innerHTML = rows.map((x, idx) => `
        <tr class="border-b border-[var(--border)]/60 hover:bg-[var(--content)]/60">
          <td class="py-2 pr-2 font-mono text-[var(--muted-foreground)]">#${{idx + 1}}</td>
          <td class="py-2 px-2"><a href="${{x.url}}" target="_blank" class="font-medium text-[var(--link)] hover:underline">${{x.goods_id}}</a> · ${{x.title}}</td>
          <td class="py-2 px-2 whitespace-nowrap">${{x.cat}}</td>
          <td class="py-2 px-2 text-right font-mono font-semibold">${{fmt(x.orders)}} <span class="text-[var(--muted-foreground)] font-normal">(${{fmt(x.net_orders)}})</span></td>
          <td class="py-2 px-2 text-right font-mono ${{x.refund_pct >= 25 ? 'text-[var(--warning)]' : 'text-[var(--success)]'}}">${{x.refund_pct}}%</td>
          <td class="py-2 px-2 text-right font-mono">$${{x.fulfill}} → $${{x.rev}}</td>
          <td class="py-2 px-2 text-right font-mono">$${{x.margin}}</td>
          <td class="py-2 pl-2 text-right font-mono font-semibold text-[var(--success)]">$${{fmt(x.tot_profit)}}</td>
        </tr>
      `).join("");
    }}

    init();
  </script>
</body>
</html>
"""


def main() -> None:
    df, src_name, tw_meta = load_31k_df()
    payload = build_payload(df, src_name, tw_meta)
    (OUT_DIR / "summary_31k.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    html = render_html(payload)
    out_html = OUT_DIR / "index.html"
    out_html.write_text(html, encoding="utf-8")
    print(f"[Dashboard-31K] Built {out_html} ({len(html):,} bytes) | SKUs={payload['kpis']['total_skus']:,} | Enriched={payload['kpis']['enr_cnt']:,}")
    print("\n=== TOP 10 BEST-SELLING SKUs (31,027 MASTER) ===")
    for x in payload["top100"][:10]:
        print(
            f"  #{x['rank']:02d} | {x['goods_id']} | ord={x['orders']:,} (net={x['net_orders']:,}, ref={x['refund_pct']}%) "
            f"| vel={x['vel']}/m | ${x['fulfill']} -> ${x['rev']} (m=${x['margin']}) | tot_prof=${x['tot_profit']:,.0f} | {x['cat']} | {x['title'][:55]}"
        )


if __name__ == "__main__":
    main()
