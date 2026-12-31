#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
Build single self-contained interactive HTML dashboard for KBT-TrendPulse v5.1 Data Insights.
Reads:  C:\dataproduct\dashboard_insights\insights_data.json
Writes: C:\dataproduct\dashboard_insights\index.html
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


BASE_DIR = Path(r"C:\dataproduct\dashboard_insights")
INPUT_JSON = BASE_DIR / "insights_data.json"
OUTPUT_HTML = BASE_DIR / "index.html"


def sanitize_for_json(obj: Any) -> Any:
    """Recursively replace NaN/Inf floats with None so JSON is 100% valid JS."""
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, dict):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_for_json(v) for v in obj]
    return obj


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="vi" class="dark">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>KBT-TrendPulse v5.1 — Data Insights &amp; Quy Luật Thực Chiến (31.134 SKU)</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.3/dist/chart.umd.min.js"></script>
  <script>
    tailwind.config = {
      darkMode: 'class',
      theme: {
        extend: {
          colors: {
            bgDeep: '#090d1a',
            bgCard: '#11182c',
            bgCardHover: '#17203a',
            borderSubtle: '#1f2b4d',
          },
          fontFamily: {
            sans: ['Inter', 'Segoe UI', 'system-ui', '-apple-system', 'sans-serif'],
            mono: ['JetBrains Mono', 'Consolas', 'monospace'],
          }
        }
      }
    };
  </script>
  <style>
    :root { color-scheme: dark; }
    body {
      background-color: #090d1a;
      color: #e2e8f0;
      font-family: Inter, 'Segoe UI', system-ui, -apple-system, sans-serif;
    }
    .glass-card {
      background: linear-gradient(180deg, rgba(17,24,44,0.96) 0%, rgba(13,19,36,0.98) 100%);
      border: 1px solid #1f2b4d;
      box-shadow: 0 10px 30px -12px rgba(0, 0, 0, 0.55);
    }
    .tab-btn {
      transition: all 0.18s ease;
    }
    .tab-btn.active {
      background: linear-gradient(135deg, #4f46e5 0%, #6366f1 100%);
      color: #ffffff;
      border-color: #818cf8;
      box-shadow: 0 4px 16px -4px rgba(99, 102, 241, 0.55);
    }
    .sub-pill {
      transition: all 0.15s ease;
    }
    .sub-pill.active {
      background-color: rgba(99, 102, 241, 0.22);
      border-color: #818cf8;
      color: #e0e7ff;
    }
    .sub-pill-rose.active {
      background-color: rgba(244, 63, 94, 0.22);
      border-color: #fb7185;
      color: #ffe4e6;
    }
    .sub-pill-emerald.active {
      background-color: rgba(16, 185, 129, 0.22);
      border-color: #34d399;
      color: #d1fae5;
    }
    .data-table th {
      position: sticky;
      top: 0;
      background-color: #0e1529;
      z-index: 2;
      white-space: nowrap;
    }
    .data-table tbody tr {
      border-bottom: 1px solid rgba(31, 43, 77, 0.65);
      transition: background-color 0.12s ease;
    }
    .data-table tbody tr:hover {
      background-color: rgba(99, 102, 241, 0.08);
    }
    .sortable { cursor: pointer; user-select: none; }
    .sortable:hover { color: #a5b4fc; }
    .chart-box { position: relative; width: 100%; height: 320px; }
    .chart-box-lg { position: relative; width: 100%; height: 380px; }
    .chart-box-tall { position: relative; width: 100%; height: 470px; }
    ::-webkit-scrollbar { width: 8px; height: 8px; }
    ::-webkit-scrollbar-track { background: #090d1a; }
    ::-webkit-scrollbar-thumb { background: #26345c; border-radius: 9999px; }
    ::-webkit-scrollbar-thumb:hover { background: #3b4f87; }
    .check-card input:checked + div .check-title {
      text-decoration: line-through;
      opacity: 0.7;
    }
  </style>
</head>
<body class="min-h-screen antialiased selection:bg-indigo-500/30 selection:text-indigo-200">
  <!-- Top Header -->
  <header class="border-b border-borderSubtle bg-[#0b1021]/95 backdrop-blur sticky top-0 z-30">
    <div class="max-w-[1440px] mx-auto px-4 sm:px-6 py-3.5 flex flex-wrap items-center justify-between gap-3">
      <div class="flex items-center gap-3">
        <div class="w-10 h-10 rounded-xl bg-gradient-to-br from-indigo-500 via-violet-500 to-emerald-500 flex items-center justify-center shadow-lg shadow-indigo-500/25 font-bold text-white text-sm tracking-tight">
          KBT
        </div>
        <div>
          <div class="flex items-center gap-2 flex-wrap">
            <h1 class="text-lg sm:text-xl font-bold tracking-tight text-white">KBT-TrendPulse v5.1 — Data Insights Hub</h1>
            <span class="px-2 py-0.5 text-[11px] font-semibold rounded-full bg-indigo-500/20 text-indigo-300 border border-indigo-500/30">31.134 SKU Audit</span>
            <span class="px-2 py-0.5 text-[11px] font-semibold rounded-full bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">Self-Contained</span>
          </div>
          <p class="text-xs text-slate-400 mt-0.5" id="header-meta">Nguồn: kbt_master_31k.parquet · Giai đoạn 2026-03 → 2026-12</p>
        </div>
      </div>
      <div class="flex items-center gap-2 text-xs text-slate-400">
        <span class="px-2.5 py-1 rounded-lg bg-bgCard border border-borderSubtle">
          Model: <strong class="text-indigo-300">v5.1 Multimodal + Temporal</strong>
        </span>
        <span class="px-2.5 py-1 rounded-lg bg-bgCard border border-borderSubtle hidden sm:inline-block" id="generated-at-badge">
          Cập nhật: --
        </span>
      </div>
    </div>
  </header>

  <main class="max-w-[1440px] mx-auto px-4 sm:px-6 py-5 space-y-5">
    <!-- 6 Header KPI Cards -->
    <section id="kpi-grid" class="grid grid-cols-2 md:grid-cols-3 xl:grid-cols-6 gap-3.5"></section>

    <!-- 6 Navigation Tabs -->
    <nav class="glass-card rounded-2xl p-2 flex flex-wrap gap-1.5" role="tablist" aria-label="Dashboard Tabs">
      <button type="button" class="tab-btn active px-3.5 py-2 rounded-xl text-xs sm:text-sm font-semibold border border-transparent text-slate-300 hover:text-white hover:bg-white/5" data-tab="tab1">
        1. Tổng Quan &amp; Pareto
      </button>
      <button type="button" class="tab-btn px-3.5 py-2 rounded-xl text-xs sm:text-sm font-semibold border border-transparent text-slate-300 hover:text-white hover:bg-white/5" data-tab="tab2">
        2. Vùng Chết vs Vùng Vàng
      </button>
      <button type="button" class="tab-btn px-3.5 py-2 rounded-xl text-xs sm:text-sm font-semibold border border-transparent text-slate-300 hover:text-white hover:bg-white/5" data-tab="tab3">
        3. Bẫy Hoàn Hàng
      </button>
      <button type="button" class="tab-btn px-3.5 py-2 rounded-xl text-xs sm:text-sm font-semibold border border-transparent text-slate-300 hover:text-white hover:bg-white/5" data-tab="tab4">
        4. Mùa Vụ &amp; Vòng Đời
      </button>
      <button type="button" class="tab-btn px-3.5 py-2 rounded-xl text-xs sm:text-sm font-semibold border border-transparent text-slate-300 hover:text-white hover:bg-white/5" data-tab="tab5">
        5. Metadata, Giá &amp; Feature v5.1
      </button>
      <button type="button" class="tab-btn px-3.5 py-2 rounded-xl text-xs sm:text-sm font-semibold border border-transparent text-slate-300 hover:text-white hover:bg-white/5" data-tab="tab6">
        6. Kiểm Toán Bias &amp; Quy Tắc Do/Don't
      </button>
    </nav>

    <!-- ================= TAB 1: TỔNG QUAN & PARETO ================= -->
    <section id="tab1" class="tab-panel space-y-5">
      <div class="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <!-- Order Distribution -->
        <div class="glass-card rounded-2xl p-5">
          <div class="flex items-start justify-between gap-2 mb-3">
            <div>
              <h2 class="text-base font-bold text-white">Phân Phối Số Đơn &amp; Lợi Nhuận Theo Nhóm SKU</h2>
              <p class="text-xs text-slate-400 mt-0.5">76,9% SKU chỉ bán 1–2 đơn, trong khi 3,9% nhóm 11+ đơn mang về 35,2% tổng đơn &amp; 31,0% lợi nhuận.</p>
            </div>
            <span class="px-2 py-0.5 text-[11px] rounded-md bg-indigo-500/15 text-indigo-300 border border-indigo-500/30 whitespace-nowrap">Đuôi dài cực mạnh</span>
          </div>
          <div class="chart-box">
            <canvas id="chartOrderDist"></canvas>
          </div>
          <div id="order-dist-mini" class="grid grid-cols-5 gap-2 mt-4 text-center"></div>
        </div>

        <!-- Pareto Curve -->
        <div class="glass-card rounded-2xl p-5">
          <div class="flex items-start justify-between gap-2 mb-3">
            <div>
              <h2 class="text-base font-bold text-white">Đường Cong Pareto — Mức Độ Tập Trung Đơn &amp; Lợi Nhuận</h2>
              <p class="text-xs text-slate-400 mt-0.5">Xếp hạng toàn bộ 31.134 SKU theo tổng đơn: Top 10% tạo hơn 50% tổng đơn và 45,8% lợi nhuận.</p>
            </div>
            <span class="px-2 py-0.5 text-[11px] rounded-md bg-emerald-500/15 text-emerald-300 border border-emerald-500/30 whitespace-nowrap">Ranking &gt; Average</span>
          </div>
          <div class="chart-box">
            <canvas id="chartPareto"></canvas>
          </div>
          <div id="pareto-cards" class="grid grid-cols-2 sm:grid-cols-4 gap-2.5 mt-4"></div>
        </div>
      </div>

      <!-- 14 Categories Sortable Table -->
      <div class="glass-card rounded-2xl p-5">
        <div class="flex flex-wrap items-center justify-between gap-3 mb-4">
          <div>
            <h2 class="text-base font-bold text-white">Bản Đồ Hiệu Quả 14 Danh Mục (<code class="text-indigo-300 text-xs">cat_v4</code>)</h2>
            <p class="text-xs text-slate-400 mt-0.5">Nhấn vào nút sắp xếp hoặc tiêu đề cột để xếp hạng theo Win%, Hoàn%, Lợi nhuận/SKU hoặc Quy mô.</p>
          </div>
          <div class="flex flex-wrap items-center gap-1.5" id="cat-sort-pills">
            <button type="button" class="sub-pill active px-2.5 py-1 rounded-lg border border-borderSubtle text-xs text-slate-300" data-sort="net_winner_rate_pct">Win %</button>
            <button type="button" class="sub-pill px-2.5 py-1 rounded-lg border border-borderSubtle text-xs text-slate-300" data-sort="avg_refund_rate_pct">Hoàn %</button>
            <button type="button" class="sub-pill px-2.5 py-1 rounded-lg border border-borderSubtle text-xs text-slate-300" data-sort="avg_profit_per_sku">LN/SKU</button>
            <button type="button" class="sub-pill px-2.5 py-1 rounded-lg border border-borderSubtle text-xs text-slate-300" data-sort="n">Số lượng</button>
            <button type="button" class="sub-pill px-2.5 py-1 rounded-lg border border-borderSubtle text-xs text-slate-300" data-sort="return_trap_rate_pct">Trap %</button>
          </div>
        </div>
        <div class="overflow-x-auto max-h-[520px] rounded-xl border border-borderSubtle">
          <table class="data-table w-full text-left text-xs sm:text-sm">
            <thead class="text-slate-300 text-[11px] uppercase tracking-wider border-b border-borderSubtle">
              <tr>
                <th class="px-3.5 py-3 sortable" data-col="category">Danh mục</th>
                <th class="px-3 py-3 text-right sortable" data-col="n">Số SKU</th>
                <th class="px-3 py-3 text-right sortable" data-col="sku_share_pct">% Sàn</th>
                <th class="px-3 py-3 text-right sortable" data-col="net_winner_rate_pct">Win %</th>
                <th class="px-3 py-3 text-right sortable" data-col="return_trap_rate_pct">Trap %</th>
                <th class="px-3 py-3 text-right sortable" data-col="avg_orders">Đơn TB</th>
                <th class="px-3 py-3 text-right sortable" data-col="avg_refund_rate_pct">Hoàn TB %</th>
                <th class="px-3 py-3 text-right sortable" data-col="weighted_refund_rate_pct">Hoàn TS %</th>
                <th class="px-3 py-3 text-right sortable" data-col="avg_fulfill_price">Fulfill TB</th>
                <th class="px-3 py-3 text-right sortable" data-col="avg_profit_per_sku">LN/SKU</th>
                <th class="px-3 py-3 text-right sortable" data-col="loss_sku_rate_pct">Lỗ %</th>
              </tr>
            </thead>
            <tbody id="cat-table-body" class="divide-y divide-borderSubtle/40"></tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- ================= TAB 2: VÙNG CHẾT VS VÙNG VÀNG ================= -->
    <section id="tab2" class="tab-panel hidden space-y-5">
      <!-- Spotlight Split: Dead-Zones vs Golden-Zones -->
      <div class="grid grid-cols-1 xl:grid-cols-2 gap-5">
        <!-- Dead Zones -->
        <div class="glass-card rounded-2xl p-5 border-rose-500/30">
          <div class="flex flex-wrap items-center justify-between gap-2 mb-3">
            <div>
              <h2 class="text-base font-bold text-rose-300 flex items-center gap-2">
                <span class="w-2.5 h-2.5 rounded-full bg-rose-500 inline-block"></span>
                Top Dead-Zones (Vùng Chết Cần Tránh)
              </h2>
              <p class="text-xs text-slate-400 mt-0.5">Tổ hợp có Win cực thấp, hoàn rất cao hoặc lợi nhuận/SKU kém (n ≥ 30).</p>
            </div>
            <div class="flex flex-wrap gap-1" id="dead-mode-pills">
              <button type="button" class="sub-pill-rose active px-2.5 py-1 rounded-lg border border-borderSubtle text-[11px] font-semibold text-slate-300" data-mode="kw_x_cat_lowest_win">Win thấp</button>
              <button type="button" class="sub-pill-rose px-2.5 py-1 rounded-lg border border-borderSubtle text-[11px] font-semibold text-slate-300" data-mode="kw_x_cat_highest_refund">Hoàn cao</button>
              <button type="button" class="sub-pill-rose px-2.5 py-1 rounded-lg border border-borderSubtle text-[11px] font-semibold text-slate-300" data-mode="kw_x_cat_lowest_profit">LN thấp</button>
              <button type="button" class="sub-pill-rose px-2.5 py-1 rounded-lg border border-borderSubtle text-[11px] font-semibold text-slate-300" data-mode="cat_x_price_x_size_lowest_win">3D Chết</button>
            </div>
          </div>
          <div id="dead-spotlight-list" class="space-y-2 max-h-[420px] overflow-y-auto pr-1"></div>
        </div>

        <!-- Golden Zones -->
        <div class="glass-card rounded-2xl p-5 border-emerald-500/30">
          <div class="flex flex-wrap items-center justify-between gap-2 mb-3">
            <div>
              <h2 class="text-base font-bold text-emerald-300 flex items-center gap-2">
                <span class="w-2.5 h-2.5 rounded-full bg-emerald-400 inline-block"></span>
                Top Golden-Zones (Vùng Vàng Ưu Tiên Săn)
              </h2>
              <p class="text-xs text-slate-400 mt-0.5">Tổ hợp Win Rate vượt trội (35%–50%), tỷ lệ hoàn thấp &amp; biên lợi nhuận cao.</p>
            </div>
            <div class="flex flex-wrap gap-1" id="gold-mode-pills">
              <button type="button" class="sub-pill-emerald active px-2.5 py-1 rounded-lg border border-borderSubtle text-[11px] font-semibold text-slate-300" data-mode="kw_x_cat_highest_win">Win cao</button>
              <button type="button" class="sub-pill-emerald px-2.5 py-1 rounded-lg border border-borderSubtle text-[11px] font-semibold text-slate-300" data-mode="kw_x_cat_highest_profit">LN cao</button>
              <button type="button" class="sub-pill-emerald px-2.5 py-1 rounded-lg border border-borderSubtle text-[11px] font-semibold text-slate-300" data-mode="cat_x_price_highest_win">2D Giá</button>
              <button type="button" class="sub-pill-emerald px-2.5 py-1 rounded-lg border border-borderSubtle text-[11px] font-semibold text-slate-300" data-mode="cat_x_price_x_size_highest_win">3D Vàng</button>
            </div>
          </div>
          <div id="gold-spotlight-list" class="space-y-2 max-h-[420px] overflow-y-auto pr-1"></div>
        </div>
      </div>

      <!-- Full Interactive 2D & 3D Combos Explorer -->
      <div class="glass-card rounded-2xl p-5">
        <div class="flex flex-wrap items-center justify-between gap-3 mb-4">
          <div>
            <h2 class="text-base font-bold text-white">Bảng Khám Phá Toàn Bộ Tổ Hợp 2D &amp; 3D</h2>
            <p class="text-xs text-slate-400 mt-0.5">Lọc nhanh theo từ khóa, danh mục, chiều tổ hợp hoặc phân vùng (Vùng Vàng / Vùng Chết).</p>
          </div>
          <span id="combo-count-badge" class="px-2.5 py-1 rounded-lg bg-indigo-500/15 text-indigo-300 border border-indigo-500/30 text-xs font-semibold">0 tổ hợp</span>
        </div>

        <!-- Filters -->
        <div class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-2.5 mb-4">
          <input id="combo-search" type="text" placeholder="Tìm từ khóa, danh mục, dải giá..."
            class="lg:col-span-2 px-3.5 py-2 rounded-xl bg-[#0b1021] border border-borderSubtle text-xs sm:text-sm text-slate-100 placeholder-slate-500 focus:outline-none focus:border-indigo-400" />
          <select id="combo-cat-filter"
            class="px-3 py-2 rounded-xl bg-[#0b1021] border border-borderSubtle text-xs sm:text-sm text-slate-100 focus:outline-none focus:border-indigo-400">
            <option value="ALL">Tất cả danh mục</option>
          </select>
          <select id="combo-dim-filter"
            class="px-3 py-2 rounded-xl bg-[#0b1021] border border-borderSubtle text-xs sm:text-sm text-slate-100 focus:outline-none focus:border-indigo-400">
            <option value="ALL">Tất cả chiều (2D &amp; 3D)</option>
            <option value="2D Giá">2D Giá (Cat × Giá)</option>
            <option value="2D Size">2D Size (Cat × Size)</option>
            <option value="2D Style">2D Style (Cat × Từ khóa)</option>
            <option value="3D">3D (Cat × Giá × Size)</option>
          </select>
          <select id="combo-zone-filter"
            class="px-3 py-2 rounded-xl bg-[#0b1021] border border-borderSubtle text-xs sm:text-sm text-slate-100 focus:outline-none focus:border-indigo-400">
            <option value="ALL">Mọi phân vùng</option>
            <option value="GOLD">Chỉ Vùng Vàng (Win ≥ 28%)</option>
            <option value="DEAD">Chỉ Vùng Chết (Win ≤ 10% hoặc Hoàn ≥ 24%)</option>
          </select>
        </div>

        <div class="overflow-x-auto max-h-[520px] rounded-xl border border-borderSubtle">
          <table class="data-table w-full text-left text-xs sm:text-sm">
            <thead class="text-slate-300 text-[11px] uppercase tracking-wider border-b border-borderSubtle">
              <tr>
                <th class="px-3 py-3">Chiều</th>
                <th class="px-3 py-3 sortable" data-combo-col="label">Tổ hợp</th>
                <th class="px-3 py-3 sortable" data-combo-col="cat_v4">Danh mục</th>
                <th class="px-3 py-3 text-right sortable" data-combo-col="n">n (SKU)</th>
                <th class="px-3 py-3 text-right sortable" data-combo-col="net_winner_rate_pct">Win %</th>
                <th class="px-3 py-3 text-right sortable" data-combo-col="avg_refund_rate_pct">Hoàn %</th>
                <th class="px-3 py-3 text-right sortable" data-combo-col="avg_orders">Đơn TB</th>
                <th class="px-3 py-3 text-right sortable" data-combo-col="avg_profit_per_sku">LN/SKU</th>
                <th class="px-3 py-3 text-right sortable" data-combo-col="loss_sku_rate_pct">Lỗ %</th>
                <th class="px-3 py-3 text-center">Nhãn</th>
              </tr>
            </thead>
            <tbody id="combo-table-body"></tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- ================= TAB 3: GIẢI PHẪU BẪY HOÀN HÀNG ================= -->
    <section id="tab3" class="tab-panel hidden space-y-5">
      <!-- 4 Return Trap Diagnostic Cards -->
      <div id="trap-kpi-cards" class="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-3.5"></div>

      <!-- Charts Row -->
      <div class="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div class="glass-card rounded-2xl p-5">
          <div class="flex items-start justify-between gap-2 mb-3">
            <div>
              <h2 class="text-base font-bold text-white">Tỷ Lệ Hoàn Theo 14 Danh Mục</h2>
              <p class="text-xs text-slate-400 mt-0.5">Váy liền dẫn đầu toàn sàn (22,4% TB / 24,1% có trọng số); Nội y thấp nhất (7,3%).</p>
            </div>
            <span class="px-2 py-0.5 text-[11px] rounded-md bg-rose-500/15 text-rose-300 border border-rose-500/30">Váy liền = Điểm nóng</span>
          </div>
          <div class="chart-box-lg">
            <canvas id="chartRefundByCat"></canvas>
          </div>
        </div>

        <div class="glass-card rounded-2xl p-5">
          <div class="flex items-start justify-between gap-2 mb-3">
            <div>
              <h2 class="text-base font-bold text-white">Tỷ Lệ Hoàn &amp; Lỗ Ròng Theo Dải Giá Fulfill</h2>
              <p class="text-xs text-slate-400 mt-0.5">Vượt $25 tỷ lệ hoàn tăng gấp đôi; vượt $50 hoàn chạm 39,0% và tỷ lệ lỗ vọt lên 12,8%.</p>
            </div>
            <span class="px-2 py-0.5 text-[11px] rounded-md bg-amber-500/15 text-amber-300 border border-amber-500/30">Ngưỡng độc &gt; $25</span>
          </div>
          <div class="chart-box-lg">
            <canvas id="chartRefundByPrice"></canvas>
          </div>
        </div>
      </div>

      <!-- Tables Row -->
      <div class="grid grid-cols-1 xl:grid-cols-2 gap-5">
        <!-- Top Return Traps by Style x Category -->
        <div class="glass-card rounded-2xl p-5">
          <div class="mb-3">
            <h2 class="text-base font-bold text-white">Top 15 Bẫy Hoàn Theo Chất Liệu / Kiểu Dáng × Danh Mục</h2>
            <p class="text-xs text-slate-400 mt-0.5">Cảnh báo đỏ: 10/10 tổ hợp hoàn cao nhất toàn dataset đều rơi vào nhóm <strong class="text-rose-300">Váy liền</strong>.</p>
          </div>
          <div class="overflow-x-auto max-h-[420px] rounded-xl border border-borderSubtle">
            <table class="data-table w-full text-left text-xs sm:text-sm">
              <thead class="text-slate-300 text-[11px] uppercase border-b border-borderSubtle">
                <tr>
                  <th class="px-3 py-2.5">Tổ hợp</th>
                  <th class="px-2.5 py-2.5 text-right">n</th>
                  <th class="px-2.5 py-2.5 text-right">Hoàn %</th>
                  <th class="px-2.5 py-2.5 text-right">Win %</th>
                  <th class="px-2.5 py-2.5 text-right">LN/SKU</th>
                </tr>
              </thead>
              <tbody id="trap-kw-table-body"></tbody>
            </table>
          </div>
        </div>

        <!-- High Volume (>=5 orders) & High Refund (>25%) by Category + Real Examples -->
        <div class="glass-card rounded-2xl p-5">
          <div class="flex flex-wrap items-center justify-between gap-2 mb-3">
            <div>
              <h2 class="text-base font-bold text-white">Nhóm Bán Nhiều (≥5 đơn) Nhưng Hoàn &gt;25%</h2>
              <p class="text-xs text-slate-400 mt-0.5">632 SKU tạo 8.527 đơn nhưng bị hoàn 3.310 đơn (38,8% hoàn có trọng số).</p>
            </div>
            <div class="flex gap-1" id="trap-subview-pills">
              <button type="button" class="sub-pill active px-2.5 py-1 rounded-lg border border-borderSubtle text-[11px] font-semibold text-slate-300" data-view="by_cat">Theo danh mục</button>
              <button type="button" class="sub-pill px-2.5 py-1 rounded-lg border border-borderSubtle text-[11px] font-semibold text-slate-300" data-view="worst_loss">SKU lỗ nặng nhất</button>
              <button type="button" class="sub-pill px-2.5 py-1 rounded-lg border border-borderSubtle text-[11px] font-semibold text-slate-300" data-view="worst_refund">SKU hoàn nặng nhất</button>
            </div>
          </div>
          <div class="overflow-x-auto max-h-[420px] rounded-xl border border-borderSubtle">
            <table class="data-table w-full text-left text-xs sm:text-sm" id="trap-right-table"></table>
          </div>
        </div>
      </div>
    </section>

    <!-- ================= TAB 4: MÙA VỤ & VÒNG ĐỜI ================= -->
    <section id="tab4" class="tab-panel hidden space-y-5">
      <!-- Lifecycle KPI Cards -->
      <div id="lifecycle-cards" class="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-3.5"></div>

      <!-- Seasonal Themes Chart -->
      <div class="glass-card rounded-2xl p-5">
        <div class="flex flex-wrap items-center justify-between gap-3 mb-3">
          <div>
            <h2 class="text-base font-bold text-white">Động Lực Mùa Vụ Theo Tháng (2026-03 → 2026-12)</h2>
            <p class="text-xs text-slate-400 mt-0.5">Đồ bơi đỉnh T7 (30,4%), Halloween dồn cực mạnh T10 (58,7%), Noel &amp; Áo len bùng nổ T11–T12 (77%–85%).</p>
          </div>
          <div class="flex items-center gap-1.5" id="season-mode-pills">
            <button type="button" class="sub-pill active px-3 py-1 rounded-lg border border-borderSubtle text-xs font-semibold text-slate-300" data-mode="stacked_orders">Cột chồng (Số đơn)</button>
            <button type="button" class="sub-pill px-3 py-1 rounded-lg border border-borderSubtle text-xs font-semibold text-slate-300" data-mode="line_share">Đường (% theo tháng)</button>
          </div>
        </div>
        <div class="chart-box-lg">
          <canvas id="chartSeasonThemes"></canvas>
        </div>
      </div>

      <!-- Monthly Total Orders & Category Peak Table -->
      <div class="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div class="glass-card rounded-2xl p-5">
          <div class="mb-3">
            <h2 class="text-base font-bold text-white">Tổng Đơn Phát Sinh &amp; SKU Ra Mắt Theo Tháng</h2>
            <p class="text-xs text-slate-400 mt-0.5">89,8% dữ liệu tập trung nửa cuối năm (T7–T12); đỉnh điểm T10 (22.589 đơn) &amp; T12 (21.818 đơn).</p>
          </div>
          <div class="chart-box">
            <canvas id="chartMonthlyTotal"></canvas>
          </div>
        </div>

        <div class="glass-card rounded-2xl p-5">
          <div class="mb-3">
            <h2 class="text-base font-bold text-white">Tháng Đỉnh Mùa Vụ Của 5 Chủ Đề &amp; 14 Danh Mục</h2>
            <p class="text-xs text-slate-400 mt-0.5">Ghi nhớ mốc <strong class="text-amber-300">32 ngày trước lễ</strong> (18 ngày lead time + 14 ngày hard-cutoff).</p>
          </div>
          <div class="overflow-x-auto max-h-[320px] rounded-xl border border-borderSubtle">
            <table class="data-table w-full text-left text-xs sm:text-sm">
              <thead class="text-slate-300 text-[11px] uppercase border-b border-borderSubtle">
                <tr>
                  <th class="px-3 py-2.5">Nhóm / Danh mục</th>
                  <th class="px-2.5 py-2.5 text-right">Tổng đơn</th>
                  <th class="px-2.5 py-2.5 text-center">Tháng đỉnh</th>
                  <th class="px-2.5 py-2.5 text-right">% tại tháng đỉnh</th>
                </tr>
              </thead>
              <tbody id="season-peak-table"></tbody>
            </table>
          </div>
        </div>
      </div>
    </section>

    <!-- ================= TAB 5: METADATA, GIÁ FULFILL & FEATURE v5.1 ================= -->
    <section id="tab5" class="tab-panel hidden space-y-5">
      <!-- Price & Size Laws -->
      <div class="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div class="glass-card rounded-2xl p-5">
          <div class="flex items-start justify-between gap-2 mb-3">
            <div>
              <h2 class="text-base font-bold text-white">Quy Luật Giá Fulfill (USD Thuần)</h2>
              <p class="text-xs text-slate-400 mt-0.5">Vùng ngọt &lt;$25 (Win 18–19,4%, Lỗ 1,7–2,1%); trên $35 Win rớt mạnh &amp; hoàn tăng vọt.</p>
            </div>
            <span class="px-2 py-0.5 text-[11px] rounded-md bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">Ngọt &lt; $25</span>
          </div>
          <div class="chart-box">
            <canvas id="chartPriceLaw"></canvas>
          </div>
        </div>

        <div class="glass-card rounded-2xl p-5">
          <div class="flex items-start justify-between gap-2 mb-3">
            <div>
              <h2 class="text-base font-bold text-white">Hiệu Ứng Chữ U Ngược Của Số Lượng Size</h2>
              <p class="text-xs text-slate-400 mt-0.5">1 size (Freesize) đạt Win 29,7% / Hoàn 7,95%; hàng chia size tăng đều từ 3 → 7+ size (12,9% → 23,7%).</p>
            </div>
            <span class="px-2 py-0.5 text-[11px] rounded-md bg-indigo-500/15 text-indigo-300 border border-indigo-500/30">Freesize + 6–7+ size</span>
          </div>
          <div class="chart-box">
            <canvas id="chartSizeLaw"></canvas>
          </div>
        </div>
      </div>

      <!-- Metadata Summary Strip -->
      <div id="metadata-strip" class="grid grid-cols-1 md:grid-cols-3 gap-3.5"></div>

      <!-- Model v5.1 Feature Importance -->
      <div class="glass-card rounded-2xl p-5 space-y-4">
        <div class="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 class="text-base font-bold text-white">Sức Mạnh Feature Model v5.1 (115 Features · 3 Đầu CatBoost)</h2>
            <p class="text-xs text-slate-400 mt-0.5">Hơn 71%–75% sức mạnh dự đoán đến từ tín hiệu Multimodal (SVD-32 + Dense KNN &amp; Ridge Embedding FashionSigLIP).</p>
          </div>
          <div class="flex flex-wrap gap-1.5" id="model-head-pills">
            <button type="button" class="sub-pill active px-3 py-1.5 rounded-xl border border-borderSubtle text-xs font-semibold text-slate-300" data-head="cb_cls">Dự báo Win (cb_cls)</button>
            <button type="button" class="sub-pill px-3 py-1.5 rounded-xl border border-borderSubtle text-xs font-semibold text-slate-300" data-head="cb_prof">Lợi nhuận (cb_prof)</button>
            <button type="button" class="sub-pill px-3 py-1.5 rounded-xl border border-borderSubtle text-xs font-semibold text-slate-300" data-head="cb_ret">Hoàn hàng (cb_ret)</button>
          </div>
        </div>

        <div class="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
          <div class="xl:col-span-7">
            <h3 class="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2" id="fi-bar-title">Top 20 Feature Quan Trọng Nhất — cb_cls</h3>
            <div class="chart-box-tall">
              <canvas id="chartFeatImp"></canvas>
            </div>
          </div>
          <div class="xl:col-span-5 space-y-4">
            <div>
              <h3 class="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2">Tỷ Trọng Theo 7 Nhóm Feature</h3>
              <div class="chart-box">
                <canvas id="chartFeatGroup"></canvas>
              </div>
            </div>
            <!-- Holdout Benchmark Mini Box -->
            <div class="rounded-xl bg-[#0b1021] border border-indigo-500/30 p-4">
              <div class="flex items-center justify-between mb-2">
                <span class="text-xs font-bold text-indigo-300 uppercase tracking-wider">Bước Nhảy Holdout 1.500 SKU (v4 → v5.1)</span>
                <span class="text-[11px] px-2 py-0.5 rounded bg-emerald-500/15 text-emerald-300 font-semibold">Off-season leak: 0,0%</span>
              </div>
              <div id="benchmark-grid" class="grid grid-cols-2 gap-2.5 text-xs"></div>
            </div>
          </div>
        </div>
      </div>
    </section>

    <!-- ================= TAB 6: KIỂM TOÁN BIAS & QUY TẮC DO / DON'T ================= -->
    <section id="tab6" class="tab-panel hidden space-y-5">
      <!-- Data Biases & Audit Warnings -->
      <div class="glass-card rounded-2xl p-5 space-y-4">
        <div>
          <h2 class="text-base font-bold text-white">Kiểm Toán Chất Lượng Dữ Liệu &amp; 5 Thiên Lệch Quan Trọng (Data Biases)</h2>
          <p class="text-xs text-slate-400 mt-0.5">Đọc kỹ các thiên lệch thống kê trước khi diễn giải số liệu thô hoặc áp dụng ngoài phân phối huấn luyện.</p>
        </div>
        <div id="bias-cards" class="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-3.5"></div>
        <!-- Missing fields progress bar strip -->
        <div class="rounded-xl bg-[#0b1021] border border-borderSubtle p-4">
          <h3 class="text-xs font-bold uppercase tracking-wider text-slate-300 mb-3">Tỷ Lệ Thiếu Trường Dữ Liệu (Trên 31.134 SKU)</h3>
          <div id="missing-bars" class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3"></div>
        </div>
      </div>

      <!-- Operational Checklist: DO & DON'T -->
      <div class="grid grid-cols-1 xl:grid-cols-2 gap-5">
        <!-- DO Rules -->
        <div class="glass-card rounded-2xl p-5 border-emerald-500/30">
          <div class="flex items-center justify-between gap-2 mb-4">
            <div>
              <h2 class="text-base font-bold text-emerald-300">Checklist QUY TẮC CHỌN HÀNG (DO — Ưu Tiên Nhập)</h2>
              <p class="text-xs text-slate-400 mt-0.5">Đánh dấu kiểm tra trực tiếp khi duyệt từng lô hàng SHEIN.</p>
            </div>
            <button type="button" id="reset-checklist-btn" class="px-2.5 py-1 rounded-lg bg-white/5 hover:bg-white/10 border border-borderSubtle text-[11px] text-slate-300">Đặt lại tick</button>
          </div>
          <div id="do-rules-list" class="space-y-2.5"></div>
        </div>

        <!-- DON'T Rules -->
        <div class="glass-card rounded-2xl p-5 border-rose-500/30">
          <div class="flex items-center justify-between gap-2 mb-4">
            <div>
              <h2 class="text-base font-bold text-rose-300">Checklist QUY TẮC LOẠI HÀNG (DON'T — Chặn Lỗ &amp; Hoàn)</h2>
              <p class="text-xs text-slate-400 mt-0.5">Các rào chắn cứng bảo vệ biên lợi nhuận khỏi bẫy hoàn &amp; vùng chết.</p>
            </div>
            <span id="checklist-progress" class="px-2.5 py-1 rounded-lg bg-indigo-500/15 text-indigo-300 border border-indigo-500/30 text-[11px] font-semibold">0 / 10 đã kiểm</span>
          </div>
          <div id="dont-rules-list" class="space-y-2.5"></div>
        </div>
      </div>
    </section>
  </main>

  <footer class="max-w-[1440px] mx-auto px-4 sm:px-6 py-6 border-t border-borderSubtle/60 text-xs text-slate-500 flex flex-wrap items-center justify-between gap-2">
    <span>KBT-TrendPulse v5.1 · Data Insights Dashboard (Single Self-Contained HTML)</span>
    <span>Toàn bộ số liệu kiểm toán trực tiếp từ <code>kbt_master_31k.parquet</code> &amp; <code>v5_1_mm_temporal_bundle.pkl</code></span>
  </footer>

  <script>
    window.INSIGHTS_DATA = __INSIGHTS_JSON__;
  </script>

  <script>
  (function() {
    const D = window.INSIGHTS_DATA;
    const charts = {};
    const renderedTabs = new Set();

    // Chart.js global dark styling
    Chart.defaults.color = '#94a3b8';
    Chart.defaults.borderColor = 'rgba(31, 43, 77, 0.7)';
    Chart.defaults.font.family = "Inter, 'Segoe UI', system-ui, sans-serif";
    Chart.defaults.plugins.tooltip.backgroundColor = 'rgba(9, 13, 26, 0.96)';
    Chart.defaults.plugins.tooltip.borderColor = '#334155';
    Chart.defaults.plugins.tooltip.borderWidth = 1;
    Chart.defaults.plugins.tooltip.padding = 10;
    Chart.defaults.plugins.tooltip.titleColor = '#f8fafc';
    Chart.defaults.plugins.tooltip.bodyColor = '#cbd5e1';

    // Formatting helpers
    const fmtInt = (v) => v == null ? '—' : Math.round(Number(v)).toLocaleString('vi-VN');
    const fmtDec = (v, d = 2) => v == null ? '—' : Number(v).toLocaleString('vi-VN', { minimumFractionDigits: d, maximumFractionDigits: d });
    const fmtPct = (v, d = 1) => v == null ? '—' : fmtDec(v, d) + '%';
    const fmtUsd = (v, d = 2) => {
      if (v == null) return '—';
      const num = Number(v);
      const sign = num < 0 ? '-' : '';
      return sign + '$' + Math.abs(num).toLocaleString('vi-VN', { minimumFractionDigits: d, maximumFractionDigits: d });
    };
    const esc = (s) => String(s == null ? '' : s)
      .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;').replace(/'/g, '&#39;');

    function destroyChart(key) {
      if (charts[key]) {
        charts[key].destroy();
        delete charts[key];
      }
    }

    // ================= HEADER & KPI CARDS =================
    function renderHeaderAndKPIs() {
      const ov = D.overview;
      const lb = D.loss_breakdown;
      document.getElementById('generated-at-badge').textContent = 'Cập nhật: ' + (D.generated_at || '');
      document.getElementById('header-meta').textContent =
        'Nguồn: kbt_master_31k.parquet (' + fmtInt(ov.n) + ' SKU · 14 danh mục) · Giai đoạn 2026-03 → 2026-12';

      const kpis = [
        {
          label: 'Tổng SKU kiểm toán',
          val: fmtInt(ov.n),
          sub: '14 danh mục · 93,1% Thời trang',
          accent: 'from-indigo-500/20 to-indigo-500/5 border-indigo-500/30',
          valColor: 'text-white'
        },
        {
          label: 'Tổng đơn gộp',
          val: fmtInt(ov.total_orders),
          sub: 'TB ' + fmtDec(ov.avg_orders, 2) + ' đơn/SKU · Ròng ' + fmtInt(ov.total_net_orders),
          accent: 'from-sky-500/20 to-sky-500/5 border-sky-500/30',
          valColor: 'text-sky-200'
        },
        {
          label: 'Tổng lợi nhuận ròng',
          val: fmtUsd(ov.total_net_profit_usd, 0),
          sub: 'TB ' + fmtUsd(ov.avg_profit_per_sku, 2) + '/SKU · TV ' + fmtUsd(ov.median_profit_per_sku, 2),
          accent: 'from-emerald-500/20 to-emerald-500/5 border-emerald-500/30',
          valColor: 'text-emerald-300'
        },
        {
          label: 'Tỷ lệ Net-Winner',
          val: fmtPct(ov.net_winner_rate_pct, 2),
          sub: fmtInt(ov.net_winner_count) + ' SKU thắng · Trap ' + fmtPct(ov.return_trap_rate_pct, 2),
          accent: 'from-teal-500/20 to-teal-500/5 border-teal-500/30',
          valColor: 'text-teal-300'
        },
        {
          label: 'Tỷ lệ hoàn TB',
          val: fmtPct(ov.avg_refund_rate_pct, 2),
          sub: 'Trọng số đơn ' + fmtPct(ov.weighted_refund_rate_pct, 2) + ' (' + fmtInt(ov.total_refunds) + ' đơn)',
          accent: 'from-amber-500/20 to-amber-500/5 border-amber-500/30',
          valColor: 'text-amber-300'
        },
        {
          label: 'SKU không sinh lời',
          val: fmtPct(ov.non_profit_sku_rate_pct, 2),
          sub: fmtInt(lb.non_positive_profit_skus) + ' SKU (' + fmtInt(lb.net_loss_skus) + ' lỗ + ' + fmtInt(lb.zero_profit_skus) + ' hòa)',
          accent: 'from-rose-500/20 to-rose-500/5 border-rose-500/30',
          valColor: 'text-rose-300'
        }
      ];

      document.getElementById('kpi-grid').innerHTML = kpis.map(k => `
        <div class="rounded-2xl p-4 bg-gradient-to-br ${k.accent} border backdrop-blur-sm">
          <div class="text-[11px] font-semibold uppercase tracking-wider text-slate-400">${esc(k.label)}</div>
          <div class="text-xl sm:text-2xl font-extrabold mt-1 ${k.valColor}">${esc(k.val)}</div>
          <div class="text-[11px] text-slate-400 mt-1 truncate" title="${esc(k.sub)}">${esc(k.sub)}</div>
        </div>
      `).join('');
    }

    // ================= TAB 1: TỔNG QUAN & PARETO =================
    let catSortCol = 'net_winner_rate_pct';
    let catSortAsc = false;

    function renderTab1() {
      // 1. Order distribution chart
      const od = D.order_distribution;
      destroyChart('orderDist');
      charts.orderDist = new Chart(document.getElementById('chartOrderDist'), {
        type: 'bar',
        data: {
          labels: od.map(r => r.bucket),
          datasets: [
            {
              label: '% SKU',
              data: od.map(r => r.sku_share_pct),
              backgroundColor: 'rgba(99, 102, 241, 0.78)',
              borderRadius: 6
            },
            {
              label: '% Tổng đơn',
              data: od.map(r => r.order_share_pct),
              backgroundColor: 'rgba(16, 185, 129, 0.78)',
              borderRadius: 6
            },
            {
              label: '% Lợi nhuận',
              data: od.map(r => r.profit_share_pct),
              backgroundColor: 'rgba(245, 158, 11, 0.80)',
              borderRadius: 6
            }
          ]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            legend: { position: 'top', labels: { boxWidth: 12, font: { size: 11 } } },
            tooltip: {
              callbacks: {
                afterBody: (items) => {
                  const row = od[items[0].dataIndex];
                  return [
                    'Số SKU: ' + fmtInt(row.n),
                    'LN TB/SKU: ' + fmtUsd(row.avg_profit_per_sku, 2),
                    'Hoàn TB: ' + fmtPct(row.avg_refund_rate_pct, 2)
                  ];
                }
              }
            }
          },
          scales: {
            y: { beginAtZero: true, max: 65, ticks: { callback: v => v + '%' } }
          }
        }
      });

      document.getElementById('order-dist-mini').innerHTML = od.map(r => `
        <div class="rounded-xl bg-[#0b1021] border border-borderSubtle p-2">
          <div class="text-[11px] font-bold text-slate-300">${esc(r.bucket)}</div>
          <div class="text-xs font-extrabold text-emerald-300 mt-0.5">${fmtUsd(r.avg_profit_per_sku, 0)}</div>
          <div class="text-[10px] text-slate-400">${fmtInt(r.n)} SKU</div>
        </div>
      `).join('');

      // 2. Pareto curve
      const par = D.pareto.by_orders;
      const parLabels = ['0%', ...par.map(p => 'Top ' + p.top_pct + '%'), '100%'];
      const parOrders = [0, ...par.map(p => p.orders_share_pct), 100];
      const parProfit = [0, ...par.map(p => p.profit_share_pct), 100];
      const parDiag = [0, ...par.map(p => p.top_pct), 100];

      destroyChart('pareto');
      charts.pareto = new Chart(document.getElementById('chartPareto'), {
        type: 'line',
        data: {
          labels: parLabels,
          datasets: [
            {
              label: '% Tổng đơn tích lũy',
              data: parOrders,
              borderColor: '#34d399',
              backgroundColor: 'rgba(52, 211, 153, 0.14)',
              fill: true,
              tension: 0.3,
              pointRadius: 4,
              borderWidth: 2.5
            },
            {
              label: '% Lợi nhuận tích lũy',
              data: parProfit,
              borderColor: '#818cf8',
              backgroundColor: 'rgba(129, 140, 248, 0.10)',
              fill: true,
              tension: 0.3,
              pointRadius: 4,
              borderWidth: 2.5
            },
            {
              label: 'Phân phối đều (Tham chiếu)',
              data: parDiag,
              borderColor: 'rgba(148, 163, 184, 0.4)',
              borderDash: [5, 5],
              pointRadius: 0,
              borderWidth: 1.5
            }
          ]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            legend: { position: 'top', labels: { boxWidth: 12, font: { size: 11 } } }
          },
          scales: {
            y: { beginAtZero: true, max: 100, ticks: { callback: v => v + '%' } }
          }
        }
      });

      const keyPareto = par.filter(p => [1, 5, 10, 20].includes(p.top_pct));
      document.getElementById('pareto-cards').innerHTML = keyPareto.map(p => `
        <div class="rounded-xl bg-[#0b1021] border border-borderSubtle p-2.5">
          <div class="flex items-center justify-between">
            <span class="text-xs font-bold text-indigo-300">Top ${p.top_pct}%</span>
            <span class="text-[10px] text-slate-400">≥${p.min_orders_cutoff} đơn</span>
          </div>
          <div class="text-sm font-extrabold text-emerald-300 mt-1">${fmtPct(p.orders_share_pct, 1)} đơn</div>
          <div class="text-[11px] text-amber-300">${fmtPct(p.profit_share_pct, 1)} lợi nhuận</div>
          <div class="text-[10px] text-slate-500 mt-0.5">${fmtInt(p.n_skus)} SKU</div>
        </div>
      `).join('');

      renderCategoryTable();
    }

    function renderCategoryTable() {
      const rows = [...D.by_category].sort((a, b) => {
        const av = a[catSortCol], bv = b[catSortCol];
        if (typeof av === 'string') return catSortAsc ? av.localeCompare(bv, 'vi') : bv.localeCompare(av, 'vi');
        return catSortAsc ? (av - bv) : (bv - av);
      });

      const body = document.getElementById('cat-table-body');
      body.innerHTML = rows.map(r => {
        const winCls = r.net_winner_rate_pct >= 22 ? 'text-emerald-300 font-bold' : (r.net_winner_rate_pct <= 16 ? 'text-rose-300' : 'text-slate-200');
        const refCls = r.avg_refund_rate_pct >= 18 ? 'text-rose-400 font-bold' : (r.avg_refund_rate_pct <= 10 ? 'text-emerald-300 font-semibold' : 'text-amber-200');
        const lossCls = r.loss_sku_rate_pct >= 3.2 ? 'text-rose-300 font-semibold' : 'text-slate-300';
        return `
          <tr>
            <td class="px-3.5 py-2.5 font-semibold text-white whitespace-nowrap">${esc(r.category)}</td>
            <td class="px-3 py-2.5 text-right font-mono text-slate-300">${fmtInt(r.n)}</td>
            <td class="px-3 py-2.5 text-right text-slate-400">${fmtPct(r.sku_share_pct, 2)}</td>
            <td class="px-3 py-2.5 text-right ${winCls}">${fmtPct(r.net_winner_rate_pct, 2)}</td>
            <td class="px-3 py-2.5 text-right ${r.return_trap_rate_pct >= 8 ? 'text-rose-400 font-bold' : 'text-slate-300'}">${fmtPct(r.return_trap_rate_pct, 2)}</td>
            <td class="px-3 py-2.5 text-right text-slate-200">${fmtDec(r.avg_orders, 2)}</td>
            <td class="px-3 py-2.5 text-right ${refCls}">${fmtPct(r.avg_refund_rate_pct, 2)}</td>
            <td class="px-3 py-2.5 text-right text-slate-400">${fmtPct(r.weighted_refund_rate_pct, 2)}</td>
            <td class="px-3 py-2.5 text-right text-slate-300">${fmtUsd(r.avg_fulfill_price, 2)}</td>
            <td class="px-3 py-2.5 text-right font-semibold text-emerald-300">${fmtUsd(r.avg_profit_per_sku, 2)}</td>
            <td class="px-3 py-2.5 text-right ${lossCls}">${fmtPct(r.loss_sku_rate_pct, 2)}</td>
          </tr>
        `;
      }).join('');
    }

    // ================= TAB 2: VÙNG CHẾT VS VÙNG VÀNG =================
    let allCombos = [];
    let comboSortCol = 'net_winner_rate_pct';
    let comboSortAsc = false;

    function buildUnifiedCombos() {
      if (allCombos.length) return;
      const seen = new Set();
      const pushRow = (dim, label, cat, r) => {
        const key = dim + '|' + label;
        if (seen.has(key)) return;
        seen.add(key);
        const isDead = (r.net_winner_rate_pct <= 10.0) || (r.avg_refund_rate_pct >= 24.0) || (r.loss_sku_rate_pct >= 5.0);
        const isGold = (!isDead) && (r.net_winner_rate_pct >= 28.0) && (r.avg_refund_rate_pct <= 18.0);
        allCombos.push({
          dim,
          label,
          cat_v4: cat,
          n: r.n,
          net_winner_rate_pct: r.net_winner_rate_pct,
          avg_refund_rate_pct: r.avg_refund_rate_pct,
          avg_orders: r.avg_orders,
          avg_profit_per_sku: r.avg_profit_per_sku,
          loss_sku_rate_pct: r.loss_sku_rate_pct,
          zone: isGold ? 'GOLD' : (isDead ? 'DEAD' : 'NEUTRAL')
        });
      };

      (D.matrix_2d.cat_x_price || []).forEach(r => pushRow('2D Giá', r.cat_v4 + ' × ' + r.price_band, r.cat_v4, r));
      (D.matrix_2d.cat_x_sizes || []).forEach(r => pushRow('2D Size', r.cat_v4 + ' × ' + r.size_band, r.cat_v4, r));
      const kwSources = [
        ...(D.dead_zones.kw_x_cat_lowest_win || []),
        ...(D.dead_zones.kw_x_cat_highest_refund || []),
        ...(D.dead_zones.kw_x_cat_lowest_profit || []),
        ...(D.golden_zones.kw_x_cat_highest_win || []),
        ...(D.golden_zones.kw_x_cat_highest_profit || [])
      ];
      kwSources.forEach(r => pushRow('2D Style', r.combo_label || (r.cat_v4 + ' × ' + r.keyword), r.cat_v4, r));

      const d3Sources = [
        ...(D.dead_zones.cat_x_price_x_size_lowest_win || []),
        ...(D.golden_zones.cat_x_price_x_size_highest_win || [])
      ];
      d3Sources.forEach(r => pushRow('3D', r.cat_v4 + ' × ' + r.price_band + ' × ' + r.size_band, r.cat_v4, r));

      // Populate category dropdown
      const cats = [...new Set(allCombos.map(c => c.cat_v4))].sort((a, b) => a.localeCompare(b, 'vi'));
      const sel = document.getElementById('combo-cat-filter');
      cats.forEach(c => {
        const opt = document.createElement('option');
        opt.value = c;
        opt.textContent = c;
        sel.appendChild(opt);
      });
    }

    function renderSpotlight(targetId, items, theme) {
      const isDead = theme === 'dead';
      const el = document.getElementById(targetId);
      el.innerHTML = (items || []).slice(0, 12).map((r, idx) => {
        const label = r.combo_label
          ? r.combo_label
          : (r.size_band ? (r.cat_v4 + ' × ' + r.price_band + ' × ' + r.size_band) : (r.cat_v4 + ' × ' + r.price_band));
        return `
          <div class="rounded-xl p-3 bg-[#0b1021] border ${isDead ? 'border-rose-500/25 hover:border-rose-400/50' : 'border-emerald-500/25 hover:border-emerald-400/50'} transition flex items-center justify-between gap-3">
            <div class="min-w-0">
              <div class="flex items-center gap-2">
                <span class="text-[11px] font-mono px-1.5 py-0.5 rounded ${isDead ? 'bg-rose-500/20 text-rose-300' : 'bg-emerald-500/20 text-emerald-300'}">#${idx + 1}</span>
                <span class="text-xs sm:text-sm font-semibold text-white truncate" title="${esc(label)}">${esc(label)}</span>
              </div>
              <div class="text-[11px] text-slate-400 mt-1 flex flex-wrap gap-x-3 gap-y-0.5">
                <span>n = <strong class="text-slate-200">${fmtInt(r.n)}</strong></span>
                <span>Đơn TB: <strong class="text-slate-200">${fmtDec(r.avg_orders, 2)}</strong></span>
                <span>LN/SKU: <strong class="${isDead ? 'text-amber-300' : 'text-emerald-300'}">${fmtUsd(r.avg_profit_per_sku, 2)}</strong></span>
                <span>Lỗ: <strong class="${r.loss_sku_rate_pct >= 4 ? 'text-rose-400' : 'text-slate-300'}">${fmtPct(r.loss_sku_rate_pct, 1)}</strong></span>
              </div>
            </div>
            <div class="text-right shrink-0">
              <div class="text-sm font-extrabold ${isDead ? 'text-rose-400' : 'text-emerald-300'}">Win ${fmtPct(r.net_winner_rate_pct, 1)}</div>
              <div class="text-[11px] ${r.avg_refund_rate_pct >= 22 ? 'text-rose-300 font-bold' : 'text-slate-400'}">Hoàn ${fmtPct(r.avg_refund_rate_pct, 1)}</div>
            </div>
          </div>
        `;
      }).join('');
    }

    function renderComboTable() {
      const q = document.getElementById('combo-search').value.trim().toLowerCase();
      const cat = document.getElementById('combo-cat-filter').value;
      const dim = document.getElementById('combo-dim-filter').value;
      const zone = document.getElementById('combo-zone-filter').value;

      let filtered = allCombos.filter(r => {
        if (cat !== 'ALL' && r.cat_v4 !== cat) return false;
        if (dim !== 'ALL' && r.dim !== dim) return false;
        if (zone !== 'ALL' && r.zone !== zone) return false;
        if (q && !r.label.toLowerCase().includes(q) && !r.cat_v4.toLowerCase().includes(q)) return false;
        return true;
      });

      filtered.sort((a, b) => {
        const av = a[comboSortCol], bv = b[comboSortCol];
        if (typeof av === 'string') return comboSortAsc ? av.localeCompare(bv, 'vi') : bv.localeCompare(av, 'vi');
        return comboSortAsc ? (av - bv) : (bv - av);
      });

      document.getElementById('combo-count-badge').textContent = fmtInt(filtered.length) + ' tổ hợp';
      const body = document.getElementById('combo-table-body');
      if (!filtered.length) {
        body.innerHTML = '<tr><td colspan="10" class="px-4 py-8 text-center text-slate-400">Không tìm thấy tổ hợp nào khớp bộ lọc.</td></tr>';
        return;
      }

      body.innerHTML = filtered.map(r => {
        const badge = r.zone === 'GOLD'
          ? '<span class="px-2 py-0.5 rounded-full text-[10px] font-bold bg-emerald-500/20 text-emerald-300 border border-emerald-500/30">Vùng Vàng</span>'
          : (r.zone === 'DEAD'
            ? '<span class="px-2 py-0.5 rounded-full text-[10px] font-bold bg-rose-500/20 text-rose-300 border border-rose-500/30">Vùng Chết</span>'
            : '<span class="px-2 py-0.5 rounded-full text-[10px] font-medium bg-slate-700/50 text-slate-300">Trung tính</span>');
        const dimBadge = r.dim === '3D'
          ? 'bg-violet-500/20 text-violet-300 border-violet-500/30'
          : (r.dim === '2D Style' ? 'bg-indigo-500/20 text-indigo-300 border-indigo-500/30' : 'bg-slate-700/50 text-slate-300 border-slate-600/40');
        return `
          <tr>
            <td class="px-3 py-2.5 whitespace-nowrap"><span class="px-2 py-0.5 rounded-md text-[10px] font-semibold border ${dimBadge}">${esc(r.dim)}</span></td>
            <td class="px-3 py-2.5 font-semibold text-white">${esc(r.label)}</td>
            <td class="px-3 py-2.5 text-slate-300 whitespace-nowrap">${esc(r.cat_v4)}</td>
            <td class="px-3 py-2.5 text-right font-mono text-slate-300">${fmtInt(r.n)}</td>
            <td class="px-3 py-2.5 text-right font-bold ${r.net_winner_rate_pct >= 28 ? 'text-emerald-300' : (r.net_winner_rate_pct <= 10 ? 'text-rose-400' : 'text-slate-200')}">${fmtPct(r.net_winner_rate_pct, 2)}</td>
            <td class="px-3 py-2.5 text-right ${r.avg_refund_rate_pct >= 24 ? 'text-rose-400 font-bold' : (r.avg_refund_rate_pct <= 10 ? 'text-emerald-300' : 'text-amber-200')}">${fmtPct(r.avg_refund_rate_pct, 2)}</td>
            <td class="px-3 py-2.5 text-right text-slate-200">${fmtDec(r.avg_orders, 2)}</td>
            <td class="px-3 py-2.5 text-right font-semibold text-emerald-300">${fmtUsd(r.avg_profit_per_sku, 2)}</td>
            <td class="px-3 py-2.5 text-right ${r.loss_sku_rate_pct >= 4 ? 'text-rose-300 font-semibold' : 'text-slate-400'}">${fmtPct(r.loss_sku_rate_pct, 2)}</td>
            <td class="px-3 py-2.5 text-center whitespace-nowrap">${badge}</td>
          </tr>
        `;
      }).join('');
    }

    function renderTab2() {
      buildUnifiedCombos();
      renderSpotlight('dead-spotlight-list', D.dead_zones.kw_x_cat_lowest_win, 'dead');
      renderSpotlight('gold-spotlight-list', D.golden_zones.kw_x_cat_highest_win, 'gold');
      renderComboTable();
    }

    // ================= TAB 3: BẪY HOÀN HÀNG =================
    function renderTrapRightTable(view) {
      const tbl = document.getElementById('trap-right-table');
      if (view === 'by_cat') {
        const rows = D.return_traps.high_vol_high_refund_by_cat || [];
        tbl.innerHTML = `
          <thead class="text-slate-300 text-[11px] uppercase border-b border-borderSubtle">
            <tr>
              <th class="px-3 py-2.5">Danh mục</th>
              <th class="px-2.5 py-2.5 text-right">Số SKU bẫy</th>
              <th class="px-2.5 py-2.5 text-right">% danh mục</th>
              <th class="px-2.5 py-2.5 text-right">Đơn hoàn</th>
              <th class="px-2.5 py-2.5 text-right">Hoàn TB %</th>
            </tr>
          </thead>
          <tbody>
            ${rows.map(r => `
              <tr>
                <td class="px-3 py-2 font-semibold text-white">${esc(r.category)}</td>
                <td class="px-2.5 py-2 text-right font-mono text-rose-300 font-bold">${fmtInt(r.n_trap_skus)}</td>
                <td class="px-2.5 py-2 text-right text-amber-300">${fmtPct(r.pct_of_cat, 2)}</td>
                <td class="px-2.5 py-2 text-right font-mono text-slate-300">${fmtInt(r.total_refunds)}</td>
                <td class="px-2.5 py-2 text-right font-bold text-rose-400">${fmtPct(r.avg_refund_rate_pct, 2)}</td>
              </tr>
            `).join('')}
          </tbody>
        `;
      } else {
        const rows = view === 'worst_loss'
          ? (D.return_traps.worst_loss_examples || [])
          : (D.return_traps.worst_refund_examples || []);
        tbl.innerHTML = `
          <thead class="text-slate-300 text-[11px] uppercase border-b border-borderSubtle">
            <tr>
              <th class="px-3 py-2.5">Sản phẩm (goods_id)</th>
              <th class="px-2.5 py-2.5 text-right">Đơn / Hoàn</th>
              <th class="px-2.5 py-2.5 text-right">Hoàn %</th>
              <th class="px-2.5 py-2.5 text-right">Fulfill</th>
              <th class="px-2.5 py-2.5 text-right">LN ròng</th>
            </tr>
          </thead>
          <tbody>
            ${rows.map(r => `
              <tr>
                <td class="px-3 py-2">
                  <div class="text-xs font-semibold text-white line-clamp-1" title="${esc(r.title_clean)}">${esc(r.title_clean)}</div>
                  <div class="text-[10px] text-slate-400">#${esc(r.goods_id)} · ${esc(r.cat_v4)}</div>
                </td>
                <td class="px-2.5 py-2 text-right font-mono text-slate-200 whitespace-nowrap">${fmtInt(r.orders)} / <span class="text-rose-400">${fmtInt(r.refund_count)}</span></td>
                <td class="px-2.5 py-2 text-right font-bold text-rose-400">${fmtPct(r.effective_refund_rate_pct, 1)}</td>
                <td class="px-2.5 py-2 text-right text-slate-300">${fmtUsd(r.fulfill_price, 2)}</td>
                <td class="px-2.5 py-2 text-right font-bold ${r.net_profit_total_usd < 0 ? 'text-rose-400' : 'text-amber-300'}">${fmtUsd(r.net_profit_total_usd, 2)}</td>
              </tr>
            `).join('')}
          </tbody>
        `;
      }
    }

    function renderTab3() {
      const rt = D.return_traps;
      const cards = [
        {
          title: 'Return Trap (Nhãn hệ thống)',
          big: fmtInt(rt.y_return_trap_summary.n) + ' SKU',
          sub: 'Bán ≥3 đơn nhưng hoàn ≥25% · Hoàn TB ' + fmtPct(rt.y_return_trap_summary.avg_refund_rate_pct, 1) + ' · LN TB ' + fmtUsd(rt.y_return_trap_summary.avg_profit_per_sku, 2),
          cls: 'border-rose-500/35 bg-rose-500/10 text-rose-300'
        },
        {
          title: 'Bán nhiều (≥5 đơn) & Hoàn >25%',
          big: fmtInt(rt.high_vol_high_refund_5ord_25pct.n) + ' SKU',
          sub: fmtInt(rt.high_vol_high_refund_5ord_25pct.total_orders) + ' đơn · ' + fmtInt(rt.high_vol_high_refund_5ord_25pct.total_refunds) + ' hoàn (' + fmtPct(rt.high_vol_high_refund_5ord_25pct.weighted_refund_rate_pct, 1) + ') · Margin còn ' + fmtPct(rt.high_vol_high_refund_5ord_25pct.avg_margin_pct, 1),
          cls: 'border-amber-500/35 bg-amber-500/10 text-amber-300'
        },
        {
          title: 'Bán ≥3 đơn nhưng Lỗ ròng',
          big: fmtInt(rt.multi_order_net_loss_3ord.n) + ' SKU',
          sub: 'Hoàn trọng số ' + fmtPct(rt.multi_order_net_loss_3ord.weighted_refund_rate_pct, 1) + ' · Tổng lỗ ' + fmtUsd(rt.multi_order_net_loss_3ord.total_net_profit_usd, 0),
          cls: 'border-pink-500/35 bg-pink-500/10 text-pink-300'
        },
        {
          title: 'Đối chiếu: Net-Winner',
          big: fmtInt(rt.y_net_winner_summary.n) + ' SKU',
          sub: 'Hoàn TB chỉ ' + fmtPct(rt.y_net_winner_summary.avg_refund_rate_pct, 1) + ' · LN TB ' + fmtUsd(rt.y_net_winner_summary.avg_profit_per_sku, 2) + '/SKU',
          cls: 'border-emerald-500/35 bg-emerald-500/10 text-emerald-300'
        }
      ];
      document.getElementById('trap-kpi-cards').innerHTML = cards.map(c => `
        <div class="rounded-2xl p-4 border ${c.cls}">
          <div class="text-[11px] font-semibold uppercase tracking-wider text-slate-300">${esc(c.title)}</div>
          <div class="text-2xl font-extrabold mt-1">${esc(c.big)}</div>
          <div class="text-[11px] text-slate-300/85 mt-1 leading-relaxed">${esc(c.sub)}</div>
        </div>
      `).join('');

      // Chart 1: Refund by Category
      const cats = [...D.by_category].sort((a, b) => b.avg_refund_rate_pct - a.avg_refund_rate_pct);
      destroyChart('refundCat');
      charts.refundCat = new Chart(document.getElementById('chartRefundByCat'), {
        type: 'bar',
        data: {
          labels: cats.map(c => c.category),
          datasets: [
            {
              label: 'Hoàn TB theo SKU (%)',
              data: cats.map(c => c.avg_refund_rate_pct),
              backgroundColor: cats.map(c => c.avg_refund_rate_pct >= 18 ? 'rgba(244, 63, 94, 0.85)' : (c.avg_refund_rate_pct <= 10 ? 'rgba(16, 185, 129, 0.78)' : 'rgba(245, 158, 11, 0.75)')),
              borderRadius: 5
            },
            {
              label: 'Hoàn có trọng số đơn (%)',
              data: cats.map(c => c.weighted_refund_rate_pct),
              backgroundColor: 'rgba(148, 163, 184, 0.38)',
              borderRadius: 5
            }
          ]
        },
        options: {
          indexAxis: 'y',
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { position: 'top', labels: { boxWidth: 12, font: { size: 11 } } } },
          scales: { x: { beginAtZero: true, max: 28, ticks: { callback: v => v + '%' } } }
        }
      });

      // Chart 2: Refund & Loss by Price Band
      const pb = D.shein_metadata_impact.by_price_band;
      destroyChart('refundPrice');
      charts.refundPrice = new Chart(document.getElementById('chartRefundByPrice'), {
        type: 'bar',
        data: {
          labels: pb.map(p => p.bucket + ' (n=' + fmtInt(p.n) + ')'),
          datasets: [
            {
              label: 'Tỷ lệ hoàn TB (%)',
              data: pb.map(p => p.avg_refund_rate_pct),
              backgroundColor: 'rgba(244, 63, 94, 0.8)',
              borderRadius: 6,
              yAxisID: 'y'
            },
            {
              label: 'Tỷ lệ SKU lỗ ròng (%)',
              data: pb.map(p => p.loss_sku_rate_pct),
              type: 'line',
              borderColor: '#fbbf24',
              backgroundColor: '#fbbf24',
              borderWidth: 2.5,
              pointRadius: 5,
              tension: 0.25,
              yAxisID: 'y'
            }
          ]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { position: 'top', labels: { boxWidth: 12, font: { size: 11 } } } },
          scales: { y: { beginAtZero: true, max: 45, ticks: { callback: v => v + '%' } } }
        }
      });

      // Table 1: kw_x_cat_highest_refund
      const kwTraps = D.dead_zones.kw_x_cat_highest_refund || [];
      document.getElementById('trap-kw-table-body').innerHTML = kwTraps.map(r => `
        <tr>
          <td class="px-3 py-2 font-semibold text-white">${esc(r.combo_label)}</td>
          <td class="px-2.5 py-2 text-right font-mono text-slate-300">${fmtInt(r.n)}</td>
          <td class="px-2.5 py-2 text-right font-bold text-rose-400">${fmtPct(r.avg_refund_rate_pct, 1)}</td>
          <td class="px-2.5 py-2 text-right text-slate-300">${fmtPct(r.net_winner_rate_pct, 1)}</td>
          <td class="px-2.5 py-2 text-right text-amber-300">${fmtUsd(r.avg_profit_per_sku, 2)}</td>
        </tr>
      `).join('');

      renderTrapRightTable('by_cat');
    }

    // ================= TAB 4: MÙA VỤ & VÒNG ĐỜI =================
    function renderSeasonThemesChart(mode) {
      const months = (D.seasonality.monthly_orders_total || []).map(m => m.month);
      const themes = D.seasonality.seasonal_themes || [];
      // Also add Váy liền from cat_seasonality for reference
      const dressCat = (D.seasonality.cat_seasonality || []).find(c => c.category === 'Váy liền');
      const series = [
        ...themes.map(t => ({ name: t.theme, orders: t.monthly_orders, share: t.monthly_share_pct })),
        ...(dressCat ? [{ name: 'Váy liền (Danh mục)', orders: dressCat.monthly_orders, share: dressCat.monthly_share_pct }] : [])
      ];
      const palette = ['#38bdf8', '#f97316', '#f43f5e', '#a78bfa', '#34d399', '#eab308'];

      destroyChart('seasonThemes');
      const isStacked = mode === 'stacked_orders';
      charts.seasonThemes = new Chart(document.getElementById('chartSeasonThemes'), {
        type: isStacked ? 'bar' : 'line',
        data: {
          labels: months,
          datasets: series.map((s, i) => ({
            label: s.name,
            data: months.map(m => isStacked ? (s.orders[m] || 0) : (s.share[m] || 0)),
            backgroundColor: palette[i % palette.length] + (isStacked ? 'cc' : '22'),
            borderColor: palette[i % palette.length],
            borderWidth: isStacked ? 1 : 2.5,
            tension: 0.3,
            pointRadius: isStacked ? 0 : 3.5,
            borderRadius: isStacked ? 3 : 0
          }))
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          interaction: { mode: 'index', intersect: false },
          plugins: { legend: { position: 'top', labels: { boxWidth: 12, font: { size: 11 } } } },
          scales: {
            x: { stacked: isStacked },
            y: {
              stacked: isStacked,
              beginAtZero: true,
              ticks: { callback: v => isStacked ? fmtInt(v) : (v + '%') }
            }
          }
        }
      });
    }

    function renderTab4() {
      const lc = D.seasonality.lifecycle;
      const cards = [
        {
          title: 'Đơn Net-Winner trong 30 ngày đầu',
          big: fmtPct(lc.nw_orders_first_30d_share_pct, 2),
          sub: 'Hơn một nửa sức bán của sản phẩm thắng dồn ngay tháng đầu ra mắt.',
          cls: 'border-emerald-500/35 bg-emerald-500/10 text-emerald-300'
        },
        {
          title: 'Tập trung tại 1 tháng đỉnh (TV)',
          big: fmtPct(lc.nw_peak_month_share_median_pct, 1),
          sub: 'Trung bình ' + fmtPct(lc.nw_peak_month_share_mean_pct, 1) + ' đơn của Net-Winner rơi vào đúng 1 tháng đỉnh.',
          cls: 'border-indigo-500/35 bg-indigo-500/10 text-indigo-300'
        },
        {
          title: 'Vòng đời Net-Winner vs Toàn sàn',
          big: fmtDec(lc.nw_span_median_days, 0) + ' ngày',
          sub: 'TB Net-Winner ' + fmtDec(lc.nw_span_mean_days, 1) + ' ngày · Toàn sàn TV ' + fmtDec(lc.all_span_median_days, 0) + ' ngày (P90 = ' + fmtDec(lc.all_span_p90_days, 0) + ' ngày).',
          cls: 'border-sky-500/35 bg-sky-500/10 text-sky-300'
        },
        {
          title: 'Ngưỡng nhập hàng mùa vụ',
          big: '≥ 32 ngày trước lễ',
          sub: '18 ngày lead time nhập hàng + 14 ngày hard-cutoff giao trước lễ để tránh bão hoàn.',
          cls: 'border-amber-500/35 bg-amber-500/10 text-amber-300'
        }
      ];
      document.getElementById('lifecycle-cards').innerHTML = cards.map(c => `
        <div class="rounded-2xl p-4 border ${c.cls}">
          <div class="text-[11px] font-semibold uppercase tracking-wider text-slate-300">${esc(c.title)}</div>
          <div class="text-2xl font-extrabold mt-1">${esc(c.big)}</div>
          <div class="text-[11px] text-slate-300/85 mt-1 leading-relaxed">${esc(c.sub)}</div>
        </div>
      `).join('');

      renderSeasonThemesChart('stacked_orders');

      // Monthly total chart
      const mt = D.seasonality.monthly_orders_total || [];
      const lm = D.seasonality.launches_by_month || [];
      const launchMap = Object.fromEntries(lm.map(x => [x.month, x.n]));
      destroyChart('monthlyTotal');
      charts.monthlyTotal = new Chart(document.getElementById('chartMonthlyTotal'), {
        type: 'bar',
        data: {
          labels: mt.map(m => m.month),
          datasets: [
            {
              label: 'Tổng đơn phát sinh',
              data: mt.map(m => m.orders),
              backgroundColor: 'rgba(99, 102, 241, 0.78)',
              borderRadius: 5,
              yAxisID: 'y'
            },
            {
              label: 'SKU mới ra mắt',
              data: mt.map(m => launchMap[m.month] || 0),
              type: 'line',
              borderColor: '#34d399',
              backgroundColor: '#34d399',
              borderWidth: 2.5,
              pointRadius: 4,
              tension: 0.25,
              yAxisID: 'y1'
            }
          ]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { position: 'top', labels: { boxWidth: 12, font: { size: 11 } } } },
          scales: {
            y: { beginAtZero: true, position: 'left', title: { display: true, text: 'Đơn hàng', font: { size: 10 } } },
            y1: { beginAtZero: true, position: 'right', grid: { drawOnChartArea: false }, title: { display: true, text: 'SKU mới', font: { size: 10 } } }
          }
        }
      });

      // Peak table combining themes + categories
      const peakRows = [
        ...(D.seasonality.seasonal_themes || []).map(t => ({
          name: '★ ' + t.theme,
          orders: t.total_db_orders,
          peak: t.peak_month,
          share: t.peak_month_share_pct,
          highlight: true
        })),
        ...(D.seasonality.cat_seasonality || []).map(c => ({
          name: c.category,
          orders: c.total_db_orders,
          peak: c.peak_month,
          share: c.peak_month_share_pct,
          highlight: false
        }))
      ];
      document.getElementById('season-peak-table').innerHTML = peakRows.map(r => `
        <tr class="${r.highlight ? 'bg-indigo-500/10' : ''}">
          <td class="px-3 py-2 font-semibold ${r.highlight ? 'text-indigo-200' : 'text-slate-200'}">${esc(r.name)}</td>
          <td class="px-2.5 py-2 text-right font-mono text-slate-300">${fmtInt(r.orders)}</td>
          <td class="px-2.5 py-2 text-center font-mono text-amber-300 font-semibold">${esc(r.peak)}</td>
          <td class="px-2.5 py-2 text-right font-bold ${r.share >= 40 ? 'text-rose-300' : 'text-emerald-300'}">${fmtPct(r.share, 1)}</td>
        </tr>
      `).join('');
    }

    // ================= TAB 5: METADATA, GIÁ & FEATURE v5.1 =================
    const GROUP_COLORS = {
      'SVD Multimodal (32-d)': '#6366f1',
      'Multimodal Embedding & KNN': '#10b981',
      'SHEIN Metadata': '#f59e0b',
      'Text / TF-IDF & Title': '#38bdf8',
      'Visual / Image Quality': '#a855f7',
      'Price & Category': '#f43f5e',
      'Micro-Features (Style/Keyword)': '#64748b'
    };

    function renderFeatureCharts(headKey) {
      const mfi = D.model_feature_importance[headKey];
      const labelsMap = {
        cb_cls: 'Dự báo Win (cb_cls)',
        cb_prof: 'Dự báo Lợi nhuận (cb_prof)',
        cb_ret: 'Dự báo Tỷ lệ Hoàn (cb_ret)'
      };
      document.getElementById('fi-bar-title').textContent = 'Top 20 Feature Quan Trọng Nhất — ' + labelsMap[headKey];

      const top20 = mfi.top20 || [];
      destroyChart('featImp');
      charts.featImp = new Chart(document.getElementById('chartFeatImp'), {
        type: 'bar',
        data: {
          labels: top20.map(f => f.feature),
          datasets: [{
            label: 'Độ quan trọng (%)',
            data: top20.map(f => f.importance_pct),
            backgroundColor: top20.map(f => (GROUP_COLORS[f.group] || '#818cf8') + 'dd'),
            borderRadius: 4
          }]
        },
        options: {
          indexAxis: 'y',
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            legend: { display: false },
            tooltip: {
              callbacks: {
                afterLabel: (ctx) => 'Nhóm: ' + top20[ctx.dataIndex].group
              }
            }
          },
          scales: {
            x: { beginAtZero: true, ticks: { callback: v => v + '%' } },
            y: { ticks: { font: { family: 'JetBrains Mono, Consolas, monospace', size: 11 } } }
          }
        }
      });

      const grp = mfi.by_group || [];
      destroyChart('featGroup');
      charts.featGroup = new Chart(document.getElementById('chartFeatGroup'), {
        type: 'doughnut',
        data: {
          labels: grp.map(g => g.group + ' (' + g.n_features + ')'),
          datasets: [{
            data: grp.map(g => g.importance_pct),
            backgroundColor: grp.map(g => GROUP_COLORS[g.group] || '#64748b'),
            borderColor: '#11182c',
            borderWidth: 2
          }]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          cutout: '58%',
          plugins: {
            legend: { position: 'right', labels: { boxWidth: 11, font: { size: 11 }, padding: 10 } },
            tooltip: {
              callbacks: {
                label: (ctx) => ' ' + grp[ctx.dataIndex].group + ': ' + fmtPct(ctx.parsed, 2)
              }
            }
          }
        }
      });
    }

    function renderTab5() {
      // Price law chart
      const pb = D.shein_metadata_impact.by_price_band;
      destroyChart('priceLaw');
      charts.priceLaw = new Chart(document.getElementById('chartPriceLaw'), {
        type: 'bar',
        data: {
          labels: pb.map(p => p.bucket),
          datasets: [
            {
              label: 'Win Rate (%)',
              data: pb.map(p => p.net_winner_rate_pct),
              backgroundColor: 'rgba(16, 185, 129, 0.80)',
              borderRadius: 6
            },
            {
              label: 'Hoàn TB (%)',
              data: pb.map(p => p.avg_refund_rate_pct),
              backgroundColor: 'rgba(244, 63, 94, 0.78)',
              borderRadius: 6
            },
            {
              label: 'Tỷ lệ lỗ (%)',
              data: pb.map(p => p.loss_sku_rate_pct),
              type: 'line',
              borderColor: '#fbbf24',
              backgroundColor: '#fbbf24',
              borderWidth: 2.5,
              pointRadius: 4
            }
          ]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { position: 'top', labels: { boxWidth: 12, font: { size: 11 } } } },
          scales: { y: { beginAtZero: true, max: 45, ticks: { callback: v => v + '%' } } }
        }
      });

      // Size law chart (inverted U / staircase)
      const sz = D.shein_metadata_impact.by_size_exact;
      destroyChart('sizeLaw');
      charts.sizeLaw = new Chart(document.getElementById('chartSizeLaw'), {
        type: 'bar',
        data: {
          labels: sz.map(s => s.bucket),
          datasets: [
            {
              label: 'Win Rate (%)',
              data: sz.map(s => s.net_winner_rate_pct),
              backgroundColor: sz.map(s => s.net_winner_rate_pct >= 21 ? 'rgba(16, 185, 129, 0.85)' : (s.net_winner_rate_pct <= 13 ? 'rgba(244, 63, 94, 0.75)' : 'rgba(99, 102, 241, 0.78)')),
              borderRadius: 6,
              yAxisID: 'y'
            },
            {
              label: 'Hoàn TB (%)',
              data: sz.map(s => s.avg_refund_rate_pct),
              type: 'line',
              borderColor: '#fb7185',
              backgroundColor: '#fb7185',
              borderWidth: 2.5,
              pointRadius: 4,
              tension: 0.25,
              yAxisID: 'y'
            }
          ]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            legend: { position: 'top', labels: { boxWidth: 12, font: { size: 11 } } },
            tooltip: {
              callbacks: {
                afterBody: (items) => {
                  const row = sz[items[0].dataIndex];
                  return ['Số SKU: ' + fmtInt(row.n), 'LN TB/SKU: ' + fmtUsd(row.avg_profit_per_sku, 2)];
                }
              }
            }
          },
          scales: { y: { beginAtZero: true, max: 35, ticks: { callback: v => v + '%' } } }
        }
      });

      // Metadata strip
      const enrich = D.shein_metadata_impact.by_has_shein_enrich || [];
      const colors = D.shein_metadata_impact.by_color_band || [];
      const eYes = enrich.find(x => x.bucket.includes('Có')) || enrich[1] || {};
      const eNo = enrich.find(x => x.bucket.includes('Thiếu')) || enrich[0] || {};
      const cYes = colors.find(x => !x.bucket.includes('Thiếu')) || colors[1] || {};
      const cNo = colors.find(x => x.bucket.includes('Thiếu')) || colors[0] || {};

      document.getElementById('metadata-strip').innerHTML = `
        <div class="glass-card rounded-2xl p-4">
          <div class="text-xs font-bold text-indigo-300 uppercase">SHEIN Enrich Metadata</div>
          <div class="mt-2 flex items-baseline justify-between">
            <span class="text-xs text-slate-400">Có enrich (${fmtInt(eYes.n)} SKU):</span>
            <span class="text-sm font-bold text-emerald-300">Win ${fmtPct(eYes.net_winner_rate_pct, 2)} · Hoàn ${fmtPct(eYes.avg_refund_rate_pct, 1)}</span>
          </div>
          <div class="mt-1 flex items-baseline justify-between">
            <span class="text-xs text-slate-400">Thiếu enrich (${fmtInt(eNo.n)} SKU):</span>
            <span class="text-sm font-bold text-rose-400">Win ${fmtPct(eNo.net_winner_rate_pct, 2)} · Hoàn ${fmtPct(eNo.avg_refund_rate_pct, 1)}</span>
          </div>
        </div>
        <div class="glass-card rounded-2xl p-4">
          <div class="text-xs font-bold text-indigo-300 uppercase">Thông Tin Màu Sắc (shein_n_colors)</div>
          <div class="mt-2 flex items-baseline justify-between">
            <span class="text-xs text-slate-400">Có thông tin màu (${fmtPct(cYes.sku_share_pct, 1)}):</span>
            <span class="text-sm font-bold text-emerald-300">Win ${fmtPct(cYes.net_winner_rate_pct, 2)} · ${fmtUsd(cYes.avg_profit_per_sku, 2)}</span>
          </div>
          <div class="mt-1 flex items-baseline justify-between">
            <span class="text-xs text-slate-400">Thiếu màu (${fmtPct(cNo.sku_share_pct, 1)}):</span>
            <span class="text-sm font-bold text-amber-300">Win ${fmtPct(cNo.net_winner_rate_pct, 2)} · ${fmtUsd(cNo.avg_profit_per_sku, 2)}</span>
          </div>
        </div>
        <div class="glass-card rounded-2xl p-4 border-amber-500/30">
          <div class="text-xs font-bold text-amber-300 uppercase">Ảnh Gallery &amp; Lưu Ý Thiên Lệch</div>
          <p class="text-xs text-slate-300 mt-1.5 leading-relaxed">
            Trong nhóm crawl chuẩn, <strong>16+ ảnh</strong> đạt Win <strong>18,77%</strong> &amp; LN <strong>$42,61</strong> (tốt hơn 11–15 ảnh: 16,79%).
            <em>Nhóm 1–3 ảnh (Win 41%) là ảo giác nguồn crawl — xem giải phẫu ở Tab 6.</em>
          </p>
        </div>
      `;

      // Holdout benchmark grid
      const ho = D.benchmarks.backtest_v5_1_mm.holdout_1500;
      const v4 = ho.v4_baseline;
      document.getElementById('benchmark-grid').innerHTML = `
        <div class="p-2.5 rounded-lg bg-bgCard border border-borderSubtle">
          <div class="text-[10px] text-slate-400 uppercase">ROC-AUC (Win)</div>
          <div class="text-sm font-extrabold text-emerald-300 mt-0.5">${fmtDec(v4.roc_auc, 4)} → ${fmtDec(ho.roc_auc, 4)}</div>
        </div>
        <div class="p-2.5 rounded-lg bg-bgCard border border-borderSubtle">
          <div class="text-[10px] text-slate-400 uppercase">Top-50 Win Lift</div>
          <div class="text-sm font-extrabold text-indigo-300 mt-0.5">${fmtDec(v4.top50_nw_lift, 2)}x → ${fmtDec(ho.top50_nw_lift, 2)}x (${ho.top50_nw}/50)</div>
        </div>
        <div class="p-2.5 rounded-lg bg-bgCard border border-borderSubtle">
          <div class="text-[10px] text-slate-400 uppercase">Top-50 Profit</div>
          <div class="text-sm font-extrabold text-emerald-300 mt-0.5">${fmtUsd(v4.top50_profit_usd, 0)} → ${fmtUsd(ho.top50_profit_usd, 0)}</div>
        </div>
        <div class="p-2.5 rounded-lg bg-bgCard border border-borderSubtle">
          <div class="text-[10px] text-slate-400 uppercase">Top-50 Profit Lift</div>
          <div class="text-sm font-extrabold text-amber-300 mt-0.5">${fmtDec(v4.top50_profit_lift, 2)}x → ${fmtDec(ho.top50_profit_lift, 2)}x (+65,2%)</div>
        </div>
      `;

      renderFeatureCharts('cb_cls');
    }

    // ================= TAB 6: BIAS & DO/DON'T RULES =================
    function updateChecklistCount() {
      const boxes = document.querySelectorAll('#tab6 input[type="checkbox"]');
      const checked = [...boxes].filter(b => b.checked).length;
      document.getElementById('checklist-progress').textContent = checked + ' / ' + boxes.length + ' đã kiểm';
    }

    function renderTab6() {
      const dq = D.data_quality;
      const biases = [
        {
          tag: 'Survivorship Bias',
          color: 'border-rose-500/35 bg-rose-500/10 text-rose-300',
          title: 'Thiên Lệch Sống Sót (Không Có SKU 0-Đơn)',
          body: 'Toàn bộ 31.134 SKU trong tập master đều đã có ít nhất 1 đơn (orders ≥ 1; 60,0% bán đúng 1 đơn). Tập sản phẩm đăng lên nhưng bán 0 đơn không nằm trong dữ liệu này → mọi tỷ lệ Win (18,32%) và Lỗ đều là xác suất có điều kiện "đã bán ≥ 1 đơn".'
        },
        {
          tag: 'Confounding Bias',
          color: 'border-amber-500/35 bg-amber-500/10 text-amber-300',
          title: 'Ảo Giác Nhóm 1–3 Ảnh Gallery (Win 40,99%)',
          body: '100% (' + fmtInt(dq.crawl_source_confounding.data_infer_listing_n) + '/' + fmtInt(dq.crawl_source_confounding.data_infer_listing_n) + ' SKU) nhóm 1–3 ảnh đến từ nguồn data_infer_listing (chỉ lưu 1 ảnh cho các listing đã tuyển chọn sẵn, tương tự crawlora_catalog Win ' + fmtPct(dq.crawl_source_confounding.crawlora_catalog_win_pct, 2) + '). Không suy diễn "ít ảnh bán tốt hơn"!'
        },
        {
          tag: 'FX Proxy Noise · 94,73%',
          color: 'border-orange-500/35 bg-orange-500/10 text-orange-300',
          title: 'Nhiễu Giá Ngoại Tệ Từ Proxy Crawl SHEIN',
          body: fmtInt(dq.fx_proxy_price_audit.fx_not_1_skus) + ' SKU (' + fmtPct(dq.fx_proxy_price_audit.fx_not_1_pct, 2) + ') có shein_fx_factor ≠ 1 (trung vị ' + fmtDec(dq.fx_proxy_price_audit.fx_median_when_not_1, 2) + 'x do nội tệ SAR/AED/BRL), khiến giá thô (' + fmtUsd(dq.fx_proxy_price_audit.shein_price_raw_median, 2) + ') cao gấp ' + fmtDec(dq.fx_proxy_price_audit.raw_to_fulfill_ratio_median, 2) + 'x fulfill USD thuần (' + fmtUsd(dq.fx_proxy_price_audit.fulfill_price_usd_median, 2) + '). Đã khắc phục bằng PA3.'
        },
        {
          tag: 'Q1 Data Gap',
          color: 'border-sky-500/35 bg-sky-500/10 text-sky-300',
          title: 'Khoảng Trống Dữ Liệu Quý 1 (T1–T4)',
          body: 'Tháng 1–2 có 0 SKU, T3 chỉ 5 SKU, T4 chỉ 117 SKU. Có tới ' + fmtPct(dq.q1_gap.h2_jul_to_dec_pct, 2) + ' (' + fmtInt(dq.q1_gap.h2_jul_to_dec_skus) + ' SKU) tập trung từ T7–T12. Khi dự báo Q1 (Valentine, Xuân), Engine B cần dựa mạnh vào Google Trends + Holiday Prior.'
        },
        {
          tag: 'Domain Skew · 93,1%',
          color: 'border-indigo-500/35 bg-indigo-500/10 text-indigo-300',
          title: 'Độ Lệch Ngành Hàng Thời Trang vs Phi Thời Trang',
          body: 'Thời trang chiếm ' + fmtPct(dq.fashion_pct, 2) + ' (' + fmtInt(dq.fashion_skus) + ' SKU, Win ' + fmtPct(dq.fashion_vs_non_fashion_metrics.fashion.net_winner_rate_pct, 2) + '); Phi thời trang chỉ ' + fmtPct(dq.non_fashion_pct, 2) + ' (' + fmtInt(dq.non_fashion_skus) + ' SKU, Win ' + fmtPct(dq.fashion_vs_non_fashion_metrics.non_fashion.net_winner_rate_pct, 2) + ', Hoàn ' + fmtPct(dq.fashion_vs_non_fashion_metrics.non_fashion.avg_refund_rate_pct, 2) + '). Cần thận trọng khi chấm hàng Phi thời trang.'
        },
        {
          tag: 'Anti-Leakage Audit',
          color: 'border-emerald-500/35 bg-emerald-500/10 text-emerald-300',
          title: 'Chống Data Leakage Post-Launch Trong v5.1',
          body: 'shein_rating & shein_review_count thiếu tới ' + fmtPct(dq.missing_shein_rating_pct, 2) + ' và mang thông tin hậu kỳ nên v5.1 đã loại bỏ hoàn toàn. Toàn bộ 115 features đầu vào đều hợp lệ tại thời điểm pre-launch (trước khi có đơn).'
        }
      ];

      document.getElementById('bias-cards').innerHTML = biases.map(b => `
        <div class="rounded-2xl p-4 border ${b.color}">
          <div class="text-[10px] font-bold uppercase tracking-wider opacity-90">${esc(b.tag)}</div>
          <h3 class="text-sm font-bold text-white mt-1">${esc(b.title)}</h3>
          <p class="text-xs text-slate-300 mt-1.5 leading-relaxed">${esc(b.body)}</p>
        </div>
      `).join('');

      const missingItems = [
        { label: 'shein_rating / review (đã bỏ)', pct: dq.missing_shein_rating_pct, n: dq.missing_shein_rating_n, bar: 'bg-slate-400' },
        { label: 'shein_n_colors', pct: dq.missing_shein_colors_pct, n: dq.missing_shein_colors_n, bar: 'bg-amber-400' },
        { label: 'shein_n_sizes', pct: dq.missing_shein_sizes_pct, n: dq.missing_shein_sizes_n, bar: 'bg-rose-400' },
        { label: 'has_shein_enrich = 0', pct: dq.missing_shein_enrich_pct, n: dq.missing_shein_enrich_n, bar: 'bg-orange-400' },
        { label: 'first_order_month', pct: dq.missing_order_time_pct, n: dq.missing_order_time_n, bar: 'bg-sky-400' }
      ];
      document.getElementById('missing-bars').innerHTML = missingItems.map(m => `
        <div>
          <div class="flex justify-between text-[11px] mb-1">
            <span class="text-slate-300 truncate" title="${esc(m.label)}">${esc(m.label)}</span>
            <span class="font-mono font-bold text-white">${fmtPct(m.pct, 2)}</span>
          </div>
          <div class="w-full h-2 rounded-full bg-slate-800 overflow-hidden">
            <div class="h-full ${m.bar} rounded-full" style="width:${Math.min(100, m.pct)}%"></div>
          </div>
          <div class="text-[10px] text-slate-500 mt-0.5">${fmtInt(m.n)} SKU</div>
        </div>
      `).join('');

      const doRules = [
        {
          id: 'DO #1',
          title: 'Săn "Vùng Vàng Co Giãn & Freesize"',
          desc: 'Ưu tiên Bodysuit, Jumpsuit/romper (mesh/sheer, lace, lingerie/sexy, ruched, cosplay) và Nội y/đồ ngủ với fulfill <$15, đặc biệt bản Freesize (1 size) — Win 37%–50%, Hoàn chỉ 2%–8%.'
        },
        {
          id: 'DO #2',
          title: 'Chọn hàng chia size đầy đủ (≥ 6 size)',
          desc: 'Với Áo, Váy, Bộ đồ, Hóa trang chia size truyền thống, ưu tiên mã có 6–7+ size (Win 21,5%–23,7%, LN $48–$52/SKU — cao gấp 1,5–1,8 lần nhóm 3–4 size).'
        },
        {
          id: 'DO #3',
          title: 'Giữ giá fulfill trong "Vùng Ngọt" < $25',
          desc: 'Lý tưởng nhất là <$15 (Win 19,4%, Hoàn 11,1%, Lỗ 1,7%) hoặc $15–$25 (Đơn TB 2,91, LN $42,3/SKU).'
        },
        {
          id: 'DO #4',
          title: 'Nhập hàng mùa vụ trước lễ 35–60 ngày',
          desc: 'Đồ bơi lên hàng cuối T4–đầu T5 (đón đỉnh T6–T7); Halloween cuối T8–đầu T9 (đỉnh T10 chiếm 58,7% đơn); Áo len/Noel lên hàng T10 (đỉnh T11–T12).'
        },
        {
          id: 'DO #5',
          title: 'Ưu tiên Top-50 điểm v5.1 & ảnh chất lượng cao',
          desc: 'Chọn mã có ảnh rõ nét (vis_resolution_mp tốt), đủ SHEIN enrich và điểm Final_Score / emb_knn_nw v5.1 cao (Top-50 đạt 3,91x Win Lift & 4,13x Profit Lift).'
        }
      ];

      const dontRules = [
        {
          id: "DON'T #1",
          title: 'Cấm nhập tràn lan "Váy tiệc giá cao"',
          desc: 'Cảnh báo đỏ Váy liền × embroidered (38% hoàn), chiffon (33,3%), sequin (32,3%), satin/silk (27,0%), prom/formal (26,9%), maxi/long (25,7%, Win 10,3%). Nếu test bắt buộc fulfill <$20 & ≥6 size.'
        },
        {
          id: "DON'T #2",
          title: 'Chặn cứng dải giá fulfill ≥ $35 (đặc biệt ≥ $50)',
          desc: 'Mức $35–$50 lỗ 5,7% & hoàn 23,0%; mức $50+ Win chỉ 2,56%, hoàn 39,0% & lỗ 12,8%. Tổ hợp Váy liền × $35–50 × 3–4 size là vùng chết tuyệt đối (Win 2,08%).'
        },
        {
          id: "DON'T #3",
          title: 'Loại các tổ hợp Dead-Zone phom cứng / khó bán',
          desc: 'Tránh Chân váy sequin (Win 2,4%), Jumpsuit/Quần cargo/wide leg (2,9%–6,1%), Quần denim/jeans (7,1%), Hóa trang corset/bustier (4,3%), Phụ kiện beach/lace/cosplay (3,3%–5,7%).'
        },
        {
          id: "DON'T #4",
          title: 'Không nhập mã thiếu metadata SHEIN / thiếu size',
          desc: 'Mã thiếu shein_n_sizes có Win tụt còn 11,93% (và rơi xuống 2,4%–5,8% khi kết hợp Váy liền/Bộ đồ/Đồ bơi); thiếu enrich Win chỉ 10,92%.'
        },
        {
          id: "DON'T #5",
          title: 'Tuân thủ Hard-Cutoff 14 ngày & khóa biên gộp',
          desc: 'Không nhập/đẩy hàng lễ khi còn <32 ngày (18 ngày lead time + 14 ngày cutoff). Khóa sàn giá bán revenue_avg > fulfill_price × 1,6 để chặn 1.892 SKU biên âm.'
        }
      ];

      const renderRuleCard = (r, isDo) => `
        <label class="check-card flex items-start gap-3 p-3.5 rounded-xl bg-[#0b1021] border ${isDo ? 'border-emerald-500/25 hover:border-emerald-400/50' : 'border-rose-500/25 hover:border-rose-400/50'} cursor-pointer transition">
          <input type="checkbox" class="mt-1 w-4 h-4 rounded accent-indigo-500 shrink-0" />
          <div class="min-w-0">
            <div class="flex items-center gap-2 flex-wrap">
              <span class="px-1.5 py-0.5 rounded text-[10px] font-bold ${isDo ? 'bg-emerald-500/20 text-emerald-300' : 'bg-rose-500/20 text-rose-300'}">${esc(r.id)}</span>
              <span class="check-title text-xs sm:text-sm font-bold text-white">${esc(r.title)}</span>
            </div>
            <p class="text-xs text-slate-400 mt-1 leading-relaxed">${esc(r.desc)}</p>
          </div>
        </label>
      `;

      document.getElementById('do-rules-list').innerHTML = doRules.map(r => renderRuleCard(r, true)).join('');
      document.getElementById('dont-rules-list').innerHTML = dontRules.map(r => renderRuleCard(r, false)).join('');
      document.querySelectorAll('#tab6 input[type="checkbox"]').forEach(cb => cb.addEventListener('change', updateChecklistCount));
      updateChecklistCount();
    }

    // ================= TAB NAVIGATION & EVENT WIRING =================
    function switchTab(tabId) {
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.toggle('active', b.dataset.tab === tabId));
      document.querySelectorAll('.tab-panel').forEach(p => p.classList.toggle('hidden', p.id !== tabId));

      if (!renderedTabs.has(tabId)) {
        renderedTabs.add(tabId);
        if (tabId === 'tab1') renderTab1();
        if (tabId === 'tab2') renderTab2();
        if (tabId === 'tab3') renderTab3();
        if (tabId === 'tab4') renderTab4();
        if (tabId === 'tab5') renderTab5();
        if (tabId === 'tab6') renderTab6();
      } else {
        // Trigger resize on visible charts so canvas fits cleanly
        Object.values(charts).forEach(ch => { try { ch.resize(); } catch (e) {} });
      }
    }

    document.querySelectorAll('.tab-btn').forEach(btn => {
      btn.addEventListener('click', () => switchTab(btn.dataset.tab));
    });

    // Tab 1 sort pills & headers
    document.querySelectorAll('#cat-sort-pills button').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('#cat-sort-pills button').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        catSortCol = btn.dataset.sort;
        catSortAsc = false;
        renderCategoryTable();
      });
    });
    document.querySelectorAll('#tab1 th.sortable').forEach(th => {
      th.addEventListener('click', () => {
        const col = th.dataset.col;
        if (catSortCol === col) catSortAsc = !catSortAsc;
        else { catSortCol = col; catSortAsc = false; }
        renderCategoryTable();
      });
    });

    // Tab 2 spotlights & filters
    document.querySelectorAll('#dead-mode-pills button').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('#dead-mode-pills button').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        renderSpotlight('dead-spotlight-list', D.dead_zones[btn.dataset.mode], 'dead');
      });
    });
    document.querySelectorAll('#gold-mode-pills button').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('#gold-mode-pills button').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        renderSpotlight('gold-spotlight-list', D.golden_zones[btn.dataset.mode], 'gold');
      });
    });
    ['combo-search', 'combo-cat-filter', 'combo-dim-filter', 'combo-zone-filter'].forEach(id => {
      document.getElementById(id).addEventListener(id === 'combo-search' ? 'input' : 'change', renderComboTable);
    });
    document.querySelectorAll('#tab2 th.sortable').forEach(th => {
      th.addEventListener('click', () => {
        const col = th.dataset.comboCol;
        if (comboSortCol === col) comboSortAsc = !comboSortAsc;
        else { comboSortCol = col; comboSortAsc = false; }
        renderComboTable();
      });
    });

    // Tab 3 right-table view switch
    document.querySelectorAll('#trap-subview-pills button').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('#trap-subview-pills button').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        renderTrapRightTable(btn.dataset.view);
      });
    });

    // Tab 4 season mode switch
    document.querySelectorAll('#season-mode-pills button').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('#season-mode-pills button').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        renderSeasonThemesChart(btn.dataset.mode);
      });
    });

    // Tab 5 model head switch
    document.querySelectorAll('#model-head-pills button').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('#model-head-pills button').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        renderFeatureCharts(btn.dataset.head);
      });
    });

    // Tab 6 reset checklist
    document.getElementById('reset-checklist-btn').addEventListener('click', () => {
      document.querySelectorAll('#tab6 input[type="checkbox"]').forEach(cb => { cb.checked = false; });
      updateChecklistCount();
    });

    // Initial render
    renderHeaderAndKPIs();
    switchTab('tab1');
  })();
  </script>
</body>
</html>
"""


def build_html() -> Path:
    if not INPUT_JSON.exists():
        raise FileNotFoundError(f"Missing input JSON: {INPUT_JSON}")

    with INPUT_JSON.open("r", encoding="utf-8") as f:
        raw_data = json.load(f)

    clean_data = sanitize_for_json(raw_data)
    embedded_json = json.dumps(clean_data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    embedded_json = embedded_json.replace("</", "<\\/")

    html = HTML_TEMPLATE.replace("__INSIGHTS_JSON__", embedded_json)
    OUTPUT_HTML.write_text(html, encoding="utf-8")
    return OUTPUT_HTML


if __name__ == "__main__":
    out_path = build_html()
    size_kb = out_path.stat().st_size / 1024.0
    print(f"[OK] Built self-contained dashboard: {out_path} ({size_kb:.1f} KB)")
