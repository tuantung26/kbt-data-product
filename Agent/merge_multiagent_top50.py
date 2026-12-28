"""Tổng hợp phiếu bầu từ 3 Agent phản biện (Closing Round) -> Chọn Final Top 50 + Xuất Gallery UI.

Đầu vào:
  - result/data_infer_shortlist100.json (Top 100 từ Tầng 1 ML + Tầng 2 Dossier/TrendPulse)
  - result/agent_votes/agent1_merchandising.json (Agent 1: Viral & Merchandising Scout)
  - result/agent_votes/agent2_risk_skeptic.json  (Agent 2: Return Risk & Unit-Economics Skeptic)
  - result/agent_votes/agent3_portfolio_chair.json (Agent 3: Trend, Diversity & Portfolio Chair)

Đầu ra:
  - result/data_infer_top50.csv
  - result/data_infer_top50.json
  - result/top50_images/<goods_id>.jpg (50/50 ảnh thật)
  - result/top50_gallery.html (Standalone HTML nhúng base64, hiển thị đầy đủ phản biện 3 Agent)
"""
from __future__ import annotations

import base64
import concurrent.futures
import csv
import io
import json
import shutil
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

ROOT = Path(r"C:\dataproduct")
RESULT_DIR = ROOT / "result"
VOTES_DIR = RESULT_DIR / "agent_votes"
IMG_OUT_DIR = RESULT_DIR / "top50_images"
ARTIFACT_IMG_DIR = Path(
    r"C:\Users\Admin\.gemini\antigravity\brain\d11e9e72-7b31-461d-b748-65c79610b34a\top50_images"
)


def _download_thumb(gid: str, url: str) -> Tuple[str, Optional[str], Optional[str]]:
    IMG_OUT_DIR.mkdir(parents=True, exist_ok=True)
    dst = IMG_OUT_DIR / f"{gid}.jpg"
    raw_bytes: Optional[bytes] = None
    if dst.exists() and dst.stat().st_size > 500:
        raw_bytes = dst.read_bytes()
    elif url:
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126.0.0.0 Safari/537.36",
                    "Referer": "https://us.shein.com/",
                },
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                raw_bytes = resp.read()
        except Exception:
            raw_bytes = None

    if not raw_bytes or len(raw_bytes) < 500:
        return gid, None, None

    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            rgb = im.convert("RGB")
            if not dst.exists() or dst.stat().st_size < 500:
                rgb.save(dst, format="JPEG", quality=88)
            thumb = rgb.copy()
            thumb.thumbnail((280, 360), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            thumb.save(buf, format="JPEG", quality=72, optimize=True)
            b64 = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
            return gid, str(dst), b64
    except Exception:
        return gid, None, None


def build_gallery_html(
    top50: List[Dict[str, Any]],
    stats: Dict[str, Any],
    vetoed_list: List[Dict[str, Any]],
    use_relative_img: bool = False,
) -> str:
    payload_items = []
    for it in top50:
        row = {k: v for k, v in it.items() if k != "img_b64"}
        if use_relative_img:
            row["img_src"] = f"./top50_images/{it['goods_id']}.jpg"
        else:
            row["img_src"] = it.get("img_b64") or it.get("main_image") or ""
        payload_items.append(row)

    data_json = json.dumps(payload_items, ensure_ascii=False)
    stats_json = json.dumps(stats, ensure_ascii=False)
    veto_json = json.dumps(vetoed_list, ensure_ascii=False)

    return f"""<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>KBT-TrendPulse v3.1 Multi-Agent — Top 50 Visual Gallery</title>
  <script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
  <style>
    .prod-card {{
      transition: transform 160ms ease, border-color 160ms ease, box-shadow 160ms ease;
    }}
    .prod-card:hover {{
      transform: translateY(-2px);
      border-color: var(--primary);
      box-shadow: 0 8px 20px rgba(0, 0, 0, 0.10);
    }}
  </style>
</head>
<body class="bg-[var(--background)] text-[var(--foreground)] antialiased m-0 p-0">
  <div class="max-w-7xl mx-auto px-3 sm:px-6 py-4 sm:py-6 space-y-4 min-w-0">

    <!-- Header & Pipeline Funnel KPIs -->
    <header class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 sm:p-5 space-y-3">
      <div class="flex flex-wrap items-start justify-between gap-3">
        <div class="space-y-1 min-w-0">
          <div class="flex flex-wrap items-center gap-2">
            <span class="px-2.5 py-0.5 rounded-full text-xs font-mono font-semibold bg-[var(--primary)] text-[var(--primary-foreground)]">KBT-TrendPulse v3.2</span>
            <span class="px-2 py-0.5 rounded-full text-xs font-mono border border-[var(--border)] text-[var(--muted-foreground)]">SHEIN Price Unified + 3-Agent Debate</span>
            <span class="px-2 py-0.5 rounded-full text-xs font-mono border border-[var(--success)] text-[var(--success)]">Final Top 50 / 5,149 SKUs</span>
          </div>
          <h1 class="text-lg sm:text-xl font-semibold">Top 50 Sản Phẩm Đề Xuất Qua Hội Đồng 3 Agent (data_infer.csv)</h1>
          <p id="meta-line" class="text-xs sm:text-sm text-[var(--muted-foreground)]"></p>
        </div>
        <div id="kpi-strip" class="grid grid-cols-2 sm:grid-cols-5 gap-2 text-center w-full sm:w-auto"></div>
      </div>

      <!-- 3-Agent Roles Strip -->
      <div class="grid grid-cols-1 md:grid-cols-3 gap-2 pt-2 border-t border-[var(--border)] text-xs">
        <div class="p-2.5 rounded-lg bg-[var(--content)] border border-[var(--border)]">
          <div class="font-semibold text-[var(--foreground)]">Agent 1 · Merchandising & Viral Scout</div>
          <div class="text-[var(--muted-foreground)] mt-0.5">Chấm độ ăn hình video TikTok US, visual hook (thêu hoa, set phối, cài trước) & loại mẫu basic nhạt.</div>
        </div>
        <div class="p-2.5 rounded-lg bg-[var(--content)] border border-[var(--border)]">
          <div class="font-semibold text-[var(--foreground)]">Agent 2 · Return Risk & Margin Skeptic</div>
          <div class="text-[var(--muted-foreground)] mt-0.5">Soi bẫy hoàn nội y, rating/review, biên an toàn & phủ quyết cứng <span id="veto-count-badge" class="font-mono font-semibold text-[var(--error)]"></span> mẫu rủi ro nặng.</div>
        </div>
        <div class="p-2.5 rounded-lg bg-[var(--content)] border border-[var(--border)]">
          <div class="font-semibold text-[var(--foreground)]">Agent 3 · Portfolio & Valentine Chair</div>
          <div class="text-[var(--muted-foreground)] mt-0.5">Đón sóng Valentine US (Jan–Feb 2027), phân 11 cụm thiết kế & chặn lặp kiểu trong giỏ Top 50.</div>
        </div>
      </div>

      <!-- Controls -->
      <div class="flex flex-wrap items-center gap-2 pt-2 border-t border-[var(--border)] text-xs">
        <input id="q" type="text" placeholder="Tìm theo tên, goods_id, cụm thiết kế, nhận xét Agent..."
          class="flex-1 min-w-[200px] px-3 py-1.5 rounded-lg bg-[var(--background)] border border-[var(--border)] text-[var(--foreground)] placeholder:text-[var(--placeholder)] focus:outline-none focus:border-[var(--primary)]" />
        <select id="f-dec" class="px-2.5 py-1.5 rounded-lg bg-[var(--background)] border border-[var(--border)] text-[var(--foreground)]">
          <option value="ALL">Tất cả Quyết định</option>
          <option value="APPROVE_SCALE">APPROVE_SCALE</option>
          <option value="APPROVE_TEST">APPROVE_TEST</option>
          <option value="TEST_WITH_SIZE_GUARD">TEST_WITH_SIZE_GUARD</option>
        </select>
        <select id="f-season" class="px-2.5 py-1.5 rounded-lg bg-[var(--background)] border border-[var(--border)] text-[var(--foreground)]">
          <option value="ALL">Tất cả Sóng mùa</option>
          <option value="Valentine Peak">Valentine Peak</option>
          <option value="Winter/NewYear Peak">Winter/NewYear Peak</option>
          <option value="Spring/Everyday">Spring/Everyday</option>
          <option value="All-Season Niche">All-Season Niche</option>
        </select>
        <select id="f-cluster" class="px-2.5 py-1.5 rounded-lg bg-[var(--background)] border border-[var(--border)] text-[var(--foreground)]">
          <option value="ALL">Tất cả Cụm thiết kế</option>
        </select>
        <select id="f-sort" class="px-2.5 py-1.5 rounded-lg bg-[var(--background)] border border-[var(--border)] text-[var(--foreground)]">
          <option value="rank">Sắp xếp: Multi-Agent Rank (#1→#50)</option>
          <option value="viral">Agent 1 Viral cao nhất</option>
          <option value="safe">Agent 2 An toàn nhất</option>
          <option value="rating">SHEIN Rating cao nhất</option>
          <option value="price_asc">Giá tăng dần</option>
          <option value="price_desc">Giá giảm dần</option>
        </select>
        <button id="btn-veto-modal" class="px-2.5 py-1.5 rounded-lg border border-[var(--error)] text-[var(--error)] hover:bg-[var(--content)] font-medium">
          Xem 16 mẫu bị Agent 2 phủ quyết
        </button>
      </div>
    </header>

    <!-- Status Bar -->
    <div class="flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--muted-foreground)] px-1">
      <div id="count-line"></div>
      <div>Nhấn vào từng thẻ sản phẩm để xem đầy đủ <b>Biên bản phản biện 3 Agent</b> &amp; link SHEIN gốc.</div>
    </div>

    <!-- Product Gallery Grid -->
    <main id="grid" class="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-4 xl:grid-cols-5 gap-3.5"></main>
  </div>

  <!-- Product Detail & 3-Agent Debate Modal -->
  <div id="modal" class="fixed inset-0 z-50 hidden items-center justify-center bg-black/60 p-3 sm:p-6" onclick="if(event.target===this) closeModal()">
    <div class="bg-[var(--card)] border border-[var(--border)] rounded-2xl max-w-4xl w-full max-h-[90vh] overflow-y-auto p-4 sm:p-6 space-y-4">
      <div class="flex items-start justify-between gap-3">
        <div class="space-y-1">
          <div id="m-badges" class="flex flex-wrap items-center gap-1.5"></div>
          <h2 id="m-title" class="text-base sm:text-lg font-semibold leading-snug"></h2>
        </div>
        <button onclick="closeModal()" class="px-2.5 py-1 rounded-lg border border-[var(--border)] text-xs hover:border-[var(--primary)]">Đóng ✕</button>
      </div>
      <div class="grid grid-cols-1 md:grid-cols-12 gap-4">
        <div class="md:col-span-5">
          <img id="m-img" src="" alt="" class="w-full rounded-xl border border-[var(--border)] object-cover aspect-[3/4] bg-[var(--content)]" />
        </div>
        <div class="md:col-span-7 space-y-3 text-xs sm:text-sm">
          <div id="m-metrics" class="grid grid-cols-2 sm:grid-cols-3 gap-2"></div>
          <div class="space-y-2">
            <div class="text-xs font-semibold uppercase tracking-wide text-[var(--muted-foreground)]">Biên bản phản biện Hội đồng 3 Agent</div>
            <div id="m-debate" class="space-y-2"></div>
          </div>
          <div class="p-3 rounded-xl bg-[var(--content)] border border-[var(--border)] space-y-1">
            <div class="text-xs font-semibold text-[var(--muted-foreground)]">Tầng 1–2 · Luật định lượng &amp; Dossier</div>
            <div id="m-quant" class="text-xs leading-relaxed"></div>
          </div>
          <div class="flex flex-wrap items-center gap-2 pt-1">
            <a id="m-link" href="#" target="_blank" rel="noopener noreferrer"
              class="px-3.5 py-2 rounded-lg bg-[var(--primary)] text-[var(--primary-foreground)] text-xs font-medium">
              Mở trang sản phẩm SHEIN US ↗
            </a>
            <span id="m-gid" class="text-xs font-mono text-[var(--muted-foreground)]"></span>
          </div>
        </div>
      </div>
    </div>
  </div>

  <!-- Veto Audit Modal -->
  <div id="veto-modal" class="fixed inset-0 z-50 hidden items-center justify-center bg-black/60 p-3 sm:p-6" onclick="if(event.target===this) closeVetoModal()">
    <div class="bg-[var(--card)] border border-[var(--border)] rounded-2xl max-w-3xl w-full max-h-[85vh] overflow-y-auto p-4 sm:p-6 space-y-3">
      <div class="flex items-center justify-between gap-2 pb-2 border-b border-[var(--border)]">
        <div>
          <h2 class="text-base font-semibold text-[var(--error)]">Danh sách mẫu bị Agent 2 (Risk Skeptic) Phủ Quyết (VETO)</h2>
          <p class="text-xs text-[var(--muted-foreground)]">Các mẫu này đã qua Tầng 1 ML nhưng bị Agent 2 loại khỏi Top 50 do rủi ro hoàn hàng, rating kém hoặc biên lợi nhuận quá mỏng.</p>
        </div>
        <button onclick="closeVetoModal()" class="px-2.5 py-1 rounded-lg border border-[var(--border)] text-xs">Đóng ✕</button>
      </div>
      <div id="veto-list" class="space-y-2 text-xs"></div>
    </div>
  </div>

  <script>
    const DATA = {data_json};
    const STATS = {stats_json};
    const VETOED = {veto_json};

    const $ = id => document.getElementById(id);

    function decBadge(dec) {{
      if (dec === "APPROVE_SCALE") return "bg-[var(--success)]/15 text-[var(--success)] border-[var(--success)]/40";
      if (dec === "APPROVE_TEST") return "bg-[var(--primary)]/15 text-[var(--primary)] border-[var(--primary)]/40";
      return "bg-[var(--warning)]/15 text-[var(--warning)] border-[var(--warning)]/40";
    }}

    function shiftLabel(shift) {{
      if (shift > 0) return `<span class="text-[var(--success)] font-mono">↑${{shift}}</span>`;
      if (shift < 0) return `<span class="text-[var(--error)] font-mono">↓${{Math.abs(shift)}}</span>`;
      return `<span class="text-[var(--muted-foreground)] font-mono">•</span>`;
    }}

    function init() {{
      $("meta-line").textContent =
        `Đầu vào: ${{STATS.total_input.toLocaleString()}} SKUs → Gộp trùng: -${{STATS.clones_collapsed}} → HARD_BLOCK Tầng 2: -${{STATS.hard_blocked_tier1}} → Shortlist 100 → Agent 2 Veto: -${{STATS.agent2_vetoed}} → Final Top 50 (ảnh thật: ${{STATS.images_loaded}}/50 · cập nhật ${{STATS.generated_at}})`;
      $("veto-count-badge").textContent = STATS.agent2_vetoed;
      $("btn-veto-modal").textContent = `Xem ${{STATS.agent2_vetoed}} mẫu bị Agent 2 phủ quyết`;

      const kpis = [
        ["APPROVE_SCALE", STATS.n_approve_scale, "text-[var(--success)]"],
        ["APPROVE_TEST", STATS.n_approve_test, "text-[var(--primary)]"],
        ["Valentine Peak", STATS.n_valentine_peak, "text-[var(--accent)]"],
        ["TB Rating", `${{STATS.avg_rating}}★`, "text-[var(--foreground)]"],
        ["TB Hoàn dự báo", `${{STATS.avg_ret_pct}}%`, "text-[var(--warning)]"],
      ];
      $("kpi-strip").innerHTML = kpis.map(([l, v, c]) =>
        `<div class="px-2.5 py-2 rounded-lg bg-[var(--content)] border border-[var(--border)]">
          <div class="text-xs text-[var(--muted-foreground)] whitespace-nowrap">${{l}}</div>
          <div class="text-sm font-mono font-semibold ${{c}}">${{v}}</div>
        </div>`
      ).join("");

      const clusters = [...new Set(DATA.map(x => x.a3_style_cluster))].sort();
      const sel = $("f-cluster");
      clusters.forEach(c => {{
        const opt = document.createElement("option");
        opt.value = c;
        opt.textContent = `${{c}} (${{DATA.filter(x => x.a3_style_cluster === c).length}})`;
        sel.appendChild(opt);
      }});

      $("veto-list").innerHTML = VETOED.map(v => `
        <div class="p-2.5 rounded-lg bg-[var(--content)] border border-[var(--border)] flex flex-wrap items-start justify-between gap-2">
          <div class="space-y-0.5 flex-1 min-w-[220px]">
            <div class="font-medium text-[var(--foreground)]">#${{v.stage12_rank}} · <span class="font-mono">${{v.goods_id}}</span> — ${{v.title}}</div>
            <div class="text-[var(--muted-foreground)]">${{v.a2_note_vi}}</div>
          </div>
          <div class="flex flex-wrap gap-1.5 font-mono text-xs">
            <span class="px-2 py-0.5 rounded bg-[var(--error)]/15 text-[var(--error)]">${{v.a2_risk_tag}} (${{v.a2_risk_delta}})</span>
            <span class="px-2 py-0.5 rounded border border-[var(--border)]">$${{v.price_usd}}</span>
            <span class="px-2 py-0.5 rounded border border-[var(--border)]">${{v.shein_rating ?? "N/A"}}★ (${{v.shein_reviews ?? 0}})</span>
          </div>
        </div>
      `).join("");

      ["q", "f-dec", "f-season", "f-cluster", "f-sort"].forEach(id => {{
        $(id).addEventListener("input", render);
        $(id).addEventListener("change", render);
      }});
      $("btn-veto-modal").addEventListener("click", () => {{
        $("veto-modal").classList.remove("hidden");
        $("veto-modal").classList.add("flex");
      }});
      render();
    }}

    function render() {{
      const q = $("q").value.trim().toLowerCase();
      const dec = $("f-dec").value;
      const sea = $("f-season").value;
      const cl = $("f-cluster").value;
      const sortBy = $("f-sort").value;

      let rows = DATA.filter(x => {{
        if (dec !== "ALL" && x.multiagent_decision !== dec) return false;
        if (sea !== "ALL" && x.a3_seasonal_fit !== sea) return false;
        if (cl !== "ALL" && x.a3_style_cluster !== cl) return false;
        if (q) {{
          const hay = `${{x.goods_id}} ${{x.title}} ${{x.a1_hook_tag}} ${{x.a2_risk_tag}} ${{x.a3_style_cluster}} ${{x.a1_note_vi}} ${{x.a2_note_vi}} ${{x.a3_note_vi}}`.toLowerCase();
          if (!hay.includes(q)) return false;
        }}
        return true;
      }});

      if (sortBy === "rank") rows.sort((a, b) => a.rank - b.rank);
      else if (sortBy === "viral") rows.sort((a, b) => b.a1_viral_score - a.a1_viral_score);
      else if (sortBy === "safe") rows.sort((a, b) => b.a2_risk_delta - a.a2_risk_delta);
      else if (sortBy === "rating") rows.sort((a, b) => (b.shein_rating || 0) - (a.shein_rating || 0));
      else if (sortBy === "price_asc") rows.sort((a, b) => a.price_usd - b.price_usd);
      else if (sortBy === "price_desc") rows.sort((a, b) => b.price_usd - a.price_usd);

      $("count-line").textContent = `Đang hiển thị ${{rows.length}} / ${{DATA.length}} sản phẩm Top 50`;

      $("grid").innerHTML = rows.map(x => `
        <article onclick="openModal('${{x.goods_id}}')" class="prod-card cursor-pointer bg-[var(--card)] border border-[var(--border)] rounded-xl overflow-hidden flex flex-col">
          <div class="relative aspect-[3/4] bg-[var(--content)] overflow-hidden">
            <img src="${{x.img_src}}" alt="${{x.title.replace(/"/g, '&quot;')}}" loading="lazy"
              onerror="if(this.dataset.fb!=='1'){{this.dataset.fb='1';this.src='${{x.main_image}}';}}"
              class="w-full h-full object-cover" />
            <div class="absolute top-2 left-2 flex items-center gap-1">
              <span class="px-2 py-0.5 rounded-md text-xs font-mono font-bold bg-[var(--background)]/90 text-[var(--foreground)] border border-[var(--border)]">#${{x.rank}}</span>
              <span class="px-1.5 py-0.5 rounded-md text-xs bg-[var(--background)]/90 border border-[var(--border)]" title="Thay đổi thứ hạng sau Multi-Agent (so với Tầng 1-2 #${{x.stage12_rank}})">${{shiftLabel(x.rank_shift)}}</span>
            </div>
            <div class="absolute top-2 right-2">
              <span class="px-2 py-0.5 rounded-md text-xs font-mono font-bold bg-[var(--primary)] text-[var(--primary-foreground)]">${{x.consensus_score}}</span>
            </div>
            <div class="absolute bottom-2 left-2 right-2 flex items-center justify-between gap-1">
              <span class="px-2 py-0.5 rounded-md text-xs font-mono bg-[var(--background)]/90 text-[var(--foreground)] border border-[var(--border)]">$${{x.price_usd.toFixed(2)}}</span>
              <span class="px-2 py-0.5 rounded-md text-xs font-mono bg-[var(--background)]/90 text-[var(--foreground)] border border-[var(--border)]">${{x.shein_rating ? x.shein_rating.toFixed(2)+'★' : 'N/A'}} (${{x.shein_reviews ?? 0}})</span>
            </div>
          </div>

          <div class="p-3 flex-1 flex flex-col justify-between gap-2">
            <div class="space-y-1.5">
              <div class="flex flex-wrap items-center gap-1">
                <span class="px-1.5 py-0.5 rounded text-xs font-mono border ${{decBadge(x.multiagent_decision)}}">${{x.multiagent_decision}}</span>
                ${{x.a3_seasonal_fit === "Valentine Peak" ? '<span class="px-1.5 py-0.5 rounded text-xs border border-[var(--accent)] text-[var(--accent)]">Valentine</span>' : ''}}
              </div>
              <h3 class="text-xs font-medium leading-snug line-clamp-2 text-[var(--foreground)]">${{x.title}}</h3>
            </div>

            <div class="space-y-1 pt-2 border-t border-[var(--border)] text-xs">
              <div class="grid grid-cols-3 gap-1 text-center font-mono">
                <div class="py-1 rounded bg-[var(--content)]" title="Agent 1 Viral">A1 <b>${{x.a1_viral_score}}</b></div>
                <div class="py-1 rounded bg-[var(--content)]" title="Agent 2 Risk Delta">A2 <b>${{x.a2_risk_delta >= 0 ? '+'+x.a2_risk_delta : x.a2_risk_delta}}</b></div>
                <div class="py-1 rounded bg-[var(--content)]" title="Agent 3 Portfolio Delta">A3 <b>${{x.a3_portfolio_delta >= 0 ? '+'+x.a3_portfolio_delta : x.a3_portfolio_delta}}</b></div>
              </div>
              <div class="flex items-center justify-between text-[var(--muted-foreground)] truncate">
                <span class="truncate">${{x.a1_hook_tag}}</span>
                <span class="font-mono shrink-0 ml-1">Hoàn ${{x.predicted_return_risk_pct}}%</span>
              </div>
            </div>
          </div>
        </article>
      `).join("");
    }}

    function openModal(gid) {{
      const x = DATA.find(r => r.goods_id === gid);
      if (!x) return;
      $("m-title").textContent = x.title;
      $("m-img").src = x.img_src;
      $("m-link").href = x.url;
      $("m-gid").textContent = `goods_id: ${{x.goods_id}} · Tầng 1–2: #${{x.stage12_rank}} → Multi-Agent: #${{x.rank}}`;

      $("m-badges").innerHTML = `
        <span class="px-2 py-0.5 rounded text-xs font-mono font-semibold bg-[var(--primary)] text-[var(--primary-foreground)]">#${{x.rank}} · Consensus ${{x.consensus_score}}</span>
        <span class="px-2 py-0.5 rounded text-xs font-mono border ${{decBadge(x.multiagent_decision)}}">${{x.multiagent_decision}}</span>
        <span class="px-2 py-0.5 rounded text-xs border border-[var(--border)]">${{x.a3_style_cluster}}</span>
        <span class="px-2 py-0.5 rounded text-xs border border-[var(--accent)] text-[var(--accent)]">${{x.a3_seasonal_fit}}</span>
      `;

      const metrics = [
        ["Giá SHEIN US", `$${{x.price_usd.toFixed(2)}}`],
        ["SHEIN Rating", `${{x.shein_rating ?? 'N/A'}}★ (${{x.shein_reviews ?? 0}} rev)`],
        ["Hoàn dự báo", `${{x.predicted_return_risk_pct}}%`],
        ["Giá nhập an toàn", x.max_safe_cost_usd != null ? `$${{x.max_safe_cost_usd}}` : "N/A"],
        ["Điểm ML V2", `${{x.v2_score}}`],
        ["Danh mục SHEIN", x.shein_category || x.category],
      ];
      $("m-metrics").innerHTML = metrics.map(([k, v]) => `
        <div class="p-2 rounded-lg bg-[var(--content)] border border-[var(--border)]">
          <div class="text-xs text-[var(--muted-foreground)]">${{k}}</div>
          <div class="text-xs font-mono font-semibold mt-0.5">${{v}}</div>
        </div>
      `).join("");

      const agents = [
        ["Agent 1 · Merchandising & Viral", `Viral ${{x.a1_viral_score}}/100 · ${{x.a1_hook_tag}}`, x.a1_note_vi],
        ["Agent 2 · Return Risk Skeptic", `Delta ${{x.a2_risk_delta >= 0 ? '+'+x.a2_risk_delta : x.a2_risk_delta}} · ${{x.a2_risk_tag}}`, x.a2_note_vi],
        ["Agent 3 · Portfolio & Valentine", `Delta ${{x.a3_portfolio_delta >= 0 ? '+'+x.a3_portfolio_delta : x.a3_portfolio_delta}} · ${{x.a3_seasonal_fit}}`, x.a3_note_vi],
      ];
      $("m-debate").innerHTML = agents.map(([name, tag, note]) => `
        <div class="p-2.5 rounded-lg bg-[var(--content)] border border-[var(--border)] space-y-1">
          <div class="flex flex-wrap items-center justify-between gap-1 text-xs">
            <span class="font-semibold">${{name}}</span>
            <span class="font-mono text-[var(--primary)]">${{tag}}</span>
          </div>
          <div class="text-xs text-[var(--muted-foreground)] leading-relaxed">${{note}}</div>
        </div>
      `).join("");

      $("m-quant").textContent = x.reasoning_vi || "Không có ghi chú thêm.";
      $("modal").classList.remove("hidden");
      $("modal").classList.add("flex");
    }}

    function closeModal() {{
      $("modal").classList.add("hidden");
      $("modal").classList.remove("flex");
    }}
    function closeVetoModal() {{
      $("veto-modal").classList.add("hidden");
      $("veto-modal").classList.remove("flex");
    }}
    document.addEventListener("keydown", e => {{
      if (e.key === "Escape") {{ closeModal(); closeVetoModal(); }}
    }});

    init();
  </script>
</body>
</html>
"""


def main() -> None:
    shortlist_doc = json.loads((RESULT_DIR / "data_infer_shortlist100.json").read_text(encoding="utf-8"))
    a1 = json.loads((VOTES_DIR / "agent1_merchandising.json").read_text(encoding="utf-8"))["votes"]
    a2 = json.loads((VOTES_DIR / "agent2_risk_skeptic.json").read_text(encoding="utf-8"))["votes"]
    a3 = json.loads((VOTES_DIR / "agent3_portfolio_chair.json").read_text(encoding="utf-8"))["votes"]

    cands = shortlist_doc["candidates"]
    rks = [float(c["rank_key"]) for c in cands]
    rk_min, rk_max = min(rks), max(rks)

    eligible: List[Dict[str, Any]] = []
    vetoed_list: List[Dict[str, Any]] = []

    for c in cands:
        gid = str(c["goods_id"])
        v1 = a1[gid]
        v2 = a2[gid]
        v3 = a3[gid]

        quant_norm = 55.0 + 40.0 * ((float(c["rank_key"]) - rk_min) / max(1e-9, rk_max - rk_min))
        viral_s = float(v1["viral_score"])
        risk_d = float(v2["risk_delta"])
        safety_s = max(12.5, min(100.0, 75.0 + 2.5 * risk_d))
        port_d = float(v3["portfolio_delta"])
        port_s = max(40.0, min(100.0, 65.0 + 2.33 * port_d))

        consensus = round(0.40 * quant_norm + 0.30 * viral_s + 0.15 * safety_s + 0.15 * port_s, 2)

        enriched = dict(c)
        enriched.update({
            "quant_norm": round(quant_norm, 2),
            "consensus_score": consensus,
            "a1_viral_score": int(round(viral_s)),
            "a1_hook_tag": v1["hook_tag"],
            "a1_note_vi": v1["note_vi"],
            "a2_risk_delta": int(round(risk_d)),
            "a2_veto": bool(v2["veto"]),
            "a2_risk_tag": v2["risk_tag"],
            "a2_note_vi": v2["note_vi"],
            "a3_portfolio_delta": int(round(port_d)),
            "a3_style_cluster": v3["style_cluster"],
            "a3_seasonal_fit": v3["seasonal_fit"],
            "a3_note_vi": v3["note_vi"],
        })

        if enriched["a2_veto"]:
            vetoed_list.append(enriched)
            continue

        if consensus >= 83.0 and risk_d >= 0:
            enriched["multiagent_decision"] = "APPROVE_SCALE"
        elif consensus >= 75.0 and risk_d >= -6:
            enriched["multiagent_decision"] = "APPROVE_TEST"
        else:
            enriched["multiagent_decision"] = "TEST_WITH_SIZE_GUARD"

        eligible.append(enriched)

    eligible.sort(key=lambda x: (-x["consensus_score"], -x["a1_viral_score"], -x["a2_risk_delta"]))

    # Diversity-aware selection: max 10 items per style_cluster in pass 1
    top50: List[Dict[str, Any]] = []
    cluster_counts: Dict[str, int] = {}
    overflow: List[Dict[str, Any]] = []
    for it in eligible:
        cl = it["a3_style_cluster"]
        cap = 7 if cl == "basic_underwire_wireless" else 11
        if cluster_counts.get(cl, 0) < cap and len(top50) < 50:
            top50.append(it)
            cluster_counts[cl] = cluster_counts.get(cl, 0) + 1
        else:
            overflow.append(it)
    while len(top50) < 50 and overflow:
        top50.append(overflow.pop(0))

    for rank_i, it in enumerate(top50, start=1):
        it["rank"] = rank_i
        it["rank_shift"] = int(it["stage12_rank"]) - rank_i

    # Download any newly-promoted images in parallel
    print(f"[MultiAgent-Merge] Downloading/verifying 50 images...", flush=True)
    img_map: Dict[str, Tuple[Optional[str], Optional[str]]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        for gid, local_p, b64 in ex.map(lambda x: _download_thumb(x["goods_id"], x["main_image"]), top50):
            img_map[gid] = (local_p, b64)

    ARTIFACT_IMG_DIR.mkdir(parents=True, exist_ok=True)
    imgs_ok = 0
    for it in top50:
        lp, b64 = img_map.get(it["goods_id"], (None, None))
        it["local_image_path"] = lp
        it["img_b64"] = b64
        if lp and Path(lp).exists():
            imgs_ok += 1
            shutil.copy2(lp, ARTIFACT_IMG_DIR / f"{it['goods_id']}.jpg")

    ratings_valid = [x["shein_rating"] for x in top50 if x.get("shein_rating") is not None]
    stats = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "as_of": shortlist_doc["as_of"],
        "total_input": shortlist_doc["total_input"],
        "clones_collapsed": shortlist_doc["clones_collapsed"],
        "hard_blocked_tier1": shortlist_doc["hard_blocked_tier1"],
        "shortlist_for_agents": len(cands),
        "agent2_vetoed": len(vetoed_list),
        "top_k": len(top50),
        "images_loaded": imgs_ok,
        "n_approve_scale": sum(1 for x in top50 if x["multiagent_decision"] == "APPROVE_SCALE"),
        "n_approve_test": sum(1 for x in top50 if x["multiagent_decision"] == "APPROVE_TEST"),
        "n_size_guard": sum(1 for x in top50 if x["multiagent_decision"] == "TEST_WITH_SIZE_GUARD"),
        "n_valentine_peak": sum(1 for x in top50 if x["a3_seasonal_fit"] == "Valentine Peak"),
        "avg_rating": round(sum(ratings_valid) / max(1, len(ratings_valid)), 2),
        "avg_ret_pct": round(sum(x["predicted_return_risk_pct"] for x in top50) / len(top50), 1),
        "cluster_distribution": {k: sum(1 for x in top50 if x["a3_style_cluster"] == k) for k in sorted({x["a3_style_cluster"] for x in top50})},
    }

    # Save CSV
    csv_cols = [
        "rank", "stage12_rank", "rank_shift", "goods_id", "title", "shein_category",
        "price_usd", "original_price_usd", "shein_rating", "shein_reviews",
        "consensus_score", "multiagent_decision", "v2_score", "predicted_return_risk_pct",
        "max_safe_cost_usd", "a1_viral_score", "a1_hook_tag", "a2_risk_delta", "a2_risk_tag",
        "a3_portfolio_delta", "a3_style_cluster", "a3_seasonal_fit",
        "a1_note_vi", "a2_note_vi", "a3_note_vi", "url", "main_image",
    ]
    with (RESULT_DIR / "data_infer_top50.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols, extrasaction="ignore")
        w.writeheader()
        for it in top50:
            w.writerow(it)

    # Save JSON
    clean_top50 = [{k: v for k, v in it.items() if k != "img_b64"} for it in top50]
    (RESULT_DIR / "data_infer_top50.json").write_text(
        json.dumps({"stats": stats, "top50": clean_top50, "vetoed_by_agent2": vetoed_list}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Save standalone base64 HTML (works anywhere offline/Chrome)
    html_standalone = build_gallery_html(top50, stats, vetoed_list, use_relative_img=False)
    (RESULT_DIR / "top50_gallery.html").write_text(html_standalone, encoding="utf-8")

    # Save lightweight relative-image HTML for Antigravity Artifact publishing
    html_artifact_src = build_gallery_html(top50, stats, vetoed_list, use_relative_img=True)
    (RESULT_DIR / "top50_gallery_artifact_src.html").write_text(html_artifact_src, encoding="utf-8")

    print(f"[MultiAgent-Merge] DONE | Top50={len(top50)} | Images={imgs_ok}/50 | Vetoed={len(vetoed_list)} | ArtifactHTML={len(html_artifact_src)} bytes")
    print(f"[MultiAgent-Merge] Decisions: SCALE={stats['n_approve_scale']} | TEST={stats['n_approve_test']} | SIZE_GUARD={stats['n_size_guard']} | Valentine={stats['n_valentine_peak']}")
    print("[MultiAgent-Merge] Top 8 after 3-Agent Debate:")
    for it in top50[:8]:
        print(
            f"  #{it['rank']:02d} (was #{it['stage12_rank']:02d}) | {it['goods_id']} | Cons={it['consensus_score']} "
            f"| A1={it['a1_viral_score']}({it['a1_hook_tag']}) A2={it['a2_risk_delta']:+d} A3={it['a3_portfolio_delta']:+d} "
            f"| ${it['price_usd']} | {it['shein_rating']}*({it['shein_reviews']}) | {it['multiagent_decision']}"
        )


if __name__ == "__main__":
    main()
