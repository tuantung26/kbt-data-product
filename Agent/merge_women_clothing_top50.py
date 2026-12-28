"""Tổng hợp phiếu bầu 3 Agent cho nhóm Women Clothing (2.396 SKUs) -> Top 50 + Gallery HTML riêng."""
from __future__ import annotations

import base64
import concurrent.futures
import csv
import io
import json
import sys
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

ROOT = Path(r"C:\dataproduct")
AGENT_DIR = ROOT / "Agent"
RESULT_DIR = ROOT / "result"
VOTES_DIR = RESULT_DIR / "agent_votes_wc"
IMG_OUT_DIR = RESULT_DIR / "women_clothing_top50_images"

if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

from merge_multiagent_top50 import build_gallery_html


def _download_wc_thumb(gid: str, url: str) -> Tuple[str, Optional[str], Optional[str]]:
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


def main() -> None:
    shortlist_doc = json.loads((RESULT_DIR / "women_clothing_shortlist100.json").read_text(encoding="utf-8"))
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

        if consensus >= 82.0 and risk_d >= 0:
            enriched["multiagent_decision"] = "APPROVE_SCALE"
        elif consensus >= 74.0 and risk_d >= -6:
            enriched["multiagent_decision"] = "APPROVE_TEST"
        else:
            enriched["multiagent_decision"] = "TEST_WITH_SIZE_GUARD"

        eligible.append(enriched)

    eligible.sort(key=lambda x: (-x["consensus_score"], -x["a1_viral_score"], -x["a2_risk_delta"]))

    # Diversity-aware selection: cap lingerie_intimate_leak <= 3 and general clusters <= 8
    top50: List[Dict[str, Any]] = []
    cluster_counts: Dict[str, int] = {}
    overflow: List[Dict[str, Any]] = []
    for it in eligible:
        cl = it["a3_style_cluster"]
        if cl == "lingerie_intimate_leak":
            cap = 3
        elif cl in ("off_category_novelty_acc", "workwear_scrubs_niche"):
            cap = 1
        else:
            cap = 8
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

    print("[WC-Merge] Downloading 50 Women Clothing product images...", flush=True)
    img_map: Dict[str, Tuple[Optional[str], Optional[str]]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        for gid, local_p, b64 in ex.map(lambda x: _download_wc_thumb(x["goods_id"], x["main_image"]), top50):
            img_map[gid] = (local_p, b64)

    imgs_ok = 0
    for it in top50:
        lp, b64 = img_map.get(it["goods_id"], (None, None))
        it["local_image_path"] = lp
        it["img_b64"] = b64
        if lp and Path(lp).exists():
            imgs_ok += 1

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
        "n_valentine_peak": sum(1 for x in top50 if x["a3_seasonal_fit"] in ("Valentine Peak", "Winter/NewYear Peak")),
        "avg_rating": round(sum(ratings_valid) / max(1, len(ratings_valid)), 2),
        "avg_ret_pct": round(sum(x["predicted_return_risk_pct"] for x in top50) / len(top50), 1),
        "category_distribution": {k: sum(1 for x in top50 if x["category"] == k) for k in sorted({x["category"] for x in top50})},
        "cluster_distribution": {k: sum(1 for x in top50 if x["a3_style_cluster"] == k) for k in sorted({x["a3_style_cluster"] for x in top50})},
    }

    csv_cols = [
        "rank", "stage12_rank", "rank_shift", "goods_id", "title", "category", "shein_category",
        "price_usd", "original_price_usd", "shein_rating", "shein_reviews",
        "consensus_score", "multiagent_decision", "v2_score", "predicted_return_risk_pct",
        "a1_viral_score", "a1_hook_tag", "a2_risk_delta", "a2_risk_tag",
        "a3_portfolio_delta", "a3_style_cluster", "a3_seasonal_fit",
        "a1_note_vi", "a2_note_vi", "a3_note_vi", "url", "main_image",
    ]
    with (RESULT_DIR / "women_clothing_top50.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols, extrasaction="ignore")
        w.writeheader()
        for it in top50:
            w.writerow(it)

    clean_top50 = [{k: v for k, v in it.items() if k != "img_b64"} for it in top50]
    (RESULT_DIR / "women_clothing_top50.json").write_text(
        json.dumps({"stats": stats, "top50": clean_top50, "vetoed_by_agent2": vetoed_list}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    html = build_gallery_html(top50, stats, vetoed_list, use_relative_img=False)
    html = html.replace("Final Top 50 / 5,149 SKUs", "Women Clothing Top 50 / 2,396 SKUs")
    html = html.replace(
        "Top 50 Sản Phẩm Đề Xuất Qua Hội Đồng 3 Agent (data_infer.csv)",
        "Top 50 Women Clothing Đề Xuất Qua Hội Đồng 3 Agent (Đa Danh Mục)",
    )
    html = html.replace('["Valentine Peak", STATS.n_valentine_peak', '["Peak Mùa (Đông+Val)", STATS.n_valentine_peak')
    (RESULT_DIR / "women_clothing_top50_gallery.html").write_text(html, encoding="utf-8")

    print(f"[WC-Merge] DONE | Top50={len(top50)} | Images={imgs_ok}/50 | Vetoed={len(vetoed_list)}")
    print(f"[WC-Merge] Categories in Top 50: {stats['category_distribution']}")
    print(f"[WC-Merge] Decisions: SCALE={stats['n_approve_scale']} | TEST={stats['n_approve_test']} | SIZE_GUARD={stats['n_size_guard']}")
    print("[WC-Merge] Top 10 Women Clothing:")
    for it in top50[:10]:
        print(
            f"  #{it['rank']:02d} (was #{it['stage12_rank']:02d}) | {it['goods_id']} | Cons={it['consensus_score']} "
            f"| A1={it['a1_viral_score']} A2={it['a2_risk_delta']:+d} A3={it['a3_portfolio_delta']:+d} "
            f"| ${it['price_usd']} | {it['shein_rating']}*({it['shein_reviews']}) | {it['category']} | {it['title'][:45]}"
        )


if __name__ == "__main__":
    main()
