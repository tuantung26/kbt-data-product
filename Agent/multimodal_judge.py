"""Multimodal Agent V3: Step-0 Visual Feature Extractor + Step-3 Dialectical Closing Judge.

Two-Pass Multimodal Sandwich Architecture:
  - Pass 0 (`extract_visual_features_vlm`): When a product image is available, VLM inspects
    `Image + Title` against KBT's exact Closed Schema (13 categories, 20 colors, 50 trained
    MULTI flags) to fill missing design attributes (`Chất liệu`, `Dáng/chi tiết`, `Độ dài`,
    `Tay/cổ áo`, `Phong cách`, `Dịp sử dụng`) and synthesize `visual_search_keywords` BEFORE
    Stage 1 Veto, Stage 2 CatBoost/RuleFit, and KNN Twins run.
  - Pass 3 (`judge_single_live_dossier` / `judge_shortlist`): Evaluates the enriched 360°
    Dossier (including Return Post-Mortem RAG from `Sổ đối chiếu`, 5-point Price-Sensitivity
    Sweep, Category/Color Benchmarks, OOD Novelty Flag, Break-even Unit Economics, and
    Episodic Category Lessons) using a Dialectical Bull-vs-Bear rubric.
"""
from __future__ import annotations
import hashlib
import json
import os
import re
import ssl
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(r"C:\dataproduct")

STEP0_EXTRACTION_RUBRIC_VI = """Bạn là Multimodal Fashion Feature Extractor (Bước 0) cho hệ thống ML của KBT (thời trang nữ SHEIN US bán trên TikTok Shop US).
Nhiệm vụ: Quan sát KỸ ẢNH SẢN PHẨM kết hợp với TÊN SẢN PHẨM để điền chính xác các thuộc tính thiết kế bị thiếu trong tên theo ĐÚNG TỪ ĐIỂN CỐ ĐỊNH dưới đây (tuyệt đối không tự chế nhãn ngoài danh sách).

TỪ ĐIỂN CỐ ĐỊNH:
- `detected_category` (chọn đúng 1): ["Váy liền", "Áo", "Bộ đồ (set)", "Nội y / đồ ngủ", "Jumpsuit / romper", "Bodysuit", "Chân váy", "Quần", "Hóa trang", "Đồ bơi", "Định hình (shapewear)", "Phụ kiện", "Trang trí / quà", "Khác"]
- `primary_color` (chọn đúng 1 màu chủ đạo nhìn thấy trên ảnh): ["black", "white", "red", "green", "pink", "brown", "blue", "grey", "burgundy", "purple", "yellow", "beige", "apricot", "navy", "khaki", "silver", "gold", "orange", "champagne"]
- `salient_attributes` (CHỈ CHỌN TỐI ĐA 3 ĐẾN 5 THUỘC TÍNH NỔI BẬT & RÕ RÀNG NHẤT TRÊN ẢNH từ danh sách 50 cờ sau — KHÔNG tick tràn lan để giữ đúng phân phối dữ liệu train ML; KHÔNG đoán mặt lưng nếu ảnh chỉ chụp mặt trước):
  * Chất liệu: "Chất liệu::Satin", "Chất liệu::Ren (lace)", "Chất liệu::Kim sa / sequin", "Chất liệu::Nhung", "Chất liệu::Lưới / xuyên thấu", "Chất liệu::Da / PU", "Chất liệu::Len / dệt kim", "Chất liệu::Lông / plush", "Chất liệu::Voan / chiffon", "Chất liệu::Denim"
  * Dáng / chi tiết: "Dáng / chi tiết::Ôm (bodycon / fitted)", "Dáng / chi tiết::Chữ A / xòe", "Dáng / chi tiết::Đuôi cá", "Dáng / chi tiết::Xẻ tà", "Dáng / chi tiết::Hở lưng", "Dáng / chi tiết::Nhún / ruched", "Dáng / chi tiết::Khoét / cut-out", "Dáng / chi tiết::Dây đan / lace-up", "Dáng / chi tiết::Khóa kéo", "Dáng / chi tiết::Thắt eo / belt"
  * Độ dài: "Độ dài::Mini / ngắn", "Độ dài::Midi", "Độ dài::Maxi / dài"
  * Tay / cổ áo: "Tay / cổ áo::Tay dài", "Tay / cổ áo::Tay lửng / ngắn", "Tay / cổ áo::Không tay", "Tay / cổ áo::Quây / cúp ngực", "Tay / cổ áo::Yếm (halter)", "Tay / cổ áo::Hai dây", "Tay / cổ áo::Trễ vai", "Tay / cổ áo::Cổ V", "Tay / cổ áo::Cổ cao", "Tay / cổ áo::Cổ vuông"
  * Phong cách: "Phong cách::Sexy", "Phong cách::Thanh lịch", "Phong cách::Gothic / dark", "Phong cách::Y2K", "Phong cách::Boho", "Phong cách::Vintage", "Phong cách::Tối giản", "Phong cách::Thời trang đường phố", "Phong cách::Cổ tích / nữ tính"
  * Dịp sử dụng: "Dịp sử dụng::Tiệc / đi chơi đêm", "Dịp sử dụng::Trang trọng / cưới", "Dịp sử dụng::Biển / mùa hè", "Dịp sử dụng::Hằng ngày", "Dịp sử dụng::Hẹn hò", "Dịp sử dụng::Hóa trang / role play", "Dịp sử dụng::Halloween", "Dịp sử dụng::Giáng sinh / lễ"

Trả về ĐÚNG 1 ĐỐI TƯỢNG JSON HỢP LỆ:
{
  "detected_category": "Váy liền",
  "primary_color": "black",
  "salient_attributes": ["Chất liệu::Len / dệt kim", "Dáng / chi tiết::Ôm (bodycon / fitted)", "Độ dài::Mini / ngắn", "Tay / cổ áo::Không tay"],
  "plus_size": false,
  "piece_count": 1,
  "visual_search_keywords": "6-10 từ khóa tiếng Anh chuẩn SHEIN mô tả đúng phom dáng, cổ, tay, chất vải nhìn thấy trên ảnh (vd: black sleeveless square neck fitted knit mini dress)",
  "visual_perception_note": "1 câu tiếng Việt mô tả ngắn những chi tiết quan trọng nhìn thấy trên ảnh mà tiêu đề chưa nói rõ"
}"""


SYSTEM_RUBRIC_VI = """Bạn là Multimodal Merchandising Agent V3 vòng chốt cuối của KBT (tuyển chọn thời trang nữ SHEIN US bán trên TikTok Shop US).
NGUYÊN TẮC CỨNG (BẮT BUỘC TUÂN THỦ):
1. KHÔNG BỊA SỐ: Không tự bịa số đơn dự kiến, giá vốn hay lợi nhuận USD ngoài các con số đã có trong hồ sơ (`quantitative_signals`, `price_sensitivity_sweep`, `unit_economics`, `category_and_color_benchmark`).
2. KIỂM ĐỊNH ẢNH CHỐNG BỊA ĐẶT:
   - Nếu `has_image = false`: `visual_verdict` BẮT BUỘC là `"unavailable_no_image"`.
   - Nếu `has_image = true`: đánh giá trực tiếp chất vải, độ dày/xuyên thấu, độ bắt sáng/ăn video TikTok, bố cục ảnh và nguy cơ hàng nhận về khác kỳ vọng ảnh mẫu (`expectation gap`).
3. PHẢN BIỆN 2 MẶT (`bull_case_vi` vs `bear_case_vi`) TRƯỚC KHI CHỐT:
   - `bull_case_vi`: nêu 2 luận điểm ủng hộ mạnh nhất kèm số liệu cụ thể từ hồ sơ.
   - `bear_case_vi`: bắt buộc đóng vai người phản biện chỉ ra 2 rủi ro lớn nhất (đặc biệt đối chiếu `neighborhood_return_post_mortem` — các lý do khách Mỹ từng trả hàng ở 15 mẫu tương tự, `negative_rules_matched`, `stage1_veto`, `novelty_assessment` và `episodic_category_lessons`).
4. TỐI ƯU KHUNG GIÁ (`price_sensitivity_sweep` & `unit_economics`):
   - Đối chiếu các mốc giá trong `price_sensitivity_sweep`: nếu mức giá hiện tại dính Veto hoặc điểm thấp hơn hẳn mốc `optimal_price_point`, phải chỉ rõ mức giá tối ưu nên đặt trong `optimal_price_note_vi`, kèm trần giá nhập an toàn từ `unit_economics`.
5. PHÂN TÍCH TREND THỜI ĐIỂM & PAIN POINTS KHÁCH MỸ (`external_trend_pulse`):
   - Đối chiếu `external_trend_pulse` (Google Trends 52 tuần tại Mỹ: `gt_yoy_ratio`, `gt_multiscale_burst` kiểu Snapchat, `relative_burst_vs_category` kiểu MuQAR `[A+X]`, `trend_lifecycle`), `hot_micro_trends_now`, và **Pain Points thật của khách Mỹ** (`us_customer_pain_points`).
   - Nếu sản phẩm thuộc `FADING_STALE` hoặc `OFF_SEASON` hoặc ảnh sản phẩm để lộ đúng pain-point khách Mỹ hay phàn nàn (vd: xuyên thấu/thiếu lót, dễ tuột dây, form chật eo), bắt buộc đưa vào `bear_case_vi`.
6. XUẤT BỘ KEYWORD HÀNH ĐỘNG 3 CHIỀU (`keyword_strategy`):
   - `tiktok_us_seo_keywords`: 5–6 cụm từ khóa tiếng Anh tự nhiên chuẩn SEO TikTok Shop US khớp sản phẩm & đúng cửa sổ mặc hàng (`target_wear_window`).
   - `pain_point_video_hooks`: 2–3 câu hook video/bullet ngắn (tiếng Anh kèm chú thích tiếng Việt) giải quyết thẳng pain-point khách Mỹ từ `us_customer_pain_points` và `neighborhood_return_post_mortem`.
   - `pivot_sourcing_keywords`: nếu quyết định là `SKIP_RISK` hoặc `HOLD_OFF_SEASON`, đề xuất 3 từ khóa sản phẩm thay thế đang có đà tăng mạnh (`top_category_pivot_keywords` / `hot_micro_trends_now`) trong cùng danh mục để team sourcing xoay trục; nếu sản phẩm nên bán, có thể gợi ý 1–2 biến thể mở rộng hoặc để mảng rỗng `[]`.
   - `research_queries`: nếu `novelty_assessment.level == "NOVEL_NICHE_LOW_PRECEDENT"`, gợi ý 2 truy vấn Google Trends / TikTok để team kiểm chứng thêm; ngược lại để `[]`.
7. QUY TẮC QUYẾT ĐỊNH:
   - Nếu `stage1_veto.vetoed = true` ở mọi mức giá khả thi hoặc rủi ro chất liệu/luật âm áp đảo: chọn `SKIP_RISK`.
   - Nếu mẫu lễ hội trễ hạn ship US (~10 ngày) hoặc trái mùa cứng: chọn `HOLD_OFF_SEASON`.
   - Nếu sức bán/điểm V2 tốt nhưng rủi ro hoàn đến từ lệch size/form ôm (`is_tight_or_cup_fit = true` hoặc `neighborhood_return_post_mortem` báo lỗi Size nhỏ/Size to cao): chọn `TEST_WITH_SIZE_GUARD` kèm hướng dẫn bảng size inch US sát đúng lỗi của mẫu đàn anh.
   - Chỉ điều chỉnh `agent_delta` trong khoảng [-18.0, +10.0].

Trả về ĐÚNG 1 ĐỐI TƯỢNG JSON HỢP LỆ (không kèm markdown thừa):
{
  "bull_case_vi": ["luận điểm thuận 1 có số liệu", "luận điểm thuận 2 có số liệu"],
  "bear_case_vi": ["rủi ro phản biện 1 (nêu rõ bệnh án hoàn mẫu tương tự / luật âm / Veto / TrendPulse)", "rủi ro phản biện 2"],
  "optimal_price_note_vi": "khuyến nghị mức giá bán tối ưu từ bảng quét giá & trần giá nhập an toàn",
  "decision": "PRIORITY_TEST | TEST_WITH_SIZE_GUARD | TEST_SMALL | HOLD_OFF_SEASON | SKIP_RISK",
  "agent_delta": 0.0,
  "confidence": "high | medium | low",
  "visual_verdict": "strong_tiktok_fit | acceptable | high_expectation_gap | unavailable_no_image",
  "visual_notes": "nhận xét chi tiết về ảnh thật (chất vải, phom, nguy cơ khác ảnh) hoặc ghi rõ chưa có ảnh",
  "size_guard_note": "hướng dẫn bảng size US (inch) / mô tả listing khắc phục đúng lỗi hoàn của các mẫu tương tự, hoặc null",
  "keyword_strategy": {
    "tiktok_us_seo_keywords": ["keyword 1", "keyword 2", "keyword 3", "keyword 4", "keyword 5"],
    "pain_point_video_hooks": ["hook 1 giải quyết pain-point khách Mỹ", "hook 2"],
    "pivot_sourcing_keywords": ["từ khóa xoay trục 1 nếu SKIP/HOLD"],
    "research_queries": []
  },
  "recommended_action_vi": "1 câu hành động thực thi cụ thể cho team vận hành",
  "reasoning_vi": "3-4 câu tổng hợp sắc bén kết nối điểm V2, xác suất hiệu chuẩn, bệnh án hoàn KNN, độ nhạy giá, tín hiệu TrendPulse 52w và thị giác để đi tới quyết định cuối"
}"""

_KNOWN_FPT_MODEL_ALIASES: dict[str, str] = {
    "deepseek-v4.1-flash": "DeepSeek-V4.1-Flash",
    "alibaba:deepseek-v4.1-flash": "Alibaba:DeepSeek-V4.1-Flash",
    "deepseek-v4-pro-0813": "Alibaba:Deepseek-V4-Pro-0813",
    "alibaba:deepseek-v4-pro-0813": "Alibaba:Deepseek-V4-Pro-0813",
    "gemini-3.5-flash": "Google:Gemini-3.5-Flash",
    "google:gemini-3.5-flash": "Google:Gemini-3.5-Flash",
    "qwen3.8-omni-flash": "Alibaba:Qwen3.8-Omni-Flash",
    "alibaba:qwen3.8-omni-flash": "Alibaba:Qwen3.8-Omni-Flash",
    "qwen3.8-max": "Alibaba:Qwen3.8-Max",
    "kimi-k3": "Alibaba:Kimi-K3",
    "glm-5.3-flash": "Z.ai:GLM-5.3-Flash",
    "gpt-4.1-nano": "Azure:gpt-4.1-nano",
    "gpt-5.6-luna": "Azure:gpt-5.6-luna",
}
_DEFAULT_FPT_MULTIMODAL_MODELS: list[dict[str, str]] = [
    {"id": "DeepSeek-V4.1-Flash", "modality": "image+text->text"},
    {"id": "Alibaba:DeepSeek-V4.1-Flash", "modality": "image+text->text"},
    {"id": "Google:Gemini-3.5-Flash", "modality": "image+text->text"},
    {"id": "Alibaba:Qwen3.8-Omni-Flash", "modality": "image+text->text"},
    {"id": "Azure:gpt-5.6-luna", "modality": "image+text->text"},
]
_MODEL_CATALOG_CACHE: dict[str, list[dict[str, Any]]] = {}


def load_dotenv_vars(env_path: Path | None = None) -> dict[str, str]:
    p = env_path or (ROOT / ".env")
    out: dict[str, str] = {}
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
    for k in ("FPT_BASE_URL", "FPT_API_KEY", "FPT_MODEL", "OPENAI_BASE_URL", "OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "KBT_VLM_MODEL"):
        if os.environ.get(k):
            out[k] = os.environ[k]
    return out


def get_ssl_context() -> ssl.SSLContext:
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        ctx = ssl.create_default_context()
        ctx.verify_flags |= getattr(ssl, "VERIFY_X509_TRUSTED_FIRST", 0)
        return ctx


def normalize_chat_endpoint(base_url: str) -> str:
    u = (base_url or "https://api.openai.com/v1").strip().rstrip("/")
    if u.endswith("/chat/completions"):
        return u
    return u + "/chat/completions"


def derive_models_endpoint(chat_endpoint: str) -> str:
    if chat_endpoint.endswith("/chat/completions"):
        return chat_endpoint[: -len("/chat/completions")] + "/models"
    return chat_endpoint.rstrip("/") + "/models"


def fetch_available_models(chat_endpoint: str, api_key: str) -> list[dict[str, Any]]:
    if chat_endpoint in _MODEL_CATALOG_CACHE:
        return _MODEL_CATALOG_CACHE[chat_endpoint]
    models_url = derive_models_endpoint(chat_endpoint)
    req = urllib.request.Request(
        models_url,
        headers={"Authorization": f"Bearer {api_key}", "User-Agent": "Mozilla/5.0"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, context=get_ssl_context(), timeout=18) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        items = []
        for m in payload.get("data", []):
            mid = str(m.get("id") or "")
            mod = str(m.get("architecture", {}).get("modality") or "")
            if mid and "embedding" not in mid.lower() and "reranker" not in mid.lower() and "tts" not in mid.lower():
                items.append({"id": mid, "modality": mod or "text->text"})
        if items:
            _MODEL_CATALOG_CACHE[chat_endpoint] = items
            return items
    except Exception:
        pass
    if "fpt.ai" in chat_endpoint:
        return list(_DEFAULT_FPT_MULTIMODAL_MODELS)
    return []


def resolve_model_id(requested_model: str, chat_endpoint: str, api_key: str) -> tuple[str, list[dict[str, Any]]]:
    req_clean = (requested_model or "").strip()
    low_req = req_clean.lower()
    alias_hit = _KNOWN_FPT_MODEL_ALIASES.get(low_req)
    catalog = fetch_available_models(chat_endpoint, api_key)
    if alias_hit:
        return alias_hit, (catalog or list(_DEFAULT_FPT_MULTIMODAL_MODELS))
    if not catalog or not req_clean:
        return req_clean or "DeepSeek-V4.1-Flash", catalog

    ids = [m["id"] for m in catalog]
    if req_clean in ids:
        return req_clean, catalog
    for mid in ids:
        if mid.lower() == low_req:
            return mid, catalog
    for mid in ids:
        if ":" in mid and mid.split(":", 1)[1].lower() == low_req:
            return mid, catalog
    for mid in ids:
        if low_req in mid.lower():
            return mid, catalog
    return req_clean, catalog


def extract_json_object(raw_text: str) -> dict[str, Any]:
    txt = str(raw_text or "").strip()
    txt = re.sub(r"<think>[\s\S]*?</think>", "", txt, flags=re.IGNORECASE).strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*", "", txt, flags=re.IGNORECASE)
        txt = re.sub(r"\s*```$", "", txt).strip()
    try:
        return json.loads(txt)
    except json.JSONDecodeError:
        start = txt.find("{")
        end = txt.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(txt[start : end + 1])
        raise


def extract_visual_features_vlm(
    title: str,
    price_usd: float,
    image_data_url: str | None,
    model_override: str | None = None,
) -> dict[str, Any] | None:
    """Pass 0: Inspect Image + Title via Multimodal VLM to fill Closed-Schema ML attributes before running CatBoost/RuleFit/KNN."""
    if os.environ.get("KBT_STEP0_VLM", "1") == "0":
        return None
    if not image_data_url or not image_data_url.startswith("data:image/"):
        return None
    m_img = re.match(r"^data:(image/[a-zA-Z0-9.+-]+);base64,(.+)$", image_data_url.strip(), re.DOTALL)
    if not m_img:
        return None
    mime, b64 = m_img.group(1), m_img.group(2).strip()

    # Sprint 4: Lightweight sha256 cache for Step-0 VLM visual feature extraction
    cache_key = hashlib.sha256(f"{title.strip().lower()}|{b64[:4096]}|{len(b64)}".encode("utf-8")).hexdigest()[:20]
    cache_path = ROOT / "Agent" / "cache" / "step0_vlm_cache.json"
    cache_db: dict[str, Any] = {}
    if cache_path.exists():
        try:
            cache_db = json.loads(cache_path.read_text(encoding="utf-8"))
            if cache_key in cache_db:
                hit = dict(cache_db[cache_key])
                hit["cache_hit"] = True
                hit["latency_ms"] = 0
                return hit
        except Exception:
            cache_db = {}

    env = load_dotenv_vars()
    api_key = env.get("FPT_API_KEY") or env.get("OPENAI_API_KEY")
    base_url = env.get("FPT_BASE_URL") if env.get("FPT_API_KEY") else env.get("OPENAI_BASE_URL")
    gemini_key = env.get("GEMINI_API_KEY") or env.get("GOOGLE_API_KEY")

    t0 = time.time()
    user_txt = f"TÊN SẢN PHẨM: {title}\nGIÁ BÁN DỰ KIẾN: ${price_usd:.2f}\nHãy quan sát kỹ ảnh đính kèm và trích xuất thuộc tính theo đúng JSON từ điển cố định."

    try:
        if api_key:
            endpoint = normalize_chat_endpoint(base_url or "https://token-api.fpt.ai/v1/chat/completions")
            req_m = model_override or env.get("FPT_MODEL") or env.get("KBT_VLM_MODEL") or "DeepSeek-V4.1-Flash"
            resolved_model, _ = resolve_model_id(req_m, endpoint, api_key)
            payload_dict: dict[str, Any] = {
                "model": resolved_model,
                "temperature": 0.05,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": STEP0_EXTRACTION_RUBRIC_VI},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": user_txt},
                            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                        ],
                    },
                ],
            }
            headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}", "User-Agent": "Mozilla/5.0"}
            try:
                req = urllib.request.Request(endpoint, data=json.dumps(payload_dict).encode("utf-8"), headers=headers, method="POST")
                with urllib.request.urlopen(req, context=get_ssl_context(), timeout=65) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as err:
                if err.code == 400:
                    payload_dict.pop("response_format", None)
                    req2 = urllib.request.Request(endpoint, data=json.dumps(payload_dict).encode("utf-8"), headers=headers, method="POST")
                    with urllib.request.urlopen(req2, context=get_ssl_context(), timeout=65) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                else:
                    raise
            parsed = extract_json_object(data["choices"][0]["message"]["content"])
            parsed["latency_ms"] = int(round((time.time() - t0) * 1000))
            parsed["extractor_model"] = resolved_model
            try:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_db[cache_key] = parsed
                cache_path.write_text(json.dumps(cache_db, ensure_ascii=False, indent=2), encoding="utf-8")
            except Exception:
                pass
            return parsed
        elif gemini_key:
            gm = model_override or env.get("KBT_VLM_MODEL") or "gemini-2.5-flash"
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{gm}:generateContent?key={gemini_key}"
            body = json.dumps({
                "contents": [{"role": "user", "parts": [
                    {"text": STEP0_EXTRACTION_RUBRIC_VI + "\n\n" + user_txt},
                    {"inlineData": {"mimeType": mime, "data": b64}},
                ]}],
                "generationConfig": {"temperature": 0.05, "responseMimeType": "application/json"},
            }).encode("utf-8")
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, context=get_ssl_context(), timeout=35) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            parsed = extract_json_object(data["candidates"][0]["content"]["parts"][0]["text"])
            parsed["latency_ms"] = int(round((time.time() - t0) * 1000))
            parsed["extractor_model"] = gm
            return parsed
    except Exception as exc:
        return {"visual_perception_note": f"Bước 0 VLM lỗi nhẹ ({exc}) — dùng thuộc tính từ tên.", "salient_attributes": [], "latency_ms": int(round((time.time() - t0) * 1000))}
    return None


def build_vlm_user_prompt(dossier: dict[str, Any]) -> dict[str, Any]:
    """Create a clean, full-context V3 JSON dossier without raw base64 bytes."""
    vis = {k: v for k, v in dossier["multimodal_visual"].items() if not k.startswith("_")}
    keys_order = [
        "ml_shortlist_rank", "id", "name", "category", "brand", "color", "color_source",
        "price_usd", "price_band", "price_vs_category_median_ratio",
        "extracted_attributes", "attribute_provenance", "plus_size", "piece_count",
        "user_notes", "shein_signals", "stage1_veto", "historical_clone_check",
        "quantitative_signals", "neighborhood_return_post_mortem", "price_sensitivity_sweep",
        "category_and_color_benchmark", "novelty_assessment", "unit_economics",
        "episodic_category_lessons", "statistical_evidence", "seasonality_and_timing",
        "external_trend_pulse", "adaptive_niche_search",
        "policy_guard", "source_provenance", "missing_evidence",
    ]
    out = {k: dossier.get(k) for k in keys_order if dossier.get(k) is not None}
    out["multimodal_visual"] = vis
    return out


def call_gemini_vlm(dossier: dict[str, Any], api_key: str, model: str = "gemini-2.5-flash") -> dict[str, Any]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    clean_payload = build_vlm_user_prompt(dossier)
    parts: list[dict[str, Any]] = [
        {"text": SYSTEM_RUBRIC_VI + "\n\nHỒ SƠ ỨNG VIÊN 360°:\n" + json.dumps(clean_payload, ensure_ascii=False, indent=2)}
    ]
    vis = dossier["multimodal_visual"]
    if vis.get("has_image") and vis.get("_base64_data"):
        parts.append({"inlineData": {"mimeType": vis.get("_mime_type") or "image/jpeg", "data": vis["_base64_data"]}})
    body = json.dumps({
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {"temperature": 0.12, "responseMimeType": "application/json"},
    }).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, context=get_ssl_context(), timeout=45) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return extract_json_object(data["candidates"][0]["content"]["parts"][0]["text"])


def call_openai_vlm(
    dossier: dict[str, Any],
    api_key: str,
    model: str = "DeepSeek-V4.1-Flash",
    base_url: str | None = None,
) -> tuple[dict[str, Any], str]:
    endpoint = normalize_chat_endpoint(base_url or os.environ.get("FPT_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1")
    resolved_model, catalog = resolve_model_id(model, endpoint, api_key)
    mod_map = {m["id"]: m.get("modality", "") for m in catalog}
    supports_image = ("image" in mod_map.get(resolved_model, "image+text")) if mod_map else True

    clean_payload = build_vlm_user_prompt(dossier)
    vis = dossier["multimodal_visual"]
    prompt_text = "HỒ SƠ ỨNG VIÊN 360° CẦN THẨM ĐỊNH:\n" + json.dumps(clean_payload, ensure_ascii=False, indent=2)

    if vis.get("has_image") and vis.get("_base64_data") and supports_image:
        mime = vis.get("_mime_type") or "image/jpeg"
        user_content: Any = [
            {"type": "text", "text": prompt_text},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{vis['_base64_data']}"}},
        ]
    else:
        user_content = prompt_text

    temp_val = float(os.environ.get("KBT_LLM_TEMPERATURE", "0.0"))
    payload_dict: dict[str, Any] = {
        "model": resolved_model,
        "temperature": temp_val,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_RUBRIC_VI},
            {"role": "user", "content": user_content},
        ],
    }
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}", "User-Agent": "Mozilla/5.0"}

    try:
        req = urllib.request.Request(endpoint, data=json.dumps(payload_dict).encode("utf-8"), headers=headers, method="POST")
        with urllib.request.urlopen(req, context=get_ssl_context(), timeout=95) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        if err.code == 400:
            payload_dict.pop("response_format", None)
            req2 = urllib.request.Request(endpoint, data=json.dumps(payload_dict).encode("utf-8"), headers=headers, method="POST")
            with urllib.request.urlopen(req2, context=get_ssl_context(), timeout=95) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        else:
            detail = err.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(f"HTTP {err.code} từ LLM endpoint ({resolved_model}): {detail}") from err

    return extract_json_object(data["choices"][0]["message"]["content"]), resolved_model


def structured_evidence_judge(dossier: dict[str, Any]) -> dict[str, Any]:
    """Deterministic Evidence-Grounded Agent Reasoner V3 (with Bull/Bear & Price Sweep fallback)."""
    q = dossier["quantitative_signals"]
    ev = dossier["statistical_evidence"]
    sea = dossier["seasonality_and_timing"]
    vis = dossier["multimodal_visual"]
    veto_info = dossier.get("stage1_veto") or {}
    is_vetoed = bool(veto_info.get("vetoed"))
    pm = dossier.get("neighborhood_return_post_mortem") or {}
    ps = dossier.get("price_sensitivity_sweep") or {}
    ue = dossier.get("unit_economics") or {}
    tp = dossier.get("external_trend_pulse") or {}
    nov = dossier.get("novelty_assessment") or {}
    prov = dossier.get("attribute_provenance") or {}

    pos_rules = ev["positive_rules_matched"]
    neg_rules = ev["negative_rules_matched"]
    formulas = ev["product_formulas_matched"]
    good_formulas = [f for f in formulas if f.get("verdict") == "Nên săn / Nên bán"]
    bad_formulas = [f for f in formulas if f.get("verdict") == "Nên tránh"]
    twins = q.get("knn_historical_twins", [])

    delta = 0.0
    bulls: list[str] = []
    bears: list[str] = []

    if is_vetoed:
        delta -= 10.0
        bears.append("Vi phạm Chốt 1 Veto Gate: " + "; ".join(veto_info.get("reasons", [])))

    if pos_rules:
        top_r = pos_rules[0]
        delta += min(4.5, 1.5 + (top_r["lift_eb"] - 1.25) * 2.0)
        bulls.append(f"Khớp luật dương '{top_r['rule_if']}' (Lift {top_r['lift_eb']:.2f}× trên {top_r['n_train']} mẫu Train)")
    if good_formulas:
        top_f = good_formulas[0]
        delta += min(3.5, 1.2 + (top_f["lift"] - 1.25) * 1.2)
        bulls.append(f"Thuộc công thức Nên săn '{top_f['name']}' ({top_f['net_per_ma']:.1f} đ.ròng/mẫu, hoàn EB {top_f['ret_eb_pct']:.1f}%)")

    if neg_rules:
        bad_r = neg_rules[0]
        if not pos_rules:
            delta -= 6.5
        bears.append(f"Chạm cảnh báo luật âm '{bad_r['rule_if']}' (Lift {bad_r['lift_eb']:.2f}×)")
    elif bad_formulas and not good_formulas:
        delta -= 3.0
        bears.append(f"Rơi vào cụm công thức yếu '{bad_formulas[0]['name']}'")

    strong_twins = [t for t in twins if int(t.get("don") or 0) >= 3 and float(t.get("sim") or 0) >= 0.25]
    if strong_twins:
        t0 = strong_twins[0]
        delta += 2.0
        bulls.append(f"Mẫu lịch sử tương tự #{t0['id']} bán {t0['don']} đơn ròng (sim {int(t0['sim']*100)}%)")

    top_causes = pm.get("top_return_causes") or []
    if top_causes:
        c_str = ", ".join(f"{c['reason']} ({c['share_pct']}%)" for c in top_causes[:2])
        bears.append(f"Bệnh án hoàn từ 15 mẫu tương tự: chủ yếu do {c_str}")

    delta += float(sea.get("seasonal_adjustment_hint") or 0.0)
    h_tag = sea.get("holiday_tag", "EVERGREEN")
    if h_tag in ("EXPIRED_XMAS_LEADTIME", "OFF_SEASON_HALLOWEEN"):
        bears.append(sea["holiday_note"])
    elif h_tag in ("VALENTINE_PREP_WINDOW", "WINTER_PARTY_IN_SEASON", "EVERGREEN_ROLEPLAY"):
        bulls.append(sea["holiday_note"])

    pred_ret = float(q.get("predicted_return_risk_pct") or 22.0)
    size_share = float(q.get("predicted_size_issue_share_pct") or 40.0)
    tight = bool(q.get("is_tight_or_cup_fit"))
    size_guard_note = None
    if pred_ret >= 31.0 and not tight:
        delta -= 6.0
        bears.append(f"Rủi ro hoàn dự báo cao ({pred_ret:.1f}%) thiên về chất liệu/mô tả")
    elif (pred_ret >= 24.0 and tight) or (tight and size_share >= 52.0):
        size_guard_note = "Form ôm / có cup hoặc khóa kéo: bắt buộc đối chiếu bảng size inch US & thêm ảnh hướng dẫn chọn size."

    if float(dossier.get("price_usd") or 0) < 9.0:
        delta -= 4.5
        bears.append(f"Giá bán ${dossier['price_usd']:.2f} quá thấp trên TikTok US — biên gộp mỏng")

    # KBT-TrendPulse bounded adjustment & Bull/Bear signals (respects Structural Negative Lock & non-live fallback!)
    qm = tp.get("qar_metrics") or {}
    pol = dossier.get("policy_guard") or {}
    neg_locked = bool(pol.get("structural_negative_lock"))
    tp_bonus = float(qm.get("trend_alignment_bonus") or 0.0)
    if neg_locked and tp_bonus > 0.0:
        tp_bonus = 0.0
    if tp_bonus != 0.0:
        delta += max(-6.0, min(5.0, tp_bonus))
    if pol.get("policy_tier") == "HARD_BLOCK":
        delta = min(delta, -10.0)
        bears.insert(0, "HARD_BLOCK: " + "; ".join(pol.get("hard_block_reasons") or []))
    elif pol.get("policy_tier") == "RISK_PENALTY":
        delta -= 5.0
        bears.insert(0, "RISK_PENALTY: " + "; ".join(pol.get("risk_penalty_reasons") or []))
    tp_lc = str(qm.get("trend_lifecycle") or "")
    tp_burst = qm.get("item_gt_burst_score")
    tp_yoy = qm.get("item_gt_yoy_ratio")
    tw = tp.get("target_wear_window") or {}
    tw_lbl = f"{tw.get('target_wear_start', '')}→{tw.get('target_wear_end', '')}" if isinstance(tw, dict) else str(tw)
    if tp_lc in ("BREAKOUT_TRENDING", "RISING_SEASONAL") and tp_burst is not None:
        bulls.append(f"TrendPulse Mỹ ({tp_lc}): Burst {tp_burst} (YoY {tp_yoy}×) khớp cửa sổ mặc {tw_lbl}")
    elif tp_lc in ("FADING_STALE", "OFF_SEASON"):
        bears.append(f"TrendPulse Mỹ cảnh báo {tp_lc}: đà tìm kiếm yếu/trái mùa trong cửa sổ {tw_lbl}")

    delta = round(max(-18.0, min(10.0, delta)), 2)
    base_v2 = float(q.get("v2_cascade_score_100") or 0.0)
    adj_score = round(max(0.0, min(100.0, base_v2 + delta)), 1)

    opt_pt = ps.get("optimal_price_point")
    opt_note = None
    if opt_pt:
        opt_note = f"Mốc giá tối ưu theo quét độ nhạy: ${opt_pt['price_usd']:.2f} (khung {opt_pt['price_band']}, điểm V2 {opt_pt['v2_score_100']}, hoàn {opt_pt['pred_ret_pct']}%)."
        if ue.get("note_vi"):
            opt_note += " " + ue["note_vi"]

    if is_vetoed:
        decision, conf, rec_act = "SKIP_RISK", "high", "Không nên bán ở mức giá này do phạm Chốt 1 Veto (~0% Winner lịch sử)."
    elif h_tag in ("EXPIRED_XMAS_LEADTIME", "OFF_SEASON_HALLOWEEN"):
        decision, conf, rec_act = "HOLD_OFF_SEASON", "high", "Tạm hoãn mở bán do trái mùa / trễ hạn ship US (~10 ngày)."
    elif (neg_rules and not pos_rules and adj_score < 68.0) or (pred_ret >= 33.0 and not tight) or adj_score < 32.0:
        decision, conf, rec_act = "SKIP_RISK", "medium", "Bỏ qua — tín hiệu sức bán yếu hoặc rủi ro hoàn chất lượng cao."
    elif adj_score >= 70.0 and (pos_rules or good_formulas or strong_twins):
        decision = "TEST_WITH_SIZE_GUARD" if size_guard_note else "PRIORITY_TEST"
        conf = "high" if (pos_rules and good_formulas) else "medium"
        rec_act = "Ưu tiên lên listing test lô nhỏ có kiểm soát."
    elif adj_score >= 48.0:
        decision = "TEST_WITH_SIZE_GUARD" if size_guard_note else "TEST_SMALL"
        conf = "medium"
        rec_act = "Test thăm dò quy mô nhỏ (không ôm tồn kho trước khi có đơn thật)."
    else:
        decision = "SKIP_RISK" if adj_score < 38.0 else "TEST_SMALL"
        conf = "low"
        rec_act = "Điểm kỳ vọng thấp — chỉ giữ dự bị."

    if not bulls:
        bulls.append(f"Điểm định lượng V2 đạt {base_v2:.1f}/100 (hạng #{q.get('equivalent_catalog_rank')}/983).")
    if not bears:
        bears.append(f"Rủi ro hoàn dự báo {pred_ret:.1f}% cần theo dõi sát 14 ngày đầu.")

    # Synthesize deterministic 3-Way Keyword Strategy (SEO · Pain-Point Hooks · Pivot Sourcing)
    seo_seeds = list(tp.get("seasonal_seo_seeds") or [])
    vis_kw = str(prov.get("visual_search_keywords") or "").strip()
    matched_kw = str(tp.get("matched_trend_keyword") or "").strip()
    seo_out: list[str] = []
    for kw in ([matched_kw] if matched_kw else []) + ([vis_kw] if vis_kw else []) + seo_seeds:
        k_c = str(kw).strip()
        if k_c and k_c.lower() not in {x.lower() for x in seo_out}:
            seo_out.append(k_c)
        if len(seo_out) >= 6:
            break

    hooks_out: list[str] = []
    for pp in (tp.get("us_customer_pain_points") or [])[:2]:
        if isinstance(pp, dict):
            hook_txt = pp.get("visual_check_and_hook_vi") or pp.get("fix")
            asp_txt = pp.get("aspect") or pp.get("issue") or "Fit/Fabric"
            if hook_txt:
                hooks_out.append(f"{asp_txt}: {hook_txt}")
    if size_guard_note and len(hooks_out) < 3:
        hooks_out.append("True-to-US-size inch guide: đo vòng ngực/eo thực tế để tránh hoàn lệch size.")
    if not hooks_out:
        hooks_out.append("Show real lighting fabric close-up & stretch test in first 3 seconds of TikTok video.")

    pivot_kws: list[str] = []
    if decision in ("SKIP_RISK", "HOLD_OFF_SEASON"):
        for pk in (tp.get("top_category_pivot_keywords") or []):
            if isinstance(pk, str) and pk.strip():
                pivot_kws.append(pk.strip())
            elif isinstance(pk, dict) and pk.get("keyword"):
                pivot_kws.append(str(pk["keyword"]))
        for hm in (tp.get("hot_micro_trends_now") or []):
            if len(pivot_kws) < 3:
                pivot_kws.append(str(hm))
        pivot_kws = pivot_kws[:3]

    research_qs: list[str] = []
    if nov.get("level") == "NOVEL_NICHE_LOW_PRECEDENT":
        base_q = vis_kw or str(dossier.get("name") or "")[:45]
        research_qs = [f"{base_q} tiktok shop us viral", f"{base_q} review fit sizing"]

    return {
        "bull_case_vi": bulls[:2],
        "bear_case_vi": bears[:2],
        "optimal_price_note_vi": opt_note,
        "decision": decision,
        "agent_delta": delta,
        "confidence": conf,
        "visual_verdict": "acceptable" if vis.get("has_image") else "unavailable_no_image",
        "visual_notes": vis.get("visual_hint"),
        "size_guard_note": size_guard_note,
        "keyword_strategy": {
            "tiktok_us_seo_keywords": seo_out[:6],
            "pain_point_video_hooks": hooks_out[:3],
            "pivot_sourcing_keywords": pivot_kws,
            "research_queries": research_qs,
        },
        "recommended_action_vi": rec_act,
        "reasoning_vi": " · ".join((bulls[:2] + bears[:1])),
        "judge_backend": "structured_evidence_agent",
    }


def judge_single_live_dossier(
    dossier: dict[str, Any],
    model_override: str | None = None,
    use_llm: bool = True,
) -> dict[str, Any]:
    """Run Pass-3 Live Multimodal Dialectical VLM Evaluation."""
    t0 = time.time()
    env = load_dotenv_vars()
    fpt_key = env.get("FPT_API_KEY")
    fpt_url = env.get("FPT_BASE_URL")
    fpt_model = model_override or env.get("FPT_MODEL") or "DeepSeek-V4.1-Flash"
    openai_key = env.get("OPENAI_API_KEY")
    openai_url = env.get("OPENAI_BASE_URL")
    gemini_key = env.get("GEMINI_API_KEY") or env.get("GOOGLE_API_KEY")

    structured_ref = structured_evidence_judge(dossier)
    verdict: dict[str, Any]
    llm_error: str | None = None

    has_img = bool((dossier.get("multimodal_visual") or {}).get("has_image"))

    if not use_llm:
        verdict = dict(structured_ref)
        verdict["judge_backend"] = (
            "structured_evidence_judge"
            if has_img
            else "structured_evidence_judge_without_image"
        )
    elif fpt_key:
        try:
            raw_v, resolved_m = call_openai_vlm(dossier, api_key=fpt_key, model=fpt_model, base_url=fpt_url)
            raw_v["judge_backend"] = (
                f"live_vlm_with_image ({resolved_m})"
                if has_img
                else f"live_evidence_judge_without_image ({resolved_m})"
            )
            verdict = raw_v
        except Exception as exc:
            llm_error = str(exc)
            verdict = dict(structured_ref)
            verdict["judge_backend"] = f"structured_fallback_without_image (fpt_error: {exc})" if not has_img else f"structured_fallback (fpt_error: {exc})"
    elif openai_key:
        try:
            raw_v, resolved_m = call_openai_vlm(dossier, api_key=openai_key, model=model_override or env.get("KBT_VLM_MODEL") or "gpt-4o-mini", base_url=openai_url)
            raw_v["judge_backend"] = (
                f"live_vlm_with_image ({resolved_m})"
                if has_img
                else f"live_evidence_judge_without_image ({resolved_m})"
            )
            verdict = raw_v
        except Exception as exc:
            llm_error = str(exc)
            verdict = dict(structured_ref)
            verdict["judge_backend"] = f"structured_fallback_without_image (openai_error: {exc})" if not has_img else f"structured_fallback (openai_error: {exc})"
    elif gemini_key:
        try:
            gm = model_override or env.get("KBT_VLM_MODEL") or "gemini-2.5-flash"
            raw_v = call_gemini_vlm(dossier, api_key=gemini_key, model=gm)
            raw_v["judge_backend"] = (
                f"live_vlm_with_image ({gm})"
                if has_img
                else f"live_evidence_judge_without_image ({gm})"
            )
            verdict = raw_v
        except Exception as exc:
            llm_error = str(exc)
            verdict = dict(structured_ref)
            verdict["judge_backend"] = f"structured_fallback_without_image (gemini_error: {exc})" if not has_img else f"structured_fallback (gemini_error: {exc})"
    else:
        verdict = dict(structured_ref)
        verdict["judge_backend"] = (
            "structured_evidence_judge"
            if has_img
            else "structured_evidence_judge_without_image"
        )

    if not has_img:
        verdict["visual_verdict"] = "unavailable_no_image"

    valid_decisions = {"PRIORITY_TEST", "TEST_WITH_SIZE_GUARD", "TEST_SMALL", "HOLD_OFF_SEASON", "SKIP_RISK"}
    dec = str(verdict.get("decision") or structured_ref["decision"]).strip().upper()
    if dec not in valid_decisions:
        dec = structured_ref["decision"]

    delta = max(-18.0, min(10.0, float(verdict.get("agent_delta") or 0.0)))

    # Deterministic LLM Policy Guard (LLM can NEVER override HARD_BLOCK or grant PRIORITY_TEST on MANUAL_REVIEW)
    pol = dossier.get("policy_guard") or {}
    pol_tier = str(pol.get("policy_tier") or "CLEAR")
    policy_override_applied: str | None = None
    if pol_tier == "HARD_BLOCK":
        h_tag = str((dossier.get("seasonality_and_timing") or {}).get("holiday_tag") or "")
        forced_dec = "HOLD_OFF_SEASON" if h_tag in ("EXPIRED_XMAS_LEADTIME", "OFF_SEASON_HALLOWEEN") else "SKIP_RISK"
        if dec != forced_dec or delta > 0.0:
            policy_override_applied = f"HARD_BLOCK_ENFORCED({dec}->{forced_dec})"
        dec = forced_dec
        delta = min(delta, -8.0)
    else:
        max_d = float(pol.get("max_llm_delta") if pol.get("max_llm_delta") is not None else 10.0)
        if delta > max_d:
            policy_override_applied = f"DELTA_CAPPED({delta:.1f}->{max_d:.1f})"
            delta = max_d
        if not bool(pol.get("allow_priority_test", True)) and dec == "PRIORITY_TEST":
            dec = "TEST_WITH_SIZE_GUARD" if dossier.get("quantitative_signals", {}).get("is_tight_or_cup_fit") else "TEST_SMALL"
            policy_override_applied = (policy_override_applied + "; " if policy_override_applied else "") + f"NO_PRIORITY_ON_{pol_tier}"

    v2_100 = float(dossier["quantitative_signals"]["v2_cascade_score_100"])
    final_hybrid = round(max(0.0, min(100.0, v2_100 + delta)), 1)
    step3_ms = int(round((time.time() - t0) * 1000))
    step0_ms = int((dossier.get("attribute_provenance") or {}).get("vlm_step0_latency_ms") or 0)

    raw_kw = verdict.get("keyword_strategy") if isinstance(verdict.get("keyword_strategy"), dict) else {}
    ref_kw = structured_ref.get("keyword_strategy") or {}
    merged_kw = {
        "tiktok_us_seo_keywords": raw_kw.get("tiktok_us_seo_keywords") or ref_kw.get("tiktok_us_seo_keywords") or [],
        "pain_point_video_hooks": raw_kw.get("pain_point_video_hooks") or ref_kw.get("pain_point_video_hooks") or [],
        "pivot_sourcing_keywords": raw_kw.get("pivot_sourcing_keywords") if raw_kw.get("pivot_sourcing_keywords") is not None else (ref_kw.get("pivot_sourcing_keywords") or []),
        "research_queries": raw_kw.get("research_queries") if raw_kw.get("research_queries") is not None else (ref_kw.get("research_queries") or []),
    }

    # Cap confidence when image/economics missing or trend conflict (gop_y.md §4.1, §4.3, §4.4)
    conf = str(verdict.get("confidence") or "medium").strip().lower()
    ec_stat = str((dossier.get("unit_economics") or {}).get("economics_status") or "")
    tp_conflict = bool(((dossier.get("external_trend_pulse") or {}).get("trend_phase_eval") or {}).get("is_conflict"))
    if (not has_img or ec_stat == "ECONOMICS_UNKNOWN" or tp_conflict) and conf == "high":
        conf = "low" if (tp_conflict and not has_img) else "medium"
    if tp_conflict and conf == "medium" and not has_img:
        conf = "low"

    clean_dossier = build_vlm_user_prompt(dossier)
    return {
        **clean_dossier,
        "agent_verdict": {
            "bull_case_vi": verdict.get("bull_case_vi") or structured_ref["bull_case_vi"],
            "bear_case_vi": verdict.get("bear_case_vi") or structured_ref["bear_case_vi"],
            "optimal_price_note_vi": verdict.get("optimal_price_note_vi") or structured_ref["optimal_price_note_vi"],
            "decision": dec,
            "agent_delta": round(delta, 2),
            "final_hybrid_score": final_hybrid,
            "confidence": conf,
            "visual_verdict": verdict.get("visual_verdict", "unavailable_no_image"),
            "visual_notes": verdict.get("visual_notes") or dossier["multimodal_visual"].get("visual_hint"),
            "size_guard_note": verdict.get("size_guard_note") or structured_ref.get("size_guard_note"),
            "keyword_strategy": merged_kw,
            "recommended_action_vi": verdict.get("recommended_action_vi") or structured_ref.get("recommended_action_vi"),
            "reasoning_vi": verdict.get("reasoning_vi") or structured_ref["reasoning_vi"],
            "judge_backend": verdict.get("judge_backend", "structured_evidence_agent"),
            "policy_override_applied": policy_override_applied,
            "latency_ms": step0_ms + step3_ms,
            "step0_latency_ms": step0_ms,
            "step3_latency_ms": step3_ms,
            "llm_error": llm_error,
        },
        "structured_reference": {
            "decision": structured_ref["decision"],
            "final_hybrid_score": round(max(0.0, min(100.0, v2_100 + structured_ref["agent_delta"])), 1),
        },
    }


def judge_shortlist(
    dossiers: list[dict[str, Any]],
    backend: str = "auto",
    cached_llm_map: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], str, list[dict[str, Any]]]:
    """Evaluate shortlist dossiers for Tab 6 benchmark compatibility."""
    env = load_dotenv_vars()
    fpt_key = env.get("FPT_API_KEY")
    fpt_url = env.get("FPT_BASE_URL")
    fpt_model = env.get("FPT_MODEL") or "DeepSeek-V4.1-Flash"
    gemini_key = env.get("GEMINI_API_KEY") or env.get("GOOGLE_API_KEY")
    openai_key = env.get("OPENAI_API_KEY")
    vlm_model = env.get("KBT_VLM_MODEL")

    used_backend = "structured_evidence_agent"
    if backend == "llm_blind_cache" or (backend == "auto" and cached_llm_map and not os.environ.get("FORCE_LIVE_VLM")):
        used_backend = "llm_blind_subagent_inference (100% blind anonymized dossiers)"
    elif backend in ("auto", "vlm"):
        if fpt_key:
            resolved_m, _ = resolve_model_id(fpt_model, normalize_chat_endpoint(fpt_url or ""), fpt_key)
            used_backend = f"fpt_vlm ({resolved_m})"
        elif gemini_key:
            used_backend = f"gemini_vlm ({vlm_model or 'gemini-2.5-flash'})"
        elif openai_key:
            used_backend = f"openai_vlm ({vlm_model or 'gpt-4o-mini'})"
        elif backend == "vlm":
            raise RuntimeError("Yêu cầu --backend vlm nhưng chưa tìm thấy API key.")

    judged: list[dict[str, Any]] = []
    vlm_prompts: list[dict[str, Any]] = []

    for d in dossiers:
        clean_prompt_obj = build_vlm_user_prompt(d)
        vlm_prompts.append({
            "id": d["id"],
            "system_rubric": SYSTEM_RUBRIC_VI,
            "candidate_dossier": clean_prompt_obj,
            "attach_image_path": d["multimodal_visual"].get("image_path"),
            "geekbi_reference_url": d["multimodal_visual"].get("geekbi_reference_url"),
        })

        has_img_d = bool((d.get("multimodal_visual") or {}).get("has_image"))
        if used_backend.startswith("llm_blind_subagent") and cached_llm_map and d["id"] in cached_llm_map:
            verdict = dict(cached_llm_map[d["id"]])
            verdict["judge_backend"] = used_backend
        elif used_backend.startswith("fpt_vlm") and fpt_key:
            try:
                verdict, res_m = call_openai_vlm(d, fpt_key, model=fpt_model, base_url=fpt_url)
                verdict["judge_backend"] = f"live_vlm_with_image ({res_m})" if has_img_d else f"live_evidence_judge_without_image ({res_m})"
            except Exception as exc:
                verdict = structured_evidence_judge(d)
                verdict["judge_backend"] = f"structured_fallback_without_image (fpt_error: {type(exc).__name__})" if not has_img_d else f"structured_fallback (fpt_error: {type(exc).__name__})"
        elif used_backend.startswith("gemini_vlm") and gemini_key:
            try:
                gm_s = vlm_model or "gemini-2.5-flash"
                verdict = call_gemini_vlm(d, gemini_key, model=gm_s)
                verdict["judge_backend"] = f"live_vlm_with_image ({gm_s})" if has_img_d else f"live_evidence_judge_without_image ({gm_s})"
            except Exception as exc:
                verdict = structured_evidence_judge(d)
                verdict["judge_backend"] = f"structured_fallback_without_image (gemini_error: {type(exc).__name__})" if not has_img_d else f"structured_fallback (gemini_error: {type(exc).__name__})"
        elif used_backend.startswith("openai_vlm") and openai_key:
            try:
                verdict, res_m = call_openai_vlm(d, openai_key, model=vlm_model or "gpt-4o-mini")
                verdict["judge_backend"] = f"live_vlm_with_image ({res_m})" if has_img_d else f"live_evidence_judge_without_image ({res_m})"
            except Exception as exc:
                verdict = structured_evidence_judge(d)
                verdict["judge_backend"] = f"structured_fallback_without_image (openai_error: {type(exc).__name__})" if not has_img_d else f"structured_fallback (openai_error: {type(exc).__name__})"
        else:
            verdict = structured_evidence_judge(d)
            verdict["judge_backend"] = "structured_evidence_judge" if has_img_d else "structured_evidence_judge_without_image"

        if not has_img_d:
            verdict["visual_verdict"] = "unavailable_no_image"

        delta = max(-18.0, min(10.0, float(verdict.get("agent_delta") or 0.0)))
        unclipped_base = float(d["quantitative_signals"]["unclipped_rank_score"])
        v2_100 = float(d["quantitative_signals"]["v2_cascade_score_100"])
        final_rank_key = round(v2_100 + delta + 0.05 * unclipped_base, 3)
        final_display_score = round(max(0.0, min(100.0, v2_100 + delta)), 1)

        judged.append({
            **clean_prompt_obj,
            "agent_verdict": {
                "decision": verdict.get("decision", "TEST_SMALL"),
                "agent_delta": round(delta, 2),
                "final_hybrid_score": final_display_score,
                "_final_rank_key": final_rank_key,
                "confidence": verdict.get("confidence", "medium"),
                "visual_verdict": verdict.get("visual_verdict", "unavailable_no_image"),
                "visual_notes": verdict.get("visual_notes"),
                "size_guard_note": verdict.get("size_guard_note"),
                "reasoning_vi": verdict.get("reasoning_vi", ""),
                "judge_backend": verdict.get("judge_backend", used_backend),
            },
        })

    return judged, used_backend, vlm_prompts


def select_diverse_portfolio(
    judged_items: list[dict[str, Any]],
    final_k: int = 10,
    max_per_category: int = 4,
    max_per_brand: int = 2,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    eligible_decisions = {"PRIORITY_TEST", "TEST_WITH_SIZE_GUARD", "TEST_SMALL"}
    ordered = sorted(judged_items, key=lambda x: x["agent_verdict"]["_final_rank_key"], reverse=True)
    selected, deferred = [], []
    cat_counts: dict[str, int] = {}
    brand_counts: dict[str, int] = {}

    for item in ordered:
        dec = item["agent_verdict"]["decision"]
        cat = str(item.get("category") or "Khác")
        br = str(item.get("brand") or "(không có)")
        if dec not in eligible_decisions:
            item["portfolio_slot"] = "DEFERRED_BY_AGENT"
            item["portfolio_note"] = f"Tạm dừng / Loại ở vòng Agent ({dec})"
            deferred.append(item)
            continue
        if len(selected) >= final_k:
            item["portfolio_slot"] = "BACKUP_QUEUE"
            item["portfolio_note"] = f"Dự bị ngoài Top {final_k}"
            deferred.append(item)
            continue
        if cat_counts.get(cat, 0) >= max_per_category:
            item["portfolio_slot"] = "DIVERSITY_CAPPED"
            item["portfolio_note"] = f"Giới hạn tối đa {max_per_category} mẫu thuộc danh mục '{cat}' trong Top {final_k}"
            deferred.append(item)
            continue
        if br != "(không có)" and brand_counts.get(br, 0) >= max_per_brand:
            item["portfolio_slot"] = "DIVERSITY_CAPPED"
            item["portfolio_note"] = f"Giới hạn tối đa {max_per_brand} mẫu cùng thương hiệu '{br}' trong Top {final_k}"
            deferred.append(item)
            continue
        cat_counts[cat] = cat_counts.get(cat, 0) + 1
        if br != "(không có)":
            brand_counts[br] = brand_counts.get(br, 0) + 1
        item["final_portfolio_rank"] = len(selected) + 1
        item["portfolio_slot"] = "SELECTED_TOP_K"
        item["portfolio_note"] = f"Chốt Top {final_k} (#{item['final_portfolio_rank']})"
        selected.append(item)

    return selected, deferred
