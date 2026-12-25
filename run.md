# Hướng dẫn chạy 2 Dashboard KBT

## 1. Vị trí project & các file chính

Project nằm ở:

```text
C:\dataproduct
```

Gồm **2 dashboard tách riêng độc lập**:

1. **Dashboard 1 — Phân tích dữ liệu các bảng Excel** (`dashboard\index.html`)
   - Nguồn dữ liệu: `dashboard\data.js` (sinh bởi `dashboard\build.py`).
2. **Dashboard 2 — Hệ thống Gợi ý, Dự báo, Phễu Hybrid Agent & Live Infer (7 Tab)** (`prototype_results\index.html`)
   - Nguồn dữ liệu tĩnh: `prototype_results\engine_data.js` (`recommend_engine.py`), `prototype_results\rule_data.js` (`rule_model.py`), và `prototype_results\agent_data.js` (`Agent\agent_pipeline.py`).
   - Server chấm điểm trực tiếp mẫu mới (**Tab 7 — Live Infer**): `live_infer_server.py` (tự động đọc cấu hình `FPT_BASE_URL`, `FPT_API_KEY`, `FPT_MODEL` từ file `.env`).
   - Báo cáo & bảng xuất kèm theo: `prototype_results\summary_report.md`, `Agent\outputs\decision_run.md`, `Agent\outputs\live_infer_history.jsonl`, `formula_ranking.csv`, `action_table.csv`, `coldstart_ranking.csv`, `extracted_rules.csv`, `tree_rules.csv`, `rule_predictions.csv`.
3. **Tài liệu kỹ thuật chi tiết**: `note.md` và `Agent\architecture.md`.

## 2. Cách chạy nhanh 2 Dashboard UI

### Cách A: Chạy qua Live Infer Server tại cổng 8765 (khuyên dùng — bật đủ cả 2 Dashboard + API chấm mẫu mới từ `.env`)

Đảm bảo file `C:\dataproduct\.env` có cấu hình LLM/VLM (ví dụ `FPT_BASE_URL`, `FPT_API_KEY`, `FPT_MODEL`), sau đó chạy:

```powershell
cd C:\dataproduct
Start-Process powershell -ArgumentList '-NoExit', '-Command', 'python -I -W ignore live_infer_server.py --port 8765'
Start-Process 'http://127.0.0.1:8765/dashboard/index.html'
Start-Process 'http://127.0.0.1:8765/prototype_results/index.html'
```

*(Server này vừa phục vụ giao diện web của cả 2 dashboard, vừa mở API `POST /api/infer` kết nối trực tiếp tới Multimodal VLM trong `.env` cho **Tab 7 — Đánh giá Sản phẩm Mới**).*

Nếu server đã chạy ở cổng `8765`:

```powershell
# Dashboard 1: Phân tích dữ liệu bảng Excel
Start-Process 'http://127.0.0.1:8765/dashboard/index.html'

# Dashboard 2: Gợi ý & Dự báo sản phẩm (3 Module)
Start-Process 'http://127.0.0.1:8765/prototype_results/index.html'
```

### Cách B: Mở trực tiếp file HTML (không cần bật server)

```powershell
Start-Process C:\dataproduct\dashboard\index.html
Start-Process C:\dataproduct\prototype_results\index.html
```

## 3. Chạy lại khi dữ liệu Excel thay đổi

Yêu cầu Python có `pandas`, `openpyxl`, `scikit-learn`, `catboost`, `scipy`.

```powershell
cd C:\dataproduct
python -I -W ignore .\dashboard\build.py
python -I -W ignore .\recommend_engine.py
python -I -W ignore .\rule_model.py
python -I -W ignore .\Agent\agent_pipeline.py
```

Nếu muốn bật kiểm định ảnh trực tiếp bằng Multimodal VLM (Gemini hoặc OpenAI): bỏ ảnh sản phẩm vào `C:\dataproduct\Agent\images\<ma_shein>.jpg`, đặt biến môi trường `GEMINI_API_KEY` (hoặc `OPENAI_API_KEY`), rồi chạy:

```powershell
python -I -W ignore .\Agent\agent_pipeline.py --backend vlm --as-of 2026-12-22
```

Sau khi chạy xong chỉ cần refresh trình duyệt.

## 4. Nội dung 7 Tab trên Dashboard 2 — Bản Cải Tiến V2 + Hybrid Agent + TrendPulse (`prototype_results\index.html`)

- **Tab 1 — Phễu 2 Chốt V2 · Cold-Start (100 mẫu thiết kế Test)**:
  - Gộp 1.169 SKU (320 mã trùng tên, 39 cụm mâu thuẫn nhãn) về **983 mẫu thiết kế gốc** (883 Train / 100 Test, `0%` trùng tên), gỡ hoàn toàn biến thiên lệch `has_shop`, đổi mục tiêu sang **Net Winner** (`đơn ≥ 3`, `đơn ròng ≥ 2`, `hoàn EB < 28%`).
  - **Chốt 1 (Veto Gate)** chặn sớm các tổ hợp chắc chắn kém · **Chốt 2 (Two-Head Ranker)** kết hợp **CatBoost** (native categorical + text) + **RuleFit** + **Semantic Word/Char Ridge & KNN** nhân với độ an toàn hoàn.
- **Tab 2 — Công thức sản phẩm (Đơn ròng)**: chấm điểm tổ hợp `Danh mục × Giá`, `Danh mục × Thuộc tính`, `Thương hiệu` theo đơn ròng & tỷ lệ Net Winner, kiểm chứng Out-of-Sample trên 100 mẫu Test.
- **Tab 3 — Dự báo thời gian & Hành động mã đang bán**: Time-Split Backtest thật trên `Dữ liệu backtest` (7 mốc Train → 2 mốc tương lai) + Bảng hành động 4 nhóm (`Nên đẩy mạnh`, `Sửa listing / bảng size`, `Đổi shop thay thế`, `Cắt bỏ`).
- **Tab 4 — Rút luật Rule-Base (Net Winner)**: Decision Tree (CART) + Subgroup Rule Mining + RuleFit (đạt ROC-AUC **0,719**) rút tập luật IF–THEN cho `Net Winner` và `Không nên bán`.
- **Tab 5 — Xu thế theo thời gian**: biểu đồ đường theo tuần của Top 6 danh mục & 6 dịp sử dụng/mùa vụ + chuỗi đơn thật 60 ngày qua 9 mốc thời gian.
- **Tab 6 — Phễu Hybrid + Multimodal Agent**: luồng 3 tầng (`983 → Veto & Khử clone mờ khác brand → Top 25 ML → Agent Chốt Top 10 đa dạng hóa`), đối chiếu số đơn thực tế của Top 10 trên 100 mẫu Test (`97 đơn tổng / 77 đơn ròng`, trúng `6/10 = 60% Net Winner`, `0` Bẫy hoàn cao), hồ sơ bằng chứng 360° kèm lưu ý bảng size (`TEST_WITH_SIZE_GUARD`).
- **Tab 7 — Đánh giá Sản phẩm Mới V3 (Live Infer & Batch CSV)**:
  - **Bước 0 (VLM Multimodal Feature Extractor)**: khi có ảnh sản phẩm, VLM (`FPT_MODEL` từ `.env`) đọc `Ảnh + Tên` để tự điền các thuộc tính thiết kế bị thiếu (`Chất liệu`, `Dáng/chi tiết`, `Độ dài`, `Tay/cổ áo`, `Màu sắc`) theo đúng từ điển cố định 50 cờ của Model ML + sinh từ khóa thị giác cho KNN trước khi chạy ML.
  - **Bước 1 & 2 (Context 360° mở rộng)**: Chốt 1 Veto + CatBoost/RuleFit + **Quét Độ Nhạy Khoảng Giá 5 mốc (What-If Price Sweep)** + **Bệnh án hoàn/hủy thực tế từ `Sổ đối chiếu` & `Sheet 6b` của 15 mẫu KNN tương đồng** + **Benchmark Ngành/Màu (`Sheet 6c`)** + **Cảnh báo Ngách mới OOD** + **Điểm Hòa vốn Hoàn hàng / Trần Giá vốn SHEIN (`Unit Economics`)** + **Bộ nhớ Bài học (`Agent/lessons_memory.json`)**.
  - **Bước 3 (Phản biện 2 mặt Bull vs Bear + Bộ Keyword 3 Chiều)**: Agent đối chiếu luận điểm ủng hộ vs rủi ro phản biện, tín hiệu **KBT-TrendPulse** (Google Trends 52w Mỹ + Snapchat Multi-Scale Burst + MuQAR `[A+X]` + Pain Points khách Mỹ từ `knowledge_base/` & Reddit), xác suất Net Winner hiệu chuẩn **Isotonic Regression**, rồi xuất **Bộ Keyword Hành Động 3 Chiều** (`SEO TikTok US` · `Pain-Point Video Hooks` · `Pivot Sourcing Keywords`). Hỗ trợ chấm từng mẫu trực tiếp, bấm **🌐 Cập nhật Trend & Pain-Point Thời Điểm**, hoặc **Chấm Batch file `infer_sample\infer_samples.csv`** (hoặc chạy CLI `python -I -W ignore .\Agent\batch_infer_csv.py`).

## 5. Cập nhật Trend Thời Điểm 4 Nguồn (`KBT-TrendPulse`)

### Biến môi trường `.env` (`C:\dataproduct\.env`)
- Bắt buộc cho VLM/Compiler: `FPT_BASE_URL`, `FPT_API_KEY`, `FPT_MODEL` (`deepseek-v4.1-flash`).
- Khuyên dùng để kéo dữ liệu live 100%:
  - `SERPAPI_API_KEY`: kéo **26/26 từ khóa Google Trends 52w Mỹ** (đã tối ưu gom 5 từ/lần → chỉ tốn **6 lượt gọi/lần**, nằm gọn trong gói Free 100 lượt/tháng).
  - `TAVILY_API_KEY`: kéo bài viết xu hướng thời trang nữ TikTok Shop US + kích hoạt **Step 2.5 Adaptive Micro-Search** cho mẫu ngách mới.
- **Nguồn 4 — KBT Live MCP** (`kbt-danh-gia-shop` & `kbt-du-doan`): đọc cấu hình tại `C:\Users\Admin\.gemini\config\mcp_config.json`.

### Lệnh cập nhật hàng tuần (hoặc bấm nút 1-click trên Tab 7)

```powershell
cd C:\dataproduct

# Bước 1 (tùy chọn): kéo mới toàn bộ 25 bảng dữ liệu từ 2 cổng KBT MCP -> data\kbt_mcp_export\
python -I -W ignore .\Agent\export_kbt_mcp.py

# Bước 2: tổng hợp 4 nguồn TrendPulse -> Agent\seasonal_trend_packs.json
python -I -W ignore .\Agent\trend_updater.py --as-of 2026-12-24
```

- Tự động tính `Target_Wear_Window = as_of + 16 ngày` (bù lead-time ship sang Mỹ).
- Tổng hợp từ **4 nguồn tách biệt**:
  1. **Google Trends 52 tuần Mỹ** (`SerpApi` batch-5 hoặc `pytrends` + fallback mùa vụ).
  2. **Pain Points & bài viết khách Mỹ** (`knowledge_base\` + `Tavily` web search + Reddit public JSON).
  3. **Động lượng nội bộ KBT** 5 tuần từ `prototype_results\engine_data.js`.
  4. **KBT Live MCP (`data\kbt_mcp_export\`)**: 100 từ khóa KBT 7 ngày tới, 100 mẫu SHEIN US đang bán chạy, 9 dịp lễ Mỹ có hạn đặt hàng, lý do hoàn từ 2.568 đơn TikCRM, 19 mã cảnh báo hoàn sớm & 8 shop thay thế.
- Nén toàn bộ thành 1 gói sạch `Agent\seasonal_trend_packs.json` để `live_infer_engine.py`, `multimodal_judge.py` và Tab 7 tiêu thụ ở thời gian chạy (không tăng số ô người dùng phải nhập).
