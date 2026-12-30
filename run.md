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

## 4. Nội dung 6 Tab trên Dashboard 2 — Bản Cải Tiến V2 + Hybrid Agent (`prototype_results\index.html`)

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

## 5. Cập nhật Trend Thời Điểm (`KBT-TrendPulse`: Google Trends + Reddit) & Embedding (1 Lệnh)

Chạy định kỳ (hàng tuần hoặc trước mỗi đợt infer mới) để kéo lại **Google Trends US 52 tuần**, **thảo luận Reddit thời trang nữ Mỹ** (tự động fallback qua SerpAPI `site:reddit.com` khi Reddit chặn `403`), **bài viết Web**, **KBT MCP** và **tính lại vector OpenCLIP ViT-B-32 Text Embedding** cho toàn bộ từ khóa Trend:

```powershell
Set-Location C:\dataproduct
& 'C:\dataproduct\.venv\Scripts\python.exe' -u .\Agent\refresh_trend_and_embeddings.py
```

Các tùy chọn bổ sung khi cần:

```powershell
# Chỉ định ngày mốc cụ thể (mặc định là ngày hôm nay)
& 'C:\dataproduct\.venv\Scripts\python.exe' -u .\Agent\refresh_trend_and_embeddings.py --as-of 2026-12-28

# Cập nhật Trend + Embedding từ khóa + Re-embed luôn toàn bộ ảnh sản phẩm mới trong data\product_images\
& 'C:\dataproduct\.venv\Scripts\python.exe' -u .\Agent\refresh_trend_and_embeddings.py --reembed-images

# Chỉ chạy riêng bộ cập nhật Trend (không chạy OpenCLIP embedding)
& 'C:\dataproduct\.venv\Scripts\python.exe' -u .\Agent\trend_updater.py --as-of 2026-12-28
```

- Tự động tính `Target_Wear_Window = as_of + 16 ngày` (bù lead-time ship sang Mỹ).
- Kéo dữ liệu từ **4 nguồn tách biệt**: (1) **Google Trends 52 tuần Mỹ** (`SerpApi` batch-5: 26 từ khóa live nếu có `SERPAPI_API_KEY` trong `.env`), (2) **Thảo luận Reddit US & Pain Points** (`knowledge_base\` + Reddit public JSON / SerpAPI `site:reddit.com` + `Tavily` web search), (3) **Động lượng nội bộ KBT** từ `prototype_results\engine_data.js`, và (4) **KBT Live MCP**.
- Đầu ra được cập nhật đồng bộ:
  - Gói Trend nén: `Agent\seasonal_trend_packs.json` + snapshot đóng băng `data\snapshots\as_of=YYYY-MM-DD\`.
  - Vector OpenCLIP ViT-B-32 cho từ khóa Trend: `Agent\cache\trend_keyword_embeddings.npz` & `trend_keyword_embeddings_meta.json`.
  - Vector OpenCLIP cho ảnh sản phẩm (khi bật `--reembed-images`): `Agent\cache\visual_embeddings.parquet`.

## 6. Kiểm thử CI Tầng A, Walk-Forward Replay & Ablation (`A0 → A4`)

```powershell
cd C:\dataproduct

# 1. Chạy toàn bộ 8 bài test Unit, Parity, Walk-Forward & Chống rò rỉ (<5s, $0)
python -I -W ignore .\Agent\tests\test_trendpulse_v2.py

# 2. Chạy Retrospective Walk-Forward Replay trên 9 mốc Dữ liệu backtest (110 dòng)
python -I -W ignore .\Agent\walkforward_replay.py

# 3. Chạy Ablation A0..A4 + 5x2 OOF CV + R=3 Stability Gate (thêm --use-llm --write-dashboard-js để cập nhật Tab 6)
python -I -W ignore .\Agent\eval_trendpulse_test.py --ablation A2 --as-of 2026-12-25 --oof-cv
python -I -W ignore .\Agent\eval_trendpulse_test.py --ablation A4 --as-of 2026-12-25 --llm-repeats 3
```

## 7. Cơ chế Ghi Log Tập trung & Tra cứu Trace (`logs\` & `Agent\run_logger.py`)

Mỗi lần chạy bất kỳ pipeline nào (`trend_updater.py`, `eval_trendpulse_test.py`, `walkforward_replay.py`, `export_kbt_mcp.py`, hoặc gọi `POST /api/infer` trên `live_infer_server.py`), hệ thống tự động ghi 2 nơi (đã chặn khỏi Git bằng `.gitignore`):
- **Sổ cái tổng**: `logs\run_history.jsonl` (1 dòng JSON/lần chạy: `run_id`, `component`, `status`, `duration_sec`, `git_branch@sha`, `params`, `metrics`, `error`, `log_file`).
- **Log chi tiết từng lần chạy**: `logs\runs\<run_id>.log` (timestamp từng bước + full traceback nếu lỗi).

Lệnh tra cứu nhanh bằng CLI hoặc qua HTTP (`GET http://127.0.0.1:8765/api/logs`):

```powershell
cd C:\dataproduct

# Xem 20 lần chạy gần nhất toàn repo
python -I -W ignore .\Agent\run_logger.py --list 20

# Lọc theo component (vd: eval_trendpulse, trend_updater, api_infer, walkforward)
python -I -W ignore .\Agent\run_logger.py --component eval_trendpulse --list 10

# Chỉ xem các lần chạy bị lỗi (FAILED)
python -I -W ignore .\Agent\run_logger.py --failed

# Mở toàn bộ file log chi tiết của một run_id cụ thể
python -I -W ignore .\Agent\run_logger.py --show <run_id>
```

## 8. Dashboard Phân Tích Bộ Dữ Liệu Lớn 31.027 SKUs (`dashboard_31k\index.html`) & Mô hình v4 (`KBTBridgeTrain\`)

Dashboard tương tác 6 Tab phân tích trọn bộ **31.027 SKUs KBT Bridge** (Tổng quan & Pareto, 13 Danh mục & Dải giá Fulfill, Top 100 Bán Chạy có tìm kiếm/lọc, Top 50 Bẫy Hoàn, Kiểm chứng Mô hình v4 Holdout 1.500, và **Xu hướng 7/30/90 ngày**):

```powershell
Set-Location C:\dataproduct

# 1. Cập nhật lại dữ liệu KBT Bridge mới nhất từ API (toàn bộ + 3 khung 7/30/90 ngày)
& 'C:\dataproduct\.venv\Scripts\python.exe' -u .\Agent\crawl_kbt_bridge.py --windows 7,30,90,all

# 2. Rebuild Master 31K dataset (LEFT JOIN 7d/30d/90d + SHEIN enrich -> 64 cột)
& 'C:\dataproduct\.venv\Scripts\python.exe' -u .\Agent\build_master_31k_dataset.py

# 3. Sinh lại Dashboard 31K (tự đọc bản mới nhất + 3 khung 7/30/90 ngày)
& 'C:\dataproduct\.venv\Scripts\python.exe' -u .\dashboard_31k\build_31k_dashboard.py

# 4. Mở Dashboard 31K trực tiếp trên trình duyệt (hoạt động offline 1 file duy nhất)
Start-Process C:\dataproduct\dashboard_31k\index.html
```

*(Hoặc mở qua Live Infer Server nếu đang chạy cổng 8765: `Start-Process 'http://127.0.0.1:8765/dashboard_31k/index.html'`.)*

### Chạy lại Mô hình v4 (`KBTBridgeTrain\` — 28.367 thiết kế + `Marqo-FashionSigLIP 768-d`)

```powershell
Set-Location C:\dataproduct
# (Chỉ chạy 1 lần khi có thêm dữ liệu mới) Embed titles bằng Marqo-FashionSigLIP
& 'C:\SHEIN_Camoucat_Lite\.venv\Scripts\python.exe' -u .\KBTBridgeTrain\extract_fashionsiglip_embeddings.py

# Train v4 trên ~26.867 mẫu + Đánh giá 1.500 Holdout Test + Chạy Infer 5.149 SKUs
& 'C:\dataproduct\.venv\Scripts\python.exe' -u .\KBTBridgeTrain\train_kbt_bridge_v4.py
& 'C:\dataproduct\.venv\Scripts\python.exe' -u .\KBTBridgeTrain\infer_data_infer_v4.py
Start-Process C:\dataproduct\KBTBridgeTrain\infer_top50_v4_gallery.html
```

## 9. KBT-TrendPulse v5.0 Multimodal + Temporal Live Infer Web UI (`http://127.0.0.1:8766`)

Mở giao diện tương tác chọn ngày list/infer (`Lead-Time = 0` mặc định: list lên là bán luôn), lọc ngành/giá/nhóm chiến lược, xem 26 từ khóa Google Trends và xuất CSV trên tập `5.149` sản phẩm mới:

```powershell
Set-Location C:\dataproduct
& 'C:\dataproduct\.venv\Scripts\python.exe' -u -X utf8 .\KBTBridgeTrain_v5\v5_ui_server.py
# Sau đó mở trình duyệt tại: http://127.0.0.1:8766
```
