# KBT-TrendPulse v5.2 — Hệ Thống Hỗ Trợ Chọn Hàng (Relative Quality Ranking & Proxy-Margin Decision Support)

> **Phạm vi vận hành (Internal Pilot / Decision-Support):** Hệ thống phục vụ quyết định **Listing & Test-Small** cho mô hình dropshipping thời trang nữ US (`SHEIN → US`, `LEAD_TIME_DAYS = 0`, horizon chính `30 ngày`). Dữ liệu huấn luyện thuộc **tập sản phẩm từng phát sinh đơn (positive-order universe)** và lợi nhuận offline là **Proxy 30d Profit** (tổng hợp `orders_first_30d` × biên lợi nhuận/hoàn cấp SKU); hệ thống đóng vai trò hỗ trợ xếp hạng tương đối (Relative Quality Ranking), **không phải** hệ thống dự báo absolute demand/CVR hay tự động go-live không giám sát.

---

## 1. Kiến trúc hệ thống (3 Tầng vận hành)

```text
URL Danh mục SHEIN (hoặc kho 5.149 mẫu đã cào)
   │
   ▼
[Tầng 1] Crawl & Chuẩn hóa dữ liệu
   ├─ Crawl URL qua SHEIN_Camoucat_Lite (chỉ nhận giá USD sạch; bỏ giá sai tỷ giá)
   └─ Tải ảnh sản phẩm & trích xuất embedding Marqo-FashionSigLIP (768-d Image + Text)
   │
   ▼
[Tầng 2] Temporal Multimodal Scoring v5.1 (Luôn chạy)
   ├─ CatBoost Ensemble dự báo P(Win), P(Return), Expected Profit & Lift
   ├─ Circular Day-of-Year KNN (so khớp lịch sử bán theo ngày/tháng lặp lại hằng năm)
   ├─ Google Trends US 52 tuần + Holiday Hard-Cutoff (LEAD_TIME_DAYS = 0: list lên bán luôn)
   └─ Trả về Top-K sản phẩm tốt nhất theo ngày bán (as_of)
   │
   ▼
[Tầng 3] AI Agent Team Phản Biện (TÙY CHỌN — chỉ chạy khi bấm nút trên UI)
   ├─ A1 Viral Scout (Đánh giá sức hút thị giác & trend)
   ├─ A2 Return Risk & Veto Skeptic (Soi rủi ro hoàn hàng, size/chất liệu, VETO bẫy)
   ├─ A3 Portfolio Chair (Chốt danh mục cân bằng, xuất verdict APPROVE_SCALE / APPROVE_TEST / VETO)
   └─ Gọi LLM OpenAI-compatible từ .env (tự động rule_fallback nếu offline/lỗi mạng)
```

---

## 2. Kết quả Benchmark Offline (Có phạm vi — Proxy 30d Profit & Relative Ranking)

> **Lưu ý đọc số liệu:** Mỗi chỉ số dưới đây gắn chặt với protocol/manifest riêng (chi tiết trong `KBTBridgeTrain_v5/eval_manifest.json` và [`result_report.md`](result_report.md)). Thành phần **Engine B Circular KNN Lift** đang ở trạng thái **`experimental` (tắt mặc định)** cho tới khi vượt Paired Bootstrap 95% CI trên ablation temporal.

| Bộ đánh giá (Protocol) | Chỉ số chính | Kết quả đo được | Ghi chú phạm vi |
| :--- | :--- | :---: | :--- |
| **Holdout 1.500** *(stratified theo Win)* | `ROC-AUC` | **0.7404** | Tăng từ `0.6700` (v4.0) trên cùng protocol |
| **Frozen Multi-Stratified 1.500** *(Tháng × Ngành × Giá × Win × Ảnh)* | `NDCG@50` / `AUC` | **0.2616** / **0.6763** | Top 50 chiếm 10.1% đơn & 9.7% Proxy Profit (`$6,150`) |
| **3-Fold Temporal Ablation v5.2** *(T9/T10/T11, Embargo 30d, Fold-Maturity)* | `Proxy 30d Profit@50` + `95% CI` | Xem [`result_report.md`](result_report.md) | Chạy trên cùng `candidate_ids` + `scoring_core.py` |

Chi tiết phương pháp và báo cáo đầy đủ xem tại:
- Kiến trúc thuật toán: [`time_method.md`](time_method.md)
- Báo cáo đánh giá & backtest: [`result_report.md`](result_report.md)
- Hướng dẫn lệnh chạy nhanh: [`run.md`](run.md)

---

## 3. Cấu trúc thư mục

```text
C:\dataproduct\
├── KBTBridgeTrain_v5\                # Core ML v5.1, UI Infer & outputs
│   ├── url_infer_app.py              # Backend UI Infer từ URL + Tầng 3 AI Agent (Port 8767)
│   ├── url_infer_ui.html             # Frontend UI 2 bước (Port 8767)
│   ├── v5_ui_server.py               # Backend UI Live Infer trên kho 5.149 mẫu (Port 8766)
│   ├── ui_index.html                 # Frontend UI Live Infer (Port 8766)
│   ├── train_kbt_v5_temporal.py      # Script train & 3-fold backtest v5.1
│   ├── infer_v5_top50.py             # CLI xuất Top-50 Gallery HTML + CSV
│   ├── eval_frozen_1500_stratified_temporal.py  # Script đánh giá tập Frozen 1.500
│   ├── download_and_extract_multimodal_v5.py    # Tải ảnh & trích xuất FashionSigLIP 768-d
│   ├── v5_1_mm_temporal_bundle.pkl   # [Git LFS] Trọng số mô hình v5.1 (~137 MB)
│   ├── embeddings_v5_multimodal.npz  # [Git LFS] Vector ảnh + text 768-d (~137 MB)
│   └── infer_outputs\                # [gitignored] Toàn bộ CSV/JSON/HTML kết quả infer
├── Agent\                            # Pipeline kéo dữ liệu & cập nhật trend
│   ├── crawl_kbt_bridge.py           # Kéo dữ liệu đơn hàng KBT Bridge API (7/30/90d/all)
│   ├── build_master_31k_dataset.py   # Gộp Master 31K dataset (parquet + csv)
│   └── refresh_trend_and_embeddings.py # Cập nhật Google Trends US 52w
├── dashboard_31k\                    # Dashboard phân tích 31K mẫu (6 tab tương tác)
│   ├── build_31k_dashboard.py
│   └── index.html
├── SHEIN_Camoucat_Lite\              # Tool cào SHEIN tích hợp sẵn (Camoufox/Playwright)
│   ├── app\tools\shein_crawl_infer.py # Crawler listing SHEIN chuẩn giá USD
│   ├── config\                       # Cấu hình crawl mặc định
│   └── private\proxies.example.json  # Mẫu file proxy (copy thành proxies.json khi chạy)
├── data\                             # Dữ liệu tập trung (master, raw, camoucat_crawl, images)
├── docs\                             # Tài liệu lưu trữ / tham khảo cũ
├── .env.example                      # Mẫu biến môi trường
├── requirements.txt                  # Thư viện Python chính
├── run.md                            # Lệnh chạy nhanh hằng ngày
├── time_method.md                    # Tài liệu kiến trúc thời gian & 6 tầng
└── result_report.md                  # Báo cáo kết quả huấn luyện & đánh giá
```

---

## 4. Yêu cầu hệ thống & Hướng dẫn Setup từ đầu

### 4.1. Yêu cầu môi trường
- **Hệ điều hành:** Windows 10/11 (PowerShell 5.1+).
- **Python:** `3.12+` (đã kiểm chứng trên `Python 3.12.10`).
- **RAM khuyến nghị:** Tối thiểu `8 GB` (khuyến nghị `16 GB` khi load `embeddings_v5_multimodal.npz` và train CatBoost).
- **Crawler SHEIN tích hợp sẵn:** Mã nguồn nằm ngay trong `SHEIN_Camoucat_Lite\` (chỉ cần tạo `.venv` crawler và điền `private\proxies.json` khi muốn crawl trực tiếp từ URL).

### 4.2. Bước 1 — Clone repo (kèm Git LFS) & tạo môi trường ảo Python

```powershell
# Đảm bảo máy đã cài Git LFS (https://git-lfs.com) để tự tải 2 file trọng số .pkl và .npz
git lfs install
git clone https://github.com/tuantung26/kbt-data-product.git C:\dataproduct
Set-Location C:\dataproduct
git lfs pull

python -m venv .venv
& 'C:\dataproduct\.venv\Scripts\python.exe' -m pip install --upgrade pip
& 'C:\dataproduct\.venv\Scripts\python.exe' -m pip install -r requirements.txt
```

### 4.3. Bước 2 — Cài đặt Visual ML (`Marqo-FashionSigLIP`) *(tùy chọn khi trích xuất ảnh mới)*

Chỉ cần cài nếu bạn muốn chạy `download_and_extract_multimodal_v5.py` hoặc crawl URL mới cần encode ảnh trực tiếp trên máy này:

```powershell
# Máy không có GPU hoặc GPU đời cũ (Maxwell CC <= 5.0) — cài bản CPU:
& 'C:\dataproduct\.venv\Scripts\python.exe' -m pip install torch --index-url https://download.pytorch.org/whl/cpu
& 'C:\dataproduct\.venv\Scripts\python.exe' -m pip install open-clip-torch

# Máy có GPU NVIDIA hiện đại (CUDA 12.x) — có thể cài bản CUDA từ pytorch.org thay cho dòng trên.
```

### 4.4. Bước 3 — Cấu hình Tool Cào SHEIN (`SHEIN_Camoucat_Lite`) *(khi chạy Infer từ URL)*

```powershell
Set-Location C:\dataproduct\SHEIN_Camoucat_Lite
python -m venv .venv
& '.\.venv\Scripts\python.exe' -m pip install -r requirements.install.txt
Copy-Item .\private\proxies.example.json .\private\proxies.json
# Sau đó mở .\private\proxies.json và điền danh sách proxy US của bạn (file này đã nằm trong .gitignore).
```

### 4.5. Bước 4 — Cấu hình biến môi trường (`.env`)

Copy file mẫu `.env.example` thành `.env` tại thư mục gốc `C:\dataproduct\.env` và điền thông tin nội bộ (**không bao giờ commit `.env`**):

```powershell
Copy-Item .env.example .env
```

Các biến môi trường được sử dụng:

```dotenv
# Bắt buộc nếu muốn bật LLM thật cho Tầng 3 AI Agent Team (nếu bỏ trống sẽ tự dùng rule_fallback)
FPT_BASE_URL=https://token-api.fpt.ai/v1/chat/completions
FPT_API_KEY=<your_api_key>
FPT_MODEL=deepseek-v4.1-flash

# Bắt buộc nếu chạy script kéo dữ liệu mới từ KBT Bridge API (Agent/crawl_kbt_bridge.py)
AGENT_BRIDGE_API=<your_bridge_api_endpoint>
KBT_URL=<your_kbt_url>

# Tùy chọn cho module tìm kiếm / xu hướng web
SERPAPI_API_KEY=<optional>
TAVILY_API_KEY=<optional>
```

### 4.6. Bước 5 — Ghi chú về trọng số & dữ liệu lớn

- **2 file trọng số cần thiết để chạy UI Infer URL (`port 8767`)** (`v5_1_mm_temporal_bundle.pkl` và `embeddings_v5_multimodal.npz`) đã được đính kèm sẵn trong repo qua **Git LFS** — chỉ cần `git lfs pull` là chạy ngay.
- Dữ liệu gốc `data/master/kbt_master_31k.parquet` & `data/product_images/` chỉ cần thiết nếu bạn muốn chạy Dashboard 31K hoặc Retrain lại từ đầu (xem mục 4 trong [`run.md`](run.md)).

---

## 5. Hướng dẫn chạy nhanh (Quick Start)

### 5.1. UI Infer từ URL SHEIN + Lọc Tầng 3 AI Agent Team — Port `8767`
```powershell
Set-Location C:\dataproduct
& 'C:\dataproduct\.venv\Scripts\python.exe' -u -X utf8 .\KBTBridgeTrain_v5\url_infer_app.py
```
Mở trình duyệt tại **`http://127.0.0.1:8767`**:
1. Dán **URL danh mục / tìm kiếm SHEIN US**, chọn **Số trang**, **Top-K** và **Ngày bán (`as_of`)**.
2. Bấm **1. Chạy Tầng 1+2** để cào URL, mã hóa ảnh/text và nhận **Top-K**.
3. *(Tùy chọn)* Khi muốn lọc sâu hơn, nhập số mẫu cần giữ (`keep_n`) và bấm **"2. Lọc tiếp bằng AI Agent Team (Tầng 3)"**, sau đó xuất CSV trực tiếp. Toàn bộ log chạy được lưu tại `logs\url_infer\`.

### 5.2. UI Live Infer trên kho `5.149` mẫu đã cào — Port `8766`
```powershell
Set-Location C:\dataproduct
& 'C:\dataproduct\.venv\Scripts\python.exe' -u -X utf8 .\KBTBridgeTrain_v5\v5_ui_server.py
```
Mở trình duyệt tại **`http://127.0.0.1:8766`** để lọc nhanh theo ngành hàng, dải giá, nhóm chiến lược và xem 26 từ khóa Google Trends US.

### 5.3. Dashboard Phân tích 31K mẫu
```powershell
Set-Location C:\dataproduct
& 'C:\dataproduct\.venv\Scripts\python.exe' -u -X utf8 .\dashboard_31k\build_31k_dashboard.py
Start-Process C:\dataproduct\dashboard_31k\index.html
```

---

## 6. Xử lý sự cố thường gặp (Troubleshooting)

- **Tầng 3 AI Agent Team chạy ở chế độ `rule_fallback` thay vì LLM:**
  - Kiểm tra lại `FPT_BASE_URL`, `FPT_API_KEY`, `FPT_MODEL` trong `.env`.
  - Kiểm tra **ngày giờ hệ thống Windows**: nếu đồng hồ hệ thống bị lệch sang tương lai/quá khứ, Python sẽ báo `SSL: CERTIFICATE_VERIFY_FAILED (certificate has expired)` và tự động chuyển sang `rule_fallback` để không làm gián đoạn UI.
- **Một số sản phẩm hiển thị `"Chưa có giá USD"`:**
  - Đây là cơ chế lọc giá sạch của v5.1: những mẫu bị SHEIN trả về sai đơn vị tiền tệ (do proxy) được đặt thành `NaN` thay vì chia ngược hệ số, giúp tránh nhiễu xếp hạng.
- **Lỗi `FileNotFoundError` cho `.pkl` hoặc `.npz` khi mở UI:**
  - Kiểm tra lại Bước 4.5 (copy file trọng số/embedding hoặc chạy lại script train trong `run.md`).
- **Trùng port `8766` hoặc `8767`:**
  - Kiểm tra và dừng tiến trình Python cũ đang giữ port bằng PowerShell:
    ```powershell
    Get-NetTCPConnection -LocalPort 8767 -ErrorAction SilentlyContinue | Select-Object OwningProcess
    ```
