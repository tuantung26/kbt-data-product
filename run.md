# KBT-TrendPulse v5.1 — Hướng Dẫn Chạy Nhanh (`run.md`)

> Chỉ giữ lại các quy trình đang vận hành chính thức trên bản **v5.1 Clean-Price Multimodal (`Marqo-FashionSigLIP 768-d` + Temporal ML)** và bộ dữ liệu lớn **31K Master**.

---

## 1. UI Infer Từ URL SHEIN + Lọc Tầng 3 AI Agent Team (Tùy Chọn) — Port `8767`

Nhập **URL SHEIN** (hoặc chạy nhanh trên tập `5.149` SP đã cào) + chọn **Top-K** + ngày bán (`Lead-Time = 0`: list lên bán luôn) → lấy Top-K từ Tầng 1+2 → bấm nút **Tầng 3 AI Agent Team** khi muốn lọc sâu thêm:

```powershell
Set-Location C:\dataproduct
& 'C:\dataproduct\.venv\Scripts\python.exe' -u -X utf8 .\KBTBridgeTrain_v5\url_infer_app.py
# Mở trình duyệt: http://127.0.0.1:8767
```

---

## 2. UI Live Infer Nhanh Trên 5.149 SP Đã Cào — Port `8766`

Chạy lọc tức thì theo ngày list, ngành hàng, nhóm chiến lược, dải giá, xem 26 từ khóa Google Trends & xuất CSV (toàn bộ kết quả infer lưu tại `KBTBridgeTrain_v5\infer_outputs\`):

```powershell
Set-Location C:\dataproduct
& 'C:\dataproduct\.venv\Scripts\python.exe' -u -X utf8 .\KBTBridgeTrain_v5\v5_ui_server.py
# Mở trình duyệt: http://127.0.0.1:8766
```

*(Hoặc chạy CLI xuất Top 50 Gallery HTML + CSV trực tiếp vào `KBTBridgeTrain_v5\infer_outputs\`):*
```powershell
Set-Location C:\dataproduct
& 'C:\dataproduct\.venv\Scripts\python.exe' -u -X utf8 .\KBTBridgeTrain_v5\infer_v5_top50.py --as-of 2026-12-30 --lead-time-days 0 --bundle .\KBTBridgeTrain_v5\v5_1_mm_temporal_bundle.pkl --emb-npz .\KBTBridgeTrain_v5\embeddings_v5_multimodal.npz --tag v5_1_mm
```

---

## 3. Dashboard Phân Tích Dữ Liệu Lớn 31K & UI Tổng Hợp Insight

- **UI Phân Tích Tổng Hợp Insight (Vùng Chết / Vùng Vàng / Bẫy Hoàn / Mùa Vụ / Feature v5.1 / Bias & Do-Don't):**
```powershell
Set-Location C:\dataproduct
& 'C:\dataproduct\.venv\Scripts\python.exe' -u -X utf8 .\dashboard_insights\mine_data_insights.py
& 'C:\dataproduct\.venv\Scripts\python.exe' -u -X utf8 .\dashboard_insights\build_insights_ui.py
Start-Process C:\dataproduct\dashboard_insights\index.html
```

- **Dashboard Phân Tích 31K (`dashboard_31k\index.html`):**
```powershell
Set-Location C:\dataproduct
& 'C:\dataproduct\.venv\Scripts\python.exe' -u -X utf8 .\dashboard_31k\build_31k_dashboard.py
Start-Process C:\dataproduct\dashboard_31k\index.html
```

---

## 4. Cập Nhật Dữ Liệu Định Kỳ & Retrain v5.1 Multimodal

```powershell
Set-Location C:\dataproduct

# 1. Cập nhật Google Trends US 52w + Reddit/Web + Keyword Embeddings
& 'C:\dataproduct\.venv\Scripts\python.exe' -u -X utf8 .\Agent\refresh_trend_and_embeddings.py

# 2. Kéo dữ liệu mới từ KBT Bridge API (7/30/90 ngày & toàn bộ) + Rebuild Master 31K
& 'C:\dataproduct\.venv\Scripts\python.exe' -u -X utf8 .\Agent\crawl_kbt_bridge.py --windows 7,30,90,all
& 'C:\dataproduct\.venv\Scripts\python.exe' -u -X utf8 .\Agent\build_master_31k_dataset.py

# 3. (Chỉ chạy khi có thêm sản phẩm/ảnh mới) Tải ảnh & trích xuất Marqo-FashionSigLIP 768-d
& 'C:\SHEIN_Camoucat_Lite\.venv\Scripts\python.exe' -u -X utf8 .\KBTBridgeTrain_v5\download_and_extract_multimodal_v5.py --workers 32 --img-batch 64

# 4. Retrain v5.1 Clean-Price Multimodal + 3-Fold Backtest
& 'C:\dataproduct\.venv\Scripts\python.exe' -u -X utf8 .\KBTBridgeTrain_v5\train_kbt_v5_temporal.py --emb-npz .\KBTBridgeTrain_v5\embeddings_v5_multimodal.npz --tag v5_1_mm

# 5. Đánh giá độc lập trên Frozen Multi-Stratified 1.500 Test
& 'C:\dataproduct\.venv\Scripts\python.exe' -u -X utf8 .\KBTBridgeTrain_v5\eval_frozen_1500_stratified_temporal.py
```
