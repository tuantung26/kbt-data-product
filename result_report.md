# Báo Cáo Tổng Kết Hệ Thống KBT-TrendPulse v5.0 (Multimodal + Temporal ML)

> **Ngày hoàn tất:** 2026-12-30  
> **Trạng thái:** **HOÀN TẤT 100% PIPELINE LÕI** (Data Master → Multimodal Embedding → Train → 3 Lớp Kiểm Chứng → Production Bundle → Live Infer Top 50 có Thời gian).  
> **Thư mục mô hình & kết quả:** `C:\dataproduct\KBTBridgeTrain_v5\` (tách biệt hoàn toàn, không làm hỏng v3.2 / v4.0).

---

## 1. Đã Xong Toàn Bộ Chưa?

**ĐÃ XONG TOÀN BỘ PHẦN BUILD, TRAIN, KIỂM CHỨNG VÀ INFER PRODUCTION V5.0:**
- [x] Hợp nhất Master Dataset (`kbt_master_31k.parquet`: `31,134` SKUs × `82` cột, `94.94%` có dữ liệu SHEIN từ `data_crawl.csv`, `98.26%` khớp thời gian ra đơn từ `102,948` đơn chi tiết GMT+7).
- [x] Tải `30,971 / 30,971` ảnh SHEIN (`100%`) và trích xuất xong toàn bộ vector **Multimodal `Marqo-FashionSigLIP 768-d`** (`27,160 / 28,483` = `95.36%` mẫu Train có ảnh; `5,132 / 5,149` = `99.67%` mẫu `data_infer.csv` có ảnh).
- [x] Loại bỏ hoàn toàn MCP `kbt-du-doan` khỏi luồng theo yêu cầu (chỉ dùng dữ liệu gốc: KBT 31K + SHEIN Multimodal + Google Trends 52w + Lịch lễ Mỹ).
- [x] Hoàn tất 3 lớp kiểm chứng độc lập (`0%` trùng tên thiết kế `norm_name`, `0%` Leakage):
  1. **Frozen Multi-Stratified Test `1,500` có Thời gian** (cân bằng phân phối trên cả Tháng, Ngành, Giá, Net Winner, Ảnh).
  2. **Holdout `1,500` Benchmark** (so tiến hóa v4.0 → v5.0 Text-Only → v5.0 Multimodal).
  3. **3-Fold Expanding-Window Temporal Backtest** (`T9 / T10 / T11`, Embargo 30 ngày).
- [x] Đóng gói Production Bundle (`v5_mm_temporal_bundle.pkl`) train trên **100% `28,483` thiết kế** và chạy xong **Live Infer Top 50** cho cửa sổ bán **Valentine 2027 (`2027-01-17 → 2027-02-16`)** kèm Gallery HTML có ảnh nhúng.

**2 hạng mục mở rộng tùy chọn (không chặn việc sử dụng ngay):**
1. Nếu muốn kết nối thêm **Layer 3 Multi-Agent VLM Debate** (gọi LLM chấm ảnh từng dossier trong Top 100 → chọn Top 50) lên trên điểm `Final_Score` của v5.0 thay cho v3.2.
2. Nếu sau này backend xuất thêm bảng **SKU đã list nhưng `0 đơn`**, có thể nạp trực tiếp vào tập âm để giảm thêm Survivorship Bias.

---

## 2. Train Cái Gì? Bao Gồm Những Gì?

### 2.1 Tập dữ liệu huấn luyện
- **Nguồn:** `C:\dataproduct\data\master\kbt_master_31k.parquet` (`31,134` SKUs) + `kbt_31k_goods_ids_chi_tiet_don.csv` (`102,948` đơn hàng chi tiết phủ `2026-03-25` → `2026-12-29`, `1,469` shops).
- **Gộp thực thể chống rò rỉ:** Gộp các listing trùng tên (`norm_name`) thành **`28,483` thiết kế độc nhất** (`5,400` Net Winners = `18.96%`).
- **Tập Production cuối cùng (`v5_mm_temporal_bundle.pkl`):**
  - **Engine A (Evergreen Base):** Train trên **toàn bộ `28,483` thiết kế** (`27,160` có đầy đủ ảnh + text = `95.36%`).
  - **Engine B (Temporal Year-Invariant):** Train trên **`23,014` thiết kế uncensored** (`don_dau_gmt7 <= 2026-11-29 23:59:59`, đảm bảo đủ 30 ngày quan sát, không bị cắt cụt cuối tháng 12).

### 2.2 Toàn bộ đặc trưng đầu vào `X` (100% Pre-Sale — Cấm Leakage)
- **Embedding Đa phương thức (`Marqo-FashionSigLIP 768-d`):**
  - `e_txt (768-d)`: `shein_category` (2 cấp cuối) + `title_clean` + `shein_description` đã cắt boilerplate `"Free Returns ... Free Shipping"` và khử trùng tiêu đề (vừa khít `64 tokens`).
  - `e_img (768-d)`: encode từ `shein_main_image` (fallback ảnh đầu trong `shein_images`).
  - `e_mm = L2Norm(0.65 * e_img + 0.35 * e_txt)` (fallback `e_mm = e_txt`, `modality_flag = 0` khi thiếu ảnh).
  - Nén vào CatBoost qua **`SVD-32`**, **`OOF Ridge`** (`e_mm`, `e_txt`, `Dual TF-IDF`), **`All-Season Dense Cosine KNN-30` (`κ=0`)**, **`Text-Only KNN-30`**, và **`NW-vs-Trap Centroid Margin`**.
- **Đặc trưng ảnh nhẹ (PIL):** `vis_resolution_mp`, `vis_aspect_ratio`, `vis_brightness_mean`, `vis_bg_clutter_score`, `cos_img_txt`, `modality_flag`.
- **Metadata Pre-Sale SHEIN & Giá:** `ref_price_usd`, `log_price`, `price_band_cat`, `shein_discount_pct`, `shein_n_sizes`, `shein_n_colors`, `shein_n_gallery_imgs`, `brand_cat`, `cat_v4` (`APPAREL_FIRST_CATEGORY`), `50` cờ thuộc tính `MULTI`.
- **TUYỆT ĐỐI LOẠI KHỎI `X`:** `shein_rating`, `shein_review_count` (post-launch), và mọi cột hậu bán hàng (`orders`, `refund_count`, `margin_usd`, `shops`, `don_dau_gmt7`, `active_span_days`).

### 2.3 Kiến trúc 2 Động cơ (`Final_Score = Evergreen_Base × Seasonal_Lift`)
- **Engine A — 3-Head CatBoost + Isotonic Calibration:**
  - Head 1 (`cb_cls`): xác suất `y_net_winner` (`orders >= 3`, `net_orders >= 2`, `effective_refund_rate_pct < 28%`) + 5-fold OOF `IsotonicRegression(0.02, 0.92)`.
  - Head 2 (`cb_prof`): `log1p(max(0, net_profit_total_usd))`.
  - Head 3 (`cb_ret`): tỷ lệ hoàn dự báo `effective_refund_rate_pct / 100`.
- **Engine B — Temporal Year-Invariant v5.0 (`LEAD_TIME_DAYS = 18`, `HARD_CUTOFF_DAYS = 14`, `k = 0.60`):**
  - Nhãn chuẩn hóa theo tháng `RankPct_m` (chống nhiễu tăng trưởng sàn `26.6×` shop / `128×` đơn).
  - **Bounded Circular von Mises KNN** (`|Δ_circ| <= 65 ngày, κ = 6`, chỉ so ngày-tháng bỏ qua năm) + **OOF Ridge Kronecker** (`SVD_32 ⊗ Fourier 6-d`) → `S_KBT` đã trừ `r_knn_all`.
  - **External Prior (`S_Prior`):** Same-Modality `z_align_txt(e_txt)` trên 10 dịp lễ Mỹ + Google Trends 52 tuần lọc đúng tháng bán.
  - **Dual OOD Gate + Empirical Bayes `α(W)`:** Q1 (T1–T3, DB trống) tự bật `α = 0` dùng External Prior; Q2–Q4 & năm sau khi DB dày lên tự chuyển sang học từ lịch sử KBT.

**Top 10 Feature Importances (Engine A Multimodal v5.0):**
`#1 emb_knn_nw (5.84)` · `#2 emb_knn_max_sim (5.75)` · `#3 shein_n_sizes (4.51)` · `#4 emb_knn_top5_sim (3.92)` · `#5 ridge_tfidf_nw (3.19)` · `#6 ridge_emb_nw (2.97)` · `#7 txt_knn_nw (2.49)` · `#8 vis_resolution_mp (2.44)` · `#9 emb_knn_prof (2.40)` · `#10 ridge_emb_prof (2.29)`.

---

## 3. Test Cái Gì? Bao Gồm Những Gì?

### 3.1 Lớp Test 1 (Chính): Frozen Multi-Stratified Test `1,500` có Thời gian (`0%` trùng `norm_name`)
- **Cách chia:** Khóa cứng **`1,500` thiết kế Test** (`5.3%`) tách riêng khỏi **`26,983` thiết kế Train** (`94.7%`), phân tầng đồng thời theo `(first_order_month × y_net_winner × cat × price_band)`.
- **Kiểm toán độ cân bằng phân phối Train vs Test (Distribution Audit):**
  - `Net Winner %`: lệch `0.66%` · `Có ảnh %`: lệch `0.26%` · `Dải giá`: max lệch `0.23%` · `Ngành hàng`: max lệch `0.68%` · **`Tháng ra đơn (T4–T12)`: max lệch chỉ `0.59%`** (T5: `2.71% vs 2.87%`, T7: `11.09% vs 11.07%`, T10: `19.33% vs 19.47%`, T11: `16.78% vs 16.60%`, T12: `16.97% vs 17.13%`).
- **Quy mô thật của tập Test `1,500`:** `275` Net Winners (`18.3%`), `4,297` đơn hàng, `\$139,849` doanh thu gộp, `\$63,231` lãi ròng, hoàn TB `14.1%`.

### 3.2 Lớp Test 2: Entity-Grouped Holdout `1,500` (Đo tiến hóa từng nâng cấp)
- So sánh trực tiếp cùng một khung Holdout `1,500` giữa **v4.0 (Text-Only cũ)** → **v5.0 Text-Only + SHEIN Metadata** → **v5.0 Multimodal (Ảnh + Text)**.

### 3.3 Lớp Test 3: 3-Fold Expanding-Window Temporal Backtest (Embargo 30 ngày)
- Mô phỏng nghiêm ngặt dự báo tương lai (cấm nhìn dữ liệu sau `train_end`, bỏ trống 30 ngày Embargo, refit toàn bộ KNN/SVD/CatBoost bên trong từng Fold):
  - **Fold 1 (T9):** Train `5,664` (`≤ 01/08`) → Embargo T8 → Test **`3,658`** mã mới T9.
  - **Fold 2 (T10 — Halloween):** Train `9,245` (`≤ 31/08`) → Embargo T9 → Test **`5,507`** mã mới T10.
  - **Fold 3 (T11 — BFCM/Đông):** Train `13,058` (`≤ 01/10`) → Embargo T10 → Test **`4,778`** mã mới T11.

---

## 4. Kết Quả Performance Chi Tiết

### 4.1 Kết quả trên Frozen Multi-Stratified Test `1,500` (có Thời gian)
- **`NDCG@50`:** Engine A (phi thời gian) `0.2338` → **v5.0 Multimodal + Thời gian `0.2616` (`+0.0278` — vượt ngưỡng Go-Live `> +0.02`)**.

| Mức chọn (% SP của 1,500 Test) | Vồ được Net Winner (vs Random) | Số đơn (% tổng · vs Random) | Doanh thu gộp (% tổng · vs Random) | Lãi ròng (% tổng · vs Random) | Hoàn TB | Trái mùa |
|---|---:|---:|---:|---:|---:|---:|
| **Top 50 (`3.3%` SP)** | **`29/50`** (`58.0%` · **`3.16×`**) | **`436`** (`10.1%` · **`3.04×`**) | **`\$13,650`** (`9.8%` · **`2.93×`**) | **`\$6,150`** (`9.7%` · **`2.92×`**) | **`9.2%`** | **`0.0%`** |
| **Top 100 (`6.7%` SP)** | **`48/100`** (`48.0%` · **`2.62×`**) | **`819`** (`19.1%` · **`2.86×`**) | **`\$25,633`** (`18.3%` · **`2.75×`**) | **`\$11,282`** (`17.8%` · **`2.68×`**) | **`8.5%`** | **`0.0%`** |
| **Top 200 (`13.3%` SP)** | **`78/200`** (`39.0%` · **`2.13×`**) | **`1,258`** (`29.3%` · **`2.20×`**) | **`\$39,576`** (`28.3%` · **`2.12×`**) | **`\$17,900`** (`28.3%` · **`2.12×`**) | **`9.4%`** | **`0.0%`** |

*(So với Random Top 50 chỉ được `9.2` NW và `\$2,108` lãi ròng, v5.0 lời thêm **`+\$4,042` mỗi 50 mã**, giảm tỷ lệ hoàn từ `14.1%` xuống `8.5–9.2%`, và giảm hàng trái mùa từ `12–15%` xuống **`0.0%`**).*

### 4.2 Tiến hóa mô hình trên Holdout `1,500` (v4.0 → v5.0 Text-Only → v5.0 Multimodal)

| Chỉ số (Holdout 1,500) | v4.0 cũ | v5.0 Text-Only + SHEIN Meta | **v5.0 Multimodal (Ảnh + Text)** | Tổng cải thiện vs v4.0 |
|---|---:|---:|---:|---:|
| **ROC-AUC (Net Winner)** | `0.6700` | `0.7203` | **`0.7447`** | **`+0.0747` (+7.5%)** |
| **Spearman (Lãi thật)** | `+0.2303` | `+0.2642` | **`+0.2870`** | **`+24.6%`** |
| **Top 50 Net Winners** | `24/50` (`2.44×`) | `31/50` (`3.23×`) | **`36/50` (`72%` · `3.80×`)** | **`+12` mẫu thắng** |
| **Top 50 Lãi thật** | `\$5,594` (`2.26×`) | `\$8,562` (`3.92×`) | **`\$9,380` (`4.20×`)** | **`+67.7%`** |
| **Top 100 Lãi thật** | `\$9,464` | `\$13,463` | **`\$15,007`** | **`+58.6%`** |

### 4.3 Kết quả 3-Fold Expanding-Window Backtest (Multimodal v5.0, `k = 0.60`, Embargo 30d)

| Fold | Train / Val | `NDCG@50` (Engine A → v5.0) | Top 50 Lãi 30d (Engine A → v5.0) | Top 50 NW (Lift) | Trái mùa (A → v5.0) |
|---|---|---:|---:|---:|---:|
| **Fold 1 (T9/2026)** | `5,664` / `3,658` | `0.0865 → 0.1264` (**`+0.0399`**) | `\$5,720 → \$5,793` (**`3.25×`**) | `24/50` (`3.08×`) | `26.0% → 0.0%` |
| **Fold 2 (T10/2026)** | `9,245` / `5,507` | `0.0758 → 0.0484` (`-0.0274`) | `\$3,481 → \$2,831` (`1.67×`) | `28/50` (`3.72×`) | `18.0% → 0.0%` |
| **Fold 3 (T11/2026)** | `13,058` / `4,778` | `0.3232 → 0.3500` (**`+0.0268`**) | `\$4,594 → \$5,615` (**`2.88×`**, `+22%`) | `20/50` (`2.19×`) | `12.0% → 0.0%` |

### 4.4 Kết quả Live Infer Top 50 (`as_of = 2026-12-30` → Cửa sổ **Valentine 2027: `2027-01-17 → 2027-02-16`**)
- **Pool:** `5,149` SKUs (`99.67%` có ảnh) → qua Gate & Dedup (`0.78 / 22%`) còn `765` ứng viên sạch → xuất Top 50.
- **Portfolio Mix:** `25` Evergreen Core (`50%`) · `18` Rising Seasonal (`36%`) · `7` Breakout Micro-Trend (`14%`), trải đều 9 ngành hàng (`Áo: 11`, `Nội y/đồ ngủ: 11`, `Khác: 6`, `Quần: 5`, `Bộ đồ: 4`, `Chân váy: 4`, `Bodysuit: 4`, `Váy liền: 3`, `Jumpsuit: 2`).
- **Chất lượng trung bình Top 50:** `P_win_cal = 71.0%` · Rủi ro hoàn dự báo `11.1%` · Từ khóa GT kích hoạt đúng mùa: `23 / 26`.

---

## 5. Thời Gian Infer Ước Tính (Đo Thực Tế Trên Máy Hiện Tại — CPU 6 Luồng)

| Kịch bản vận hành | Cho `1,000` sản phẩm | Cho `5,000` sản phẩm | Ghi chú kỹ thuật |
|---|---:|---:|---|
| **1. Đã có cache embedding `.npz`** *(đổi ngày `--as-of` / chạy lại Top 50)* | **`~6.1 giây`** | **`~31.5 giây`** *(đo thực tế)* | Chấm điểm Engine A×B + Dedup + Portfolio + xuất HTML |
| **2. Lô sản phẩm MỚI TINH (Full Multimodal Ảnh + Text)** | **`~3.4 phút`** | **`~17.0 phút`** | Gồm: Tải ảnh `7.5s` (`135 img/s`) + Encode Text `40s` (`25/s`) + Encode Ảnh `2.6 phút` (`6.4 img/s`) + Chấm điểm `6s` |
| **3. Lô sản phẩm MỚI TINH (Text-Only nhanh)** | **`~46 giây`** | **`~3.8 phút`** | Dùng fallback `e_mm = e_txt`, bỏ bước encode ảnh |
| **Chi phí API** | **`\$0`** | **`\$0`** | Chạy 100% local offline (chỉ tốn SerpAPI nếu refresh Google Trends tuần) |

---

## 6. Danh Sách File Sản Phẩm & Lệnh Chạy Nhanh

- **Gallery Top 50 Multimodal Valentine 2027:** `C:\dataproduct\KBTBridgeTrain_v5\infer_top50_v5_mm_gallery.html`
- **Model Production Multimodal:** `C:\dataproduct\KBTBridgeTrain_v5\v5_mm_temporal_bundle.pkl`
- **Multimodal Embeddings (`33,632` SKUs):** `C:\dataproduct\KBTBridgeTrain_v5\embeddings_v5_multimodal.npz`
- **Báo cáo & CSV Test:**
  - `C:\dataproduct\KBTBridgeTrain_v5\frozen_test_1500_scored.csv` & `frozen_test_1500_report.json`
  - `C:\dataproduct\KBTBridgeTrain_v5\backtest_v5_mm_report.json`
  - `C:\dataproduct\KBTBridgeTrain_v5\test_set_v5_mm_oct2026_scored.csv` & `test_set_v5_mm_nov2026_scored.csv`
  - `C:\dataproduct\KBTBridgeTrain_v5\infer_v5_mm_all_scored.csv` & `infer_v5_mm_top50.json`

### Lệnh chạy Infer theo bất kỳ ngày nào (`--as-of YYYY-MM-DD`)
```powershell
Set-Location C:\dataproduct
.\.venv\Scripts\python.exe -u -X utf8 KBTBridgeTrain_v5\infer_v5_top50.py --as-of 2026-12-30 --bundle KBTBridgeTrain_v5\v5_mm_temporal_bundle.pkl --emb-npz KBTBridgeTrain_v5\embeddings_v5_multimodal.npz --tag v5_mm
Start-Process C:\dataproduct\KBTBridgeTrain_v5\infer_top50_v5_mm_gallery.html
```
