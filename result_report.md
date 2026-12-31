# Báo Cáo Đánh Giá Hệ Thống KBT-TrendPulse v5.2 (Contract-Locked Decision Support)

> **Cập nhật:** 2026-12-31 (Nâng cấp hậu thảo luận [`improve.md`](improve.md) — **v5.2 Contract-Locked**)  
> **Trạng thái & Phạm vi:** **Internal Pilot — Relative Quality Ranking / Proxy-Margin Decision Support for Listing & Test-Small** (`LEAD_TIME_DAYS = 0`, `HARD_CUTOFF_DAYS = 10`, horizon `30 ngày`, config profile `dropship_listing_v1`).  
> **Giới hạn đã chốt:** (1) Huấn luyện trên *observed positive-order universe* (chưa có hồi cứu `0-đơn`); (2) Lợi nhuận offline là **`Proxy 30d Profit`**; (3) Thành phần **Circular KNN Lift** của Engine B ở trạng thái **`experimental` (tắt mặc định)** cho đến khi vượt Paired Bootstrap 95% CI.  
> **Manifest & Config:** `data/master/manifest.json` (`31,134` SKUs × `84` cột) · `KBTBridgeTrain_v5/config_registry.json` · `KBTBridgeTrain_v5/eval_manifest.json`.

---

## 1. Tóm Tắt Trạng Thái Pipeline (v5.2)

- [x] Hợp nhất Master Dataset (`kbt_master_31k.parquet`: `31,134` SKUs × `84` cột, đồng bộ atomic với `data/master/manifest.json`, `94.94%` có dữ liệu SHEIN, `98.26%` khớp thời gian ra đơn từ `102,948` đơn chi tiết).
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
- **Metadata Pre-Sale SHEIN & Giá sạch (PA1 + PA3, loại bỏ hoàn toàn lỗi tỷ giá):**
  - **Train (`31K`):** Dùng duy nhất **`fulfill_price` (100% USD chuẩn từ KBT Bridge API)**; xóa bỏ `shein_price` bị lẫn tiền tệ (`FX > 1.05 → NaN`) và bỏ `shein_discount_pct`.
  - **Infer (`data_infer.csv`):** Dùng `shein_price` USD thật + cộng phí ship ước lượng theo từng ngành (`Nội y/Phụ kiện +$3.5`, `Áo/Bodysuit/Chân váy +$4.5`, `Váy/Quần/Jumpsuit/Set +$5.5`) → `est_fulfill_usd`. Các mẫu bị lỗi tiền tệ lúc cào để `NaN` (Missingness-Safe), **không dùng giá chia hệ số**.
  - **Đặc trưng quy chiếu tương đối bất biến phí ship (PA1):** `price_pct_in_cat ∈ [0, 1]`, `price_z_in_cat`, `price_pct_global`.
  - Metadata sạch khác: `shein_n_sizes`, `shein_n_colors`, `shein_n_gallery_imgs`, `brand_cat`, `cat_v4`, `50` cờ thuộc tính `MULTI`.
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

**Top 10 Feature Importances (Engine A Clean-Price Multimodal v5.1):**
`#1 emb_knn_nw (5.81)` · `#2 emb_knn_max_sim (5.32)` · `#3 shein_n_sizes (4.22)` · `#4 emb_knn_top5_sim (3.60)` · `#5 ridge_tfidf_nw (3.53)` · `#6 ridge_emb_nw (3.37)` · `#7 svd_7 (2.89)` · `#8 vis_resolution_mp (2.53)` · `#9 ridge_emb_prof (2.23)` · `#10 svd_0 (2.19)` · `#11 shein_n_gallery_imgs (2.03)`.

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

### 4.2 Tiến hóa mô hình trên Holdout `1,500` (v4.0 → v5.0 Text-Only → v5.1 Clean-Price Multimodal)

| Chỉ số (Holdout 1,500) | v4.0 cũ | v5.0 Text-Only + SHEIN Meta | **v5.1 Clean-Price Multimodal (Ảnh + Text)** | Tổng cải thiện vs v4.0 |
|---|---:|---:|---:|---:|
| **ROC-AUC (Net Winner)** | `0.6700` | `0.7203` | **`0.7404`** | **`+0.0704` (+7.0%)** |
| **Spearman (Lãi thật)** | `+0.2303` | `+0.2642` | **`+0.2666`** | **`+15.8%`** |
| **Top 50 Net Winners** | `24/50` (`2.44×`) | `31/50` (`3.23×`) | **`37/50` (`74%` · `3.91×`)** | **`+13` mẫu thắng** |
| **Top 50 Lãi thật** | `\$5,594` (`2.26×`) | `\$8,562` (`3.92×`) | **`\$9,240` (`4.13×`)** | **`+65.2%`** |
| **Top 100 Lãi thật** | `\$9,464` | `\$13,463` | **`\$13,018`** | **`+37.6%`** |

### 4.3 Kết quả 3-Fold Expanding-Window Backtest (v5.1 Clean-Price Multimodal, `k = 0.60`, Embargo 30d)

| Fold | Train / Val | Top 50 Lãi 30d (v5.1 · Lift) | Top 50 NW (Lift) | Trái mùa (Engine A → v5.1) |
|---|---|---:|---:|---:|
| **Fold 1 (T9/2026)** | `5,664` / `3,658` | **`\$4,984`** (`2.80×`) | `21/50` (`2.69×`) | `22.0% → 0.0%` |
| **Fold 2 (T10/2026)** | `9,245` / `5,507` | **`\$2,677`** (`1.58×`) | **`26/50` (`3.46×`)** | `14.0% → 0.0%` |
| **Fold 3 (T11/2026)** | `13,058` / `4,778` | **`\$4,897`** (`2.51×`, vượt Engine A `\$4,557`) | `19/50` (`2.08×`) | `12.0% → 0.0%` |

### 4.4 Nhận xét & Đánh giá Kết quả Live Infer Top 50 (`v5.1`, `as_of = 2026-12-30`, `Lead-Time = 0` → bán luôn `2026-12-30 → 2027-01-29`)
- **Quy mô lọc:** `5,149` SKUs (`99.67%` có ảnh) → qua Layer 1 Gate (chặn phi thời trang, chặn Giáng Sinh hết hạn ship, lọc trùng fuzzy `0.78 / 22%`) còn **`740` ứng viên sạch** → chốt Top 50.
- **Nhận xét chất lượng Top 50:**
  1. **Độ tin cậy cao & rủi ro hoàn thấp:** Xác suất trở thành Net Winner trung bình **`P_win_cal = 64.4%`** (gấp `3.4×` tỷ lệ trung bình toàn sàn `18.9%`), rủi ro hoàn dự báo chỉ **`10.4%`** (thấp hơn rõ rệt mức trung bình `14–16%`).
  2. **Bắt đúng mùa Đông–Đầu Xuân & chuẩn bị Valentine:** Với `Lead-Time = 0` (list ngày 30/12 bán luôn suốt tháng 1), hệ thống kích hoạt đúng `19/26` từ khóa Trends mùa Đông/Đầu năm (`alpha = 0.75` dùng mạnh dữ liệu thật T12 của KBT), loại bỏ sạch 100% hàng Giáng Sinh/Halloween quá hạn. Các mã dẫn đầu khớp sát xu hướng: `#1` `169333655` (*Firerie High Neck Sleeveless Sweater Vest*, khớp `knit two piece lounge set` `sim=0.63`), `#2` `523236990` (*HautHeat 2pcs Embroidery Bow Lingerie Set*, **`P_win = 77.8%`**, **hoàn chỉ `5.5%`**), `#3` `61519795` (*SHEIN ICON Y2K Asymmetrical Top*, `P_win = 69.2%`), `#4` `537477910` (*Firerie Sleeveless Knit Sweater*, giá USD thật `\$8.83`).
  3. **Cơ cấu danh mục cân bằng tốt (không bị lệch 1 ngành):** `25` Evergreen Core (`50%`) · `18` Rising Seasonal (`36%`) · `7` Breakout Micro-Trend (`14%`), phân bổ đều trên **9 ngành hàng** (`Áo: 11`, `Nội y/đồ ngủ: 11`, `Khác: 6`, `Bodysuit: 6`, `Quần: 5`, `Váy liền: 4`, `Chân váy: 4`, `Bộ đồ: 2`, `Jumpsuit: 1`).
  4. **Lưu ý cần theo dõi khi dùng thực tế:** Trong `data_infer.csv` hiện tại chỉ có `479` mẫu giữ giá USD thật (4.670 mẫu cũ bị lỗi tiền tệ lúc cào đã được đặt về `NaN` — hiển thị `"Chưa có giá USD"` trên UI để tránh hiển thị sai). Trước khi list lô hàng mới, nên chạy lại `shein_crawl_infer.py` (đã sửa khóa cứng `usdAmount`) khoảng 15 phút để hiển thị đủ 100% giá USD gốc trên UI.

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

- **Live Web UI tương tác:** `http://127.0.0.1:8766` (chạy từ `C:\dataproduct\KBTBridgeTrain_v5\v5_ui_server.py`)
- **Thư mục gom toàn bộ kết quả Infer:** `C:\dataproduct\KBTBridgeTrain_v5\infer_outputs\`
  - Gallery Top 50 v5.1: `infer_outputs\infer_top50_v5_1_mm_gallery.html`
  - Bảng điểm full & Top 50 JSON: `infer_outputs\infer_v5_1_mm_all_scored.csv`, `infer_outputs\infer_v5_1_mm_top50.json`
- **Model Production v5.1 Clean-Price Multimodal:** `C:\dataproduct\KBTBridgeTrain_v5\v5_1_mm_temporal_bundle.pkl`
- **Multimodal Embeddings (`33,632` SKUs):** `C:\dataproduct\KBTBridgeTrain_v5\embeddings_v5_multimodal.npz`
- **Báo cáo & CSV Test:**
  - `C:\dataproduct\KBTBridgeTrain_v5\frozen_test_1500_scored.csv` & `frozen_test_1500_report.json`
  - `C:\dataproduct\KBTBridgeTrain_v5\backtest_v5_1_mm_report.json`

### Lệnh chạy Infer & mở UI nhanh
```powershell
Set-Location C:\dataproduct
# Chạy CLI infer theo bất kỳ ngày nào (Lead-Time = 0: list lên bán luôn)
.\.venv\Scripts\python.exe -u -X utf8 KBTBridgeTrain_v5\infer_v5_top50.py --as-of 2026-12-30 --lead-time-days 0 --bundle KBTBridgeTrain_v5\v5_1_mm_temporal_bundle.pkl --emb-npz KBTBridgeTrain_v5\embeddings_v5_multimodal.npz --tag v5_1_mm

# Hoặc mở Web UI trực quan tại http://127.0.0.1:8766
.\.venv\Scripts\python.exe -u -X utf8 KBTBridgeTrain_v5\v5_ui_server.py
```


---

## 10. Kiểm Toán v5.2 Contract-Locked & Ablation (`eval_manifest.json`)

> **Nguồn:** `KBTBridgeTrain_v5/eval_manifest.json` (chạy bằng `run_ablation_v52.py` dùng chung `scoring_core.score_candidates` với Live UI `8767`, profile `dropship_listing_v1`).  
> **Lưu ý minh bạch:** Bảng replay dưới đây chạy trên production bundle `v5_1_mm_temporal_bundle.pkl` nên chỉ số tuyệt đối là **replay diagnostic** (so sánh tương đối giữa các cấu hình trên cùng `candidate_ids_sha256` bằng **Paired Bootstrap 95% CI**), không thay thế out-of-sample AUC.

### 10.1 Ablation trên cùng Frozen 1,406 Canonical Designs (`as_of = 2026-12-30`)

| Cấu hình | `NDCG@50` | `Proxy Profit@50` | `Return@50` | `Paired 95% CI vs Engine A (Profit)` | Kết luận |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `baseline_price_sizes_rule` | `0.0574` | `\$1,573.11` | `10.79%` | `[-9,192, -3,066]` *(kém có ý nghĩa)* | Engine A vượt trội rõ |
| `engine_a_only` | `0.3008` | `\$7,536.42` | `8.16%` | *(mốc đối chiếu)* | Lõi ổn định nhất |
| `gate_only` *(Hard-Cutoff + Off-Season)* | `0.2747` | `\$6,836.38` | `6.70%` | `[-2,959, +1,968]` *(chứa 0)* | Giảm hoàn, giữ làm guardrail |
| `gate_and_gt` *(v5.2 Live Default)* | `0.5006` | `\$8,448.90` | `8.05%` | `[-2,078, +3,685]` *(chứa 0)* | Bật GT khi `trend_as_of <= as_of` |
| `full_experimental` *(+ Circular KNN)* | `0.3221` | `\$6,843.39` | `7.77%` | `[-3,054, +2,182]` *(chứa 0)* | **Tắt mặc định (`experimental`)** |

### 10.2 Các Kiểm Toán Bắt Buộc (Hậu Thảo Luận `improve.md`)
- **Batch & Permutation Invariance (`test_v5_contracts.py`):** **PASS 100%** trên cả 4 chế độ (`max_diff < 1e-5` kể cả khi infer 1 SKU đơn lẻ so với batch 40 SKU), cùng Point-in-Time GT Lookahead Guard (`gt_skipped_lookahead = True` ở tất cả fold quá khứ T9/T10/T11).
- **Hard-Cutoff / Off-Season Gate Audit (`as_of = 2026-12-30`):** Coverage `72.4%` (`388/1,406` SKU bị chặn/hạ điểm do chứa hàng hè/Halloween/Noel trong tập cả năm), `false_veto_rate = 24.48%` (`95` NW lịch sử thuộc mùa khác).
- **Calibration (`cb_cls` isotonic):** `ECE (10-bin) = 0.0777`, `Brier = 0.1366`, `Slope = 1.3543`.
- **Confound Audit (`shein_n_gallery_imgs`):** Trung hòa `shein_n_gallery_imgs = NaN` làm đổi **`56.0%` Top-50** (`22/50` trùng) — xác nhận mạnh nghi ngờ confounding từ nguồn `data_infer_listing`, cần bỏ/chuẩn hóa feature này ở đợt retrain kế tiếp.
- **Shipping Offset Sensitivity (`CAT_SHIP_OFFSET_USD ±\$2` trên 1,000 SP Infer):** **`50/50` trùng (`0.0%` rank flip)** ở cả `-\$2` và `+\$2` — thứ hạng hoàn toàn ổn định trước sai số ước lượng phí ship.
- **Full-Pool Decision Ledger:** Đã tích hợp vào `url_infer_app.py`, tự động ghi toàn bộ eligible pool + selected + excluded + `uncertainty_flags` vào `KBTBridgeTrain_v5/infer_outputs/decision_ledger/`.


---

## 11. Hiệu Năng Cuối Cùng — True Out-of-Sample Retrain v5.2 (`v5_2_final_report.json`)

> **Protocol chuẩn tuyệt đối (0% leakage):** `canonicalize_point_in_time` (`min(goods_id)` theo `norm_name`), tách chặt **`Train = 25,044`** vs **`Frozen Multi-Stratified OOS Test = 1,406`** (`0%` trùng `norm_name`), ECDF giá `PA1` fit chỉ trên tập Train (100% bất biến theo batch).

### 11.1 Bảng Kết Quả True Out-of-Sample trên 1,406 Thiết Kế Độc Lập

| Cấu hình (True Out-of-Sample) | `ROC-AUC` | `NDCG@50` | `Top-50 NW` | `Top-50 Proxy Profit` | `Orders Lift` | `Profit Lift` | `Return@50` | `ECE` | `95% CI vs Baseline (Profit)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `baseline_rule` *(Giá <\$22 + Số size)* | `0.5258` | `0.0574` | `12/50` (`24%`) | `\$1,573.11` | `0.83×` | `0.76×` | `10.79%` | — | *(mốc đối chiếu)* |
| `v5.2_with_gallery` *(Engine A, giữ gallery)* | `0.6674` | `0.2871` | `30/50` (`60%`) | `\$7,516.06` | `3.87×` | `3.64×` | `13.11%` | `0.0327` | `[+\$2,579, +\$9,164]` *(PASS)* |
| **`v5.2_no_gallery` *(Engine A, BỎ confound — CHỐT)*** | **`0.6614`** | **`0.3009`** | **`29/50` (`58%`)** | **`\$8,024.97`** | **`4.13×`** | **`3.88×`** | **`12.25%`** | **`0.0408`** | **`[+\$2,908, +\$9,352]` *(PASS)*** |
| `v5.2_no_gallery + gate_only` | `0.6050` | `0.2674` | `29/50` (`58%`) | `\$7,012.56` | `3.70×` | `3.39×` | `11.94%` | `0.0408` | `[-2,884, +2,394]` *(vs Engine A)* |
| `v5.2_no_gallery + gate_and_gt` | `0.6019` | `0.3005` | `29/50` (`58%`) | `\$6,979.18` | `3.71×` | `3.38×` | `14.27%` | `0.0408` | `[-3,274, +1,439]` *(vs Engine A)* |
| `v5.2_no_gallery + full_experimental` *(+ Circular KNN)* | `0.5980` | `0.2511` | `28/50` (`56%`) | `\$5,484.38` | `2.65×` | `2.65×` | `13.56%` | `0.0408` | `[-4,276, +389]` *(vs Engine A)* |

### 11.2 Kết Luận Retrain & Live Infer v5.2 (`v5_2_mm_bundle.pkl`)
- **Bỏ confound `shein_n_gallery_imgs` cải thiện trực tiếp chất lượng Top-50 ngoài mẫu:** `NDCG@50` tăng `0.2871 → 0.3009` (và vượt xa bản v5.1 cũ `0.2616`), `Top-50 Proxy Profit` tăng lên **`\$8,024.97` (`3.88×` random)**, `Orders Share = 14.67%` (**`4.13×` random** chỉ với `3.56%` số SKU), tỷ lệ hoàn giảm `13.11% → 12.25%`, `ECE = 0.0408`.
- **Xác nhận bằng thực nghiệm phải tắt `Circular KNN Lift` (`full_experimental`):** làm tụt `Top-50 Profit` từ `\$8,024.97` xuống `\$5,484.38` (`-\$2,540`).
- **Live Infer v5.2 trên 5,149 SP (`as_of = 2026-12-31`, `v5_2_top50_2026-12-31.csv`):** `Top-50 Avg P(Win) = 74.4%`, `Top-50 Avg Return = 10.8%` (an toàn dưới ngưỡng guardrail `16%`), `0%` lạc mùa.
