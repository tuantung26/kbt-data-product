# Tài Liệu Kiến Trúc & Giải Pháp Kỹ Thuật — Nhánh `KBT-TrendPulse` (v3)

> **Đối tượng đọc:** Kỹ sư phần mềm (Backend / Frontend / Fullstack / Data Engineer) chưa có nền tảng chuyên sâu về AI/ML.  
> **Mục tiêu:** Trình bày rõ luồng hệ thống làm được gì, giao ước Đầu vào / Đầu ra, kiến trúc pipeline 3 tầng, vai trò từng thuật toán & module trong codebase, kết quả benchmark và ranh giới triển khai hiện tại.

---

## 0. Luồng hệ thống

`KBT-TrendPulse` giúp sàng lọc từ **vài nghìn sản phẩm thời trang nữ đầu vào (vd: 2.000–5.000 SKU)** để chọn ra **~100 sản phẩm tiềm năng nhất (Top-100)** nên thử bán trên TikTok Shop US.

```text
Vài nghìn sản phẩm ứng viên (vd: 2.000–5.000 SKU)
      ↓
Lọc trùng, lỗi, rủi ro và hàng trái mùa
      ↓
ML chấm điểm nhu cầu và nguy cơ hoàn
      ↓
Bổ sung Google Trends, mùa vụ và tốc độ bán SHEIN US
      ↓
Tạo hồ sơ giải thích cho từng sản phẩm
      ↓
Chọn Top-100 đa dạng theo danh mục và thương hiệu (cấu hình linh hoạt Top-K)
```

Hệ thống ưu tiên **đơn ròng sau hoàn**, không chỉ tổng số đơn. Đầu vào chính là tập vài nghìn SKU (tên và giá sản phẩm; có thể thêm mã sản phẩm, danh mục, ảnh, giá vốn và ngày dự kiến bán). Đầu ra là danh sách **~100 sản phẩm đề xuất** (Top-K cấu hình được) kèm điểm số, rủi ro hoàn, thời điểm bán, cảnh báo và lý do đề xuất.

> Pipeline hiện tại không crawl hoặc phân tích video. Dữ liệu Fashion-Vault được crawl riêng vào `data_crawl/`, sau đó ingestor mới nạp vào TrendPulse.

---

## 1. Ba bước xử lý chính

### Bước 1 — Lọc an toàn

Chuẩn hóa tên và thuộc tính, gộp sản phẩm trùng, loại mẫu dưới ngưỡng kinh tế, rủi ro cao hoặc không còn đúng mùa bán.

### Bước 2 — Chấm điểm

Các mô hình ML dự đoán khả năng tạo đơn ròng và rủi ro hoàn. Google Trends, mùa vụ và tốc độ bán SHEIN US chỉ đóng vai trò tín hiệu bổ sung, có kiểm tra độ mới và độ phủ.

### Bước 3 — Chọn danh sách cuối

Hệ thống tạo hồ sơ bằng chứng, áp dụng policy guard, rồi chọn Top-K có điểm tốt và không bị tập trung quá nhiều vào một danh mục hoặc thương hiệu.

---

## 2. Kiến trúc kỹ thuật

Ba tầng tương ứng là **lọc an toàn**, **chấm điểm ML và trend**, và **ra quyết định cuối**. Chi tiết module và thuật toán nằm ở các mục sau.

```mermaid
flowchart TD
    IN["Đầu vào: Vài nghìn SKU ứng viên (vd: 2.000–5.000) + ngày as_of / target_sell_date"] --> S1

    subgraph S1 ["TẦNG 1: Trích xuất đặc trưng, Khử trùng lặp & Lọc tất định"]
        F1["Trích xuất đặc trưng NLP (~50 thuộc tính cấu trúc + chỉ số giá tương đối)"]
        F2["Gộp bản sao gần trùng (Token Jaccard + SequenceMatcher + Image dHash-64)"]
        F3["Veto học từ dữ liệu + Sàn Unit Economics + Cổng lịch Lead-Time"]
    end

    S1 --> S2

    subgraph S2 ["TẦNG 2: Chấm điểm ML đa mô hình & Phân tích chuỗi thời gian (Shortlist M)"]
        C1["K_core (~70–75% Shortlist — Mô hình lõi V2 đóng băng)<br/>Ensemble: CatBoost + RuleFit + Ridge(TF-IDF/SVD) + KNN<br/>+ Nhánh dự báo Return-Risk + Out-of-Fold Isotonic Calibration"]
        C2["K_discovery (~25–30% Shortlist — Tầng tín hiệu ngoại sinh & thời điểm)<br/>Google Trends 52 tuần (Multi-Scale Burst, YoY Lead, EXP Slope/Accel)<br/>+ Tốc độ bán SHEIN US từ Fashion-Vault (gia tốc sold_7d / sold_30d)"]
    end

    S2 --> S3

    subgraph S3 ["TẦNG 3: Suy luận đa phương thức & Tối ưu danh mục (Chốt ~100 SKU / Top-K)"]
        L1["Tổng hợp Hồ sơ 360° (RAG: Mẫu lịch sử tương đồng, Luật, Unit Economics, Ảnh)"]
        L2["Multimodal LLM Judge (Phản biện 2 chiều, temp=0.0) + Deterministic Policy Guard"]
        L3["Tối ưu đa dạng hóa danh mục (Giới hạn tỷ trọng danh mục & thương hiệu)"]
    end

    S3 --> OUT["Đầu ra: Danh mục Top-K + Hồ sơ kiểm toán & Run Logs"]
```

> **Phạm vi runtime hiện tại:** Pipeline không ingest hoặc phân tích dữ liệu video. Dữ liệu Fashion-Vault được crawl qua `search_shein_us` và lưu vào `data_crawl/`; `get_hot_trends_summary` được lưu làm dữ liệu tham khảo/audit nhưng hiện chưa được nối trực tiếp vào feature hoặc scoring của TrendPulse.

### Luồng crawl và nạp dữ liệu thực tế

```text
fashion-vault MCP (crawl thủ công)
├── get_hot_trends_summary
│   └── data_crawl/raw/trends/*.json
│       └── tham khảo/audit; chưa đi vào model scoring
└── search_shein_us theo keyword
    └── data_crawl/raw/products/*.json
        └── data_crawl/normalized/products_*.json
            └── Agent/fashion_vault_ingestor.py
                ├── deduplicate theo SHEIN code
                ├── tính sold velocity và lọc Safe Anchor
                ├── tải ảnh nếu được bật
                └── Agent/cache/fashion_vault_hot_shein.json
                    └── TrendPulse/live inference đọc làm market evidence
```

`fashion_vault_ingestor.py` hiện **không tự gọi MCP**; nó đọc file normalized mới nhất. Scheduler/crawler định kỳ cũng chưa được triển khai trong repository, nên việc cập nhật `data_crawl/` hiện là bước vận hành riêng.

Các tool video (`list_vault_videos`, `get_video_product`, `find_similar_shein_products`) không thuộc luồng crawl hiện tại và không được gọi.

---

### Chi tiết kỹ thuật từng tầng và ánh xạ Codebase

#### Stage 1: Tiền xử lý, Khử trùng lặp & Sàng lọc Tất định
*Module chính:* [recommend_engine.py](file:///c:/dataproduct/recommend_engine.py), [Agent/dossier_builder.py](file:///c:/dataproduct/Agent/dossier_builder.py), [Agent/visual_feature_extractor.py](file:///c:/dataproduct/Agent/visual_feature_extractor.py)

1. **Structured Feature Extraction:** Trích ~50 thuộc tính nhị phân từ tiêu đề sản phẩm (chất liệu, độ dài, phom dáng, kiểu tay/cổ, dịp mặc, màu sắc, số món) cùng các biến chuẩn hóa giá (`log_price`, `price_rel_cat`, `price_z_cat`).
2. **Near-Duplicate Collapse:** Loại bỏ bản sao cùng thiết kế nhưng khác brand/listing bằng kết hợp `Token Jaccard + SequenceMatcher` trên tiêu đề chuẩn hóa và `dHash-64` (perceptual image hash, Hamming distance) khi có ảnh local.
3. **3-Tier Policy & Pre-Filter (`HARD_BLOCK` / `RISK_PENALTY` / `MANUAL_REVIEW`):**
   - **Data-Driven Veto:** Học tự động từ dữ liệu Train các cụm có xác suất thắng ròng gần 0% hoặc tỷ lệ hoàn vượt ngưỡng an toàn (không hard-code cảm tính).
   - **Unit Economics Guard:** Tính toán `platform_fee_usd`, `return_handling_cost_usd`, ngưỡng hòa vốn theo `source_cost_usd` (khi có) hoặc ước lượng `cost_ceiling` (khi thiếu giá vốn); tự động `HARD_BLOCK` nếu giá bán dưới sàn hòa vốn (`<$12` đồ đơn / `<$15` bộ nhiều món).
   - **Lead-Time Calendar Gate:** Loại bỏ sản phẩm mùa vụ đã hết cửa sổ bán trước khi hàng tới kho (`sell_window_remaining_days <= 0`).

---

#### Stage 2: Hội đồng Mô hình Học máy (V2 Ensemble) & Phân tích Chuỗi thời gian
*Module chính:* [recommend_engine.py](file:///c:/dataproduct/recommend_engine.py), [Agent/time_features.py](file:///c:/dataproduct/Agent/time_features.py), [Agent/trend_updater.py](file:///c:/dataproduct/Agent/trend_updater.py), [Agent/fashion_vault_ingestor.py](file:///c:/dataproduct/Agent/fashion_vault_ingestor.py)

Thay vì trộn trực tiếp tín hiệu ngoại sinh vào trọng số mô hình lõi, Stage 2 áp dụng kiến trúc **Two-Bucket Funnel**. Tỷ lệ ~70–75% `K_core` và ~25–30% `K_discovery` là định hướng thiết kế; tỷ lệ thực tế phụ thuộc vào `shortlist_k`, `k_core`, veto, matching và cấu hình ablation của từng run, không phải invariant được enforce ở mọi lần chạy:

##### A. `K_core` — Frozen V2 Ensemble Backbone (Đánh giá chất lượng nội tại)
Kết hợp nhiều họ mô hình khác nhau để giảm phương sai và tận dụng cả dữ liệu bảng (tabular), văn bản (text) và tương đồng cục bộ:
- **CatBoost (Gradient Boosted Decision Trees):** Học tương tác phi tuyến giữa các biến phân loại (`danh_muc`, `thuong_hieu`, `khoang_gia`, biến tương tác `dm_x_mat`, `dm_x_dip`), văn bản (`clean_text`) và ~50 thuộc tính nhị phân. Xử lý native giá trị `NaN`.
- **RuleFit Linear Ranker:** Tạo không gian luật kết hợp 1–2 điều kiện từ dữ liệu Train và huấn luyện mô hình tuyến tính có chính quy hóa để vừa chấm điểm vừa xuất luật giải thích được (`IF ... THEN ...`).
- **Ridge Regression trên TF-IDF + Truncated SVD:** Nén biểu diễn từ/ký tự của tiêu đề để dự đoán tín hiệu `net_orders` và `return_rate` thuần từ ngữ nghĩa văn bản (out-of-fold để tránh data leakage).
- **K-Nearest Neighbors (KNN Retrieval):** Tìm các sản phẩm tương đồng nhất trong tập Train theo độ tương đồng cosine văn bản + khoảng cách giá, cung cấp đặc trưng định lượng (`knn_nw_prob`, `knn_ret_eb`) và dẫn chứng đối chiếu cho Stage 3.
- **Dedicated Return-Risk Head & Out-of-Fold Isotonic Calibration:** Mô hình hồi quy dự báo riêng xác suất hoàn hàng; đầu ra phân loại được hiệu chỉnh bằng `5-Fold Train-OOF Isotonic Regression` (cải thiện Brier score từ `0.1608` xuống `0.1084`) để điểm phản ánh đúng xác suất thực.
- **Visual ML Hook (`Agent/visual_feature_extractor.py` — Missingness-Safe):** Thiết kế 2 tầng sẵn sàng cho dữ liệu ảnh:
  - *Tầng 1 (Frozen feature extraction):* `PIL` metadata + `dHash-64` + hook `OpenCLIP ViT-B-32` / `Marqo-FashionSigLIP` (CPU-only, cache incremental vào `Agent/cache/visual_embeddings.parquet`) để trích 6 contrastive probes và độ tương đồng Train-only (`vis_sim_nw_centroid`, `vis_knn5_nw_prob`).
  - *Tầng 2 (Auto-Gated Tabular Head):* Mọi mẫu thiếu ảnh mang `has_image = 0` và toàn bộ `vis_* = np.nan` (không điền `0.0`). Chỉ tự động bật đưa vào `CatBoost` khi tập Train có đủ `>= 200` ảnh và vượt qua ablation test; dưới ngưỡng này V2 được giữ đóng băng bit-for-bit.

##### B. `K_discovery` — Forward-Looking Time Analysis & External Velocity
Chịu trách nhiệm cứu các SKU nằm ngoài `K_core` nhưng có tín hiệu cầu đang lên tại cửa sổ bán tương lai:
- **Target-Window Forward Shift & 12-Month Calendar ([Agent/time_features.py](file:///c:/dataproduct/Agent/time_features.py)):** Dịch toàn bộ đặc trưng thời gian sang `t_target` (`target_week_sin/cos`, `days_to_next_major_holiday`, `sell_window_remaining_days`, `lead_time_decay_factor`) phủ 7+ chu kỳ bán lẻ Mỹ quanh năm; đồng thời cấp trực tiếp 5 đặc trưng này cho mô hình `HistGradientBoostingRegressor` ở Module 3 Backtest.
- **Google Trends 52-Week Time-Series Signals ([Agent/trend_updater.py](file:///c:/dataproduct/Agent/trend_updater.py)):**
  - *G_core Attribute Matching:* Chỉ ghép từ khóa Google Trends khớp danh mục và không xung đột chất liệu đặc thù (ví dụ không ghép keyword *mesh* cho áo cotton thường).
  - *Multi-Scale Burst (4w/8w/16w):* Trung bình điều hòa có trọng số đo mức bùng nổ đa khung thời gian.
  - *52w YoY Seasonal Lead:* Tính tỷ số cầu của cửa sổ 3–6 tuần tới năm ngoái (`yoy_future_demand_ratio`) và khoảng cách tới đỉnh mùa vụ (`yoy_future_peak_weeks`).
  - *Trajectory Slope & Acceleration:* Làm mượt chuỗi bằng Exponential Smoothing (`α = 0.35`), tính `slope_4w`, `slope_8w` và gia tốc `accel_4w_vs_8w = slope_4w - slope_8w`.
  - *State Machine 4 Pha + Khóa `CONFLICT`:* Phân loại theo thứ tự ưu tiên cứng: `CONFLICT` (`relative_burst_vs_category <= -1.0` → cưỡng chế `bonus = 0.0`) → `PEAKING` (burst cao nhưng giảm tốc hoặc YoY sắp rơi → `bonus = 0.0`) → `EMERGING` (mở discovery bonus) → `FADING` / `CLASSIC_EVERGREEN`.
- **KBT MCP snapshot:** Nguồn nội bộ riêng, được nạp từ `data/kbt_mcp_export/`; có thể cung cấp safe keywords/products và shop intelligence. `Vel_MCP_safe` chỉ đóng góp discovery bonus khi ablation/run bật nó và vượt freshness/coverage guard.
- **Hot SHEIN US Velocity ([Agent/fashion_vault_ingestor.py](file:///c:/dataproduct/Agent/fashion_vault_ingestor.py)):** Đọc dữ liệu crawl thị trường đã normalized (`data_crawl/normalized/products_*.json` — hiện có 354 mã SHEIN US duy nhất, 197 mã Safe Anchor `>= $15`), tính gia tốc `sold_7d / (sold_30d / 4.28) - 1` và chỉ cho phép đóng góp discovery khi đạt điều kiện `freshness_days <= 7` và `coverage >= 0.5`. Ingestor không tự gọi MCP; nó chỉ đọc crawl artifact mới nhất và ghi `Agent/cache/fashion_vault_hot_shein.json`.

> **Lưu ý về ablation:** `A0` bỏ TrendPulse; `A1` tắt live Google Trends; `A2` bật live Google Trends; `A3` mới bật `Vel_MCP_safe`; `A4` bật NMF anchor cho nghiên cứu. Vì vậy một nguồn có thể đã được nạp làm evidence nhưng không nhất thiết đóng góp bonus vào score ở mọi run.

---

#### Stage 3: Multimodal LLM Reasoning, Policy Guard & Portfolio Optimization
*Module chính:* [Agent/multimodal_judge.py](file:///c:/dataproduct/Agent/multimodal_judge.py), [Agent/live_infer_engine.py](file:///c:/dataproduct/Agent/live_infer_engine.py)

1. **360° Evidence Dossier (Structured RAG):** Đóng gói toàn bộ đầu ra của Stage 1 & Stage 2 thành JSON chuẩn hóa (kèm `source_provenance` 8 trường cho từng nguồn `gt`, `mcp`, `fashion_vault`, `vlm`, `economics`), **tuyệt đối không chứa nhãn thực tế** (`assert_zero_leakage()`).
2. **Judge / Structured Evidence:** Khi bật live LLM/VLM backend, thực hiện suy luận 2 chiều (`bull_case_vi` vs `bear_case_vi`) và đánh giá hình ảnh khi `has_image = True`; khi chạy mặc định offline/backtest, dùng `structured_evidence_agent` tất định và không gọi LLM. Kết quả có thể xuất `agent_delta` và `keyword_strategy` (SEO keywords, creative hooks); đây là nội dung gợi ý, không phải dữ liệu video được ingest.
3. **Deterministic Policy Guard (Anti-Hallucination Layer):**
   - LLM **không thể** override `HARD_BLOCK`.
   - Khi `has_image = False`: backend tự động gắn nhãn `live_evidence_judge_without_image`, khóa `decision != PRIORITY_TEST`, giới hạn `agent_delta <= +1.0` và cap `confidence != "high"`.
4. **Portfolio Diversification:** Chọn Top-K cuối cùng theo `final_hybrid_score` có ràng buộc giới hạn tối đa theo danh mục và thương hiệu (`max_per_category`, `max_per_brand`).

---

