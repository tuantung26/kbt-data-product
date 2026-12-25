# Tài Liệu Kiến Trúc & Giải Pháp Kỹ Thuật — Nhánh `KBT-TrendPulse` (v3)

> **Đối tượng đọc:** Kỹ sư phần mềm (Backend / Frontend / Fullstack / Data Engineer) chưa có nền tảng chuyên sâu về AI/ML.  
> **Mục tiêu:** Trình bày rõ luồng hệ thống làm được gì, giao ước Đầu vào / Đầu ra, kiến trúc pipeline 3 tầng, vai trò từng thuật toán & module trong codebase, kết quả benchmark và ranh giới triển khai hiện tại.

---

## 0. Luồng Hệ Thống Này Làm Được Gì? (Tóm Tắt Chức Năng & Đầu Vào / Đầu Ra)

**`KBT-TrendPulse` là một pipeline lọc, chấm điểm và xếp hạng sản phẩm mới trước khi nhập bán (Pre-Sale Product Selection & Demand Timing)** cho mảng thời trang nữ (nguồn SHEIN US → bán trên TikTok Shop US).

Thay vì phải rà thủ công hàng trăm đến hàng nghìn mẫu ứng viên mỗi đợt, hệ thống tự động thực hiện trọn vẹn 4 tác vụ:
1. **Lọc & xếp hạng `N` sản phẩm mới về Top-K mẫu đáng ưu tiên test nhất** (quy mô `N → Shortlist M → Top-K` cấu hình linh hoạt, ví dụ `1.000 → 100 → 30` hoặc `50 → 25 → 10`), tối ưu theo **khả năng tạo đơn ròng sau hoàn** thay vì chỉ đơn gộp.
2. **Chặn sớm rủi ro tài chính & thời điểm:** tự động loại hàng dưới sàn hòa vốn, hàng trái mùa/trễ hạn giao sang Mỹ, mẫu trùng lặp khác tên shop, và cảnh báo sớm các mẫu có nguy cơ hoàn cao (lệch size, vải mỏng/xuyên thấu).
3. **Bắt sóng xu hướng theo mốc thời gian muốn bán:** đối chiếu với chuỗi tìm kiếm Mỹ 52 tuần + tốc độ bán thực tế trên SHEIN US để cứu các mẫu đang vào pha tăng trưởng và chặn các mẫu đang ở đỉnh sắp rơi.
4. **Xuất hồ sơ giải thích 360° & gợi ý thực thi:** trả về lý do ủng hộ/phản biện, trần giá nhập tối đa để có lãi, hạn chót đặt hàng và bộ từ khóa SEO / hook video TikTok US cho từng SKU.

### Đầu vào (Input) → Đầu ra (Output) cụ thể

| Thành phần | Nội dung cụ thể | Ví dụ thực tế |
|---|---|---|
| **Đầu vào — Danh sách sản phẩm (`N` SKU)** | Bắt buộc: `title` (tên sản phẩm), `price_usd` (giá bán dự kiến).<br/>Tùy chọn: `product_code` (mã SHEIN), `category`, `brand`, `image` (ảnh sản phẩm), `source_cost_usd` (giá nhập gốc). | 500 hoặc 1.000 mẫu thời trang nữ mới lấy từ SHEIN US *(hoặc chấm lẻ 1 mẫu trực tiếp trên Dashboard Tab 7)*. |
| **Đầu vào — Mốc thời gian** | `as_of` (ngày ra quyết định) và/hoặc `target_sell_date` (ngày dự kiến mở bán trên sàn — tùy chọn; nếu bỏ trống hệ thống tự cộng `+16 ngày` lead-time). | `as_of = 2026-12-25`, `target_sell_date = 2027-02-01` (nhắm sóng Valentine). |
| **Đầu ra — Danh sách xếp hạng (`Top-K`)** | Danh mục `Top-K` sản phẩm đã đa dạng hóa theo danh mục & thương hiệu (kèm danh sách ứng viên dự bị & danh sách bị loại kèm lý do). | Top 10 / 30 / 50 mẫu ưu tiên nhập test cho đợt bán `2027-02-01`. |
| **Đầu ra — Hồ sơ JSON chi tiết cho từng SKU** | • `decision`: `PRIORITY_TEST` / `TEST_WITH_SIZE_GUARD` / `TEST_SMALL` / `HOLD_OFF_SEASON` / `SKIP_RISK`<br/>• `v2_score`, `final_hybrid_score`, `predicted_return_risk_pct`<br/>• `unit_economics`: trần giá nhập tối đa (`max_safe_shein_cost_usd`) hoặc lãi ròng/đơn (`net_profit_per_order`)<br/>• `seasonality_and_timing`: `target_sell_start`, `order_deadline`, trạng thái pha xu hướng (`EMERGING`/`PEAKING`/`CONFLICT`)<br/>• `reasoning_vi` (Bull vs. Bear) & `keyword_strategy` (SEO + video hooks) | Ví dụ: SKU `#522987402` → `v2_score: 86.4`, `pred_return: 18.2%`, `order_deadline: 2027-01-16`, `max_safe_cost: $12.40`, kèm 2 mẫu lịch sử tương đồng và bộ từ khóa TikTok US. |

---

## 1. Bốn Thách Thức Kỹ Thuật Cốt Lõi Của Bài Toán

1. **Cold-Start (Thiếu lịch sử bán ở cấp SKU):** Sản phẩm ứng viên mới hoàn toàn chưa có dữ liệu bán hàng trên kênh TikTok Shop US; mô hình chỉ có thể khai thác metadata tiền bán hàng (tên sản phẩm, danh mục, thương hiệu, giá bán dự kiến, ảnh sản phẩm nếu có).
2. **Tối ưu theo Đơn ròng thay vì Đơn gộp (Net-Order & Return-Risk Objective):** Tỷ lệ hoàn hàng thời trang nữ trên US thường cao (20–45%). Một SKU có lượng đơn gộp lớn nhưng tỷ lệ hoàn cao sẽ âm biên lợi nhuận sau khi trừ phí sàn và chi phí xử lý hoàn.
3. **Độ trễ chuỗi cung ứng (Lead-Time Shift):** Chu kỳ từ lúc chốt nhập đến khi hàng sẵn sàng bán & có hiệu ứng video kéo dài khoảng `14–21 ngày`. Do đó bài toán là **dự báo cầu tại cửa sổ tương lai `t_target = [t + 16d, t + 46d]`**, không phải đo mức độ phổ biến tại ngày hiện tại `t`.
4. **Chống nhiễu tín hiệu ngoại sinh (Exogenous Signal Noise):** Tín hiệu xu hướng bên ngoài (Google Trends, dữ liệu crawl thị trường) có độ nhiễu cao và dễ lệch phân phối với tệp khách của KBT; cần cơ chế cách ly để không làm suy giảm mô hình lõi.

---

## 2. Kiến Trúc Pipeline 3 Tầng (Multi-Stage Hybrid Architecture)

Hệ thống tách bạch rõ **tầng tất định (Deterministic Guards)**, **tầng học máy thống kê & chuỗi thời gian (Statistical ML & Time-Series)**, và **tầng suy luận ngữ cảnh đa phương thức (Multimodal LLM + Portfolio Optimization)**.

```mermaid
flowchart TD
    IN["Đầu vào: N SKU ứng viên + ngày as_of / target_sell_date"] --> S1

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

    subgraph S3 ["TẦNG 3: Suy luận đa phương thức & Tối ưu danh mục (Top-K cuối)"]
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

## 3. Kiểm Chứng Thực Nghiệm (Evaluation Harness & Benchmark Results)

Hệ thống có bộ test tự động và hai giao thức đánh giá tách biệt tập Test (mục tiêu 0% data leakage). Các con số benchmark bên dưới là **benchmark snapshot** của một lần chạy trước; cần đối chiếu `git commit`, input snapshot và run log tương ứng trước khi dùng làm claim hiện trạng. Không nên hiểu các số liệu này là kết quả tự động được cập nhật sau mỗi lần crawl:

1. **Causal Walk-Forward Replay** ([Agent/walkforward_replay.py](file:///c:/dataproduct/Agent/walkforward_replay.py)) trên 9 mốc lịch sử (`110` bản ghi):
   - Tỷ lệ lọt hàng trái mùa (`Stale_Off_Season_Rate`): **`0.0%`** *(Gate: `< 5.0%` — PASS)*.
   - Tracking Signal (`|TS|`): **`1.93`** *(Gate: `< 3.75` — PASS)*.
   - Vượt baseline naive ở `5/9` cửa sổ.

2. **5-Seed Rotated Benchmark** ([Agent/multi_seed_benchmark.py](file:///c:/dataproduct/Agent/multi_seed_benchmark.py)):
   - *Cấu hình benchmark:* Xoay 5 random seeds (`42, 101, 2026, 777, 999`), mỗi seed giữ 50 mẫu holdout → rút gọn Shortlist 25 → chốt Top 10 *(chỉ là tham số của bài test đối chứng; trong production quy mô `N → M → K` thay đổi linh hoạt)*.
   - Báo cáo **Dual-View** song song cả **Full Pool** và **Ex-Hero** (loại trừ SKU ngoại lai `#522987402`) để đánh giá chính xác mức cải thiện thực chất:

| Metric (Trung bình 5 Seeds) | Random Baseline | Frozen V2 ML (`A0`) | **TrendPulse v3 (`A2` + `data_crawl`)** | Delta (`v3` vs `A0`) |
|---|---:|---:|---:|---|
| `Recall@Shortlist` (Net Winners) | 50.0% | 54.3% | **60.0%** | **+5.7 pp** |
| `net_winners_rescued_from_rank_26_plus` (tổng 5 runs) | 0 | 0 | **5** | **+5 NW** |
| Net Order Share (Full Pool) | 20.0% (`1.00×`) | 44.4% (`2.22×`) | **45.1% (`2.26×`)** | **+0.7 pp** |
| Net Revenue (Full Pool, avg/run) | ~\$949 | \$1,656.69 | **\$1,684.68** | **+\$27.99/run** |
| **Ex-Hero Net Orders** (bỏ `#522987402`) | — | 16.2 | **17.0** | **+0.8/run** |
| **Ex-Hero Net Revenue** (bỏ `#522987402`) | ~\$360 | \$435.69 | **\$463.68** | **+6.4% (+\$27.99/run)** |
| Total Return Traps (5 runs) | ~10 | 5 | **4** | **-20%** |
| Distinct Categories (avg/run) | — | 4.6 | **5.2** | **+0.6** |

> *Ghi chú ablation:* Nhánh `NMF Style Anchor (A4)` đã được hạ cấp về `research-only` (`KBT_ENABLE_NMF_ANCHOR=0` mặc định) vì không mang lại uplift vượt `A2` trên OOF CV.

---

## 4. Ranh Giới Triển Khai (GO / NO-GO) & Data Gaps

### Hiện trạng triển khai
- **GO (Sẵn sàng dùng ngay):**
  - Chạy như lớp **Candidate Shortlisting, Timing/Risk Guard & Decision Support** (Human-in-the-loop) qua Dashboard API (`live_infer_server.py`, port `8765`) hoặc batch CLI (`eval_trendpulse_test.py`).
  - Logging & audit trail đầy đủ cho mọi lần chạy tại `logs/run_history.jsonl` và endpoint `/api/logs`.
- **NO-GO (Chưa tự động hóa hoàn toàn):**
  - Không dùng để auto-purchasing / auto-scaling ngân sách quảng cáo khi chưa lấp đủ 3 khoảng trống dữ liệu dưới đây.

### 3 Data Gaps cần bổ sung ở giai đoạn tiếp theo
1. **Product Image Coverage (`data/product_images/`):** Hạ tầng `visual_feature_extractor.py` đã sẵn sàng. Ingestor có thể tải ảnh từ URL sản phẩm Fashion-Vault và copy các mã overlap vào `data/product_images/`; lần crawl hiện tại đã tạo 354 ảnh Hot SHEIN US và 33 ảnh trong `data/product_images/` (con số overlap có thể thay đổi theo snapshot). Cần đạt `>= 200` ảnh Train và vượt ablation gate trước khi kích hoạt `KBT_USE_VISUAL_FEATURES=1`.
2. **Actual Source Cost (`source_cost_usd`):** Schema `unit_economics` đã hỗ trợ đủ 6 trường chi phí/lợi nhuận; khi có giá vốn nhập thực tế sẽ chuyển từ chế độ `cost_ceiling_estimate` sang tối ưu trực tiếp theo `Return-Adjusted Expected Profit`.
3. **Weekly/Daily Panel Data (`product × time_bucket`):** Hiện tập 983 mẫu là snapshot cộng dồn ~6 tháng. `data_crawl/` hiện được cập nhật thủ công; scheduler/crawler định kỳ chưa được triển khai trong repository. Nếu duy trì crawl có timestamp theo tuần/ngày trong 4–6 tuần, có thể mở khóa Time Analysis Tầng B (*Direct Multi-Horizon Forecasting `y(i, t+h)`* cho `h ∈ {2w, 4w, 6w}` + STL Decomposition + `Cauchy Q90`).

---

## 5. Tham Chiếu Nhanh Vận Hành Cho Dev

- **Môi trường:** `C:\dataproduct\.venv` (Python 3.12, danh sách dependency tại [requirements.txt](file:///c:/dataproduct/requirements.txt)).
- **Chạy Unit Tests (CI Tier A):**
  ```powershell
  .\.venv\Scripts\python.exe Agent/tests/test_v3_visual_time_policy.py
  .\.venv\Scripts\python.exe Agent/tests/test_trendpulse_v2.py
  ```
- **Chạy Evaluation & Benchmark:**
  ```powershell
  .\.venv\Scripts\python.exe Agent/eval_trendpulse_test.py --as-of 2026-12-25 --target-sell-date 2027-02-01
  .\.venv\Scripts\python.exe Agent/walkforward_replay.py
  .\.venv\Scripts\python.exe Agent/multi_seed_benchmark.py
  ```
- **Nạp dữ liệu crawl mới & ảnh:** `.\.venv\Scripts\python.exe Agent/fashion_vault_ingestor.py`
- **Khởi chạy Dashboard & Live API:** Xem chi tiết trong [run.md](file:///c:/dataproduct/run.md).
