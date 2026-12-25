# Đề Xuất Nâng Cấp Kiến Trúc KBT-TrendPulse v3.0: Xóa Mù Ảnh (Visual ML), Dự Báo Tương Lai (Time Analysis) & Khắc Phục Theo `gop_y.md`

> **Trạng thái:** **CHỜ DUYỆT (Chưa sửa code / chưa tạo thư mục / chưa chạy train)**  
> **Nguồn tổng hợp:** Đội phản biện 3 Agent chuyên trách (`Visual ML Architect`, `Time-Series & Forecasting Architect`, `Policy & Evaluation Critic`) đối chiếu trực tiếp trên codebase `C:\dataproduct` và [gop_y.md](file:///c:/dataproduct/gop_y.md).

---

## Tóm Tắt Quyết Định Nhanh (Executive Summary)

1. **Xóa mù ảnh có cần train không?**
   - **Tầng 1 (Trích xuất đặc trưng ảnh):** **KHÔNG cần train / fine-tune backbone**. Dùng pretrained đóng băng (`OpenCLIP ViT-B-32` / `Marqo-FashionSigLIP`) + nhánh fallback thuần `PIL/numpy` (0 cần `torch`) để trích ~14 cột đặc trưng cô đọng và `dHash-64` dedup.
   - **Tầng 2 (Tabular ML Head — CatBoost):** **CÓ cần train lại CatBoost**, nhưng **CHỈ bật** khi đã gom đủ **≥ 200 ảnh thật trong tập Train** (≥ 25–30% Train) và chứng minh thắng baseline `A0` qua ablation. Dưới ngưỡng này, **đóng băng V2 100%** (ảnh vẫn dùng ngay cho `dHash` dedup, PIL metadata và VLM).
   - **Sẵn sàng trước khi có crawler:** Tạo thư mục chuẩn `C:\dataproduct\data\product_images\<ma_shein>.jpg` + cache `Agent/cache/visual_embeddings.parquet` + cơ chế **Missingness-Safe (`has_image = 0/1`, thiếu ảnh = `np.nan` native CatBoost, tuyệt đối không điền `0.0`)** để code chạy trơn tru ngay cả khi đang có `0` ảnh.
2. **Có cần thêm Time Analysis trong ML để dự báo TƯƠNG LAI (`t + 16..45 ngày`) không?**
   - **CÓ — BẮT BUỘC.** Hiện tại V2 CatBoost **mù thời gian (0 biến thời gian)**, Module 3 Backtest mới dùng 1 số nguyên `month`, còn `trend_updater.py` chỉ đo burst tại tuần hiện tại `t` nên dễ mắc **bẫy mua đúng đỉnh (`PEAKING`)** khi hàng mất 14–21 ngày ship về US.
   - Triển khai theo **2 Tầng**: **Tầng A (làm ngay)** với `Target-Window Forward Shift (t + 16..45d)`, `52w YoY Seasonal Lead`, `Cyclical & 12-Month Holiday Lead-Time`, `Trajectory Slope/Acceleration`, và phân loại **4 pha + khóa `CONFLICT`**; **Tầng B (chờ panel theo ngày)** với Direct Multi-Horizon `y(i, t+h)` (`h ∈ {2w, 4w, 6w}`) + STL + `Cauchy Q90 + C1/C2`.
3. **Điều chỉnh kiến trúc & khắc phục triệt để theo `gop_y.md`:**
   - **Đóng băng V2 / Hybrid V2 làm Net Winner Primary Backbone (`K_core`)**.
   - Định vị **`KBT-TrendPulse` là lớp Timing / Risk / Discovery (`K_discovery` Shadow) / Explanation** — **NO-GO** tự động nhập hàng hay thay V2 làm ranking chính.
   - Sửa ngay **5 lỗi P0** (bug `BREAKOUT_TRENDING (+2.5)` khi `relative_burst_vs_category = -2.297`, đặt tên sai backend VLM khi `0/25` ảnh, hạ cấp `NMF A4` về `research-only`, chặn `Vel_MCP_safe` stale/low-coverage, tách sạch `K_core` vs `K_discovery`) và **4 hạng mục P1** (6 metric Discovery Rescue, schema `unit_economics` đủ 6 cột chi phí, Provenance v1, và báo cáo Dual-View **Full vs Ex-Hero `#522987402`**).

---

## Phần 1. Kiến Trúc "Xóa Mù Ảnh" (Visual ML) — Sẵn Sàng Trước Khi Có Crawler

### 1.1. Phân tách 2 Tầng: Không Train Backbone vs. Train Lại CatBoost

| Tầng | Có cần train? | Cách làm thực tế cho KBT (983 mẫu) | Khi nào kích hoạt |
|---|---|---|---|
| **Tầng 1: Visual Feature Extraction** | **KHÔNG train / KHÔNG fine-tune** | Dùng pretrained **đóng băng (frozen)**: `OpenCLIP ViT-B-32` (nhẹ, nhanh) hoặc `Marqo-FashionSigLIP` (chuyên thời trang) + nhánh fallback thuần `PIL/numpy` (không cần `torch`). Trích ~14 cột cô đọng thay vì nhét raw 512-d vector vào GBDT (tránh overfit). | **Chạy được NGAY từ 1 ảnh đầu tiên** cho `dHash` clone dedup, PIL quality metadata, và VLM Step-0/Step-3. |
| **Tầng 2: Tabular ML Head (CatBoost)** | **CÓ train lại CatBoost** | Nối ~14 cột `vis_*` vào `X_tab` của `CatBoostClassifier` / `CatBoostRegressor` để học tương tác giữa ảnh với giá, danh mục, rule. **Không** nối vào `Ridge` / `RuleFit` (không nhận `NaN` native). | **Chỉ bật khi ≥ 200 ảnh Train** (`KBT_USE_VISUAL_FEATURES=1`) và phải thắng ablation `A0 (Pure V2)` trên CV + Holdout. Dưới 200 ảnh: **đóng băng V2 bit-for-bit**. |

### 1.2. Bộ ~14 Đặc Trưng Ảnh Cô Đọng (Giải Thích Được & Chống Leakage)

1. **Zero-Shot Contrastive Probes (6 cột — frozen CLIP/FashionSigLIP):** `sim(img, pos_prompt) - sim(img, neg_prompt)`:
   - `vis_probe_fabric_quality`: vải dày, đứng phom, đường may sắc nét vs. vải mỏng, nhăn, rẻ tiền.
   - `vis_probe_tiktok_appeal`: ảnh studio sắc nét, màu bắt mắt, ăn video vs. ảnh mờ nhạt, phẳng.
   - `vis_probe_flattering_fit`: phom tôn dáng, chiết eo gọn vs. phom thùng thình, mất dáng.
   - `vis_probe_sheer_risk`: vải xuyên thấu, lưới mỏng không lót vs. vải dày có lót *(đánh thẳng bẫy hoàn!)*.
   - `vis_probe_expectation_gap`: ảnh chỉnh sửa bóng bẩy quá mức vs. kết cấu vải tự nhiên thực tế.
   - `vis_probe_seasonal_vibe`: độ khớp với prompt mùa mục tiêu tại `t_target`.
2. **Train-Only Visual Similarity (3 cột — 0% test leakage):**
   - `vis_sim_nw_centroid`: cosine tới centroid cụm ảnh **KBT Net Winner chỉ trong tập Train** (OOF leave-one-fold-out khi train).
   - `vis_knn5_nw_prob`: tỷ lệ Net Winner của Top-5 ảnh hàng xóm gần nhất **chỉ trong tập Train**.
   - `vis_sim_hot_shein_30d`: cosine tới kho ảnh Hot SHEIN US 30d (nếu có nguồn ngoài).
3. **Image Quality & Studio Metadata (4 cột — thuần `PIL` + `numpy`, 0 GPU):**
   - `vis_resolution_mp`, `vis_aspect_ratio`, `vis_brightness_mean`, `vis_bg_clutter_score` (gradient viền 15% ảnh để phân biệt nền studio sạch vs nền rối).
4. **Missingness Flag (1 cột):** `has_image` (`0` hoặc `1`).
5. **Visual Clone Dedup (dùng ở Stage 1 Funnel, không đưa vào CatBoost):** `dhash_64` (10 dòng `PIL + numpy`, không cần cài `imagehash`) + `CLIP cosine >= 0.94` để gộp các mã SHEIN giống hệt ảnh nhưng khác brand/tên.

### 1.3. Quy Ước Thư Mục, Incremental Cache & Missingness-Safe

- **Thư mục ảnh chuẩn:** `C:\dataproduct\data\product_images\<ma_shein>.{jpg,jpeg,png,webp}`
  - Hỗ trợ tùy chọn `C:\dataproduct\data\product_images\manifest.csv` (`ma_shein,file_name,sha256,source,fetched_at,image_url`); nếu chưa có thì tự scan theo `stem == ma_shein`.
  - Giữ tương thích ngược: ưu tiên tìm ở `data/product_images/` → fallback sang `Agent/images/`.
- **Cache Incremental:** `C:\dataproduct\Agent\cache\visual_embeddings.parquet` (`pyarrow 26.0.1` đã có sẵn). Khi thả thêm ảnh mới, chỉ encode `(ma_shein, sha256)` chưa tồn tại rồi append/upsert.
- **Quy tắc Missingness-Safe:** Khi `has_image == 0`, **toàn bộ cột `vis_*` BẮT BUỘC là `np.nan`** (tuyệt đối không điền `0.0`). CatBoost xử lý `np.nan` native (`nan_mode='Min'/'Max'`).

### 1.4. Lưu Ý Phần Cứng Thực Tế & Thời Gian Chạy

> [!WARNING]
> Máy hiện tại dùng **CPU Intel i5-10400F (6C/12T)** + **GPU NVIDIA Quadro K2200 (Maxwell, Compute Capability 5.0, 4GB)**. PyTorch CUDA 12.x hiện đại **không hỗ trợ CC 5.0**, nên nếu cài `torch` thì **BẮT BUỘC dùng bản CPU-only** (`--index-url https://download.pytorch.org/whl/cpu`).

| Chế độ | Dependency | Thời gian xử lý 1.000 ảnh (i5-10400F CPU) | Khả năng |
|---|---|---|---|
| **Fallback nhẹ (Mặc định ngay lúc này)** | Chỉ dùng `PIL` + `numpy` + `pyarrow` *(đã có sẵn)* | **~3–6 giây** | `has_image`, `sha256`, `dHash-64` dedup, 4 cột PIL metadata, cache `.parquet`, cấp ảnh cho VLM |
| **Full Visual Nhẹ (Khuyến nghị khi có ảnh)** | `torch` (CPU) + `open_clip_torch` (`ViT-B-32`) | **~50–80 giây** (1 lần duy nhất, đọc cache `< 0.1s`) | Toàn bộ Fallback + 6 Zero-shot Probes + Train-only Centroid/kNN + CLIP clone dedup |
| **Full Fashion-Specialized** | Như trên, đổi sang `hf-hub:Marqo/marqo-fashionSigLIP` | **~3–5 phút** (batch 16, cache 1 lần) | Chính xác hơn trên chất vải/phom thời trang nữ |

---

## Phần 2. Phân Tích Thời Gian Hướng Tương Lai (Forward-Looking Time Analysis)

### 2.1. Chẩn Đoán Lỗ Hổng Hiện Tại
1. **V2 CatBoost mù thời gian:** `X_tab` trong [recommend_engine.py](file:///c:/dataproduct/recommend_engine.py) (`L584–615`) có **0 biến thời gian** và dùng `StratifiedKFold(shuffle=True)` → học xác suất Net Winner trung bình quá khứ, không học cầu tại `t + h`.
2. **Module 3 Backtest mới dùng `month` thô (1–12):** không có tính tuần hoàn (`sin/cos`), không dịch cửa sổ lead-time, không có khoảng cách tới dịp lễ.
3. **Bẫy mua đúng đỉnh (`PEAKING`):** Với lead-time SHEIN → US TikTok Shop là **14–21 ngày ship & ramp video** + **15–30 ngày bán**, cửa sổ cầu mục tiêu là **`t + 16..45 ngày` (`h = 2..6 tuần`)**. Nhưng [trend_updater.py](file:///c:/dataproduct/Agent/trend_updater.py) chỉ đo `burst` tại tuần hiện tại `t` và `assess_seasonality()` trong [dossier_builder.py](file:///c:/dataproduct/Agent/dossier_builder.py) mới hard-code 3 dịp lễ (`Xmas`, `Halloween`, `Valentine`).

### 2.2. Kiến Trúc Time Analysis 2 Tầng

#### Tầng A — Triển Khai NGAY Với Dữ Liệu Hiện Có (`Agent/time_features.py`, `as_of`-strict)

1. **Target-Window Forward Shift (`t_target = as_of + lead_time_days`, mặc định `16` ngày):**
   - Mọi đặc trưng mùa vụ/lịch lễ/trend phải đánh giá tại **cửa sổ khách mặc & mua `[t_target, t_target + 30d]`**, không phải ngày nhập hàng `as_of`.
2. **52w YoY Seasonal Lead (GTM-Transformer lag 50–52w):**
   - Đọc trực tiếp cửa sổ tương lai 3–6 tuần tới của năm ngoái trên mảng 52 tuần Google Trends hiện có:
     $$\text{yoy\_future\_demand\_ratio} = \frac{\text{mean}(GT[\text{lead\_w} : \text{lead\_w} + 4]) + 5}{\text{mean}(GT[0 : 3]) + 5} \quad (\text{lead\_w} = 2..3)$$
   - `> 1.15`: lịch sử mùa vụ cho thấy 3–6 tuần tới cầu **tăng tiếp**; `< 0.85`: 3–6 tuần tới **rơi mạnh** (chặn mua đúng đỉnh).
   - Kèm `yoy_future_peak_weeks = argmax(GT[0:10])` (số tuần tới đỉnh mùa vụ gần nhất theo năm ngoái; `<= 1` với hàng mùa vụ = đã trễ pha).
3. **Cyclical & 12-Month Holiday Lead-Time Features:**
   - `target_week_sin = sin(2π · iso_week(t_target) / 52)`, `target_week_cos = cos(2π · iso_week(t_target) / 52)`.
   - Phủ đủ **7+ dịp retail Mỹ quanh năm** (Valentine, Spring Break, Prom/Graduation, Summer/4th July, Back-to-Campus, Halloween, BFCM/Xmas/NYE):
     - `days_to_next_major_holiday` (tại `t_target`).
     - `sell_window_remaining_days = (holiday_cutoff - t_target).days` (`<= 0` → `HARD_BLOCK`).
     - `lead_time_decay_factor`: `1.0` nếu evergreen (`gt_entropy >= 0.80`), ngược lại $\exp(-\max(0, 14 - \text{sell\_window\_remaining\_days}) / 7)$.
4. **Trajectory Slope, Gia Tốc Bậc 2 & Phân Loại 4 Pha + Khóa `CONFLICT`:**
   - Làm mượt 52w bằng Exponential Smoothing `u_exp` (`α = 0.35`, *Fashion Forward*), tính `slope_4w`, `slope_8w`, và gia tốc `accel_4w_vs_8w = slope_4w - slope_8w`.
   - Quy tắc phân pha theo thứ tự ưu tiên cứng:
     1. **`CONFLICT`** *(khóa trước mọi thưởng)*: `relative_burst_vs_category <= -1.0` → `trend_discovery_bonus = 0.0`, hạ confidence; nếu `<= -2.0` → cấm đẩy hạng, chỉ giữ cảnh báo.
     2. **`EMERGING`** *(đang lên sớm → mở Discovery)*: `slope_4w > 0.03`, `accel_4w_vs_8w >= -0.01`, `yoy_future_demand_ratio >= 1.10`, `burst >= 1.05`, `yoy_future_peak_weeks >= 2`.
     3. **`PEAKING`** *(đang đỉnh → khóa bonus, gắn cờ `PEAK_RISK`)*: `burst >= 1.25` NHƯNG (`accel_4w_vs_8w < 0` HOẶC `yoy_future_demand_ratio < 0.90` HOẶC `yoy_future_peak_weeks <= 1`) → `trend_discovery_bonus = 0.0`.
     4. **`FADING`** *(đang rơi → cấm đẩy / phạt)*: `slope_4w < -0.02` VÀ (`burst < 0.90` HOẶC `yoy_future_demand_ratio < 0.80`).
     5. **`CLASSIC_EVERGREEN`**: `gt_entropy >= 0.85` và `|slope_4w| <= 0.03`.
5. **Tích hợp vào ML & Ablation (`T0 → T3`):**
   - Đưa vào `trend_updater.py`, `dossier_builder.py`, **Module 3 Backtest** (`recommend_engine.py`, thay `month` thô), và `walkforward_replay.py` (9 mốc lịch sử `as_of`-strict).
   - Với **V2 CatBoost**: giữ nguyên bản gốc đóng băng; chỉ bật nhánh thí nghiệm sau khi ablation `T0 → T3` thắng ổn định (CI không phủ 0, `Stale < 5%`, `|TS| < 3.75`, Return Trap không tăng).

#### Tầng B — Khi Có Panel `product × date/week` (TikCRM / 4Seller / Order Log — Chờ Dữ Liệu)
- **Direct Multi-Horizon Forecasting `y(i, t + h)` (`h ∈ {2w, 4w, 6w}`, Non-AR theo *GTM-Transformer*)** tránh lỗi cộng dồn AR.
- **STL Decomposition** (`trend + seasonal + resid`) ở cấp cụm Style/Danh mục + Lag `1w, 2w, 4w, 52w` + `stockout_adjusted_velocity`.
- **Nhãn `Cauchy Q90 + C1/C2`** (*TrendSpotter*) + Asymmetric Quantile Loss (`L1 + L_q`).

---

## Phần 3. Ma Trận Khắc Phục Theo `gop_y.md` & Chuẩn Đánh Giá Mới

### 3.1. Vai Trò & Ranh Giới Quyền Hạn (GO / NO-GO)

```text
[Hard Safety Gates]   Veto / Non-Apparel / Calendar Lead-Time (<10d) / Price Floor (<$12 or <$15 set)
         │            (Deterministic — Trend & LLM CẤM override)
         ▼
[Frozen V2 Backbone]  CatBoost + RuleFit + KNN + Return-Risk + OOF Isotonic (ĐÓNG BĂNG, không bị Trend/MCP/NMF làm nhiễu)
         │
    ┌────┴────────────────────────┐
    ▼                             ▼
[K_core: 18–20 slots]      [K_discovery: 5–7 slots — Shadow / Experiment]
• Thuần V2_Base + Guard    • Chỉ từ rank #(K_core+1)..#M_oof
• Bảo vệ 100% baseline     • Chỉ nhận LIVE GT (state != CONFLICT/PEAKING), 0 HARD_BLOCK / Negative Lock
                           • MCP chỉ làm Risk/Context; NMF A4 chỉ research-only
    └────┬────────────────────────┘
         ▼
[Full 360° Dossier]   Unit Economics (rõ cost ceiling vs exact profit) + Post-Mortem RAG + Provenance v1 + Visual Status
         │
         ▼
[Evidence Judge]      • has_image=False: `live_evidence_judge_without_image`, cấm PRIORITY_TEST, delta <= +1.0
                      • has_image=True : `live_vlm_with_image` (Step-0 VLM + Bull-vs-Bear, cấm override Policy Matrix)
         │
         ▼
[Human Approval / Shadow Mode] — NO-GO tự động nhập hàng / tự đẩy PRIORITY_TEST
```

### 3.2. Bảng Ma Trận 11 Hạng Mục Sửa Đổi (`gop_y.md` Fix Matrix)

| # | Vấn đề cụ thể trong `gop_y.md` | Ưu tiên | File cần sửa | Hành động kỹ thuật | Acceptance Gate / Test |
|---:|---|---|---|---|---|
| 1 | Bug Top-1 `BREAKOUT_TRENDING (+2.5)` dù `relative_burst_vs_category = -2.297` (§4.1) | **P0** | `Agent/trend_updater.py`, `Agent/dossier_builder.py` | Thêm `trend_state = "CONFLICT"` khi `rel_burst <= -1.0` → cưỡng chế `bonus = 0.0`, hạ confidence; `<= -2.0` cấm đẩy hạng. | `conflict_positive_bonus == 0` |
| 2 | Đặt tên sai backend `fpt_vlm/openai_vlm` khi `0/25` ảnh (§4.3) | **P0** | `Agent/multimodal_judge.py` | Khi `has_image=False`: đổi tên thành `live_evidence_judge_without_image (<model>)`, ép `visual_verdict = "unavailable_no_image"`, cấm `PRIORITY_TEST`, `delta <= 1.0`, cap `confidence != "high"`. | `missing_image_priority_test == 0` |
| 3 | `NMF A4` không thắng `A2` nhưng đang bật mặc định (§5.1) | **P0** | `Agent/nmf_style_anchor.py`, `Agent/multi_seed_benchmark.py`, `Agent/eval_trendpulse_test.py` | Đổi mặc định `KBT_ENABLE_NMF_ANCHOR="0"` (opt-in `--allow-research-nmf`). Benchmark chuẩn chạy tách bạch `A0 / A1 / A2 / A3`. | `nmf_discovery_bonus == 0.0` khi mặc định |
| 4 | `Vel_MCP_safe` hardcode `freshness_days=0`, `coverage=1.0` (§5.2) | **P0** | `Agent/trend_updater.py` | Tính thật `freshness_days` & `coverage`. Nếu `> 7d` hoặc `< 0.5` hoặc cờ tắt → `mcp_discovery_bonus = 0.0`, `fallback_reason = "stale_or_low_coverage"`. Khóa MCP làm Risk/Context. | `test_mcp_stale_or_low_coverage_zero_bonus` |
| 5 | `K_discovery` còn cộng `sea_h` dương khi GT là fallback (§3.1, §4.2) | **P0** | `Agent/dossier_builder.py` | `K_core` xếp thuần Frozen V2; `K_discovery` chỉ nhận `origin == "live"` & `state not in ("CONFLICT", "PEAKING")`, `fallback_positive_bonus == 0`. | `fallback_positive_bonus == 0` |
| 6 | Thiếu metric đo Discovery Rescue & Policy Survival (§4.5) | **P1** | `Agent/dossier_builder.py`, `Agent/eval_trendpulse_test.py`, `Agent/multi_seed_benchmark.py` | Lưu `v2_base_rank`, log đủ 6 metric: `net_winners_rescued_from_rank_26_plus`, `recall_at_25/35/45`, `trend_only_candidates`, `trend_only_candidates_survived_policy`. | Đủ 6 key trong `run_manifest.json` |
| 7 | Thiếu schema chi tiết `unit_economics` & dễ nhầm "cost ceiling" với "lãi thật" (§4.4) | **P1** | `Agent/dossier_builder.py`, `Agent/live_infer_engine.py` | Chuẩn hóa đủ 6 cột: `source_cost_usd`, `platform_fee_usd`, `shipping_cost_usd`, `ad_cost_usd`, `return_handling_cost_usd`, `net_profit_per_order` (`None` nếu thiếu cost, ghi `"cost ceiling estimate"`). | `test_unit_economics_schema_and_unknown_guard` |
| 8 | Provenance mới có 5/8 trường & thiếu nhánh `mcp`/`vlm`/`economics` (§3.2) | **P1** | `Agent/trend_updater.py`, `Agent/dossier_builder.py` | Bổ sung đủ 8 trường `signal-schema-v1` (`source`, `data_origin`, `observed_at`, `as_of`, `coverage`, `freshness_days`, `confidence`, `version`) cho cả 4 nguồn. | `test_provenance_schema_v1` |
| 9 | Multi-Seed bị chi phối bởi hero SKU `#522987402` | **P1** | `Agent/multi_seed_benchmark.py` | Báo cáo **Dual-View song song**: **(a) Full Pool (có `#522987402`)** và **(b) Ex-Hero (bỏ `#522987402`)** cho `net_orders`, `net_revenue_usd`, `net_winners`, `return_traps`. | `test_multiseed_ex_hero_reporting` |
| 10 | Fetch ảnh thật Top 25–28 + thu thập `source_cost_usd` thật (§7 Sprint 3) | **P2** | `Agent/image_fetcher.py` *(chờ crawler)* | Khi có nguồn ảnh & bảng giá vốn thật, đạt `image_coverage_top25 >= 90%`, `cost_coverage_top25 >= 90%`. | Gate Sprint 3 |
| 11 | Video-to-SHEIN Radar & Panel Global CatBoost (§5.3, §5.4) | **P2** | *Tạm hoãn* | Giữ **NO-GO** cho tới khi đủ panel ngày (`>= 30d` clicks/stockout, return maturity `>= 35d`). | 5 Hard Gates Level B |

### 3.3. Evaluation Contract Chuẩn Cho Mọi Lần Chạy Sau Này
- **Hard Gates (Vi phạm = Reject Run):** `leakage == 0`, `hard_block_override == 0`, `missing_image_priority_test == 0`, `fallback_positive_bonus == 0`, `conflict_positive_bonus == 0`, `stale_off_season < 5%`, `|TS| < 3.75`.
- **Promotion Gate (Chỉ được phép bật Production khi đạt đồng thời):**
  1. `Recall@25` hoặc `Recall@35` tăng ổn định trên 5×2 OOF CV + 5-Seed với **95% CI không chứa 0**.
  2. `Return Traps@10 <= baseline`.
  3. `Net Orders (Ex-Hero #522987402)` không giảm so với `A0 (Pure V2)`.

---

## Phần 4. Lộ Trình Thực Thi Đề Xuất (Sau Khi Bạn Duyệt)

Nếu bạn duyệt bản đề xuất này, tôi sẽ thực thi theo đúng 4 bước gọn gàng, kiểm thử tự động từng bước:

1. **Bước 1 — Hạ tầng Visual ML (sẵn sàng trước khi có crawler):**
   - Tạo thư mục `C:\dataproduct\data\product_images\` (kèm `README.md` & `manifest.csv` mẫu) và `C:\dataproduct\Agent\cache\`.
   - Tạo mới `Agent/visual_feature_extractor.py` (chạy ngay bản `PIL/numpy` + `dHash-64` + sẵn hook `OpenCLIP/Marqo-FashionSigLIP` + Train-only centroid/kNN + Missingness-Safe `np.nan`).
   - Nối vào `dossier_builder.py` (ưu tiên `data/product_images/` → `Agent/images/`, thêm `dHash-64` dedup), `recommend_engine.py` và `live_infer_engine.py` dưới feature flag `KBT_USE_VISUAL_FEATURES=0` (tự bật khi `>= 200` ảnh Train).
2. **Bước 2 — Forward-Looking Time Analysis (Tầng A):**
   - Tạo mới `Agent/time_features.py` (`t_target = as_of + 16d`, `yoy_future_demand_ratio`, `yoy_future_peak_weeks`, cyclical `sin/cos`, 12-month holiday lead-time, `slope_4w/accel`, 4 pha + `CONFLICT`).
   - Tích hợp vào `trend_updater.py`, `dossier_builder.py`, Module 3 Backtest (`recommend_engine.py`), và `walkforward_replay.py`.
3. **Bước 3 — Khắc phục toàn bộ P0 & P1 theo `gop_y.md`:**
   - Sửa `multimodal_judge.py` (`live_evidence_judge_without_image`), hạ cấp `NMF A4` về research-only, tính thật freshness/coverage cho MCP, chuẩn hóa `unit_economics` 6 cột & Provenance v1, thêm 6 metric Discovery Rescue và báo cáo **Dual-View (Full vs Ex-Hero `#522987402`)** trong `eval_trendpulse_test.py` & `multi_seed_benchmark.py`.
4. **Bước 4 — Chạy Unit Tests + Ablation + Cập Nhật Log:**
   - Viết & chạy toàn bộ unit test (`Agent/tests/test_trendpulse_v2.py` + `Agent/tests/test_visual_pipeline.py`).
   - Chạy lại `walkforward_replay.py` (9 mốc lịch sử) và `multi_seed_benchmark.py` (`A0 / A1 / A2`, Full vs Ex-Hero) và ghi log vào `logs/run_history.jsonl`.

---

### Câu Hỏi Xác Nhận Trước Khi Thực Thi
1. Bạn duyệt triển khai toàn bộ **Bước 1 → Bước 4** như trên chứ?
2. Về phần **Visual ML (`torch` CPU + `open_clip_torch`)**: bạn muốn tôi **chỉ code sẵn hook + chạy bản nhẹ `PIL/numpy` trước** (0 cài thêm thư viện nặng, đến khi có ảnh mới `pip install`), hay muốn **cài luôn `torch` CPU + `open_clip_torch`** ngay trong đợt này?
