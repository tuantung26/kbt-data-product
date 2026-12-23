# KeyTrend: Automated Keyword Synthesis via LLMs for Demand Forecasting with Google Trends

> **File gốc:** [pdf.pdf](file:///c:/dataproduct/paper/pdf.pdf)  
> **Trạng thái ghi chú:** Đầy đủ toàn bộ nội dung (Main paper + Appendices A–G, Tables 1–5, Figure 1).

---

## 1. Thông tin bài báo (Metadata)

- **Tiêu đề:** KEYTREND: Automated Keyword Synthesis via LLMs for Demand Forecasting with Google Trends
- **Tác giả:** Ali Barooni (GIGL, Polytechnique Montréal & GERAD), Patrick Munroe (GERAD, HEC Montréal), Frédéric Quesnel (AOTI, Université du Québec à Montréal & GERAD)
- **Hội nghị / Năm:** ICLR 2026 Workshop on Time Series in the Age of Large Models (TSALM) — Track: Industry & Applications
- **Bài toán cốt lõi:** Sử dụng Google Trends (GT) làm biến ngoại sinh (exogenous covariates) cho bài toán dự báo nhu cầu (demand forecasting) trong thương mại điện tử / logistics mà **không cần chọn từ khóa thủ công** (manual keyword selection vốn chủ quan, phụ thuộc nặng vào domain knowledge và khó mở rộng).
- **Đóng góp chính:**
  1. Đề xuất framework **KeyTrend** 3 bước: dùng LLM sinh từ khóa GT từ nội dung website e-commerce → trích xuất & feature engineering chuỗi Google Trends → lọc ổn định dựa trên tương quan (correlation-based stability filter) chọn Top-K từ khóa đưa vào mô hình dự báo (XGBoost).
  2. Đánh giá trên 4 tập dữ liệu logistics thực tế (~290.000 lô hàng) của một công ty giao nhận lớn tại Canada; chứng minh tập cố định Top-25 từ khóa lọc cải thiện SMAPE của XGBoost mặc định (không tune hyperparameter) trên cả 4 tập.
  3. So sánh với Time Series Foundation Models (**Chronos**, **TimesFM**) và phương pháp cổ điển (**Seasonal Naïve**, **ETS**), rút ra bài học thực tiễn về prompt engineering, mức độ cụ thể của từ khóa (intermediate-specificity) và mức địa lý (global vs. country-level).

---

## 2. Tổng quan luồng hệ thống & Kiến trúc (End-to-End Pipeline)

```text
+-------------------------------------------------------------------------+
| STEP 1: DATA COLLECTION & LLM KEYWORD GENERATION                        |
|  [E-commerce Website / Wayback Machine Archive]                         |
|     (Product Titles, Descriptions, Category Info)                       |
|        |                                                                |
|        v  (Product-focused Prompt)                                      |
|  [LLM: Claude Opus 4.5] ---> ~200 search-ready keywords / dataset       |
+-------------------------------------------------------------------------+
                                    |
                                    v
+-------------------------------------------------------------------------+
| STEP 2: GOOGLE TRENDS EXTRACTION & FEATURE ENGINEERING                  |
|  [Google Trends API]                                                    |
|     - Query 2 geo levels: Country-specific (Canada) + Worldwide         |
|     - Raw frequency: Weekly                                             |
|        |                                                                |
|        v                                                                |
|  [Preprocessing & Feature Engineering (Fig. 1: Lags, Growth, Seasonality)]|
|     1. Resample Weekly -> Daily via Forward-Fill                        |
|     2. Lag features: 1–4 week lags + Seasonality/Calendar features      |
|     3. Growth rates: Week-over-Week (WoW) growth rates                  |
|     4. Standardization: z-score using ONLY Train stats (mu, sigma)      |
+-------------------------------------------------------------------------+
                                    |
                                    v
+-------------------------------------------------------------------------+
| STEP 3: CORRELATION-BASED FILTERING & FORECASTING                       |
|  [Strict Temporal Split: 60% Train / 20% Val / 20% Test]                |
|     - Compute Pearson & Spearman corr with target demand on Train (60%) |
|       across: (a) raw daily, (b) first-differenced, (c) weekly agg      |
|       at lags 0..28 days                                                |
|     - Repeat on Validation (20%)                                        |
|     - Stability check: same correlation sign on Train & Val + min mag   |
|     - Rank by composite stability score -> Select Top-K (K = 25)        |
|        |                                                                |
|        v                                                                |
|  [Retrain XGBoost (default hyperparams) on 80% (Train + Val)]           |
|     Inputs: Calendar features + Top-25 GT past covariates               |
|        |                                                                |
|        v                                                                |
|  [Evaluate on held-out 20% Test set] -> Predicted Daily Shipments       |
+-------------------------------------------------------------------------+
```

---

## 3. Công nghệ, Mô hình & Thiết kế chi tiết

### 3.1. Step 1: Thu thập nội dung Website & Sinh từ khóa bằng LLM
- **Thu thập dữ liệu catalog:** Lấy trang danh mục sản phẩm (titles, descriptions, category info).
- **Chống look-ahead bias theo thời gian:** Khi có thể, dùng bản lưu lịch sử từ **Wayback Machine** để đảm bảo danh mục sản phẩm phản ánh đúng giai đoạn train lịch sử thay vì website hiện tại.
- **So sánh Prompt Strategies & LLMs (Table 3):**

| Prompt Strategy | Mô tả chiến lược | Model | Số Keywords | Chất lượng |
|---|---|---|---:|---|
| **SEO-style** | Đóng vai chuyên gia SEO, sinh từ khóa khách hàng tiềm năng sẽ tìm | Claude Sonnet 3.5 | 103 | Good |
| **Category-focused** | Tổ chức từ khóa theo từng danh mục sản phẩm | GPT-4 Turbo | 102 | Systematic |
| **Product-focused** *(chọn dùng chính)* | Cung cấp từng product title & description, yêu cầu sinh từ khóa tìm kiếm phù hợp nhất cho từng sản phẩm | **Claude Opus 4.5** | **100** | **Best** |
| **Product-focused** | Như trên | Llama 3.1 70B | 30 | Failed |

- **Lưu ý số lượng:** Mỗi từ khóa sau đó được query ở 2 cấp địa lý (Canada + Worldwide) nên sinh ra tổng cộng ~200 chuỗi thời gian GT cho mỗi dataset (cụ thể: 197, 205, 210, 184).
- **Insight về độ cụ thể của từ khóa (Intermediate-Specificity):**
  - Quá chung chung (vd: `"beauty products"`): lượng tìm kiếm ổn định, không bắt được biến động nhu cầu thực tế.
  - Quá cụ thể: lượng tìm kiếm quá thấp/thưa (nhiều số 0).
  - **Tốt nhất là mức trung bình** (vd: `"pink gel polish"`, `"custom sweatshirts"`): nắm bắt tốt chu kỳ mùa vụ gắn với hành vi mua hàng.

### 3.2. Step 2: Trích xuất Google Trends & Feature Engineering
- **Nguồn:** Google Trends API, query cho từng từ khóa ở 2 phạm vi: **Country-specific (Canada)** và **Worldwide (Global)**.
- **Resampling:** Dữ liệu GT gốc theo tuần (weekly) → chuyển sang ngày (daily) bằng **forward-fill**.
- **Feature Engineering cho chuỗi GT:**
  - Lag features: **1 đến 4 tuần** (1–4 week lags).
  - Growth rates: **Week-over-Week (WoW) growth rates**.
- **Chuẩn hóa chống Data Leakage:** Toàn bộ đặc trưng được chuẩn hóa (standardization) chỉ dùng thống kê `(\mu, \sigma)` tính trên tập **Training**.

### 3.3. Step 3: Lọc ổn định theo tương quan (Correlation-Based Stability Filter)
- **Mục tiêu:** Loại bỏ từ khóa nhiễu (nhiều từ khóa do LLM sinh ra làm giảm chất lượng dự báo nếu không lọc).
- **Cách tính:**
  - Chia thời gian nghiêm ngặt: **60% Train / 20% Validation / 20% Test** để tránh selection bias.
  - Tính cả **Pearson** và **Spearman** correlation giữa từng chuỗi từ khóa GT và target demand trên **Train (60%)** theo **3 biến đổi**:
    1. Raw daily values (giá trị ngày gốc)
    2. First-differenced values (sai phân bậc 1)
    3. Weekly aggregates (tổng hợp theo tuần)
    với các độ trễ **lags từ 0 đến 28 ngày**.
  - Lặp lại phép tính tương tự trên tập **Validation (20%)**.
  - **Tiêu chí "ổn định" (Stable):** Từ khóa phải có **cùng dấu tương quan (same sign)** trên cả Train và Validation, và **vượt ngưỡng độ lớn tối thiểu** (minimum magnitude threshold).
  - Xếp hạng theo **composite stability score** và chọn **Top-K** (mặc định `K = 25`).

### 3.4. Mô hình dự báo & Baselines
- **Mô hình chính:** **XGBoost** với **default hyperparameters (không tune)**.
  - Lý do chọn XGBoost mặc định: Tính tất định (`std = 0`), giúp cô lập hoàn toàn đóng góp của GT covariates mà không bị nhiễu bởi phương sai random seed hay tuning.
  - Đầu vào: **Calendar features** + **Top-25 GT past covariates**.
  - Quy trình: Retrain trên **80% dữ liệu (Train + Val)**, đánh giá trên **20% Test**.
- **Mô hình Neural đã thử nhưng loại bỏ:** **N-BEATS**, **N-HiTS**, **TFT** (Temporal Fusion Transformer) — bị loại khỏi ablation vì **seed sensitivity quá cao** và kết quả không nhất quán giữa các implementation.
- **Baselines & Foundation Models:**
  - **Seasonal Naïve:** lặp lại giá trị tuần trước (lag 7 ngày).
  - **ETS:** Exponential Smoothing (phương pháp thống kê cổ điển).
  - **Chronos** (Ansari et al., 2024): Time-series foundation model, chạy **rolling 7-day forecasts** (univariate).
  - **TimesFM** (Das et al., 2024): Decoder-only time-series foundation model, chạy **rolling 7-day forecasts** (univariate).

---

## 4. Dữ liệu & Đặc điểm (Dataset Details — Appendix E)

- **Nguồn:** Dữ liệu logistics thực tế đã ẩn danh từ một công ty freight forwarder lớn tại Canada (giai đoạn train 2020–2022).
- **Target variable:** Số lượng lô hàng theo ngày (`daily shipment count`).
- **Tổng khối lượng:** ~290.000 shipments trên 4 khách hàng e-commerce thuộc các ngành khác nhau.
- **Đặc trưng chuỗi thời gian:** Có tính mùa vụ theo tuần (weekly seasonality — cuối tuần giảm mạnh) và thỉnh thoảng có đỉnh khuyến mãi (promotional spikes).

| Thuộc tính | Client A | Client B | Client C | Client D |
|---|---:|---:|---:|---:|
| **Domain** | Clothing | Cosmetics | Sporting Equip. | Women's clothing |
| **Daily avg. shipments** | 291.5 | 177.4 | 57.0 | 189.7 |
| **Time span (days)** | 408 | 499 | 730 | 238 |
| **Total shipments** | 117,165 | 88,538 | 38,862 | 43,817 |
| **Test period (days)** | 82 | 100 | 146 | 48 |
| **Train / Val / Test** | 60% / 20% / 20% | 60% / 20% / 20% | 60% / 20% / 20% | 60% / 20% / 20% |
| **Extracted GT keywords** | 197 | 205 | 210 | 184 |

---

## 5. Thực nghiệm, Metric & Kết quả chi tiết

### 5.1. Metric đánh giá
- **SMAPE%** (Symmetric Mean Absolute Percentage Error, càng thấp càng tốt): scale-independent, cho phép so sánh công bằng giữa các dataset có quy mô nhu cầu khác nhau.

### 5.2. Bảng kết quả chính (Table 1 — SMAPE%, thấp hơn là tốt hơn)

| Category | Method | A (Clothing) | B (Cosmetics) | C (Sporting) | D (Women's) |
|---|---|---:|---:|---:|---:|
| **Baseline** | Seasonal Naïve | 51.18 | 61.25 | 82.16 | 72.98 |
| **Baseline** | ETS | **31.13** | 63.83 | 73.18 | 81.61 |
| **Foundation** | Chronos (rolling 7d) | 33.39 | 62.68 | 56.88 | 87.57 |
| **Foundation** | TimesFM (rolling 7d) | 52.30 | **52.21** | 57.33 | **47.56** |
| **XGBoost** | No GT | 59.67 | 61.51 | 57.97 | 59.57 |
| **XGBoost** | + Random GT (K=25, avg 20 draws) | 61.1 ± 3.4 | 57.0 ± 1.8 | 56.7 ± 2.3 | 60.4 ± 2.8 |
| **XGBoost** | **+ KeyTrend GT (K=25)** | 55.07 | 56.28 | **55.64** | 59.29 |

- **Nhận xét chính:**
  - KeyTrend GT (K=25) cải thiện XGBoost trên **cả 4/4 dataset**: A (`-4.6pp`), B (`-5.2pp`), C (`-2.3pp`), D (`-0.3pp`).
  - Random GT làm **tệ hơn** trên A (`+1.5pp`) và D (`+0.8pp`), chứng minh bước lọc theo tương quan là bắt buộc.
  - Không có họ mô hình nào thắng tuyệt đối trên mọi domain: ETS thắng A (`31.13`), TimesFM thắng B (`52.21`) & D (`47.56`), XGBoost+GT thắng C (`55.64`). **TimesFM** là mô hình ổn định tổng thể nhất.

### 5.3. Ablation 1: Độ nhạy theo số lượng từ khóa `K` (Table 2 — SMAPE%)

| Dataset | No GT (XGB) | K=10 Random | K=10 KeyTrend | K=25 Random | K=25 KeyTrend | K=50 Random | K=50 KeyTrend |
|---|---:|---:|---:|---:|---:|---:|---:|
| **A** | 59.67 | 63.0 ± 6.1 | 57.93 | 61.1 ± 3.4 | 55.07 | 59.7 ± 4.1 | **52.25** |
| **B** | 61.51 | 57.2 ± 1.7 | 56.76 | 57.0 ± 1.8 | **56.28** | 56.9 ± 1.3 | 56.32 |
| **C** | 57.97 | 58.7 ± 4.2 | 70.45 | 56.7 ± 2.3 | **55.64** | 57.7 ± 2.7 | 59.65 |
| **D** | 59.57 | 61.4 ± 3.2 | 64.06 | 60.4 ± 2.8 | **59.29** | 60.5 ± 4.6 | 61.00 |

- KeyTrend bằng hoặc thắng Random ở **11/12 ô**.
- Tại `K=10` trên C (`70.45`) và D (`64.06`), tập từ khóa quá nhỏ dễ **overfit** vào vài từ khóa có tương quan cao trong quá khứ nhưng không tổng quát ra tập test.
- Vùng hoạt động ổn định nhất: **`K ∈ [15, 30]`** (điểm chuẩn `K = 25`).

### 5.4. Ablation 2: Global vs. Country-level Google Trends (Table 5 — SMAPE%)

| GT Source | A | B | C | D |
|---|---:|---:|---:|---:|
| No GT (baseline) | 59.67 | 61.51 | 57.97 | 59.57 |
| Global only | 54.71 | 59.68 | 55.78 | 62.01 |
| Country only (Canada) | **54.61** | **54.25** | 59.43 | 60.20 |
| Both (K=25) | 55.07 | 56.28 | **55.64** | **59.29** |

- Không có cấp địa lý nào thắng tuyệt đối (Country mạnh nhất ở B, Global mạnh nhất ở C, ngang nhau ở A). Việc đưa cả 2 cấp vào cho bộ lọc tương quan tự chọn giúp bỏ qua khâu tune địa lý thủ công.

---

## 6. Chi tiết triển khai, Hạn chế & Rủi ro

- **Hạn chế trong paper:**
  1. Chỉ dùng **1 temporal split** (không phải multi-origin rolling backtest cho XGBoost).
  2. Chưa công bố công thức chính xác của **composite stability score** và ngưỡng minimum magnitude threshold.
  3. Foundation models (Chronos, TimesFM) là **univariate**, chưa tích hợp được GT covariates; và trên A/B/D, XGBoost+GT mặc định vẫn thua ETS (trên A) hoặc TimesFM (trên B, D).
  4. Dự báo ở mức **aggregate daily shipment** cấp shop/client, không phải cấp từng SKU/sản phẩm.
  5. Chưa nghiên cứu **temporal stability** (độ bền vững theo thời gian) của danh sách từ khóa và tần suất refresh tối ưu.
- **Rủi ro triển khai thực tế:**
  - Google Trends API có rate limit và dữ liệu trả về là chỉ số tương đối (0–100) thay đổi theo cửa sổ thời gian query; cần cố định cửa sổ hoặc chuẩn hóa nối chuỗi cẩn thận.
  - Resampling weekly → daily bằng forward-fill có thể gây bậc thang giả; cần cẩn thận alignment ngày công bố dữ liệu GT để không leak tương lai trong tuần hiện tại.

---

## 7. Checklist công nghệ / thành phần có thể áp dụng

| Thành phần / Kỹ thuật | Dùng cho việc gì | Điều kiện dữ liệu | Độ phức tạp & Lưu ý áp dụng |
|---|---|---|---|
| **Product-focused LLM Prompting** (Claude Opus / LLM mạnh) | Tự động sinh từ khóa tìm kiếm mức độ cụ thể trung bình từ catalog sản phẩm | Title, description, category của sản phẩm | Thấp; tránh prompt quá chung chung hoặc model nhỏ (Llama 3.1 70B fail) |
| **Wayback Machine / Historical Catalog Snapshot** | Tránh look-ahead bias khi backtest từ khóa lịch sử | URL website lịch sử | Thấp; rất quan trọng khi evaluate offline |
| **Dual-Geo Google Trends Extraction** (Local + Global) | Bắt cả nhu cầu nội địa lẫn xu hướng toàn cầu mà không cần đoán trước | Google Trends API / PyTrends | Trung bình; lưu ý rate-limit và chuẩn hóa chuỗi |
| **GT Feature Engineering** (Forward-fill + Lag 1–4w + WoW growth + Train-only z-score) | Biến đổi chuỗi GT tuần thành past covariates cho mô hình bảng | Chuỗi GT hàng tuần + target ngày | Thấp; bắt buộc fit `(\mu, \sigma)` chỉ trên Train |
| **Correlation-Based Stability Filter** (Pearson + Spearman, raw/diff/weekly, lag 0–28d, sign consistency Train vs Val) | Lọc bỏ từ khóa nhiễu trước khi đưa vào mô hình | Split 60/20/20 theo thời gian | Trung bình; chọn `K ∈ [15, 30]` (mặc định 25) |
| **Benchmark với TimesFM / Chronos** | Baseline mạnh (univariate zero-shot) để đối chiếu với mô hình GBDT + exogenous | Chuỗi lịch sử nhu cầu | Trung bình; rất đáng làm benchmark song song với XGBoost/CatBoost |
