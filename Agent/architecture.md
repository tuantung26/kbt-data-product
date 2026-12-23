# Kiến trúc hệ thống Agent dự đoán sản phẩm nên bán

**Phiên bản:** 0.2 — Phễu Hybrid 3 Tầng + Multimodal Agent Vòng Chốt Cuối (đã triển khai tại `Agent/`)  
**Ngày:** 2026-12-22  
**Phạm vi:** chọn sản phẩm nên bán/thử/đẩy để tối đa hóa đơn ròng & lợi nhuận kỳ vọng, không chỉ giảm tỷ lệ hoàn.

## 0. Hiện trạng triển khai thực tế trong `C:\dataproduct\Agent\`

Luồng Phễu Hybrid 3 Tầng đã được hiện thực hóa thành 3 module chạy thật:

1. **`Agent/dossier_builder.py` (Tầng 1 & Lắp ráp Hồ sơ 360°)**:
   - Nhận đầu ra định lượng từ `prototype_results/engine_data.js` và `extracted_rules.csv` (tuyệt đối tách rời các trường kết quả thực tế `actual_orders`, `actual_label` khỏi hồ sơ gửi cho Agent để đảm bảo **0% rò rỉ đáp án**).
   - Loại bỏ các mẫu bị **Chốt 1 Veto Gate** chặn (154 mẫu toàn tập) và chạy **Khử trùng lặp mờ bỏ tên Brand (`fuzzy_dedup_candidates`)** gộp 55 bản clone đổi tên thương hiệu.
   - Lọc **Top 25 ứng viên sạch** bằng điểm liên tục không cắt trần (`unclipped_rank_score`, xóa bỏ hoàn toàn lỗi đồng hạng `100.0`).
   - Đóng gói hồ sơ bằng chứng cho từng ứng viên: điểm V2, rủi ro hoàn dự báo, tỷ trọng hoàn do lệch size vs chất lượng, các luật IF–THEN khớp, công thức sản phẩm khớp, 2 mẫu lịch sử KNN gần nhất, xu thế ngành 5 tuần, kiểm tra hạn ship lịch lễ Mỹ từ ngày `as_of`, và khe nạp ảnh sản phẩm (`Agent/images/<id>.jpg` + link tham chiếu GeekBI).
2. **`Agent/multimodal_judge.py` (Tầng 3 — Multimodal Agent Vòng Chốt Cuối & Phân bổ Danh mục)**:
   - Hỗ trợ **2 backend liền mạch**:
     - **Live Multimodal VLM (`gemini` qua `GEMINI_API_KEY` / `GOOGLE_API_KEY`, hoặc `openai` qua `OPENAI_API_KEY` + `OPENAI_BASE_URL`)**: gửi hồ sơ thống kê + ảnh base64 kèm luật cấm bịa số và bắt buộc trả `"unavailable_no_image"` nếu chưa có ảnh đính kèm.
     - **Structured Evidence Agent (`structured_evidence_agent` — mặc định khi chạy offline / backtest tái lập)**: chấm điểm điều chỉnh có giới hạn `agent_delta ∈ [-18, +10]` theo 5 trụ cột (đồng thuận Luật + Công thức, láng giềng KNN, lịch lễ Mỹ & lead-time ship ~10 ngày, tách `TEST_WITH_SIZE_GUARD` cho hàng form ôm/cup ngực khỏi hàng rủi ro chất liệu, và kiểm soát biên giá quá thấp `< $9`).
   - **Đa dạng hóa danh mục (`select_diverse_portfolio`)**: giới hạn trần số mẫu trên mỗi danh mục (`max_per_category = 4`) và mỗi thương hiệu listing (`max_per_brand = 2`) khi chốt **Top 10 cuối cùng**.
3. **`Agent/agent_pipeline.py` (CLI Điều phối & Kiểm toán Hậu kiểm)**:
   - Chạy đồng thời trên **Tập kiểm chứng 100 mẫu thiết kế Test** (đối chiếu khách quan `Thuần V2 ML Top 10` vs `Phễu Hybrid + Agent Top 10` — giữ vững 50% Net Winner & 37,5% tổng đơn ròng, giảm Bẫy hoàn cao về **0**, tăng đa dạng lên **5 danh mục**) và **Toàn bộ 983 mẫu thiết kế** (shortlist vận hành).
   - Xuất `Agent/outputs/decision_run.json`, `Agent/outputs/decision_run.md`, `Agent/outputs/vlm_prompts_top25.json` và `prototype_results/agent_data.js` (hiển thị trực tiếp trên **Tab 6** của `prototype_results/index.html`).

## 1. Tóm tắt quyết định kiến trúc

Hệ thống không để LLM/Agent tự đoán sản phẩm bán chạy. Kiến trúc tách thành ba lớp:

1. **Data/Feature layer:** chuẩn hóa dữ liệu KBT, SHEIN/GeekBI, listing, shop, giá, tồn kho, traffic và thời gian.
2. **Prediction/Optimization layer:** model ML dự đoán nhu cầu; time-series dự đoán xu hướng theo thời gian; optimizer tính giá, số lượng và lợi nhuận kỳ vọng.
3. **Agent layer:** điều phối pipeline, gọi đúng tool, kiểm tra chất lượng dữ liệu, giải thích đề xuất, hỏi người khi thiếu thông tin và ghi lại quyết định.

Agent là lớp điều phối và giải thích. **ML/time-series tạo con số. Optimizer đưa ra quyết định kinh tế. Con người duyệt hành động có rủi ro.**

## 2. Mục tiêu kinh doanh

Với mỗi sản phẩm ứng viên, hệ thống cần trả lời:

- Có nên bán/thử sản phẩm này không?
- Dự kiến có bao nhiêu đơn trong 7/14/30 ngày?
- Giá nào tối đa hóa lợi nhuận kỳ vọng?
- Nên lấy từ shop nào?
- Nên thử bao nhiêu sản phẩm trước khi scale?
- Điều kiện nào thì tăng vốn, sửa listing, đổi shop hoặc dừng?

Mục tiêu tối ưu:

```text
Expected Profit
= Expected Successful Orders × Contribution Margin
− Expected Return Cost
− Expected Ad Cost
− Expected Fulfillment Cost
− Expected Holding / Markdown Cost
```

Tỷ lệ hoàn là một feature rủi ro, không phải mục tiêu duy nhất.

## 3. Các giới hạn của dữ liệu hiện tại

Prototype hiện có:

- khoảng 1.221 mã trong sheet `5c. Theo mã + tick`;
- tên, danh mục/thuộc tính trích từ tên, giá bán trung bình;
- đơn, hoàn, hủy, lý do hoàn;
- một phần shop SHEIN, điểm/review;
- dữ liệu `Dữ liệu backtest` theo mốc thời gian;
- sổ đối chiếu các đơn hoàn/hủy;
- kết quả cold-start, formula ranking và time-split đã xuất trong `prototype_results`.

Còn thiếu hoặc độ phủ thấp:

- snapshot đơn thành công theo ngày cho từng mã;
- ngày listing bắt đầu/dừng;
- impressions, views, clicks, conversion;
- giá vốn, phí sàn, chi phí quảng cáo, chi phí hoàn;
- tồn kho theo thời điểm;
- dữ liệu ứng viên chưa được chọn;
- ảnh/review thô và embedding ảnh/text.

Vì vậy, bản hiện tại chỉ được dùng cho **prototype ranking và backtest có giới hạn**, chưa phải hệ thống tự động nhập hàng.

## 4. Kiến trúc logic

```text
                         ┌──────────────────────────────┐
                         │ User / Seller                 │
                         │ mục tiêu, ngân sách, dịp,    │
                         │ ràng buộc danh mục            │
                         └──────────────┬───────────────┘
                                        │
                         ┌──────────────▼───────────────┐
                         │ Agent Orchestrator             │
                         │ plan → gọi tool → kiểm tra    │
                         │ → giải thích → xin duyệt       │
                         └───────┬───────────┬──────────┘
                                 │           │
                  ┌──────────────▼───┐   ┌──▼────────────────┐
                  │ Data tools/MCP    │   │ Knowledge/LLM     │
                  │ CRM, Hub, Trend,  │   │ title/image/review│
                  │ SHEIN/GeekBI      │   │ extraction, match │
                  └──────────────┬───┘   └──┬────────────────┘
                                 │          │
                         ┌───────▼──────────▼────────┐
                         │ Canonical data + features  │
                         │ product/listing/shop/time  │
                         └───────┬──────────┬────────┘
                                 │          │
                ┌────────────────▼──┐   ┌──▼─────────────────┐
                │ Global ML model    │   │ Hierarchical TS     │
                │ cold-start demand, │   │ total → category →  │
                │ conversion, risk   │   │ attribute → product │
                └──────────────┬────┘   └──────────┬─────────┘
                               │                   │
                               └────────┬──────────┘
                                        ▼
                         ┌──────────────────────────────┐
                         │ Hybrid demand service         │
                         │ forecast + interval +         │
                         │ confidence + explanation      │
                         └──────────────┬───────────────┘
                                        ▼
                         ┌──────────────────────────────┐
                         │ Price / source / quantity      │
                         │ profit optimizer               │
                         └──────────────┬───────────────┘
                                        ▼
                         ┌──────────────────────────────┐
                         │ Decision portfolio             │
                         │ SCALE / TEST / HOLD / SKIP     │
                         └──────────────┬───────────────┘
                                        ▼
                         ┌──────────────────────────────┐
                         │ Human approval + execution     │
                         │ listing, test order, budget    │
                         └──────────────┬───────────────┘
                                        ▼
                         ┌──────────────────────────────┐
                         │ Outcome logging + monitoring   │
                         │ actual orders/profit/return    │
                         └──────────────┬───────────────┘
                                        └── retrain/backtest
```

## 5. Thành phần hệ thống

### 5.1. Agent Orchestrator

Agent nhận câu hỏi hoặc yêu cầu vận hành, chuyển thành một `DecisionRequest`, rồi chạy workflow có kiểm soát.

Agent được phép:

- hiểu mục tiêu: tối đa lợi nhuận, tăng số đơn, test trend, xả tồn;
- chọn tool dữ liệu cần thiết;
- kiểm tra mốc dữ liệu và độ phủ;
- gọi prediction service;
- yêu cầu optimizer chấm các mức giá/số lượng;
- viết báo cáo dễ hiểu;
- nêu uncertainty và dữ liệu thiếu;
- ghi decision log;
- xin người duyệt trước hành động ghi dữ liệu hoặc phát sinh vốn.

Agent không được:

- tự bịa số đơn, giá vốn hoặc lợi nhuận;
- tự sửa kết quả model;
- tự gọi tool ghi/xóa/publish khi chưa được duyệt;
- dùng dữ liệu tương lai để giải thích dự đoán quá khứ;
- gọi tỷ lệ hoàn là lợi nhuận.

### 5.2. Data connectors

Các connector dự kiến:

| Connector | Dữ liệu | Vai trò |
|---|---|---|
| KBT CRM MCP | đơn, hoàn, hủy, tồn kho, nhập kho, tiền | dữ liệu nội bộ |
| KBT Hub Listing MCP | listing, draft, analytics, shop | trạng thái bán và funnel |
| KBT Trend Hub MCP | keyword, đối thủ, trend, crawler | tín hiệu thị trường |
| SHEIN/GeekBI | sản phẩm, giá, bán, review, ảnh | candidate và market signal |
| Báo cáo Excel hiện tại | snapshot/báo cáo đã xuất | bootstrap/backfill |

Mỗi connector phải trả `source`, `as_of`, `query`, `coverage` và `warnings` cùng dữ liệu. Nếu tool lỗi, hệ thống ghi `unavailable`, không chuyển thành số 0.

### 5.3. Canonical data layer

Các entity chính:

- `Product`: mã sản phẩm, tên chuẩn, category, attributes, text/image embedding.
- `Listing`: listing_id, product_id, shop_id, created_at, active_from, active_to, status.
- `Shop`: shop_id, source, score, grade, supply reliability.
- `PriceSnapshot`: product/listing, timestamp, selling price, discount, source price.
- `DemandSnapshot`: product/listing, date, active, impressions, views, clicks, orders, revenue, stock.
- `ReturnSnapshot`: product, cohort date, returns, cancels, reason, size, color, delivery.
- `CostSnapshot`: cost, fees, ads, fulfillment, return cost.
- `Candidate`: sản phẩm chưa bán hoặc chưa được chọn, nguồn và bằng chứng thị trường.
- `DecisionLog`: đề xuất, người duyệt, hành động, lý do, prediction version, kết quả thực tế.

Khóa dữ liệu bắt buộc:

```text
product_id + listing_id + shop_id + observed_at
```

Không gộp nhiều mã chỉ dựa trên tên. Gộp sản phẩm tương tự cần có `match_method`, `match_score` và khả năng review thủ công.

## 6. Prediction layer

### 6.1. Global ML demand model

Dùng cho sản phẩm mới hoặc sản phẩm có chuỗi quá thưa.

Input:

- category, attributes, price, source price;
- shop/source quality;
- title/image embedding;
- sản phẩm tương tự;
- review/sold signal từ SHEIN/GeekBI;
- season/event;
- listing/traffic nếu có.

Output:

```json
{
  "orders_7d": {"p50": 3.1, "p10": 1.0, "p90": 8.0},
  "orders_14d": {"p50": 6.2, "p10": 2.0, "p90": 14.0},
  "prob_orders_ge_5_14d": 0.61,
  "model_version": "global-demand-v1",
  "confidence": "medium"
}
```

Target chính là `orders_horizon`, không phải `return_rate`.

### 6.2. Hierarchical time-series forecast

Vì phần lớn mã có ít đơn, forecast theo tầng:

```text
shop total → category → category × price band → attribute group → product
```

Model sản phẩm riêng chỉ bật khi có đủ active days và observations.

Tín hiệu time-series:

- orders/revenue theo ngày hoặc tuần;
- traffic và conversion;
- price/discount;
- stock availability;
- trend keyword;
- mùa vụ và event calendar;
- listing age.

Không dùng chuỗi hoàn/hủy thay cho chuỗi nhu cầu. Hoàn/hủy là outcome/risk series.

### 6.3. Hybrid forecast

Ba phương án phải được backtest và chọn theo dữ liệu:

1. Forecast làm feature cho ML.
2. ML baseline + time-series forecast phần dư.
3. Ensemble học trọng số giữa ML, category forecast, product forecast và similar-product baseline.

Trọng số không hard-code trong production. Chọn bằng rolling time-split trên metric lợi nhuận và top-K selection.

### 6.4. Return/cancel risk model

Đây là model phụ, dùng để điều chỉnh lợi nhuận:

- `p_return_horizon`;
- `p_cancel`;
- risk theo size/màu/shop/listing;
- khoảng tin cậy và cohort maturity.

Không loại mẫu chỉ vì một tỷ lệ hoàn 100% từ 1 đơn. Dùng smoothing và confidence.

## 7. Profit optimizer

Với từng candidate, optimizer chạy nhiều kịch bản:

```text
candidate × source_shop × price × quantity × horizon
```

Công thức:

```text
successful_orders = demand_orders × (1 - p_return - p_cancel)
contribution = selling_price - product_cost - platform_fee - fulfillment_cost
expected_profit = successful_orders × contribution
                  - expected_returns × return_cost
                  - ad_cost
                  - holding_cost
```

Output cần có:

- recommended price;
- test quantity;
- scale quantity;
- capital required;
- expected revenue/profit;
- downside/base/upside scenario;
- condition để scale/stop.

Nếu thiếu cost/fee, optimizer phải trả trạng thái `partial_economics`, không hiển thị “lợi nhuận thật”.

## 8. Decision policy

| Quyết định | Điều kiện dự kiến |
|---|---|
| `SCALE` | lợi nhuận kỳ vọng cao, uncertainty chấp nhận được, supply đủ |
| `TEST` | upside tốt nhưng thiếu bằng chứng; vốn thử nhỏ |
| `HOLD` | tín hiệu chưa đủ hoặc cần thêm traffic/giá/ảnh |
| `SKIP` | lợi nhuận kỳ vọng âm, supply rủi ro hoặc demand thấp |
| `FIX_LISTING` | demand có tín hiệu nhưng click/conversion/size issue cần sửa |
| `SWITCH_SOURCE` | cùng mẫu có source khác cho contribution tốt hơn |

Ngân sách nên là portfolio:

- phần chính cho winner có bằng chứng;
- phần test cho mẫu tương tự winner;
- phần exploration cho trend mới.

Agent chỉ đề xuất phân bổ; người dùng duyệt ngân sách và hành động có chi phí.

## 9. Hợp đồng input/output của Agent

### `DecisionRequest`

```json
{
  "goal": "maximize_expected_profit",
  "horizon_days": 14,
  "budget_usd": null,
  "candidate_source": ["shein", "geekbi", "trend_hub"],
  "category_filter": null,
  "price_range": null,
  "event": null,
  "constraints": {
    "max_return_rate": null,
    "min_margin_usd": null,
    "max_test_skus": 20
  },
  "as_of": "2026-12-22"
}
```

### `Recommendation`

```json
{
  "run_id": "uuid",
  "candidate_id": "string",
  "decision": "TEST",
  "demand": {
    "orders_7d_p50": 3.0,
    "orders_14d_p50": 6.0,
    "orders_14d_p10": 2.0,
    "orders_14d_p90": 13.0
  },
  "economics": {
    "recommended_price": 34.99,
    "capital_required": null,
    "expected_profit": null,
    "status": "partial_economics"
  },
  "risk": {
    "return_probability": 0.23,
    "confidence": "medium",
    "data_warnings": ["missing_cost"]
  },
  "evidence": [],
  "model_versions": {},
  "approval_required": true
}
```

## 10. Đánh giá và chống leakage

### Cold-start evaluation

- chia product holdout stratified;
- train chỉ trên feature biết trước khi bán;
- test trên mã chưa thấy;
- so với baseline category × price;
- metric: MAE/WAPE, Precision@K, Orders Captured, top-K lift.

### Time-series evaluation

Dùng rolling time split:

```text
train: các mốc trước T
test: horizon sau T
```

Không random split cho forecast.

### Business evaluation

Metric quyết định:

- expected profit@K;
- actual profit@K;
- revenue@K;
- capital efficiency;
- hit rate của `SCALE`;
- uplift so với cách chọn hiện tại;
- calibration của khoảng dự báo.

Không dùng riêng accuracy số đơn để quyết định model tốt.

### Các biến cấm khi dự đoán sản phẩm mới

- tổng đơn cuối kỳ;
- hoàn/hủy phát sinh sau thời điểm dự báo;
- giao hàng đã xảy ra;
- warning được tạo từ tương lai;
- feature tổng hợp toàn dataset có chứa target;
- thông tin listing cập nhật sau `as_of`.

## 11. Quan sát và audit

Mỗi run phải ghi:

- input request;
- data sources và `as_of`;
- feature version;
- model versions;
- predictions;
- optimizer assumptions;
- tool calls;
- agent explanation;
- human approval;
- actual outcome sau 7/14/30 ngày.

Dashboard cần có bốn lớp:

1. **Executive verdict:** nên làm gì và vì sao.
2. **Model performance:** model có chọn đúng top sản phẩm không.
3. **Recommendation table:** demand, price, expected profit, uncertainty.
4. **Data warnings:** dữ liệu thiếu và giả định đang dùng.

## 12. Triển khai theo giai đoạn

### Phase 0 — Kiểm toán và chuẩn hóa

- giữ prototype hiện có làm baseline;
- chuẩn hóa schema và product identity;
- sửa phân biệt toàn bộ đơn, đơn đủ hạn, hoàn quan sát;
- tạo data quality report;
- không tự động hóa quyết định vốn.

### Phase 1 — Agent read-only + prototype ranking

- Agent gọi các MCP read-only;
- dùng model cold-start và formula hiện có;
- thêm explanation/evidence;
- tạo `TEST/HOLD/SKIP`;
- người dùng duyệt thủ công.

### Phase 2 — Demand snapshots và hybrid model

- thu thập `product × day` snapshots;
- thêm traffic, price, stock, listing age;
- train global ML và hierarchical time-series;
- rolling time-split;
- so sánh ML-only, TS-only, hybrid và baseline.

### Phase 3 — Economics và portfolio

- bổ sung cost/fee/ads/return cost;
- optimizer giá và quantity;
- budget allocation;
- theo dõi actual profit;
- dashboard decision-centric.

### Phase 4 — Controlled automation

- agent tự tạo báo cáo định kỳ;
- tự đề xuất test budget;
- vẫn cần approval cho publish, nhập hàng, đổi shop hoặc hành động tốn tiền;
- bandit chỉ triển khai sau khi có đủ decision log và outcome.

## 13. Quyết định công nghệ dự kiến

- **Python/pandas:** bootstrap Excel và ETL ban đầu.
- **scikit-learn/LightGBM hoặc model tương đương:** global ML và ranking.
- **Forecasting:** hierarchical baseline trước; sau đó chọn model theo backtest, không cố định sớm.
- **LLM/Agent:** orchestration, extraction, semantic matching, explanation, tool use.
- **SQLite/PostgreSQL:** canonical snapshots, predictions, decision log; prototype có thể bắt đầu SQLite.
- **FastAPI:** prediction/optimizer service khi tách khỏi script.
- **HTML dashboard:** quan sát model, recommendation và audit; không chứa logic huấn luyện.

## 14. Nguyên tắc an toàn vận hành

- Token/API key chỉ ở environment/secret manager, không ghi vào markdown, log hay repo.
- Tool ghi dữ liệu phải tách khỏi tool đọc dữ liệu.
- Mọi hành động có thể tạo chi phí cần approval.
- Không gọi dữ liệu lỗi là zero.
- Không đưa recommendation nếu thiếu mốc dữ liệu hoặc cost quan trọng mà không gắn cảnh báo.
- Agent phải nói rõ “ước tính”, “dự báo” hay “đã quan sát”.
- Kết quả model phải tái lập được từ `run_id`, version và input snapshot.

## 15. Đề xuất cải tiến sau khi review folder `Agent`

Phần này là backlog kiến trúc, chưa phải thay đổi code. Các đề xuất được xếp theo mức độ ưu tiên.

### P0 — Cần sửa trước khi dùng kết quả để ra quyết định kinh doanh

#### 15.1. Tách rõ “đánh giá model” và “chạy vận hành catalog”

Hiện pipeline chạy cả hai pool trong một lần:

- holdout 100 mẫu để benchmark;
- toàn bộ catalog 983 mẫu để đề xuất vận hành.

Cần giữ hai namespace/output độc lập:

```text
benchmark/   chỉ chứa test outcomes và metric
operational/ chỉ chứa recommendation tiền bán, không chứa actual outcomes
```

Không để `post_hoc_audit_only` đi cùng output vận hành mà UI/Agent có thể đọc nhầm. Audit có thể join sau bằng `run_id + candidate_id`, nhưng phải nằm ở artifact riêng.

#### 15.2. Không chỉ dùng một holdout; thêm rolling time-split cho cold-start

Holdout product hiện tại trả lời “model có generalize sang mã chưa thấy không”, nhưng không trả lời “nếu chạy ở ngày T thì model có dự đoán được tương lai không”. Cần thêm:

- train trước ngày T, test sau ngày T;
- nhiều cutoff T, không chỉ một cutoff;
- report mean, median, p10/p90 metric;
- so sánh Pure ML, V2 Cascade, Hybrid Agent và baseline ở cùng candidate pool.

Top-10 hiện đang tốt hơn Pure V2 trên một holdout (60% vs 50% Net Winner), nhưng chưa đủ để kết luận Agent luôn cải thiện. Phải report uplift theo nhiều split và khoảng tin cậy bootstrap.

#### 15.3. Dùng cross-fitting cho Stage 3 structured/LLM judge

Structured Agent hiện chấm các hồ sơ được xây từ rule/formula/KNN đã học từ cùng nguồn lịch sử. Dù `actual_*` bị che, Stage 3 vẫn có thể kế thừa bias từ Stage 2.

Cần tạo dossier và rule/formula chỉ từ train fold tương ứng, sau đó chấm test fold. Với LLM judge:

- prompt không chứa outcome;
- candidate được anonymize;
- cache verdict lưu `prompt_hash`, `model`, `temperature`, `schema_version`;
- chạy lại cùng prompt phải tái lập hoặc ghi rõ phiên bản khác.

#### 15.4. Chống score saturation ở toàn bộ pipeline

Code đã sửa thứ tự bằng `unclipped_rank_score`, nhưng output vận hành vẫn có rất nhiều `Hybrid 100.0`. Điểm hiển thị bị clamp làm mất thông tin thứ hạng.

Cần tách ba trường:

```text
raw_rank_score       điểm liên tục để sort
calibrated_probability xác suất đã calibration
display_score        điểm 0–100 chỉ để hiển thị
```

Không dùng `display_score` để sort, threshold hoặc phân bổ vốn. UI phải cho thấy hạng và khoảng cách raw giữa hai candidate.

#### 15.5. Không để catalog chưa có ảnh bị gọi là multimodal đã hoàn tất

Run hiện ghi `Ảnh local đã nạp: 0/25`, nhưng vẫn gọi là “Multimodal Agent vòng chốt”. Khi không có ảnh, backend structured chỉ trả `unavailable_no_image` và suy luận từ text/evidence.

Cần có trạng thái rõ:

```text
structured_text_evidence_only
multimodal_vlm_with_images
mixed_mode
```

Nếu `images_attached == 0`, không được dùng claim “đã kiểm định ảnh”. Recommendation phải có `visual_gate = not_run` và có thể bị hạ confidence nếu ảnh là dữ liệu bắt buộc.

### P1 — Cải thiện độ chính xác và khả năng giải thích

#### 15.6. Tách product identity khỏi listing identity trước fuzzy dedup

`fuzzy_dedup_candidates` hiện dùng token title bỏ brand và khoảng giá. Có nguy cơ:

- gộp nhầm hai sản phẩm khác form nhưng cùng từ khóa;
- giữ nhầm clone vì title khác nhiều;
- chọn record đầu tiên làm đại diện, không nhất thiết là source/shop tốt nhất.

Nên tạo entity resolution riêng:

```text
product_design_id
listing_id
source_shop_id
match_method
match_score
match_review_status
```

Khi gộp clone, chọn representative theo tiêu chí có thể cấu hình: ảnh, giá, shop, availability, review và data completeness; giữ toàn bộ alternatives để optimizer so sánh nguồn.

#### 15.7. Calibrate xác suất và khoảng dự báo

ROC-AUC/lift chỉ đánh giá thứ hạng, không cho biết `0.61` có thực sự gần xác suất 61% hay không. Cần thêm:

- reliability curve;
- Brier score / log loss;
- calibration theo nhóm `low/medium/high`;
- prediction interval coverage cho p10–p90;
- sample-size-aware confidence.

Không để confidence của Agent chỉ dựa vào số rule/formula khớp; phải tính cả độ phủ, độ mới của candidate và khoảng bất định model.

#### 15.8. Đánh giá Agent bằng rubric tách khỏi “đúng/sai sản phẩm”

Stage 3 nên có bộ metric riêng:

- **selection quality:** Net Winner@K, net orders captured, return traps;
- **portfolio quality:** category/brand concentration, downside risk;
- **reasoning quality:** evidence citation precision, không bịa số, tuân thủ visual unavailable;
- **stability:** cùng dossier có đổi quyết định không;
- **cost/latency:** token/API cost, thời gian chạy.

Human review chỉ chấm phần reasoning/evidence trên mẫu nhỏ; không dùng human preference thay cho outcome backtest.

#### 15.9. Giảm quy tắc mùa vụ hard-code

`assess_seasonality` đang hard-code Christmas, Halloween, Valentine và lead-time khoảng 9–12 ngày. Nên chuyển thành `event_calendar` có version:

```json
{
  "event": "valentine",
  "market": "US",
  "event_date": "2027-02-14",
  "order_cutoff": "2027-02-01",
  "shipping_days": {"p50": 9, "p90": 12},
  "source": "calendar_or_ops_config"
}
```

Mọi seasonal adjustment phải lưu source, version và assumption; không để logic ngày lễ nằm rải trong code.

#### 15.10. Làm rõ “time-series demand” với “return-series”

Backtest hiện đã có demand time-split, nhưng hệ thống dễ bị hiểu nhầm vì dossier cũng đưa category momentum và return risk vào cùng luồng. Cần đặt tên output rõ:

```text
demand_forecast
return_risk_forecast
seasonal_context
```

Không dùng event hoàn/hủy làm proxy cho demand. Khi chưa có `product × day` orders/traffic, phải gắn `forecast_status = insufficient_daily_demand_history`.

### P2 — Hoàn thiện economics và production readiness

#### 15.11. Xây economics gate trước khi cho nhãn SCALE

Hiện hệ thống đúng khi ghi `partial_economics`, nhưng vẫn dùng thuật ngữ `SCALE` trong một số shortlist. Khi thiếu cost/fee/ads/return cost, policy nên giới hạn:

```text
PRIORITY_TEST / TEST_WITH_SIZE_GUARD / HOLD
```

Chỉ cho `SCALE` khi có đủ tối thiểu:

- product cost;
- platform/payment fee;
- expected ad cost;
- return processing cost;
- stock/availability;
- margin confidence.

`expected_profit` phải có base/downside/upside, không chỉ một số điểm.

#### 15.12. Thêm budget/quantity optimizer thực sự

Kiến trúc đã mô tả optimizer nhưng folder hiện chưa có module tính:

- giá bán tối ưu;
- test quantity;
- capital required;
- expected profit theo kịch bản;
- portfolio dưới budget constraint.

Nên tách module `economics_optimizer` khỏi Agent judge. Agent chỉ truyền constraint và giải thích kết quả optimizer.

#### 15.13. Tạo decision log và outcome loop

Hiện output có `run_id`, nhưng chưa có lifecycle đầy đủ:

```text
recommendation → human_decision → executed_at → actual_7d/14d/30d → outcome
```

Cần lưu cả candidate bị bỏ và lý do bỏ để chống selection bias. Mỗi recommendation cần liên kết:

```text
run_id, candidate_id, model_version, dossier_hash, decision, approver, outcome_id
```

Đây là dữ liệu bắt buộc để đánh giá uplift so với cách chọn hiện tại và huấn luyện bandit sau này.

#### 15.14. Tạo schema validation và contract tests

Các JSON hiện được tạo bằng dict tự do. Nên có schema version cho:

- `CandidateDossier`;
- `AgentVerdict`;
- `Recommendation`;
- `HoldoutBenchmark`;
- `DecisionLog`.

Validate trước khi ghi output; reject các verdict thiếu decision, confidence, evidence hoặc chứa field outcome trong dossier tiền bán.

#### 15.15. Tăng kiểm soát dữ liệu nhạy cảm và chi phí VLM

VLM path gửi dossier/ảnh ra external provider. Cần thêm:

- redaction/allowlist field trước khi gửi;
- log provider/model/latency/cost, không log token;
- giới hạn kích thước ảnh và resize trước base64;
- cache theo `image_hash + dossier_hash + model_version`;
- retry có giới hạn và fallback rõ;
- không gửi ảnh nếu chưa có approval chính sách dữ liệu.

#### 15.16. Tách run artifact và tránh ghi đè

`decision_run.json`, `decision_run.md` và `vlm_prompts_top25.json` đang bị ghi đè sau mỗi lần chạy. Nên lưu:

```text
Agent/outputs/runs/<run_id>/decision_run.json
Agent/outputs/runs/<run_id>/decision_run.md
Agent/outputs/runs/<run_id>/prompts.json
```

Tạo một `latest.json` chỉ là pointer tới run mới nhất. Điều này cần cho reproducibility, rollback và so sánh model.

## 16. Thứ tự triển khai đề xuất

1. **P0.1:** tách benchmark/operational artifacts và loại post-hoc outcome khỏi operational output.
2. **P0.2:** thêm nhiều rolling time-split/cross-fitting; báo cáo mean và khoảng tin cậy.
3. **P0.3:** tách `raw_rank_score`, probability và display score; loại saturation khi sort.
4. **P0.4:** gắn trạng thái `text_evidence_only` khi không có ảnh; không claim multimodal đã chạy.
5. **P1.1:** thêm entity resolution có product/listing/source identity.
6. **P1.2:** calibration + Agent rubric + stability test.
7. **P2.1:** economics gate, optimizer giá/số lượng và scenario profit.
8. **P2.2:** decision log/outcome loop, schema validation và versioned run artifacts.

## 17. Tiêu chí hoàn thành trước production

Không chuyển sang tự động hóa khi chưa đạt các điều kiện:

- không có leakage trong benchmark và operational run;
- performance uplift lặp lại qua nhiều time-split, không chỉ một holdout;
- mọi probability/confidence có calibration report;
- mọi recommendation có evidence, data freshness và warning;
- ảnh thiếu được biểu diễn là `not_run`, không bị gọi là multimodal;
- có economics đầy đủ hoặc policy chặn `SCALE`;
- có human approval và decision/outcome log;
- có artifact immutable theo `run_id`;
- tool write vẫn bị khóa mặc định.

