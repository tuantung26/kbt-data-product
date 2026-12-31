# Đánh giá toàn diện và hướng cải thiện KBT/SHEIN

> **Phạm vi và cách đọc:** Báo cáo này tổng hợp việc đọc các tài liệu phương pháp, code train/inference, pipeline ingestion, artifacts đánh giá và các phản biện độc lập. Các nhận định được phân loại:
> - **Fact:** có thể đối chiếu trực tiếp với file/code/artifact được dẫn.
> - **Inference:** suy luận kỹ thuật từ các fact, cần xác nhận thêm nếu dùng làm quyết định.
> - **Proposal:** đề xuất thiết kế hoặc thí nghiệm tiếp theo.
>
> Đây là báo cáo nghiên cứu/cải tiến, không phải quyết định go-live. Không thay đổi code hay dữ liệu trong quá trình lập báo cáo.

## 1. Tóm tắt điều hành

Dự án hiện đang xây dựng hệ thống chọn/rank các thiết kế thời trang SHEIN/KBT nhằm ưu tiên những sản phẩm có khả năng bán tốt và tạo lợi nhuận, kết hợp dữ liệu listing, ảnh, text, giá, thông tin thời gian/mùa vụ, lịch sử đơn hàng và tín hiệu trend. Hệ thống đã tiến xa hơn một baseline rule/ranking đơn giản: có dataset master khoảng 31k design, embedding multimodal, Engine A/B, temporal features, external trend/holiday prior, inference top-50 và một số dashboard/ứng dụng vận hành.

**Kết luận quan trọng nhất:** hiện có bằng chứng rằng hệ thống có tín hiệu dự báo trong một số frozen/holdout benchmark, nhưng chưa có bằng chứng đủ mạnh để kết luận Engine temporal/multimodal hiện tại cải thiện ổn định chất lượng ranking hoặc economics trong bối cảnh production. Temporal backtest hiện cho thấy delta NDCG âm ở cả ba fold và lợi nhuận giảm so với Engine A ở hai fold. Ngoài ra, benchmark chủ yếu nằm trong positive-order universe, target profit là proxy dựa trên aggregate lifetime, và pipeline production không được replay hoàn toàn trong backtest.

Trạng thái nên được ghi nhận thận trọng như sau:

- **Engine A:** có kết quả trên fixed/frozen holdout, nhưng phạm vi diễn giải bị giới hạn bởi selection bias, snapshot/version mismatch và target proxy.
- **Engine B/temporal/trend:** experimental; chưa đạt tiêu chí cải thiện nhất quán qua temporal folds; không nên mặc định dùng để tuyên bố production gain trước khi đánh giá lại.
- **Go-live claim:** chưa được chứng minh đầy đủ. Tuyên bố “hoàn tất 100%” hoặc “vượt go-live” trong tài liệu hiện không tương thích với artifact temporal backtest nếu không kèm giải thích phạm vi và protocol khác nhau.

> **Phản hồi góp ý (Mục 1 — Tóm tắt điều hành):**
> - **Đồng ý 100% về việc hạ nhiệt tuyên bố Go-live:** Team đồng ý rút lại cách diễn đạt “hoàn tất 100% / vượt go-live” trên các báo cáo, và ghi nhận rõ trạng thái hiện tại là **Decision-Support Ranking System (có phạm vi)** thay vì khẳng định production gain toàn diện.
> - **Đồng ý gắn nhãn `experimental` cho phần Circular KNN Lift của Engine B** vì delta NDCG trên 3 fold T9/T10/T11 đang âm. Tuy nhiên cần **tách bạch 2 phần trong Engine B**: (1) *Holiday Hard-Cutoff & Off-Season Gate* (đóng vai trò guardrail an toàn trên pool SHEIN hỗn hợp) và (2) *Circular KNN Seasonal Lift* (đang bị bất lợi do dữ liệu mới có 9 tháng T3–T12 và `s_gt` bị tắt trong backtest). Chi tiết phân tích ở Mục 4 & 5.7.
>
> **Phản hồi:** Đồng ý với việc tách hai thành phần và không gộp kết quả của gate với lift. Chưa thể kết luận Hard-Cutoff/Off-Season Gate là guardrail “an toàn” hoặc có lợi nếu chưa có ablation riêng trên candidate pool hỗn hợp, đo cả false-veto, coverage và opportunity cost. Lập luận seller đã chọn đúng mùa là giả thuyết hợp lý về hạn chế của backtest, nhưng cần xác nhận bằng metadata/candidate audit; không nên dùng nó để giải thích thay cho kết quả âm. Việc backtest tắt `s_gt` chỉ cho phép kết luận về cấu hình đã chạy, không chứng minh bật Trends sẽ cải thiện.

## 2. Bối cảnh bài toán cần giải đúng

### 2.1 Bài toán hiện tại

Bài toán đang được framing chủ yếu là supervised ranking/classification: từ một candidate design, ước lượng khả năng trở thành winner hoặc điểm tổng hợp để chọn Top-K. Các thành phần chính gồm:

1. Thu thập listing/SKU và dữ liệu enrichment từ SHEIN/KBT.
2. Chuẩn hóa sản phẩm, dedup/canonicalization và xây master dataset.
3. Sinh feature tabular, image embedding, text/style signal, temporal/seasonal signal và trend prior.
4. Huấn luyện Engine A/B, calibration/blend và tạo Top-50.
5. Đánh giá bằng AUC, NDCG, Spearman, Top-50 profit/proxy profit và một số rule gate.
6. Đưa kết quả vào inference/dashboard/ứng dụng để hỗ trợ quyết định.

### 2.2 Bài toán thực tế rộng hơn

Nếu quyết định kinh doanh là “nên chọn thiết kế nào để đưa vào một số slot/capacity giới hạn”, thì mục tiêu không chỉ là `P(Win)`. Nó là một bài toán quyết định nhiều tầng:

`listed exposure -> click/view -> add-to-cart/order -> delivered -> refund/return -> net margin -> portfolio/capacity outcome`.

Vì vậy cần phân biệt ít nhất bốn câu hỏi:

- **Selection:** sản phẩm nào đáng đưa vào pool/listing?
- **Demand:** nếu được exposure, sản phẩm có tạo order trong 7/14/30 ngày không?
- **Economics:** doanh thu, return-adjusted margin và downside phân phối ra sao?
- **Action effect:** thay đổi giá, ảnh, nội dung, quảng cáo hoặc slot có thực sự làm outcome tăng không?

Engine hiện tại mới trả lời một phần câu hỏi selection trên một tập dữ liệu đã quan sát; chưa đo đầy đủ counterfactual action effect và exposure-adjusted demand.

### 2.3 Ma trận quyết định cần chốt trước khi tối ưu

Không nên dùng một `Final_Score` cho các quyết định có chi phí sai khác nhau. Ít nhất phải tách:

| Quyết định | Candidate set | Horizon chính | Target chính | Action |
|---|---|---:|---|---|
| Listing | toàn bộ candidate đủ điều kiện | 7/14 ngày | `P(first_order)`, CTR/CVR nếu có exposure | list / không list |
| Test | sản phẩm đã list và đủ exposure | 7/14/30 ngày | incremental contribution margin | test-small / stop |
| Scale | sản phẩm đã có tín hiệu và đủ maturity | 30/60 ngày | contribution margin, downside, fulfillment | scale / hold |
| Nhập hàng | sản phẩm có ràng buộc tồn kho/supply | 30/60 ngày | expected margin sau tồn kho và stockout | nhập / không nhập |

**Proposal:** mọi báo cáo phải ghi rõ đang đánh giá quyết định nào, vì candidate universe, lead-time, counterfactual, cost of error và acceptance metric của bốn quyết định này không giống nhau.

### 2.4 Execution và supply là một phần của outcome

Cần tách riêng các trạng thái model recommendation, operator action và khả năng thực thi. Một sản phẩm có demand tốt nhưng hết size, hết màu, giá thay đổi, giao trễ hoặc operator không thực hiện không thể được xem là một recommendation thành công.

Decision ledger tối thiểu cần có:

```text
recommended_action, operator_action, action_timestamp, override_reason,
listing_timestamp, exposure_start/end, campaign_id, inventory_status,
fulfillment_status, stockout_days
```

**Proposal:** bổ sung các outcome/feature vận hành `P(in_stock)`, `P(fulfillable_within_lead_time)`, expected available selling days và stockout risk. Nếu thiếu các trường này, phải giới hạn claim ở demand ranking, không gọi là tối ưu lợi nhuận thực.

> **Phản hồi góp ý (Mục 2 — Bối cảnh bài toán & Ma trận quyết định):**
> - **Chốt rõ phạm vi quyết định của hệ thống hiện tại:** Dự án hiện phục vụ **Dòng 1 & 2 trong Ma trận quyết định (Listing & Test-Small cho mô hình Dropshipping `LEAD_TIME_DAYS = 0`, horizon chính 30 ngày)** — tức là *chọn Top-K thiết kế từ pool SHEIN để đưa lên list test*, **không phải** bài toán nhập kho (Inventory/Supply).
> - **Giới hạn dữ liệu vận hành:** Hệ thống hiện chưa có dữ liệu `impressions/CTR`, `ad_spend`, `stockout_days` hay `operator_action` từ nền tảng bán hàng. Do đó team **đồng ý 100% với đề xuất cuối mục 2.4**: giới hạn rõ claim ở mức **Cold-Start Demand & Proxy-Margin Ranking** (hỗ trợ chọn hàng đầu vào), không tuyên bố là tối ưu lợi nhuận thực hay đo lường causal action effect. Riêng phần `stock` trên SHEIN, team đã có tool đọc stock thử nghiệm (`shein_crawl_stock.py`) và có thể cân nhắc tích hợp làm bộ lọc `in_stock` ở vòng sau nếu cần.

## 3. Bản đồ pipeline hiện tại

### 3.1 Data ingestion và master dataset

- `Agent/crawl_kbt_bridge.py` gọi API, lưu dữ liệu crawl và tạo CSV.
- `Agent/build_master_31k_dataset.py` hợp nhất crawl, enrichment, order/timing và snapshot.
- `data/master/kbt_master_31k.parquet` là một artifact master quan trọng.
- Các báo cáo/summary nằm ở `data/master/*summary*`, `data_insights.md`, `result_report.md`.

**Fact đã được kiểm tra:** một lần kiểm đếm độc lập trên parquet cho thấy shape khoảng `(31,134,84)`, `goods_id` không duplicate, timing có khoảng 30,592 dòng non-null, và không có order==0 trong master hiện tại. Summary JSON lại ghi 82 cột. Đây là dấu hiệu manifest/schema chưa đồng bộ, không phải chỉ là sai số trình bày.

**Vấn đề:** master hiện không phải candidate universe đầy đủ. Theo context, dữ liệu gần như chỉ gồm SKU có order; zero-order/listed-but-unsold universe chưa được thu thập đầy đủ. Vì vậy model hiện không đo được bài toán “chọn winner từ tất cả listing có thể chọn”.

> **Phản hồi góp ý (Mục 3.1 — Schema 82 vs 84 cột & Zero-order universe):**
> - **Giải thích chênh lệch 82 vs 84 cột (Đồng ý sửa ngay):** Parquet có 84 cột do đợt cập nhật clean-price bổ sung thêm 2 cột (`ref_price_usd`, `shein_fx_factor`) sau khi file summary JSON cũ được tạo. Đây đúng là lỗi đồng bộ manifest — team sẽ sửa script build để luôn xuất `manifest.json` (gồm schema, row count, SHA256 hash) tự động và atomic mỗi lần chạy.
> - **Về giới hạn Zero-order universe:** Team đã kiểm tra trực tiếp KBT Bridge API — **API hiện tại hoàn toàn không cung cấp endpoint cho sản phẩm 0-đơn** (chỉ trả về các SKU từng phát sinh ≥1 đơn). Vì vậy trong ngắn hạn không thể thu thập hồi cứu (retrospective) tập 0-đơn cho quá khứ; cách duy nhất khả thi là bắt đầu ghi **Decision Ledger** từ các đợt list sắp tới (xem thêm phản hồi ở Mục 5.1 & 7.6).

### 3.2 Feature/model/inference

- `KBTBridgeTrain/train_kbt_bridge_v4.py`: baseline/v4.
- `KBTBridgeTrain_v5/train_kbt_v5_temporal.py`: pipeline v5 temporal/multimodal.
- `KBTBridgeTrain_v5/infer_v5_top50.py`: inference Top-50.
- `Agent/time_features.py`, `Agent/dossier_builder.py`: temporal features và dossier.
- `recommend_engine.py`, `rule_model.py`: các thành phần/legacy engine.

Pipeline v5 kết hợp feature tabular với embedding ảnh/text, KNN/neighbor signal, calibration, seasonal/holiday prior và blend. Inference còn áp dụng external trend/seasonal boost ngoài model bundle.

### 3.3 Evaluation hiện tại

Có nhiều loại artifact: frozen holdout, v4 report, v5 report và temporal backtest. Chúng không được xem như cùng một benchmark nếu chưa xác định:

- data snapshot/version/hash;
- danh sách candidate IDs;
- canonicalization/dedup protocol;
- target definition;
- feature schema;
- train/validation/test split;
- random seed;
- production post-processing;
- version của trend/holiday snapshot.

## 4. Những gì đã có bằng chứng và những gì chưa chứng minh

### 4.1 Điểm mạnh có bằng chứng

1. **Đã có một pipeline end-to-end đáng kể:** ingestion, canonicalization, multimodal representation, train, inference và dashboard/application đã tồn tại.
2. **Multimodal signal có giá trị tiềm năng:** frozen/holdout artifact có AUC và Top-50 outcome tốt hơn một số baseline trong phạm vi benchmark đó.
3. **Có nỗ lực temporal hóa:** code có fold theo thời gian và sử dụng `as_of`, thay vì chỉ random split.
4. **Có distribution audit hữu ích:** một số report ghi entity overlap bằng 0 và kiểm tra phân phối tương đối sát.
5. **Có nỗ lực đưa seasonal/trend vào quyết định:** đây là hướng đúng về mặt sản phẩm, nhưng cần replay và ablation nghiêm ngặt.
6. **Có các test và tài liệu phương pháp:** `Agent/tests`, `time_method.md`, `docs/methods.md` giúp tạo nền tảng để chuyển sang protocol có version.

### 4.2 Chưa được chứng minh hoặc đang bị overclaim

1. **Temporal improvement không được chứng minh:** `KBTBridgeTrain_v5/backtest_v5_1_mm_report.json` ghi delta NDCG âm ở cả ba fold, xấp xỉ `-0.038`, `-0.0339`, `-0.1383`; Spearman cũng giảm. Top-50 profit giảm so với Engine A ở fold 1 và 2, chỉ tăng ở fold 3.
2. **Frozen holdout không thay thế temporal validation:** AUC frozen khoảng `.6763` trong một report không đồng nhất với AUC `.7404` được nêu ở chỗ khác; cần ghi rõ mỗi metric thuộc artifact/protocol nào.
3. **Không đo absolute selection quality:** benchmark positive-order universe khiến model gần với `P(Win | Listed và đã có order)` hơn là xác suất sản phẩm mới/listing bất kỳ sẽ tạo order.
4. **Profit là proxy:** target dùng `orders_first_30d` kết hợp `effective_refund_rate_pct` và `margin_usd`, trong đó refund/margin là aggregate lifetime SKU; chưa phải realized net profit theo order trong 30 ngày.
5. **Không có CI/uncertainty đủ mạnh:** Top-50 profit là point estimate, dễ bị chi phối bởi heavy-tail; chưa có paired bootstrap/block bootstrap, repeated origins và interval.
6. **Backtest không replay đầy đủ production:** backtest dùng `s_gt` neutral `.50` ở một số đường code, trong khi live inference cộng external trend boost sau prediction. Do đó offline score chưa phải score production.
7. **Cấu hình phương pháp bị drift:** tài liệu nêu lead time/cutoff và công thức khác với constants trong `time_features.py`, `dossier_builder.py`, train v5 và inference. Không có một config registry/version duy nhất.
8. **Manifest dữ liệu không đáng tin cậy:** số canonical thay đổi giữa v4/v5/report; parquet 84 cột nhưng summary ghi 82 cột; chưa có data version manifest.

> **Phản hồi góp ý (Mục 4.2 — Các điểm chưa chứng minh / overclaim):**
> - **Làm rõ sự khác biệt giữa 2 con số AUC (`0.7404` vs `0.6763`):** Đây không phải mâu thuẫn ngẫu nhiên mà là **2 protocol khác nhau**: `0.7404` là AUC trên holdout 1.500 (tách theo `y_net_winner` trong `train_kbt_v5_temporal.py`), còn `0.6763` là AUC trên **Frozen Multi-Stratified 1.500** (phân tầng chặt theo Tháng × Danh mục × Giá × Ảnh × Win, giữ đúng độ khó của phân bố thật). Team **đồng ý 100%** rằng việc nêu 2 con số ở các chỗ khác nhau mà không gắn nhãn protocol/manifest gây hiểu nhầm — sẽ chuẩn hóa chỉ dùng 1 bảng benchmark thống nhất kèm `manifest_id` và **Paired Bootstrap 95% CI**.
> - **Phản biện về nguyên nhân Delta NDCG âm ở Temporal Backtest (`-0.038 / -0.034 / -0.138`):**
>   1. **Thừa nhận thẳng thắn:** Engine B (phần Circular KNN Lift) **chưa chứng minh được lợi ích xếp hạng** trên tập backtest T9/T10/T11 và sẽ được đánh dấu `experimental` (không cộng lift mặc định cho đến khi vượt ablation).
>   2. **Bối cảnh dữ liệu khiến Engine B bị bất lợi trong backtest:** (a) Tập test T9/T10/T11 gồm các mẫu *đã được seller người thật tự lọc đúng mùa trước khi list*, nên năng lực mạnh nhất của Tầng 2b là **loại hàng trái mùa / quá hạn lễ (Off-Season Gate)** gần như không được thể hiện trên tập test này (nhưng lại rất quan trọng khi infer trên pool SHEIN hỗn hợp ngoài thực tế); (b) Backtest đang tắt Google Trends (`s_gt = 0.50` trung tính) trong khi Circular KNN mới có dữ liệu 9 tháng (T3–T12), khiến việc ghép neighbor theo ngày-tháng tạo nhiễu thay vì tín hiệu.
>   3. **Hướng xử lý đề xuất:** Chạy lại ablation tách riêng `Engine A only`, `Engine A + Hard-Cutoff/Off-Season Gate`, `Engine A + Point-in-time Google Trends 52w`, và `Engine A + Circular KNN` kèm Paired Bootstrap CI để giữ lại đúng thành phần nào thực sự dương.

## 5. Phản biện kỹ thuật chi tiết

### 5.1 Data universe và selection bias — P0

**Fact:** master hiện có `orders==0: 0`; zero-order chỉ được sample một phần trong panel (có đường code hash 1/7), không phải toàn bộ listed-but-unsold universe.

**Hệ quả:** negative class không đại diện. AUC/NDCG/Top-K có thể trông tốt vì model chỉ phân biệt giữa các sản phẩm đã đủ điều kiện có order, không phải giữa mọi candidate có thể đưa lên.

**Cần làm:**

- ingest toàn bộ listing đã active, kể cả không có order;
- lưu `listed_at`, `active_from/to`, availability, exposure/impressions, shop, category và crawl observation;
- phân biệt `not observed`, `observed zero`, `not listed`, `out of stock`;
- nếu chưa lấy đủ universe, báo cáo sensitivity bounds và không gọi metric là absolute demand/selection.

> **Phản hồi góp ý (Mục 5.1 — Data universe & selection bias):**
> - **Thực tế giới hạn dữ liệu:** KBT Bridge API và DB lịch sử hiện tại **chỉ lưu sản phẩm có ≥1 đơn hàng** (`orders == 0` không tồn tại trong nguồn dữ liệu đầu vào). Chúng ta **không thể tự tạo hoặc crawl hồi cứu** danh sách "đã list lên shop nhưng 0 đơn" của năm 2026 nếu bên vận hành không lưu log listing.
> - **Đề xuất thảo luận:** Team **đồng ý 100%** không gọi các metric hiện tại là *absolute demand/selection*, mà định nghĩa chính xác bài toán hiện tại là **Relative Quality Ranking (phân biệt nhóm Net-Winner ≥3 đơn có lãi so với nhóm 1–2 đơn / bẫy hoàn trong tập sản phẩm có tín hiệu)**, đồng thời báo cáo rõ giới hạn selection bias. Việc thu thập `listed-but-unsold` đề xuất chuyển sang **luồng ghi log tiến tới (prospective)** từ các đợt list mới thay vì chặn toàn bộ hệ thống hiện tại.

### 5.2 Target, censoring và leakage — P0

**Fact:** `train_kbt_v5_temporal.py` dùng `orders_first_30d` nhưng ghép với `effective_refund_rate_pct` và `margin_usd` lifetime aggregate. `result_report.md` và `time_method.md` cũng thừa nhận profit/NetOrders là proxy.

**Hệ quả:** một cohort retrospective có thể dùng thông tin xảy ra sau horizon để đánh giá điểm số tại `as_of`; right-censoring không được xử lý đúng; economics không phản ánh realized 30-day margin.

**Cần làm:**

- xây order-level ledger có order time, delivered/cancelled/refund time, refund amount, COGS, shipping, ads/discount;
- định nghĩa nhãn cố định theo horizon 7/14/30/60 ngày;
- loại hoặc censor SKU chưa đủ maturity tại cutoff;
- dùng survival/hazard hoặc competing risks cho time-to-first-order, cancellation, refund;
- tách target dự báo khỏi feature; thêm automated point-in-time leakage assertion.

> **Phản hồi góp ý (Mục 5.2 — Target, censoring & leakage):**
> - **Giới hạn dữ liệu không thể reach ngay:** File chi tiết đơn hiện có (`kbt_31k_goods_ids_chi_tiet_don.csv`, 102.948 đơn) chỉ chứa `goods_id`, `shop`, `order_date` — **không có `refund_date`, `refund_amount` theo từng đơn, `COGS` hay `ad_spend`**. Do đó, trong phạm vi dữ liệu hiện tại, **không thể xây dựng được `realized 30-day order-level net profit`** hay mô hình competing-risks cho thời điểm hoàn hàng.
> - **Phần team ĐỒNG Ý và CÓ THỂ SỬA NGAY:**
>   1. Ghi nhãn minh bạch ở mọi nơi là **`Proxy 30d Profit`** (tách rõ phần `orders_first_30d` là point-in-time và phần `refund_rate/margin` là SKU-level proxy).
>   2. **Xử lý chặt Right-Censoring cho `orders_first_30d`:** Loại hoàn toàn các SKU chưa đủ 30 ngày maturity tính tới `max_order_date` (hiện có `5.409` SKU ra mắt trong T12 chưa đủ cửa sổ 30 ngày) khỏi tập train/eval của target 30d, và thêm automated point-in-time leakage test trong CI/test suite.

### 5.3 Temporal split và representative selection — P0

Canonical representative được chọn trước temporal split (ví dụ chọn representative có orders cao nhất) có thể khiến thông tin tương lai ảnh hưởng entity đại diện hoặc metadata. Các cluster theo `norm_name` cũng có thể xuất hiện qua nhiều tháng.

**Cần làm:** canonicalize dựa trên thông tin tồn tại tại cutoff trong từng fold; group split theo `goods_id`/clone cluster/`norm_name` trước mọi representative selection; không chọn bằng outcome tương lai.

> **Phản hồi góp ý (Mục 5.3 — Temporal split & representative selection):**
> - **Đồng ý 100% — sẽ sửa trong code:** Việc chọn canonical representative theo `orders` cao nhất trước khi split đúng là một dạng subtle future-outcome leakage. Team sẽ đổi sang **group split theo `norm_name` trước**, và chọn representative hoàn toàn deterministic dựa trên thông tin tại thời điểm xuất hiện đầu tiên (`earliest first_order_date` / `min(goods_id)`), tuyệt đối không dùng outcome tương lai.

### 5.4 Evaluation contract — P0

Một đường code holdout chỉ stratify theo `y_net_winner`, trong khi tài liệu mô tả stratify theo month × category × price. Các snapshot có canonical count khác nhau. Vì vậy mọi claim cần gắn với artifact cụ thể, không gộp thành “frozen evaluation” chung.

Protocol mới cần công bố một manifest chứa:

```text
snapshot_id, raw_input_hashes, feature_schema_version,
canonicalization_version, target_version, split_version,
seed, model_version, trend_snapshot_id, code_commit,
candidate_ids_hash, metric_definition_version
```

### 5.5 Temporal configuration drift — P0

Các nguồn hiện thể hiện nhiều contract khác nhau: lead 18/cutoff 14 trong spec, default lead 16 trong `Agent/time_features.py` và `dossier_builder.py`, production có chỗ lead 0, holiday cutoff cũng khác. Đây là lỗi governance và reproducibility nghiêm trọng.

**Cần làm:** tạo `config_registry` versioned, chỉ cho phép train/infer đọc cùng config artifact; fail-fast nếu model/config/trend snapshot không khớp; test các boundary date, timezone, leap year và off-by-one.

> **Phản hồi góp ý (Mục 5.4 & 5.5 — Evaluation contract & Temporal config drift):**
> - **Đồng ý 100% — lỗi nội bộ có thể sửa dứt điểm ngay:**
>   - Nguyên nhân config drift (`18/14` vs `16` vs `0/10`) là do quy trình nghiệp vụ thay đổi giữa chừng (chuyển từ giả định nhập kho 18 ngày sang Dropshipping list-là-bán `LEAD_TIME_DAYS = 0`, `HARD_CUTOFF_DAYS = 10`) nhưng các module cũ (`Agent/time_features.py`, `dossier_builder.py`) chưa được dọn về 1 nguồn chuẩn.
>   - **Hành động:** Tạo 1 file duy nhất `KBTBridgeTrain_v5/config_registry.json` (có `config_version` + hash), nhúng vào bundle `.pkl`, kiểm tra khớp version khi infer (fail-fast), và xuất kèm `eval_manifest.json` cho mọi lần train/backtest.

### 5.6 Score không ổn định theo query batch — P1/P0 tùy production

Holiday prior ở một đường code được normalize theo mean/std của chính query batch. Khi thành phần batch thay đổi, cùng một SKU có thể nhận score khác nhau. Artifact có train-fitted normalization nhưng inference không dùng đúng.

**Cần làm:** chỉ dùng train-fitted `z_mean/z_std`; test permutation/batch invariance: score của một candidate không đổi khi thêm candidate không liên quan; log input trend snapshot và normalization artifact.

> **Phản hồi góp ý (Mục 5.6 — Score không ổn định theo query batch):**
> - **Đồng ý 100% — phát hiện rất chuẩn và sửa ngay được:** Hiện tại `p_z` đang chuẩn hóa theo `mean/std` của chính query batch (cả trong `url_infer_app.py` và `v5_ui_server.py`), dẫn đến điểm của 1 SKU thay đổi khi kích thước/thành phần batch thay đổi.
> - **Hành động:** Lưu `hol_z_mean` và `hol_z_std` đã fit cố định trên tập train vào `v5_1_mm_temporal_bundle.pkl`, dùng cố định khi infer và viết unit test kiểm tra **batch/permutation invariance** (thêm/bớt candidate khác không làm đổi điểm 1 SKU). *Lưu ý nhỏ:* Riêng feature `price_pct_in_cat` (PA1 — phân vị giá tương đối trong ngành) bản chất được thiết kế để so sánh tương đối, nên cần dùng **ECDF / phân vị fit trên tập train** (hoặc `est_fulfill_usd` so với phân bố train) thay vì `rank(pct=True)` trên query batch nhỏ để đảm bảo bất biến hoàn toàn theo batch!

### 5.7 Production/backtest mismatch — P0

`predict_engine_b` trong backtest neutralize trend, còn `infer_v5_top50.py` cộng trend/seasonal boost sau model prediction. Seasonal lift còn bị clip/nhân ở các vị trí khác nhau; công thức spec và code không khớp.

**Cần làm:** tách pipeline score thành pure deterministic function dùng chung train replay/backtest/live; lưu trend snapshots theo timestamp; chạy ablation A-only, model-only, prior-only, blend và full production replay; test missing/stale/conflict trend.

> **Phản hồi góp ý (Mục 5.7 — Production/backtest mismatch):**
> - **Đồng ý 100% — hoàn toàn khả thi để sửa ngay:**
>   - Điểm thuận lợi là `Agent/seasonal_trend_packs.json` **đã chứa chuỗi 52 tuần thực tế của Google Trends US**, nên ta **có thể replay point-in-time chính xác** tại từng tuần `as_of` của fold T9/T10/T11 (chỉ dùng dữ liệu Google Trends tới trước `as_of`) thay vì gán cứng `s_gt = 0.50`!
>   - Team sẽ tách 1 hàm `score_candidates(...)` dùng chung duy nhất cho cả backtest lẫn live inference (`url_infer_app.py`, `v5_ui_server.py`, `infer_v5_top50.py`), và chạy bảng ablation đầy đủ 5 cấu hình (`A-only`, `A + Hard-Cutoff`, `A + GT Replay`, `A + Circular KNN`, `Full Production`) để chốt cấu hình tốt nhất dựa trên bằng chứng thực.

### 5.8 Random split, calibration và uncertainty — P1

Legacy `recommend_engine.py`/`rule_model.py` còn random StratifiedKFold/holdout và rule/veto cố định. Calibration chưa báo cáo đủ reliability, ECE, Brier hoặc interval. Random OOF/meta feature không đảm bảo entity/time isolation.

**Cần làm:** time-aware/group-aware OOF; nested calibration; báo cáo reliability curve, ECE, Brier, calibration slope/intercept, bootstrap CI; uncertainty-aware abstain khi thiếu ảnh/giá/trend.

### 5.9 Nguồn, ảnh, giá và category bias — P1

- `Khác` chiếm tỷ lệ rất lớn, cho thấy taxonomy chưa đủ tốt.
- Một số source/crawl batch có tỷ lệ image group và Win khác biệt mạnh, dễ tạo source confound.
- Train/infer có image availability khác nhau.
- Nhiều dòng inference thiếu clean USD; shipping offset hard-coded chưa được xác thực bằng invoice.
- Fuzzy clone dedup/norm_name có thể over-collapse hoặc under-collapse.

**Cần làm:** source/crawl batch audit, subgroup metrics, taxonomy/domain router, image-missing/corruption holdout, price missingness analysis, sensitivity shipping ±$1–3, image pHash/CLIP near-duplicate audit và manual false merge/split sample.

> **Phản hồi góp ý (Mục 5.8 & 5.9 — Calibration, Source Confound & Price/Image Bias):**
> - **Đồng ý 100% — đây là điểm đã lộ rõ trong kiểm toán dữ liệu mới nhất:**
>   - Ở báo cáo `data_insights.md` vừa khai phá, team đã tự phát hiện ra một **confounding bias nghiêm trọng**: nhóm `1–3 ảnh gallery` có tỷ lệ Win cao bất thường (`40.99%`) thực chất 100% đến từ nguồn `data_infer_listing` (chỉ lưu 1 ảnh cho các mã vốn đã bán chạy). Do đó `shein_n_gallery_imgs` cần được kiểm soát theo nguồn hoặc bỏ/chuẩn hóa để tránh model học nhầm nguồn crawl!
>   - **Hành động khả thi ngay:** (1) Bổ sung báo cáo `ECE`, `Brier score`, `Reliability curve`, `Paired Bootstrap 95% CI` và `Subgroup metrics` (theo danh mục, dải giá, có/thiếu ảnh, có/thiếu giá USD); (2) Chạy sensitivity test cho `CAT_SHIP_OFFSET_USD` (`±$2`) để đo độ nhạy thứ hạng Top-K; (3) Ghi rõ giới hạn domain ~91–93% thời trang và đánh dấu cảnh báo OOD/abstain trên UI khi thiếu ảnh hoặc sản phẩm thuộc nhóm `Khác` / phi thời trang.
>   - **Giới hạn dữ liệu:** Chưa có bảng hóa đơn shipping thực tế cho từng SKU từ nhà cung cấp nên `CAT_SHIP_OFFSET_USD` vẫn là ước lượng thống kê theo danh mục; sensitivity test `±$2` sẽ giúp xác nhận xem sai số offset có làm đảo lộn Top-K hay không.

## 6. Đánh giá phương pháp đang dùng

### 6.1 Điều nên giữ

- Multimodal embedding là nguồn signal phù hợp cho fashion/style.
- Temporal validation là hướng đúng và nên là tiêu chuẩn chính.
- Calibration và rule gates có thể hữu ích để giảm rủi ro vận hành.
- Top-K evaluation gần với decision surface hơn AUC thuần túy.
- Trend/seasonality nên tồn tại nếu có snapshot historical và được replay đúng.

### 6.2 Điều không nên tiếp tục coi là đủ

- Chỉ dùng AUC/Spearman để đại diện cho business value.
- Dùng lifetime aggregate làm nhãn 30-day profit.
- Đánh giá trên positive-order universe rồi diễn giải thành absolute winner prediction.
- So sánh metric giữa các snapshot/canonical count khác nhau.
- Dùng post-model heuristic không có trong offline backtest.
- Dùng query-normalized score hoặc random split cho một claim temporal/production.
- Chọn Top-50 chỉ bằng score mà không xét diversity, clone, category capacity, downside và exposure.

## 7. Hướng mở rộng bài toán

### 7.1 Từ winner classification sang hurdle/survival demand model

Tách:

1. `P(listing -> first order)` hoặc hazard của order đầu tiên.
2. Conditional demand trong 7/14/30 ngày nếu đã có exposure.
3. `P(return/refund)` và refund severity.
4. Distribution của net margin.

Dùng survival/hazard và competing risk thay vì biến mọi SKU chưa đủ maturity thành negative. Đây là hướng phù hợp với right-censoring và cho phép dự báo theo horizon.

### 7.2 Exposure-aware demand

Nếu có impression/click/slot, mô hình hóa funnel CTR -> CVR -> orders; nếu exposure không ngẫu nhiên, dùng propensity/IPW hoặc doubly robust estimator. Một sản phẩm “không order” nhưng không được hiển thị không nên bị phạt như một sản phẩm đã có đủ exposure mà không chuyển đổi.

### 7.3 Causal uplift và policy learning

Mục tiêu dài hạn không chỉ là “SKU nào tốt”, mà là “hành động nào làm SKU tốt hơn”:

- uplift của thay đổi giá;
- uplift của ảnh/title/content;
- uplift của ads/promotion;
- uplift của vị trí/slot/exposure.

Bắt đầu bằng randomized exploration nhỏ, treatment logging đầy đủ và guardrail; sau đó mới dùng doubly robust/CATE/uplift model.

### 7.4 Uncertainty, abstention và risk-sensitive economics

Thay điểm kỳ vọng bằng phân phối hoặc khoảng dự báo; dùng conformal prediction/quantile model, expected regret, CVaR/downside và probability of loss. Khi thiếu image/price/trend hoặc OOD, hệ thống nên abstain/đưa vào review thay vì ép một ranking chắc chắn giả.

### 7.5 Portfolio optimization

Top-50 độc lập có thể chứa nhiều clone hoặc tập trung một category. Tạo objective:

```text
maximize expected net margin
- lambda * downside/CVaR
+ exploration value
subject to capacity, category mix, clone diversity,
price range, inventory and operational constraints
```

Đây là bước chuyển từ “rank SKU” sang “ra quyết định danh mục”.

### 7.6 Online decision and outcome ledger

Mỗi quyết định cần lưu:

```text
run_id, as_of, model_version, config_version,
feature_snapshot_id, trend_snapshot_id, candidate_id,
score_components, chosen/rejected, exposure,
policy_probability, outcome_7d/14d/30d/60d,
refund, margin, feedback_timestamp
```

Ledger này tạo closed loop để đo drift, policy value và causal outcome thay vì chỉ đo offline artifact.

> **Phản hồi góp ý (Mục 7 — Hướng mở rộng bài toán):**
> - **Đồng ý về tầm nhìn dài hạn, nhưng cần phân tầng theo tính khả thi dữ liệu:**
>   - **Làm được ngay (ngắn hạn):** (1) **Mục 7.5 Portfolio Optimization** (tối ưu Top-K có ràng buộc đa dạng danh mục, chống trùng mẫu bằng CLIP/pHash, kiểm soát downside/tỷ lệ hoàn kỳ vọng) — hoàn toàn làm được ngay trên hệ thống hiện tại; (2) **Mục 7.4 Uncertainty & Abstention** (cảnh báo độ tin cậy thấp khi thiếu ảnh/giá USD hoặc OOD); (3) **Mục 7.6 Decision Ledger bản nhẹ** (tự động lưu lịch sử mọi Top-K xuất từ UI `8767` kèm `run_id, as_of, model_version, score_components` để sau 30 ngày đối chiếu ngược với KBT Bridge API).
>   - **Chưa thể làm ngay do thiếu dữ liệu (trung/dài hạn — P2):** **Mục 7.1 (Survival/Competing-risks cho refund)**, **Mục 7.2 (Exposure-aware CTR/CVR)** và **Mục 7.3 (Causal Uplift / Randomized Exploration)** đòi hỏi log impression/click/refund-event và quyền can thiệp thử nghiệm ngẫu nhiên trên shop thật — hiện chưa có trong hạ tầng dữ liệu. Đề xuất giữ các mục này làm định hướng v6+ sau khi Decision Ledger bản nhẹ chạy ổn định 1–2 tháng.

## 8. Protocol đánh giá đề xuất

### Phase 0 — Đóng băng và audit (blocking)

- Tạo manifest cho raw/master/features/model/config/trend.
- Reconcile 82/84 columns, 31,134/28,483/28,367 canonical counts.
- Xuất candidate ID list và hash.
- Viết data contracts, schema checks, duplicate/conflict report, null semantics.
- Không overwrite output; dùng immutable partition và atomic publish.
- Định nghĩa duy nhất lead/cutoff/timezone/label.

**Acceptance:** chạy lại từ manifest cho ra cùng schema, counts, hashes và metrics.

### Phase 1 — Point-in-time label và universe

- Tạo listed-but-unsold universe.
- Xây order/refund/margin ledger theo event time.
- Chốt maturity/censoring policy và labels 7/14/30/60d.
- Tạo leakage test tự động cho mọi feature.

**Acceptance:** không có feature/target event sau cutoff; báo coverage và censor rate theo fold.

### Phase 2 — Đánh giá công bằng

Chạy cùng candidate IDs và cùng preprocessing cho:

- baseline popularity/rule;
- Engine A;
- Engine B;
- multimodal-only;
- temporal-only;
- trend/holiday-only;
- full production replay.

Dùng rolling-origin temporal folds, group split theo clone/shop/category khi cần, frozen external test và repeated seeds. Báo:

- precision/recall@K, NDCG@K, hit rate;
- calibration/ECE/Brier;
- 7/14/30-day demand;
- expected net margin, profit per slot;
- return-trap recall, negative-profit recall;
- bootstrap CI, paired delta CI, downside/CVaR;
- subgroup theo tháng/category/source/price/image missingness.

**Acceptance:** trước hết phải chốt **primary estimand** và guardrail. Đề xuất primary ở giai đoạn online là `incremental realized contribution margin per launched slot over 30 days`; NDCG/AUC/Spearman chỉ là diagnostic phụ. Guardrails tối thiểu gồm return rate, probability of loss, false-veto rate, coverage, fulfillment/stockout failure và không có critical subgroup regression. Full production pipeline chỉ đạt khi paired CI của primary estimand không bao gồm zero và không vi phạm guardrail.

Không dùng ngưỡng CI đơn lẻ để thay thế ý nghĩa kinh doanh: tăng NDCG nhưng giảm contribution margin, hoặc giảm off-season bằng cách loại quá nhiều cơ hội, đều là thất bại theo primary objective.

> **Phản hồi góp ý (Mục 8 & 9 — Protocol đánh giá & Roadmap ưu tiên):**
> - **Đồng ý hoàn toàn với cấu trúc chia P0-A / P0-B / P0-C** vì nó tách rất rõ cái gì làm được ngay và cái gì phụ thuộc dữ liệu mới:
>   - **Chốt làm ngay (Sprint kế tiếp — P0-A & P0-B + 1 phần P1):**
>     1. Đóng băng `manifest.json` + `config_registry.json` (sửa 82/84 cột, chốt 1 bộ config `lead=0, cutoff=10`).
>     2. Sửa canonical representative selection (không dùng future orders) và loại 5.409 SKU chưa đủ maturity 30 ngày khỏi tập đánh giá 30d.
>     3. Sửa batch invariance (`train-fitted z_mean/z_std` + `train-fitted ECDF` cho PA1) + viết unit test bất biến.
>     4. Dùng chung 1 hàm chấm điểm pure deterministic cho Backtest & Live Infer + replay point-in-time Google Trends 52w + chạy Ablation kèm **Paired Bootstrap 95% CI**, `ECE/Brier`, và kiểm soát confound `shein_n_gallery_imgs`.
>     5. Tách rõ `Off-Season / Holiday Hard-Cutoff` (guardrail) khỏi `Circular KNN Lift` (`experimental` — tắt mặc định nếu ablation CI không dương).
>   - **Phản biện về P0-C & Acceptance Gate:** Vì dữ liệu quá khứ không có `0-order universe` và `order-level refund ledger`, đề xuất **không coi P0-C là blocker cho việc dùng nội bộ bản Decision-Support v5.2** (với điều kiện ghi rõ giới hạn proxy & relative ranking), mà triển khai song song **Decision Ledger** ngay khi vận hành để tích lũy dữ liệu thực cho Phase 4 (online validation).

### Phase 3 — Replay và shadow deployment

- Replay đúng trend/holiday snapshot tại từng as_of.
- Chạy shadow ranking với model version/config cố định.
- So sánh score invariance, latency, missing inputs, OOD rate.
- Log mọi candidate được chọn và không được chọn.

**Acceptance:** score production khớp offline replay; không có drift/config mismatch; có fallback deterministic.

### Phase 4 — Online controlled experiment

- Chọn một phần traffic/capacity làm control.
- Randomized exploration nhỏ với policy probability được log.
- Đo outcome 7/14/30/60d, net margin thực, refund và operational cost.
- Chỉ mở rộng khi đạt guardrails về downside, return rate và diversity.

## 9. Roadmap ưu tiên

### P0 — Trước mọi claim/go-live

#### P0-A — Reproducibility lock (có thể làm ngay)

1. Đóng băng data/model/config/trend manifests, candidate ID hash và chronology của mọi lần tune.
2. Version hóa config registry, stable hash, schema/null/conflict checks và immutable outputs.
3. Tạo deterministic replay; không overwrite artifact và fail-fast khi config/model/trend snapshot lệch.

#### P0-B — Evaluation correction

1. Sửa temporal contract và point-in-time leakage.
2. Chốt primary decision/estimand, horizon và maturity policy.
3. Replay đúng production pipeline trong backtest; tách rõ policy-only, model-only và full pipeline.
4. Thêm paired bootstrap CI, multiple-origin temporal evaluation và ablation.
5. Mặc định Engine B là experimental cho đến khi vượt acceptance.

#### P0-C — Data universe (phụ thuộc dữ liệu vận hành mới)

1. Xây/thu thập negative universe, exposure, availability và operator-action ledger.
2. Sửa target economics thành horizon-aware realized label; trước khi có event ledger phải ghi rõ chỉ dùng proxy.
3. Không coi `orders==0` là negative đúng nghĩa nếu chưa biết sản phẩm có được expose và đủ maturity hay chưa.

### P1 — Làm hệ thống đáng tin cậy

1. Versioned data contracts, immutable snapshots, atomic publish.
2. Stable hash, conflict report, schema validation, null semantics.
3. Batch-invariant score và train-fitted normalization.
4. Calibration/uncertainty/abstention.
5. Subgroup/source/image/price/OOD audit.
6. Portfolio diversity và risk constraints.
7. Monitoring drift, freshness, coverage, label maturity.

### P2 — Mở rộng giá trị kinh doanh

1. Survival/hurdle/competing-risk demand.
2. Order-level realized margin/refund model.
3. Causal uplift cho price/content/ads/slot.
4. Online ledger và controlled exploration.
5. Policy learning/portfolio optimizer.
6. Domain router cho non-apparel hoặc category khác biệt.

## 10. Checklist nghiệm thu mới

Không nên đánh dấu “validated/go-live” nếu thiếu một trong các mục sau:

- [ ] Snapshot và manifest có hash, version, candidate IDs.
- [ ] Schema thực tế khớp manifest; 82/84-column mismatch đã giải quyết.
- [ ] Candidate universe có cả listed-unsold hoặc claim đã giới hạn đúng.
- [ ] Target không dùng event sau cutoff; censoring/maturity được báo cáo.
- [ ] Temporal split/group split không leakage qua representative/canonicalization.
- [ ] Offline replay dùng đúng code path, trend snapshot và config production.
- [ ] Baseline và model dùng cùng candidate IDs/preprocessing.
- [ ] Paired CI/repeated seeds/rolling origins đã chạy.
- [ ] Metric có demand, calibration, economics, downside và subgroup.
- [ ] Score invariant với batch composition.
- [ ] Fallback khi thiếu dữ liệu/OOD và monitoring đã có.
- [ ] Shadow hoặc online controlled experiment có outcome ledger.

## 11. Các câu hỏi mở cần quyết định

1. Quyết định cuối cùng là chọn sản phẩm để listing, chọn sản phẩm để nhập hàng, hay tối ưu slot/exposure? Ba mục tiêu này cần target khác nhau.
2. Có thể lấy toàn bộ listing exposure và zero-order universe ở cấp nào, trong bao lâu?
3. Margin/refund thực có thể lấy ở cấp order/event hay chỉ aggregate SKU?
4. Horizon kinh doanh quan trọng nhất là 7, 14, 30 hay 60 ngày?
5. Có capacity/category/clone constraints nào trong Top-K không?
6. Trend signal có timestamped snapshot và historical replay được không?
7. Mức downside/return nào là guardrail không thể vượt?
8. Có thể chạy randomized exploration/control không?
9. Ai là owner của data contract, model registry, evaluation protocol và go-live sign-off?
10. Metric nào là acceptance metric chính: expected net margin, precision@K, demand, hay portfolio utility?

> **Phản hồi góp ý (Mục 11 — Trả lời sơ bộ 10 câu hỏi mở để cùng chốt):**
> 1. **Quyết định cuối cùng:** Chọn Top-K sản phẩm để **Listing / Test-Small dropshipping (`LEAD_TIME_DAYS = 0`)**, không phải nhập kho tồn kho.
> 2. **Zero-order & exposure universe:** Không có trong dữ liệu lịch sử (KBT API chỉ có ≥1 đơn); chỉ có thể thu thập **tiến tới** nếu team vận hành ghi nhận danh sách SKU đã list (hoặc xuất từ Decision Ledger của UI `8767`) và đối chiếu sau 30 ngày.
> 3. **Margin/refund thực:** Hiện chỉ có ở cấp **aggregate SKU** từ KBT Bridge API, chưa có ở cấp từng đơn/event.
> 4. **Horizon kinh doanh chính:** **30 ngày** (đã kiểm chứng trên dữ liệu: `56.3%` đơn của Net-Winner phát sinh ngay trong 30 ngày đầu).
> 5. **Capacity/category/clone constraints trong Top-K:** **Có** — hiện áp trần tỷ trọng mỗi danh mục (`~28%` Top-K) và fuzzy dedup chống trùng mẫu; có thể nâng cấp thành portfolio optimizer có ràng buộc chặt hơn.
> 6. **Trend signal historical replay:** **Có thể replay được** cho Google Trends US 52 tuần (`seasonal_trend_packs.json` có chuỗi giá trị từng tuần trong quá khứ); chỉ cần viết hàm cắt đúng tuần `<= as_of`.
> 7. **Ngưỡng guardrail downside/return đề xuất để thảo luận:** Tỷ lệ hoàn kỳ vọng trung bình Top-K `<= 16%`, không lọt nhóm bẫy hoàn nặng (`P(Return) >= 28%` hoặc `Váy liền × sequin/chiffon/embroidered/prom` nếu không qua Tầng 3 duyệt), và `0%` lạc lễ cứng.
> 8. **Randomized exploration/control:** Cần hỏi thêm team vận hành về ngân sách/slot test; khả thi nhất trước mắt là **Shadow + Decision Ledger** (log 100% Top-K và đối chiếu 30 ngày sau).
> 9. **Owner ký duyệt (data contract / model registry / go-live):** Cần team thống nhất người phụ trách giữa kỹ thuật và vận hành.
> 10. **Acceptance metric chính đề xuất:**
>     - *Offline (trên dữ liệu hiện có):* **Proxy 30d Net Profit@K** (kèm Paired Bootstrap 95% CI vs Engine A và Baseline) + Guardrails (`Return Rate@K`, `Off-Season Rate = 0%`, `ECE`).
>     - *Online (khi có Decision Ledger):* **Realized Contribution Margin per Listed Slot (30d)** như người góp ý đề xuất.

## 12. Kết luận

Nền tảng hiện tại có nhiều thành phần có giá trị và là một prototype nghiên cứu nghiêm túc, nhưng bằng chứng đang bị phân mảnh giữa nhiều snapshot, protocol và target definition. Vấn đề lớn nhất không phải chỉ là tăng AUC; đó là làm cho **bài toán, dữ liệu, nhãn, thời gian, pipeline production và tiêu chí quyết định cùng nói về một đối tượng**.

Thứ tự đúng không phải tiếp tục tune blend/threshold trước, mà là:

1. đóng băng contract và provenance;
2. sửa candidate universe, point-in-time labels và censoring;
3. replay đúng production;
4. đánh giá bằng paired temporal CI và economics thực;
5. sau đó mới mở rộng sang survival, uncertainty, causal action effect và portfolio policy.

Cho đến khi các bước P0 hoàn tất, nên mô tả Engine B là **experimental**, mô tả các profit/NetOrders hiện tại là **proxy**, và mô tả các frozen holdout metric là **kết quả có phạm vi**, không phải bằng chứng tổng quát rằng hệ thống đã vượt go-live.

## 13. Phản hồi đối với các trả lời và quyết định mới

Phần này phản hồi lần lượt các câu trả lời đã được bổ sung trong tài liệu. Những điểm không được nhắc lại ở đây được xem là **đồng ý**, với điều kiện chúng không được dùng để mở rộng claim vượt quá phạm vi đã nêu.

### 13.1 Phạm vi Listing/Test-Small và `LEAD_TIME_DAYS = 0`

**Đồng ý về phạm vi hiện tại:** hệ thống nên được định danh là công cụ **Relative Quality / Cold-Start Demand Ranking cho Listing và Test-Small dropshipping**, không phải hệ thống tối ưu nhập kho hay supply planning.

**Góp ý cần giữ lại:** `LEAD_TIME_DAYS = 0` là giả định về mô hình fulfillment/listing, không tự động chứng minh rằng mọi ràng buộc vận hành bằng 0. Cần vẫn kiểm tra availability, biến động giá, variant/size, shipping promise và thời điểm sản phẩm thực sự có thể được list. Vì vậy nên dùng tên claim:

> `Relative Quality Ranking / Proxy-Margin Decision Support for Listing & Test-Small`

không nên gọi là `Cold-Start Demand` theo nghĩa tuyệt đối khi candidate universe lịch sử chỉ gồm sản phẩm từng có order. “Cold-start” ở đây chỉ nên có nghĩa là hệ thống chấm một candidate mới đối với shop, không phải đã chứng minh demand của sản phẩm hoàn toàn chưa quan sát.

### 13.2 Manifest 82/84 cột và dữ liệu zero-order

**Đồng ý** sửa manifest tự động, có schema, row count và SHA256, đồng thời publish atomic. Cần bổ sung vào manifest: source snapshot IDs, null semantics, column dtypes, code commit, canonicalization version, target version và thời điểm tạo; nếu chỉ hash output thì chưa đủ để tái lập nguyên nhân.

**Đồng ý** rằng API không có dữ liệu zero-order hồi cứu thì không thể tự tạo historical negative universe. Tuy nhiên Decision Ledger tương lai phải log **toàn bộ eligible candidate pool trước khi chọn Top-K**, không chỉ những item được xuất ra Top-K. Mỗi candidate cần có trạng thái `eligible/listed/not_listed/excluded`, lý do loại, exposure hoặc ít nhất trạng thái đã được đưa vào pool, và maturity. Chỉ log Top-K sẽ không tạo được denominator để ước lượng selection quality.

### 13.3 Định nghĩa Relative Quality Ranking

**Đồng ý** hạ claim từ absolute selection/demand xuống conditional relative ranking trong tập quan sát được.

**Góp ý về định nghĩa:** không nên tự động viết estimand là “Net-Winner ≥3 đơn có lãi so với nhóm 1–2 đơn/bẫy hoàn” nếu chưa dẫn đúng target code và ngưỡng đã frozen. Nên ghi chính xác theo target version, ví dụ:

```text
P(y_net_winner = 1 | SKU thuộc observed positive-order universe,
                  snapshot, feature/as_of contract)
```

Nếu muốn dùng nhóm `>=3` và nhóm `1–2`, phải công bố đây là operational label, bảng phân phối, sensitivity theo ngưỡng và không gọi nó là demand probability. Relative ranking này vẫn có thể hữu ích cho triage, nhưng không trả lời được xác suất một listing mới sẽ bán.

### 13.4 Proxy 30d Profit và loại SKU chưa đủ maturity

**Đồng ý** phải đổi tên công khai thành **Proxy 30d Profit**, tách rõ `orders_first_30d` point-in-time với refund/margin SKU-level proxy; đồng ý thêm automated leakage test.

**Cần sửa một chi tiết quan trọng:** không nên loại SKU chỉ theo `max_order_date` toàn dataset. Maturity phải được tính theo từng fold/cutoff và observation end:

```text
mature_30d = first_order_date + 30d <= evaluation_observation_end
```

hoặc theo đúng `as_of`/label window của fold. Nếu dùng global `max_order_date`, có thể loại sai các cohort đã đủ maturity trong fold trước hoặc vô tình dùng thông tin toàn dataset để quyết định split. Con số `5,409` cần được ghi là số đo của một snapshot cụ thể và phải tái tính sau khi áp dụng policy theo fold.

Ngoài ra, chỉ loại SKU chưa maturity là chưa đủ để xử lý lifetime `refund_rate`/`margin`: các biến aggregate này vẫn phải bị xem là proxy và không được mô tả là realized 30d economics.

### 13.5 Canonical representative và group split

**Đồng ý** không chọn representative bằng số order cao nhất trước temporal split và cần group theo clone/`norm_name`.

**Không đồng ý hoàn toàn với tiêu chí đề xuất `earliest first_order_date`:** `first_order_date` là outcome/event time, có thể không tồn tại hoặc không được biết tại thời điểm candidate được quan sát; dùng nó để chọn representative vẫn có thể làm protocol phụ thuộc vào thông tin hậu nghiệm. `min(goods_id)` là deterministic nhưng không chứng minh representative đó là bản ghi đúng tại cutoff.

Cách an toàn hơn là:

1. group/canonicalize bằng identity và metadata **được quan sát trước cutoff**;
2. chọn representative bằng khóa bất biến hoặc first-seen listing record tại cutoff;
3. nếu representative thay đổi theo thời gian, giữ bảng mapping versioned theo fold thay vì một mapping global;
4. chạy leakage test chứng minh representative selection không đọc order/refund/target sau cutoff.

### 13.6 Config registry và việc chốt `lead=0, cutoff=10`

**Đồng ý hoàn toàn** cần một `config_registry.json`, bundle phải nhúng config hash/version, inference fail-fast và mọi evaluation phải xuất `eval_manifest.json`.

**Góp ý:** registry nên lưu nhiều profile có tên và mục đích, ví dụ `dropship_listing_v1`, thay vì ghi đè lịch sử bằng một bộ số mới. Việc chọn `lead=0, cutoff=10` là quyết định nghiệp vụ cần được sign-off và test boundary; không nên coi nó đã “đúng” chỉ vì là config production hiện tại. Mọi artifact cũ phải giữ config version để giải thích vì sao metric khác nhau.

### 13.7 Batch invariance và PA1 price percentile

**Đồng ý** với train-fitted normalization và unit test batch/permutation invariance. Với ECDF, cần fit theo đúng nhóm mà production sử dụng (ít nhất category/market nếu đó là semantics), version hóa sample/reference distribution, định nghĩa rõ missing/out-of-range và không cho candidate hiện tại tự làm thay đổi reference distribution.

Cũng cần kiểm tra batch invariance cho mọi feature tương đối khác, không chỉ `p_z` và `price_pct_in_cat`; nếu một feature phụ thuộc candidate pool thì phải nêu rõ đây là ranking-relative feature và đánh giá riêng tính ổn định khi pool thay đổi.

### 13.8 Replay Google Trends và ablation Engine B

**Đồng ý** với hướng dùng một `score_candidates(...)` deterministic chung và chạy ablation A-only, Hard-Cutoff, GT Replay, Circular KNN và Full Production.

**Điều kiện kiểm chứng:** `seasonal_trend_packs.json` có chuỗi 52 tuần không tự chứng minh đó là snapshot point-in-time hợp lệ. Cần xác minh timestamp, timezone, thời điểm publish/revision và bảo đảm fold chỉ đọc giá trị có sẵn trước `as_of`; không được dùng chuỗi đã được backfill/revised mà không ghi version. Mỗi ablation phải có cùng candidate IDs, cùng preprocessing, paired fold và CI.

Việc backtest từng tắt `s_gt` chỉ cho phép nói “cấu hình neutralized không kiểm chứng được GT lift”; chưa được nói rằng GT là nguyên nhân làm delta âm hoặc rằng bật GT sẽ giải quyết vấn đề. Hard-Cutoff cũng phải được đo riêng bằng false-veto, coverage, opportunity cost và subgroup regression; không gọi là guardrail an toàn trước khi có kết quả đó.

### 13.9 Confounding gallery images, calibration và sensitivity shipping

**Đồng ý** cần kiểm soát `shein_n_gallery_imgs`, báo cáo ECE/Brier/reliability, paired CI và subgroup theo missingness/source.

**Góp ý về diễn giải:** việc nhóm 1–3 ảnh có 100% cùng source và Win rate cao là bằng chứng mạnh về source confounding cần điều tra, nhưng chưa đủ để kết luận model chắc chắn đã học source. Cần ablation/removal, source-balanced reweighting và feature importance/SHAP theo fold để xác nhận.

Sensitivity `CAT_SHIP_OFFSET_USD ±$2` là smoke test hữu ích nhưng không nên trở thành khoảng uncertainty chính nếu không có cơ sở thực nghiệm. Nên bổ sung khoảng dựa trên phân phối shipping quan sát được hoặc các kịch bản đã được business phê duyệt, đồng thời đo rank flip@K và profit impact.

### 13.10 Portfolio optimization và Decision Ledger bản nhẹ

**Đồng ý** làm diversity/clone control, uncertainty/abstention và ledger sớm hơn survival/causal modeling.

**Góp ý:** với dữ liệu hiện tại, “Portfolio Optimization” chỉ nên được gọi là **constrained selection heuristic** hoặc proxy optimizer, chưa phải optimizer đã được nghiệm thu về realized value. Có thể tối ưu diversity, category cap và proxy risk ngay, nhưng phải báo cáo trade-off so với unconstrained Top-K và không tuyên bố tăng lợi nhuận thực.

Decision Ledger bản nhẹ nên ghi không chỉ Top-K đã xuất mà cả candidate pool, scores/components, model/config/data/trend IDs, exclusions, operator action/override và lý do. Việc đối chiếu sau 30 ngày với KBT API chỉ tạo proxy outcome nếu API không có exposure và event-level refund; không được diễn giải thành causal lift hay realized margin.

### 13.11 P0-C, bản Decision-Support nội bộ và acceptance guardrails

**Đồng ý có thể triển khai một bản nội bộ bounded Decision-Support trước khi historical zero-order universe và order-level refund ledger tồn tại**, với điều kiện:

- phạm vi dùng nội bộ và claim được giới hạn bằng văn bản;
- Engine B lift experimental/off mặc định nếu chưa đạt ablation;
- log candidate pool và decision context;
- có human review/fallback;
- không dùng kết quả đó làm bằng chứng đã validated/go-live hoặc để mở rộng tự động.

**Cần phân biệt:** P0-C không nhất thiết là blocker cho một **pilot nội bộ có giới hạn**, nhưng vẫn là blocker cho claim “absolute demand”, “realized profit”, “production gain” hoặc go-live không giám sát.

Các ngưỡng `return <=16%`, `P(Return)>=28%`, và `0% off-season` hiện nên được ghi là **provisional guardrails cần sign-off**, không phải acceptance thresholds đã được chứng minh. Đặc biệt `0% off-season` có thể đạt bằng cách veto quá mạnh; phải kèm coverage, false-veto và opportunity-cost guardrails.

### 13.12 Horizon 30 ngày và primary metric

**Đồng ý** 30 ngày là horizon vận hành được đề xuất, và offline nên dùng `Proxy 30d Net Profit@K` kèm CI/guardrails trong khi online nên chuyển sang realized contribution margin per launched slot.

**Góp ý:** thống kê “56.3% đơn của Net-Winner phát sinh trong 30 ngày đầu” chỉ hỗ trợ mô tả dữ liệu hiện có; chưa đủ một mình để chốt horizon tối ưu. Cần báo cáo denominator, cohort maturity, phân phối theo tháng/category và sensitivity 7/14/30/60 ngày. Horizon 30 ngày nên được chốt bởi cả business decision và khả năng quan sát, không chỉ bởi tỷ lệ cumulative orders.

CI không bao gồm zero cũng chưa đủ nếu effect nhỏ hoặc do selection bias; cần thêm minimum practical effect, paired same-candidate comparison, repeated origins và guardrail không hồi cứu.

### 13.13 Owner và quyết định còn mở

Các câu trả lời đã chốt được scope, horizon và dữ liệu hiện có. Tuy nhiên câu hỏi về **owner của data contract, model registry, evaluation protocol và go-live sign-off** vẫn chưa được trả lời. Đây là một dependency quản trị, không nên để trống trong sprint P0. Cần chỉ định owner/backup, tiêu chí phê duyệt và người có quyền rollback trước khi gọi pipeline là production-ready.

**Kết luận phản hồi:** phần lớn các đề xuất là hợp lý và có thể dùng làm kế hoạch Sprint P0. Các điều chỉnh bắt buộc là: không gọi relative ranking là absolute cold-start demand; không chọn representative bằng `earliest first_order_date` nếu chưa chứng minh point-in-time; tính maturity theo từng fold thay vì global `max_order_date`; không gọi gate là safe trước ablation; coi portfolio hiện tại là heuristic; và tách rõ pilot nội bộ khỏi claim validated/go-live.

## 14. Kiểm định độc lập đối với src v5.2 (commit `46c247d`)

Báo cáo này kiểm định code mới bằng **chạy thực tế**, không chỉ đọc. Đã chạy `KBTBridgeTrain_v5/tests/test_v5_contracts.py` (4/4 PASS) và tái lập các phép tính trên artifact.

### 14.1 Những gì đã làm tốt

- `config_registry.json` có profile có tên, version, hash và `governance` với 4 owner placeholder — đúng hướng.
- `scoring_core.score_candidates()` là hàm chấm điểm thuần deterministic dùng chung, có mode rõ ràng (`engine_a_only` / `gate_only` / `gate_and_gt` / `full_experimental`).
- Batch/permutation invariance **thực sự đạt**: `max_diff < 1e-5` giữa batch 40, subset 12 đảo thứ tự và batch 1 dòng, trên cả 4 mode.
- Point-in-time GT guard hoạt động: `gt_skipped_lookahead=True` khi `as_of` trước snapshot trend.
- `canonicalize_point_in_time` không dùng `orders`/`first_order_date` để chọn representative — đúng nguyên tắc, test khẳng định điều này.
- `compute_fold_maturity_30d` tính theo fold, độc lập `max_order_date` — đúng yêu cầu ở Mục 13.4.
- Manifest master đã đóng băng (`snapshot_id`, SHA256, row/column count, null semantics, source hashes) và hash config khớp chính xác với file hiện tại.
- Decision Ledger ghi full pool (eligible / selected / excluded / uncertainty flags) với atomic replace.
- Việc hạ nhiệt claim ở README/result_report là đúng hướng và đúng tinh thần Mục 13.

### 14.2 Lỗi đã xác nhận (P0 — chặn nghiệm thu)

#### (1) Ablation v5.2 đánh giá trên tập đã nằm trong tập train của production bundle — train-on-test

**Bằng chứng:**
- `train_kbt_v5_temporal.py:820` — bundle production train trên **toàn bộ** canonical (`sort_values(["orders",...]).drop_duplicates("nn")`, tức rep theo max-orders), **không loại frozen test**.
- Đo trực tiếp: **1500/1500** `frozen_split_test_1500_ids.csv` nằm trong tập train của `v5_1_mm_temporal_bundle.pkl`.
- `run_ablation_v52.py:163-176` dùng đúng bundle đó để score `frozen_ids` → **1406/1406** entity của tập đánh giá có `nn` cluster nằm trong tập train của bundle; 1400/1406 là đúng bản ghi đại diện đã train.

**Hệ quả:** toàn bộ số liệu ablation v5.2 trong `eval_manifest.json` là **in-sample**. Giá trị `roc_auc 0.7846`, `NDCG@50 0.3008`, `Proxy Profit@50 $7,536` cho `engine_a_only` **không phải out-of-sample** và không so sánh được với `0.7404`/`0.6763` của các report cũ. Bảng 10.1 trong `result_report.md` hiện đang trình bày chúng như bằng chứng.

**Sửa:** ablation phải retrain Engine A **trên phần train của frozen split** (`frozen_split_train_ids.csv`, 26.983 entity) rồi score test 1.500, đúng như `eval_frozen_1500_stratified_temporal.py` đã làm. Chỉ dùng bundle production cho mục đích *serving*, không dùng làm evaluator.

#### (2) Kết luận "shipping offset ±$2 → 0.0% rank flip" là sai do chọn mẫu không có giá

**Bằng chứng:**
- `data/camoucat_crawl/data_infer.csv`: chỉ **479/5149** dòng có giá hợp lệ, và chúng nằm ở dòng **2393–3235**. Dòng 0–999 (mẫu `.head(1000)` mà `run_ablation_v52.py:303` lấy) có **0** giá hợp lệ.
- Với `ref_price_usd` NaN, `compute_est_fulfill_usd` fill `10.0` → `ship_offset_delta` không đổi được gì.
- Tái lập trên 479 dòng có giá: `max|Δscore| = 0.140`, `top50 overlap = 49/50`.

**Hệ quả:** claim trong `result_report.md` §10.2 là **không có cơ sở**. Đúng ra phải là `1/50 trùng (2% flip)`.

**Sửa:** lấy mẫu có giá hợp lệ (hoặc toàn bộ 5.149 có giá fallback) và báo cáo lại; đồng thời ghi rõ giới hạn "chỉ 9,3% pool có giá USD".

#### (3) Canonicalization vẫn là toàn cục, không point-in-time theo fold

**Bằng chứng:** `run_ablation_v52.py:106` canonicalize **toàn bộ 31.134 dòng** (min `goods_id`) *trước*, rồi mới lọc theo cửa sổ tháng ở dòng 250. Đo tương phản với canonicalize riêng trong từng fold:

| Fold | Dòng trong cửa sổ | Giữ lại (canonical toàn cục) | Canonical riêng fold | Mất |
|---|---|---|---|---|
| T9 | 3.884 | 3.632 | 3.719 | **87** |
| T10 | 5.814 | 5.322 | 5.428 | **106** |
| T11 | 4.879 | 4.465 | 4.585 | **120** |

Có **601** `nn` cluster trải trên nhiều tháng; 961 cluster có >1 dòng.

**Sửa:** canonicalize **trong từng fold**, sau khi lọc cửa sổ và trước khi split. Đây đúng là điều đã thống nhất ở Mục 13.5 nhưng code chưa thực hiện.

#### (4) Định nghĩa nhãn khác nhau giữa train và đánh giá

**Bằng chứng:**
- Train (`Agent/build_master_31k_dataset.py:414`): `y_net_winner = (orders>=3) & (net_orders>=2) & (effective_refund_rate_pct<28)`.
- Đánh giá (`run_ablation_v52.py:171`): `y_nw = (orders>=3) & (net_profit_total_usd>0)`.
- Lệch trên **1.191/28.138** canonical (4,2%); trên tập frozen đánh giá lệch **64** dòng (nw 260 theo master vs 324 theo eval).

**Hệ quả:** model được train trên nhãn A nhưng được chấm bằng nhãn B. AUC/NDCG đo khác với thứ model học. Đây là lỗi target definition, không phải lỗi metric.

**Sửa:** đóng băng một `target_version` duy nhất (đã có field này trong config/manifest nhưng **không dùng** trong `run_ablation_v52.py`), dùng cho cả train và eval, và ghi `target_version` vào từng khối metric.

#### (5) Nhãn "30d" trong temporal fold thực chất là lifetime

**Bằng chứng:** comment `run_ablation_v52.py:258` ghi *"Proxy 30d profit: orders in [first_order, first_order + 30d]"*, nhưng code dùng `net_profit_total_usd`; theo `build_master_31k_dataset.py:412-413` đó là `net_orders × margin_usd` — **tổng vòng đời SKU** (`orders` mean 2,84 nhưng max 1.113; `orders_30d` mean chỉ 0,49).

**Hệ quả:** với `as_of` = đầu tháng, nhãn chứa kết quả của các tháng sau. Temporal fold đang đo **cohort ranking**, không phải năng lực dự báo point-in-time. Đây là lý do delta NDCG âm có thể không phản ánh năng lực temporal.

**Sửa:** hoặc dùng `orders_30d`/`orders_first_30d` với `margin_usd` làm proxy, hoặc ghi rõ "lifetime-profit cohort ranking" trong tên và mô tả. Không được gọi là "30d" khi không phải.

#### (6) "Replay point-in-time Google Trends 52w" chưa tồn tại về mặt dữ liệu

**Bằng chứng:** `Agent/seasonal_trend_packs.json` có `as_of = 2026-12-28` và **một** snapshot; `keyword_signals` (26 mục) chỉ chứa metric tổng hợp (`gt_recent_4w`, `gt_yoy_ratio`, `gt_multiscale_burst`, `slope_4w`, `lifecycle`…), **không có chuỗi 52 tuần** để cắt theo `as_of`.

**Hệ quả:** trong cả 3 fold T9/T10/T11, `gt_skipped_lookahead = true` → **GT chưa bao giờ được đánh giá temporal**. Giá trị tốt nhất trong bảng ablation (`gate_and_gt`, NDCG `0.5006`) đến từ frozen set tại `as_of=2026-12-30` — tức **một ngày duy nhất**, trên tập in-sample.

**Sửa:** hoặc thu thập snapshot trend lịch sử (theo tuần) để replay thật, hoặc sửa mọi câu chữ để nói "point-in-time guard đã chặn GT trên các fold quá khứ; chưa replay được" và **loại `gate_and_gt` khỏi bảng quyết định** cho tới khi có dữ liệu.

### 14.3 Vấn đề mức P1

**(7) Gate có thể đang loại hàng TỐT hơn mức trung bình.** Trong `gate_audit`, `false_veto_rate = 24,48%` được trình bày nhưng không so với base rate. Tôi đo: base rate toàn pool **23,04%**; NW rate **trong nhóm bị veto = 24,48%**, **nhóm được giữ = 22,50%**; mean proxy profit vetoed **$43,37** vs kept **$40,56**. Gate có lợi thật về mục tiêu mụa (off-season 34%→0%, refund 8,16%→6,70%), nhưng opportunity cost ghi nhận là **$16.886** proxy profit, lớn hơn nhiều so với tổng Top-50 profit (~$7.536). Kết luận "giữ làm guardrail" trong `result_report.md` §10.1 **chưa được chứng minh**; cần trình bày trade-off này.

**(8) AUC không so sánh được giữa các mode.** Trong `gate_only`, **170/1.406** dòng có `h_cut=0` → `final_score` = 0 tuyệt đối, tạo 170 điểm bằng nhau. `roc_auc_score` xử lý tie theo trung bình rank, nên cú giảm AUC `0.7846 → 0.6679` giữa `engine_a_only` và `gate_only` phần lớn là **hiệu ứng gộp điểm**, chứ không phải suy giảm năng lực xếp hạng. Báo cáo nên dùng NDCG/hit-rate làm chính, AUC chỉ kèm chú thích về ties.

**(9) `price_ref_stats` không được khóa trong bundle.** `scoring_core.predict_engine_a_invariant` tìm `art_a["price_ref_stats"]` nhưng bundle hiện **không có** key này (đã kiểm tra). Live app phải refit từ `kbt_master_31k.parquet` lúc khởi động (`url_infer_app.py:146-149`). Hệ quả: giá trị tham chiếu giá **không được version/pin theo model**, và live có thể lệch offline nếu master thay đổi. Trùng hợp là hiện chưa lệch (median/mean theo category gần như trùng), nhưng điều này phủ định nhãn "contract-locked".

**(10) 90,7% pool infer không có giá USD → feature giá suy biến.** `compute_est_fulfill_usd` với `is_infer=True` fill `ref_price_usd` NaN bằng `10.0`, nên **4.670/5.149** dòng có `est_fulfill_usd` giống hệt nhau trong từng category. `price_pct_in_cat`, `price_z_in_cat` trở thành hằng số → feature giá không mang tín hiệu gì ở live inference. Cờ `MISSING_USD_PRICE` đã có nhưng chỉ là cảnh báo, không phải xử lý. Cần: dùng `price_raw_crawled`/`fx_factor` để recover thêm giá, hoặc coi price là **missing-at-random** và đánh giá riêng subgroup thiếu giá.

**(11) `eval_manifest.json` ghi `code_commit` cũ.** Manifest ghi `15cd19c` trong khi commit chứa thay đổi là `46c247d` (run diễn ra trước khi commit). `git_commit_short()` lấy HEAD tại thời điểm chạy nên không sai logic, nhưng manifest phải được regenerate sau commit để truy vết đúng.

**(12) Bootstrap top-k cho phép trùng lặp.** `paired_bootstrap_ci` resample **with replacement** rồi lấy top-k trên mẫu resample → một item có thể chiếm nhiều slot trong top-k, làm phình cả `delta_profit` và `delta_ndcg`. Ngoài ra chỉ dùng seed 42, không có repeated seeds. Đề xuất: bootstrap ở cấp entity rồi đánh giá top-k trên tập gốc (giữ mỗi entity một lần), hoặc dùng block bootstrap theo `nn`; và chạy nhiều seed.

### 14.4 Điểm cần lưu ý về mô tả

- `time_method.md` và `train_kbt_v5_temporal.py` vẫn để `LEAD_TIME_DAYS = 18`, `HARD_CUTOFF_DAYS = 14` trong `constants` của bundle. Bundle `v5_1_mm_temporal_bundle.pkl` được load lại bởi `scoring_core` nhưng **các hằng số này không được dùng** (config registry mới là nguồn). Nên ghi rõ trong manifest rằng `constants` trong bundle là **legacy/deprecated**, tránh người khác tưởng còn hiệu lực.
- `result_report.md` §10.2 nên bổ sung cột "CI có chứa 0" cho **từng** chỉ số, vì hiện `gate_and_gt` có NDCG CI `[-0.0561, 0.3822]` (chứa 0) nhưng profit CI `[-2078, +3685]` (chứa 0) — cả hai đều chưa có bằng chứng vượt, dù bảng đánh dấu "v5.2 Live Default".

### 14.5 Ưu tiên sửa sau khi kịch bản v5.2

| # | Việc | Mức | Ảnh hưởng |
|---|---|---|---|
| 1 | Retrain evaluator trên train-split (26.983) thay vì dùng production bundle để đánh giá | P0 | Làm lại toàn bộ bảng ablation |
| 2 | Đóng băng `target_version` dùng chung train/eval | P0 | Sửa AUC/NDCG/profit |
| 3 | Canonicalize theo fold, sau khi lọc cửa sổ | P0 | +87/+106/+120 candidate mỗi fold |
| 4 | Đổi nhãn temporal thành 30d thật hoặc đổi tên | P0 | Định nghĩa lại claim |
| 5 | Bỏ `gate_and_gt` khỏi bảng quyết định cho tới khi có trend history | P0 | Không còn số liệu tốt nhất không kiểm chứng |
| 6 | Sửa mẫu shipping sensitivity (lấy dòng có giá) | P1 | Sửa claim "0% flip" |
| 7 | Báo trade-off coverage/false-veto/opportunity-cost của gate | P1 | Quyết định giữ gate |
| 8 | Đưa `price_ref_stats` vào bundle + hash | P1 | Contract-lock thật |
| 9 | Bootstrap entity-level + repeated seeds | P1 | Độ tin cậy CI |
| 10 | Ghi rõ `constants` legacy; regenerate manifest sau commit | P2 | Truy vết |
| 11 | Audit giá missing trên live (90,7% pool) | P1 | Train/serve gap |
| 12 | Gắn `uncertainty_flags` vào quyết định (abstain/review) | P1 | Vận hành |

### 14.6 Kết luận kiểm định

Commit `46c247d` là một bước đi đúng hướng và đáng kể: đã có config registry có version, hàm chấm điểm deterministic dùng chung, contract tests thật sự PASS, manifest đóng băng, decision ledger, và việc hạ nhiệt claim trong tài liệu.

Tuy nhiên **artifact đánh giá chưa đủ điều kiện dùng làm bằng chứng quyết định**, vì ba vấn đề độc lập cùng xảy ra trên tập đánh giá: (1) bundle đã train trên chính các ID được đánh giá, (2) nhãn đánh giá khác nhãn train, và (3) canonicalization diễn ra ngoài phạm vi fold. Ba lỗi này **cùng hướng** làm cho số liệu trông tốt hơn thực tế, nên chúng cộng dồn chứ không triệt tiêu lẫn nhau.

Việc cần làm tiếp theo không phải tune thêm, mà là **làm cho artifact trung thực**: retrain evaluator đúng split, đóng băng nhãn, canonicalize theo fold, và bỏ các claim mà dữ liệu hiện chưa hỗ trợ (GT replay 52w, ship 0% flip). Sau đó chạy lại ablation và cập nhật `result_report.md`/`README.md` từ artifact mới.

