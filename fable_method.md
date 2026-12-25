# Fable Method — KBT Trend Intelligence & Product Recommendation

## 1. Mục tiêu

Xây dựng hệ thống cập nhật trend theo thời điểm cho KBT mà không làm phình input người dùng. Input khi chấm sản phẩm mới vẫn chỉ gồm:

- Tên sản phẩm
- Giá bán
- Ảnh sản phẩm
- Ngày dự kiến mở bán (`as_of`)

Trend không thay thế lõi dự đoán hiện tại. Lõi quyết định vẫn là:

```text
Net Winner + Return Risk + Unit Economics
```

Trend chỉ bổ sung câu trả lời:

```text
Sản phẩm này có hợp thời điểm mở bán và cửa sổ nhu cầu sắp tới không?
```

---

## 2. Phương án tối ưu

Dùng **Hybrid Trend Engine 3 lớp + 2 nhịp cập nhật**:

```text
KBT Trend Hub
  = nguồn trend hành động chính trên TikTok US

Google Trends US
  = tín hiệu search intent và mùa vụ dẫn trước

4Seller / GeekBI
  = xác nhận traffic, sell-through và momentum cấp sản phẩm

KBT nội bộ
  = kiểm tra Net Winner, return risk và economics

US Calendar / Weather
  = kiểm tra cửa sổ mở bán

Reddit / Blog / Review / Knowledge Base
  = pain point, visual check và video hook
```

### Hai nhịp vận hành

#### Nhịp 1 — Cập nhật dữ liệu nền

- Hằng ngày: lấy snapshot trend mới từ Trend Hub và các nguồn đã có.
- Hằng tuần: full refresh Google Trends, pain point và seasonal trend pack.
- On-demand: chỉ search thêm khi sản phẩm thuộc ngách mới, dữ liệu cũ hoặc nguồn bị mâu thuẫn.

#### Nhịp 2 — Chấm sản phẩm

- Lookup trend pack theo ngày, danh mục và thuộc tính.
- Chỉ khi sản phẩm lạ hoặc thiếu dữ liệu mới gọi adaptive search.
- Ghép trend context vào dossier trước vòng Bull-vs-Bear Agent.

---

## 3. Nguồn trend và cách lấy dữ liệu

## 3.1. KBT Trend Hub — nguồn trend chính

KBT Trend Hub tại `https://trend.kbt.global/mcp` có crawler TikTok và các route MCP đọc dữ liệu trend. Các tool chính:

| Tool | Mục đích |
|---|---|
| `system_status` | Kiểm tra bot, Kiki và lỗi hệ thống |
| `tt_run_status` | Kiểm tra lượt cào hiện tại/gần nhất |
| `tt_overview` | Từ khóa lên, sản phẩm mới, thay đổi trong thời gian ngắn |
| `tt_products` | Lấy sản phẩm mới/bán chạy |
| `tt_explore` | Đào sâu một từ khóa hoặc nhóm trend |
| `tt_summary` | Tóm tắt AI đã có sẵn |
| `keyword_lookup` | Kiểm tra từ khóa thuộc nhóm Làm/Thử/Tránh |
| `hub_dashboard` | Tổng quan trend của Hub |

### Luồng lấy dữ liệu Trend Hub

```text
system_status
    ↓
tt_run_status
    ↓
tt_overview(range=7)
    ↓
tt_products(sort=sold, limit=100)
    ↓
tt_summary(period=day, cachedOnly=1)
    ↓
tt_explore cho từ khóa/ngách nổi bật
    ↓
keyword_lookup để kiểm tra trạng thái từ khóa
```

### Các trường nên lưu

- Số sản phẩm mới trong 1/7 ngày.
- Số đơn hoặc lượng bán nếu Hub cung cấp.
- Tốc độ tăng thứ hạng sản phẩm.
- Tốc độ tăng của từ khóa.
- Số shop/creator cùng đưa sản phẩm hoặc keyword lên.
- Độ bền: xuất hiện liên tục 3/7/14 ngày hay chỉ spike một ngày.
- Sản phẩm đang tăng nhưng chưa bão hòa.
- Trạng thái `Làm`, `Thử`, `Tránh` của keyword.

Trend Hub là nguồn chính vì nó gần hành vi bán trên TikTok Shop hơn Google Trends. Google Trends cho biết người dùng đang tìm kiếm gì; Trend Hub cho biết sản phẩm và keyword nào đang được đưa lên và bán trong hệ sinh thái TikTok.

Không dùng dữ liệu `my_feed` hoặc `my_suggest` của seller riêng để tạo trend chung. Dữ liệu seller riêng phải được tách biệt theo seller.

---

## 3.2. Google Trends US — tín hiệu dẫn trước

Google Trends dùng để đo search intent và mùa vụ, không dùng làm nguồn duy nhất.

### Cấu hình

- Geo chính: `US`.
- Geo phụ: `Worldwide` để làm context.
- Cửa sổ: 52 tuần.
- Lấy lại query 3–5 lần để giảm nhiễu sampling.
- Tính cửa sổ 4/8/16 tuần.
- So sánh với cùng cửa sổ mùa trước.

### Feature cần tính

```text
gt_recent_4w_level
gt_target_window_level
gt_yoy_growth_ratio
gt_wow_growth
gt_multiscale_burst_score
gt_seasonality_entropy
gt_us_vs_global_gap
```

### Tạo keyword

Keyword universe được tạo từ:

```text
Tên sản phẩm KBT
+ thuộc tính thời trang chuẩn hóa
+ keyword đang lên từ Trend Hub
+ keyword SEO thực tế từ TikTok US
```

Dùng LLM để:

- Gộp từ đồng nghĩa.
- Loại keyword quá rộng, ví dụ `women top`.
- Loại keyword quá hẹp không có dữ liệu.
- Đưa keyword về độ cụ thể trung gian.

Không để LLM tự nghĩ keyword hoàn toàn tự do và không chấp nhận trend score không có provenance.

### Chuẩn hóa Google Trends

Google Trends trả về chỉ số tương đối. Không so sánh raw score giữa các query batch khác nhau. Mỗi batch cần một keyword anchor ổn định:

```text
Batch A:
  satin cami top
  lace cami top
  ruched top
  women top  ← anchor
```

Chuẩn hóa các keyword trong batch theo anchor trước khi tính trend score.

### Xử lý cửa sổ YoY

Không hard-code một khoảng lag duy nhất. Xác định:

```text
Target_Wear_Window = as_of + lead_time + campaign_buffer
```

Sau đó so sánh với cửa sổ lịch tương ứng cách đây khoảng 52 tuần. Có thể tạo các feature thử nghiệm như `lag_30_42` và `lag_46_52`, nhưng chọn feature bằng walk-forward backtest, không chọn trên cùng dữ liệu dùng để đánh giá.

---

## 3.3. Dữ liệu KBT nội bộ — nguồn xác nhận Net Winner

Code hiện tại đã gom `Sổ đối chiếu` theo tuần và tính tỷ trọng danh mục trong [recommend_engine.py](recommend_engine.py). Đây là tín hiệu phụ vì:

- Dữ liệu mới chỉ bao phủ thời gian ngắn.
- Hoàn hàng có độ trễ.
- Các tuần gần hiện tại chưa trưởng thành để đánh giá return.
- Đây là dữ liệu sau bán, không phải tín hiệu dẫn trước.

Feature nên lưu:

```text
internal_category_share_delta
internal_attribute_share_delta
internal_net_order_momentum
internal_return_maturity_days
internal_sample_count
```

Phải dùng smoothing và minimum sample size. Không coi tăng từ 1 lên 3 đơn là trend thật.

---

## 3.4. 4Seller / GeekBI — xác nhận ở cấp sản phẩm

Khi kết nối được dữ liệu này, dùng:

### GeekBI / SHEIN US

- `ban_7_ngay`
- `ban_30_ngay`
- tốc độ bán
- thứ hạng sản phẩm
- shop/product metadata

### 4Seller Compass / TikCRM

- `impressions`
- `CTR`
- `add_to_cart`
- orders
- `listingCreatedAt`
- tuổi listing

Nguồn này dùng để phân biệt:

```text
Sản phẩm thực sự đang lên
vs.
Sản phẩm có nhiều impression nhưng không chuyển đổi
vs.
Sản phẩm mới chưa đủ traffic
```

Khi có tối thiểu 30 ngày dữ liệu, dùng nhãn TrendSpotter:

```text
C1: average_7d >= average_30d
C2: traffic tuần trước vượt ngưỡng tối thiểu
C3: growth vượt Q90 của toàn bộ sản phẩm
```

---

## 3.5. Reddit, blog, review và knowledge base

Không đưa nguồn này trực tiếp vào `TrendScore`. Chỉ dùng để tìm:

- Pain point của khách Mỹ.
- Lý do một mẫu trend có thể bị hoàn.
- Chi tiết cần kiểm tra trên ảnh.
- Hook cho listing/video.

Nguồn gồm:

- Reddit `r/femalefashionadvice`.
- Reddit `r/MidsizeFashion`.
- Blog thời trang Mỹ.
- Review sản phẩm.
- Báo cáo do team thả vào `knowledge_base/`.
- Search API như Tavily hoặc Serper.

Compiler phải nén thành:

```text
Aspect → Pain Point → Visual Check / Listing Fix / Video Hook
```

Ví dụ:

```text
Mesh mock-neck
→ Cổ lưới cứng, gây ngứa và dễ lộ nội y
→ Kiểm tra lớp lót vùng ngực và độ trong
→ "Soft non-itchy mesh, double-lined bust"
```

---

## 4. Kiến trúc xử lý

```text
================ NHỊP CẬP NHẬT NỀN ================

[1] KBT Trend Hub
        ↓
[2] Keyword Generator + Consolidation
        ↓
[3] Google Trends US/Worldwide 52w
        ↓
[4] 4w / 8w / 16w burst + YoY + seasonality
        ↓
[5] KBT internal trend + Calendar/Weather
        ↓
[6] Pain-Point Scout từ Web/Reddit/Knowledge Base
        ↓
[7] Trend & Pain-Point Compiler
        ↓
[data/trend/processed/seasonal_trend_packs.json]

================ NHỊP CHẤM SẢN PHẨM ================

Tên + Giá + Ảnh + as_of
        ↓
[Bước 0] VLM trích xuất semantic attributes
        ↓
Map attributes → keyword universe
        ↓
Lookup Trend Pack theo Target_Wear_Window + category + attributes
        ↓
[Bước 1] Statistical Veto Gate
        ↓
[Bước 2] CatBoost + RuleFit + KNN
        ↓
[Bước 2.5] Adaptive Search nếu ngách mới hoặc KNN sim thấp
        ↓
[Bước 3] Bull-vs-Bear Agent
        ↓
Quyết định + giá + cảnh báo hoàn + keyword + pain-point hook
```

---

## 5. Hai điểm số trend

## 5.1. TrendLeadScore

Đo độ nóng và tín hiệu dẫn trước:

```text
TrendLeadScore =
    40% KBT Trend Hub
  + 25% Google Trends
  + 20% 4Seller / GeekBI
  + 10% KBT nội bộ
  +  5% Calendar / Weather
```

Khi nguồn chưa có dữ liệu, không gán 0 cứng. Tái chuẩn hóa trọng số trên các nguồn có dữ liệu:

```text
Trend Hub       50%
Google Trends   30%
KBT nội bộ      15%
Calendar         5%
```

Công thức tổng quát:

```text
effective_weight_i =
    base_weight_i
  × freshness_i
  × source_quality_i
  × coverage_i

TrendLeadScore =
  sum(effective_weight_i × normalized_signal_i)
  / sum(effective_weight_i)
```

## 5.2. TrendConfidence

Confidence phụ thuộc vào:

- Số nguồn đồng thuận.
- Độ mới của dữ liệu.
- Số sản phẩm/keyword hỗ trợ.
- Trend có bền ở nhiều cửa sổ hay chỉ spike.
- Trend có phải seasonal-only hay không.

Trạng thái chuẩn:

```text
RISING
STABLE
FALLING
SEASONAL_PEAK
RE_EMERGING
CONFLICT
STALE
NOVEL_NICHE
```

---

## 6. Đưa trend vào ranking

Ở giai đoạn đầu, không đưa raw 52 tuần Google Trends trực tiếp vào CatBoost. Chưa có đủ historical trend snapshots để train và tránh leakage.

Dùng trend như một prior nhẹ sau điểm ML:

```text
final_rank_score = base_ml_score × safe_trend_multiplier
```

`safe_trend_multiplier` ban đầu chỉ nên dao động khoảng `0.90–1.10`.

Quy tắc bắt buộc:

```text
Veto Gate                  → trend không được cứu
Return risk cao            → chỉ cho TEST_WITH_SIZE_GUARD
Trend cao + economics xấu → không PRIORITY_TEST
Trend thấp/trễ mùa         → hạ ưu tiên hoặc HOLD_OFF_SEASON
Nguồn mâu thuẫn            → không boost, gắn CONFLICT
Trend pack quá cũ          → không boost, gắn STALE
```

Sau khi có đủ snapshot theo thời gian, mới retrain CatBoost với trend features và đánh giá bằng time-split/walk-forward backtest.

---

## 7. Trend Pack Schema

Dữ liệu thật không commit lên GitHub. Lưu local tại:

```text
data/trend/raw/YYYY-MM-DD/
data/trend/processed/seasonal_trend_packs.json
```

Record mẫu:

```json
{
  "as_of": "2026-12-22",
  "target_wear_window": {
    "start": "2027-01-06",
    "end": "2027-01-12"
  },
  "category": "Váy liền",
  "attributes": ["satin", "bodycon", "party"],
  "trend_state": "RISING",
  "trend_lead_score": 0.78,
  "confidence": 0.84,
  "signals": {
    "hub_product_lift_7d": 1.42,
    "hub_keyword_growth_7d": 0.31,
    "gt_recent_4w_level": 67,
    "gt_yoy_growth_ratio": 1.28,
    "gt_burst_score": 1.34,
    "internal_share_delta_pp": 2.4,
    "holiday_fit": 0.82
  },
  "keywords": [
    "satin party dress",
    "ruched evening mini dress"
  ],
  "pain_points": [
    {
      "aspect": "lining",
      "pain_point": "Khách lo lộ nội y",
      "visual_check": "Kiểm tra lớp lót vùng ngực",
      "hook": "double-lined bust"
    }
  ],
  "provenance": [
    "trend_hub_snapshot_2026-12-22",
    "google_trends_2026-12-22",
    "kbt_report_2026-12-21"
  ]
}
```

`provenance` là bắt buộc để audit điểm trend.

---

## 8. Điểm tích hợp vào code hiện tại

### `recommend_engine.py`

- Load trend pack.
- Map category/attribute với trend context.
- Xuất thêm:
  - `trend_state`
  - `trend_lead_score`
  - `trend_confidence`
  - `trend_freshness_days`
  - `trend_source_agreement`
- Áp trend multiplier sau base ML score trong giai đoạn đầu.

### `Agent/dossier_builder.py`

Mở rộng `assess_seasonality()` để nhận:

```text
trend_pack
Target_Wear_Window
trend_state
trend_confidence
pain_points
keywords
```

Logic holiday hiện tại giữ làm fallback khi không có trend pack.

### `Agent/live_infer_engine.py`

Luồng chấm mẫu mới:

1. VLM lấy thuộc tính.
2. Lookup trend pack.
3. Đính trend context vào kết quả.
4. Chưa đưa raw trend vào CatBoost khi chưa có historical snapshots.
5. Áp timing adjustment nhẹ sau điểm ML.

### `prototype_results/index.html`

Bổ sung:

```text
Trend state
Trend score
Trend confidence
Data freshness
Leading source
Source agreement
Target wear window
Top keywords
Pain-point hooks
```

Hiển thị rõ:

```text
Trend pack stale
Nguồn đang mâu thuẫn
Chưa đủ sample
Sản phẩm đã quá hạn mùa
```

---

## 9. Lộ trình triển khai

### Pha P0 — Làm ngay

1. Kết nối đọc dữ liệu KBT Trend Hub.
2. Tạo daily snapshot.
3. Tạo Google Trends collector 52 tuần.
4. Tạo keyword universe theo category/attribute.
5. Tạo `seasonal_trend_packs`.
6. Đưa trend context vào dossier và dashboard.
7. Dùng trend làm post-score timing multiplier, chưa retrain ML.

### Pha P1 — Khi có đủ snapshot

1. Kết nối 4Seller/GeekBI.
2. Lưu traffic/order theo ngày.
3. Áp TrendSpotter C1/C2/Q90.
4. Tạo product-level trend label.
5. Retrain bằng time-split.
6. Hiệu chỉnh xác suất bằng Isotonic Regression.

### Pha P2 — Săn viral TikTok

Khi có luồng crawl video TikTok US:

- Dùng creator/content creation signal.
- Lấy 10 frame, ưu tiên 6 giây đầu.
- Dùng perceptual hash/FashionCLIP để match với kho SHEIN.
- Không dùng raw view count một mình vì dễ bị viewer-bias.

---

## 10. Nguyên tắc không được vi phạm

- Không dùng Google Trends một mình.
- Không dùng doanh số nội bộ hiện tại làm trend chính.
- Không để LLM tự chấm trend không có evidence.
- Không đưa raw 52 tuần Google Trends trực tiếp vào CatBoost.
- Không để trend override Veto Gate hoặc return/economic risk.
- Không dùng dữ liệu seller riêng để tạo trend chung.
- Không backtest bằng trend pack hiện tại cho các mốc quá khứ.
- Không commit raw trend data, API key, token hoặc output riêng tư lên GitHub.
- Mọi trend score phải có freshness, confidence và provenance.

---

## 11. Kết luận

KBT nên cập nhật trend hằng ngày, compile trend pack hằng tuần và chỉ adaptive search khi gặp ngách mới. Trend Hub là nguồn hành động chính; Google Trends là tín hiệu dẫn trước; 4Seller/GeekBI là lớp xác nhận; KBT nội bộ là lớp kiểm tra Net Winner và return risk.

Mô hình cuối cùng phải giữ thứ tự ưu tiên:

```text
Veto Gate
    ↓
ML Net Winner + Return Risk
    ↓
Unit Economics
    ↓
Trend Timing Adjustment
    ↓
Bull-vs-Bear Agent
    ↓
Human approval
```
