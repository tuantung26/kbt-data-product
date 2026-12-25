# Góp ý hướng đi chung cho KBT-TrendPulse

## 1. Kết luận điều hành

**Có thể tiếp tục, nhưng không nên tiếp tục theo vai trò hiện tại của TrendPulse.**

TrendPulse đã chứng minh được giá trị kỹ thuật và vận hành:

- Kết nối được Google Trends live qua SerpApi: `26/26` keyword.
- Có web search: `8` bài.
- Có MCP snapshot: `132` shop, `53` keyword an toàn, `37` mã SHEIN an toàn.
- Có provenance, hash trend pack, `as_of`, `git_sha`, `ablation_id`, seed và leakage assertion.
- Walk-forward replay không dùng dữ liệu tương lai.
- Giảm return trap ở Top 10 từ `1` xuống `0` trong run mới.
- Không tạo stale/off-season item trong replay: `0%`.
- Tracking Signal đạt `|TS| = 1.93`, dưới ngưỡng `3.75`.

Nhưng TrendPulse **chưa chứng minh được khả năng tăng số Net Winner**:

| Metric | Pure V2 ML | TrendPulse A4 + live VLM |
|---|---:|---:|
| Net Winner Top 10 | `5/10` | `5/10` |
| Net orders | `72` | `73` |
| Return traps | `1` | `0` |
| Recall Net Winner Top 25 | `7/13` | `7/13` |
| Gross orders | `92` | `92` |

OOF cũng chưa chứng minh uplift có ý nghĩa:

```text
A0 Recall@25: 0.2087
A1 Recall@25: 0.2217
95% CI của delta: [-0.0304, +0.0522]
```

Khoảng tin cậy vẫn chứa `0`; vì vậy không được tuyên bố TrendPulse đã thắng baseline.

### Quyết định nên chốt

```text
GO: tiếp tục phát triển
GO: dùng trong shadow mode và decision support
GO: dùng làm timing/risk/discovery context
NO-GO: thay thế Pure/Hybrid V2
NO-GO: cho trend tự động đẩy PRIORITY_TEST
NO-GO: tự động nhập hàng hoặc tăng ngân sách
```

Vai trò đúng của TrendPulse hiện tại là:

```text
V2/Hybrid V2 = trục xếp hạng Net Winner chính
TrendPulse    = lớp thời điểm, cảnh báo rủi ro, mở discovery và giải thích
```

---

## 2. Vì sao không nên loại bỏ toàn bộ TrendPulse

Không nên xóa TrendPulse chỉ vì Top 10 chưa tăng Net Winner.

### 2.1. TrendPulse đã có giá trị riêng về an toàn

Kết quả tốt nhất là giữ được `0` return trap, dù số Net Winner chưa tăng. Đây là giá trị kinh doanh khác với việc tối đa hóa hit rate:

- Giảm khả năng đẩy sản phẩm có tổng đơn nhìn tốt nhưng hoàn cao.
- Cảnh báo hàng trái mùa.
- Hạ ưu tiên sản phẩm khi tín hiệu trend xung đột với return risk.
- Giúp Agent giải thích tại sao nên `HOLD_OFF_SEASON`, `TEST_WITH_SIZE_GUARD` hoặc `MANUAL_REVIEW`.

### 2.2. TrendPulse là hạ tầng dữ liệu có thể tái sử dụng

Các phần sau vẫn đáng giữ:

- Google Trends collector.
- Trend pack có provenance.
- Keyword registry.
- Multi-scale burst metrics.
- Seasonal window và lead-time calendar.
- Pain-point compiler.
- MCP adapter/snapshot.
- Walk-forward replay.
- Leakage harness.
- Run manifest.
- Policy matrix.

Đây là nền tảng cần thiết để sau này có đủ dữ liệu product × date và đánh giá trend thật sự.

### 2.3. Kết quả hiện tại có thể bị giới hạn bởi funnel

Run mới vẫn gửi `25` item vào Agent và có:

```text
shortlist_recall25_nw = 7/13
```

Nếu một Net Winner nằm ngoài Top 25 trước khi TrendPulse được xét, TrendPulse không thể cứu item đó. Vì vậy kết quả hiện tại mới trả lời:

```text
TrendPulse có chọn tốt hơn trong Top 25 không?
```

chưa trả lời được:

```text
TrendPulse có thể phát hiện Net Winner ngoài vùng Top 25 không?
```

Không nên kết luận TrendPulse thất bại trước khi chạy discovery pool đúng nghĩa.

---

## 3. Những phần nên giữ nguyên

## 3.1. Giữ V2/Hybrid V2 làm baseline chính

Không thay CatBoost/RuleFit/KNN bằng trend model. Baseline hiện tại đã có:

- Net Winner objective.
- Return-risk head.
- Veto Gate.
- KNN historical twins.
- Rule/formula evidence.
- Hybrid Agent closing round.

Mọi thay đổi mới phải được so với baseline đóng băng:

```text
A0 = Pure V2 ML
A1 = V2 + safety/timing policy
A2 = A1 + live Google Trends
A3 = A2 + MCP discovery
A4 = A3 + NMF/embedding
```

Không gộp các ablation thành một release duy nhất.

## 3.2. Giữ provenance và snapshot

Mỗi trend signal phải giữ:

```json
{
  "value": 0.0,
  "source": "google_trends|kbt_mcp|internal_kbt|web|knowledge_base",
  "data_origin": "live|snapshot|seasonal_prior|fallback|missing",
  "observed_at": "...",
  "as_of": "...",
  "coverage": 1.0,
  "freshness_days": 0,
  "confidence": "high|medium|low|unknown",
  "version": "signal-schema-v1"
}
```

Đây là điều kiện để biết pipeline đang dùng live trend thật, snapshot hay fallback.

## 3.3. Giữ policy matrix

Tiếp tục tách ba trạng thái:

```text
HARD_BLOCK
RISK_PENALTY
MANUAL_REVIEW
```

Trend không được phép override:

- Veto Gate.
- Structural negative rule.
- Break-even floor.
- Hàng trái mùa đã trễ lead-time.
- Thiếu cost trong trường hợp cần kết luận lãi.
- Thiếu ảnh khi muốn gắn `PRIORITY_TEST`.

## 3.4. Giữ trend ở dạng feature nén

Không đưa raw 52 tuần vào CatBoost. Tiếp tục dùng:

```text
gt_recent_4w
gt_yoy_lead
gt_yoy_ratio
gt_wow_growth_pct
gt_multiscale_burst
gt_entropy
```

Đây là thiết kế đúng với dữ liệu hiện có và tránh làm mô hình học thuộc nhiễu.

---

## 4. Những phần cần sửa ngay

## 4.1. Sửa vai trò của positive trend bonus

Hiện một item có keyword breakout vẫn có thể nhận bonus dù độ nóng riêng thấp hơn phần còn lại của category. Ví dụ log Top 1 có:

```text
trend_lifecycle = BREAKOUT_TRENDING
trend_discovery_bonus = +2.5
relative_burst_vs_category = -2.297
```

Đây là tín hiệu xung đột. Nên thêm trạng thái:

```text
CONFLICT
```

và quy tắc:

```text
Nếu item burst thấp hơn category quá ngưỡng:
    không cộng positive trend bonus
    giảm confidence
    chuyển sang MANUAL_REVIEW hoặc neutral
```

Đề xuất:

```text
relative_burst_vs_category <= -1.0
    → trend_state = CONFLICT
    → Trend_Discovery = 0

relative_burst_vs_category <= -2.0
    → không được dùng trend để đẩy hạng
    → chỉ giữ làm cảnh báo
```

## 4.2. Tách rõ discovery và ranking

Không cộng trend trực tiếp vào ranking của toàn bộ pool. Tách thành:

```text
K_core:
  xếp theo V2_Base + economics/risk guard

K_discovery:
  lấy từ vùng ngoài Top K_core
  chỉ nhận item có live trend hợp lệ
  không dính hard block/negative lock
```

Điều này bảo vệ baseline và cho phép trend thật sự tìm item ngoài vùng V2.

## 4.3. Không gọi LLM là visual VLM khi không có ảnh

Run có:

```text
llm_live_count = 25
has_image = false
```

Điều đó chứng minh LLM đã đọc dossier, không chứng minh model đã nhìn ảnh.

Nên đổi output/backend label thành:

```text
live_evidence_judge_without_image
```

Khi không có ảnh:

```text
MANUAL_VISUAL_CHECK_REQUIRED
allow_priority_test = false
max_llm_delta <= 1.0
```

Quy tắc này nên giữ cứng.

## 4.4. Bổ sung cost thật trước khi tuyên bố lợi nhuận

Hiện nhiều dossier ghi:

```text
ECONOMICS_UNKNOWN
```

và dùng `max_safe_shein_cost_usd` ước lượng. Đây là useful guard nhưng chưa phải expected profit thật.

Nên thêm các trường:

```text
source_cost_usd
platform_fee_usd
shipping_cost_usd
ad_cost_usd
return_handling_cost_usd
net_profit_per_order
```

Nếu thiếu cost:

```text
không nói “lãi”
chỉ nói “cost ceiling estimate”
confidence không được high
```

## 4.5. Mở rộng pool trước khi kết luận trend không hiệu quả

Chạy lại theo cấu trúc:

```text
M = 60 hoặc M_oof được chọn trên Train
K_core = 18–20
K_discovery = 5–7
Top Agent = 25–28
```

Bắt buộc log riêng:

```text
net_winners_rescued_from_rank_26_plus
recall_at_25
recall_at_35
recall_at_45
trend_only_candidates
trend_only_candidates_survived_policy
```

Nếu sau nhiều seed mà K_discovery không cứu được Net Winner, khi đó mới loại trend ranking khỏi funnel và giữ TrendPulse ở vai trò context/risk.

---

## 5. Những phần nên tạm dừng hoặc loại khỏi release hiện tại

## 5.1. Tạm dừng NMF/embedding trong ranking production

A4 chưa tạo uplift so với A2/A3:

```text
Net Winner: 5/10
Net orders: 71
Recall@25: 7/13
```

NMF vẫn có thể giữ ở nhánh nghiên cứu/offline, nhưng không nên:

- Làm tăng độ phức tạp production.
- Tạo thêm score khó giải thích.
- Được coi là điều kiện để mở release.

Tạm giữ dưới dạng:

```text
A4 research-only
```

## 5.2. Không dùng MCP velocity làm ranking chính

MCP hiện mới là snapshot, chưa có chuỗi product × date ổn định. Giữ MCP ở:

```text
MCP_Risk / Discovery context
```

Không cho MCP:

- Override negative rule.
- Cứu item economics âm.
- Đẩy hàng thiếu dữ liệu thành `PRIORITY_TEST`.

Nếu coverage thấp hoặc snapshot stale:

```text
MCP_Discovery = 0
fallback_reason = stale_or_low_coverage
```

## 5.3. Tạm không đầu tư Video-to-SHEIN Radar

Video radar chỉ nên mở khi có:

- TikTok video crawler ổn định.
- Creator/content creation signal.
- Kho ảnh SHEIN đủ rộng.
- Historical match để đánh giá precision/recall.

Hiện tại nó chưa phải bottleneck. Bottleneck trước mắt là:

```text
funnel discovery
ảnh sản phẩm
cost thật
panel time-series
```

## 5.4. Tạm không train Panel Global CatBoost

Chưa có đủ:

- Active listing theo ngày.
- Stockout theo ngày.
- Views/clicks/conversion đủ dày.
- Return maturity 35 ngày.
- Historical product × date panel.

Không nên dựng mô hình panel chỉ từ snapshot sparse hiện tại.

---

## 6. Hướng đi chung nên chốt

Kiến trúc mục tiêu:

```text
                    ┌────────────────────┐
                    │  Hard Safety Gates │
                    │ Veto / economics  │
                    │ lead-time / rules │
                    └─────────┬──────────┘
                              ↓
                    ┌────────────────────┐
                    │  Frozen V2 Base    │
                    │ Net Winner + risk │
                    └─────────┬──────────┘
                              ↓
                 ┌────────────┴────────────┐
                 ↓                         ↓
          K_core ranking             K_discovery
          V2 + economics             live trend/MCP
          risk guard                 limited candidates
                 └────────────┬────────────┘
                              ↓
                    ┌────────────────────┐
                    │ Full dossier      │
                    │ economics + RAG   │
                    │ trend provenance  │
                    │ visual status     │
                    └─────────┬──────────┘
                              ↓
                    ┌────────────────────┐
                    │ LLM/VLM judge     │
                    │ cannot override   │
                    │ deterministic gate│
                    └─────────┬──────────┘
                              ↓
                    Human approval / shadow
```

### Vai trò cụ thể

| Thành phần | Vai trò |
|---|---|
| V2 ML | Xếp hạng Net Winner chính |
| Veto/negative rules | Chặn cấu trúc nguy hiểm |
| Economics guard | Chặn hoặc hạ sản phẩm không khả thi về biên |
| Calendar/lead-time | Chặn sản phẩm trễ mùa |
| Google Trends | Discovery/timing khi live và đủ coverage |
| MCP | Discovery/risk context, không phải truth |
| Pain-point search | Sinh hook và cảnh báo listing |
| VLM | Chỉ soi ảnh ở Top 25–28 khi có ảnh |
| LLM judge | Tổng hợp evidence trong vùng đã được gate |
| Human | Phê duyệt trước listing/chi vốn |

---

## 7. Roadmap thực tế

## Sprint 1 — Ổn định release an toàn

Mục tiêu: không tăng điểm nhưng làm pipeline đáng tin.

1. Giữ V2 baseline đóng băng.
2. Sửa `CONFLICT` khi item burst thấp hơn category.
3. Tách `K_core` và `K_discovery`.
4. Đảm bảo fallback trend không tạo positive bonus.
5. Đổi tên backend khi không có ảnh.
6. Giữ hard policy cho thiếu ảnh/thiếu cost.
7. Thêm metric rescue từ rank 26+.
8. Bổ sung source provenance ở mọi dossier.
9. Chạy deterministic CI không gọi network.

Release gate:

```text
leakage = pass
hard-block override = 0
missing-image PRIORITY_TEST = 0
fallback positive bonus = 0
```

## Sprint 2 — Kiểm chứng discovery thật

1. Mở pool `M_oof` từ 40–80.
2. Chọn `K_core` và `K_discovery` chỉ bằng Train/OOF.
3. Chạy nhiều seed.
4. So sánh:
   - Pure V2.
   - V2 + calendar guard.
   - V2 + live GT discovery.
   - V2 + MCP discovery.
5. Báo cáo rescue rank 26+.

Chỉ bật discovery production nếu:

```text
Recall@25 hoặc Recall@35 tăng ổn định
và
Return Trap không xấu hơn baseline
và
CI không bao phủ zero một cách rõ ràng
```

Nếu không đạt, TrendPulse vẫn giữ ở context/risk layer.

## Sprint 3 — Bổ sung ảnh và cost

1. Fetch ảnh cho Top 25–28.
2. Cache theo `sha256`.
3. Chạy Step-0 VLM thật.
4. Thu thập source cost.
5. Tính expected profit thật.
6. Đánh giá `Return-Adjusted Expected Profit`.

Đây có thể tạo giá trị thực tế lớn hơn việc tinh chỉnh thêm trend weight, vì hiện tại 25/25 dossier chưa có ảnh và nhiều dossier chưa có cost.

## Sprint 4 — Panel time-series

Chỉ triển khai khi có:

- Active listing daily.
- Stockout daily.
- Views/clicks/add-to-cart/orders.
- Giá theo ngày.
- Return maturity ≥35 ngày.
- Product × date đủ density.

Khi đó mới xây TrendSpotter/Panel Global model.

---

## 8. Quyết định với từng module

| Module | Quyết định | Lý do |
|---|---|---|
| V2 CatBoost/RuleFit/KNN | **Giữ làm lõi** | Là baseline mạnh nhất hiện tại |
| Veto Gate | **Giữ** | Có vai trò hard safety |
| Return-risk head | **Giữ** | Mục tiêu là Net Winner, không phải gross orders |
| Google Trends collector | **Giữ** | Đã có 26/26 live, hữu ích cho timing |
| Seasonal calendar | **Giữ** | Ràng buộc lead-time vật lý |
| Trend bonus toàn pool | **Sửa/tách bỏ** | Chưa có uplift, dễ làm nhiễu baseline |
| K-discovery | **Tiếp tục thử nghiệm** | Chưa được kiểm chứng đầy đủ vì shortlist cut |
| MCP velocity | **Giữ làm discovery/risk** | Chưa đủ historical product × date |
| MCP hard ranking | **Loại khỏi production** | Chưa có bằng chứng out-of-time |
| NMF | **Research-only** | A4 chưa tạo uplift |
| Reddit | **Giữ optional** | Hiện chưa có data thực tế |
| Web search | **Giữ pain-point/context** | Có 8 bài nhưng không phải sales truth |
| Knowledge base | **Giữ** | Fallback domain knowledge hữu ích |
| VLM | **Giữ nhưng chỉ khi có ảnh** | Run hiện tại chưa có visual evidence |
| LLM judge | **Giữ vòng cuối** | Không được override policy |
| Video-to-SHEIN | **Tạm hoãn** | Chưa phải bottleneck |
| Panel Global CatBoost | **Tạm hoãn** | Chưa đủ panel data |

---

## 9. Câu trả lời cuối cùng: có tiếp tục không?

**Có, nhưng phải đổi mục tiêu.**

Không đặt mục tiêu ngắn hạn là:

```text
TrendPulse phải đánh bại V2 trên Top 10 ngay
```

Mục tiêu đúng trong giai đoạn hiện tại là:

```text
1. Không làm hỏng V2 baseline.
2. Không để sản phẩm âm biên/trái mùa lọt qua.
3. Giảm return trap.
4. Mở được discovery pool có thể cứu item ngoài Top 25.
5. Cung cấp evidence, keyword và pain-point có provenance.
6. Chỉ bật ranking trend khi ablation chứng minh lợi ích.
```

Nếu sau Sprint 2, qua nhiều seed và walk-forward, `K_discovery` vẫn không tăng Recall/Net orders, hãy **loại bỏ trend khỏi ranking**, nhưng vẫn giữ:

- Trend calendar.
- Google Trends snapshot.
- Trend state.
- Pain-point compiler.
- Keyword strategy.
- Seasonal/risk guard.
- Dashboard context.

Như vậy không lãng phí phần hạ tầng đã xây, đồng thời không để một tín hiệu chưa được chứng minh chi phối quyết định nhập/bán.

> **Nguyên tắc chốt:** Trend được phép mở thêm cơ hội để kiểm tra và cảnh báo thời điểm, nhưng không được phép biến một mẫu có bằng chứng âm, thiếu dữ liệu hoặc không khả thi về kinh tế thành “nên bán”.
