# Đánh giá `advance_trenpulse.md` và hướng đi chung của KBT-TrendPulse

> **Mục đích:** phản biện độc lập roadmap trong [`advance_trenpulse.md`](advance_trenpulse.md), đối chiếu với code và benchmark đang có, rồi chốt thứ tự triển khai an toàn cho hệ thống chọn sản phẩm thời trang SHEIN US bán trên TikTok Shop US.
>
> **Phạm vi kiểm tra:** branch `KBT-TrendPulse`, commit `3ffcb94`, benchmark `as_of=2026-12-24`, [`Agent/eval_trendpulse_test.py`](Agent/eval_trendpulse_test.py), [`Agent/dossier_builder.py`](Agent/dossier_builder.py), [`Agent/live_infer_engine.py`](Agent/live_infer_engine.py), [`Agent/trend_updater.py`](Agent/trend_updater.py), và artifact [`Agent/outputs/trendpulse_holdout_eval.json`](Agent/outputs/trendpulse_holdout_eval.json).

---

## 1. Kết luận điều hành

### Quyết định

- **GO:** triển khai ngay sprint sửa lỗi nền, chuẩn hóa dữ liệu/snapshot, đồng bộ dossier và dựng harness đánh giá chống leakage.
- **NO-GO:** chưa bật `Tier 1.5`, `Vel_MCP_safe`, hoặc bất kỳ trend bonus mới nào làm mặc định production chỉ dựa trên benchmark hiện tại.
- **NO-GO:** chưa được gọi kết quả `6/10` Net Winner của Hybrid V2 hay `5/10` của TrendPulse là bằng chứng hệ thống đã tổng quát tốt. Đây là một lần đánh giá trên 100 item, trong đó chỉ có 13 Net Winner, nên độ bất định rất lớn.
- **NO-GO:** chưa gọi benchmark hiện tại là kiểm định “live trend”. Gói trend được dùng trong lần chạy là `seasonal_prior_fallback`, có `0` Reddit và `0` web article; 25 dossier cũng không có ảnh thật.

### Nhận định cốt lõi

`advance_trenpulse.md` đi đúng hướng về mặt kiến trúc: TrendPulse nên là một lớp tín hiệu thời gian có kiểm soát, không phải mô hình thay thế cho V2 ML; VLM/LLM chỉ nên hoạt động sau các cổng định lượng và kinh tế; mọi kết quả phải có provenance, snapshot và kiểm định walk-forward.

Tuy nhiên roadmap đang gom quá nhiều thay đổi có ảnh hưởng lẫn nhau vào một release: sửa funnel, thêm GT anchor, NMF, MCP velocity, negative-rule lock, break-even floor, dossier parity, VLM cache và thay đổi calibration cùng lúc. Nếu triển khai nguyên gói, khi metric tăng hoặc giảm sẽ không biết cơ chế nào tạo ra kết quả. Cần chuyển thành các ablation nhỏ, bật từng nguồn một, và giữ baseline V2 đóng băng.

**Hướng đi chung nên chốt:**

```text
Snapshot + provenance
        ↓
Hard safety gates có precision cao
        ↓
V2 ML baseline (Net Winner + return risk)
        ↓
Trend/MCP chỉ làm discovery signal có giới hạn
        ↓
Full dossier parity: economics + return post-mortem + seasonality
        ↓
VLM/LLM giải thích và xếp hạng trong vùng cho phép
        ↓
Portfolio constraints + human approval
        ↓
Shadow mode → đo outcome → mới retrain
```

Trend không được phép tự mình ghi đè một luật âm cấu trúc, một cảnh báo kinh tế, hoặc dữ liệu thiếu. Khi thiếu cost/ảnh/live signal, trạng thái đúng phải là `UNKNOWN` hoặc `MANUAL_REVIEW`, không phải tự suy thành cơ hội hoặc rủi ro chắc chắn.

---

## 2. Những gì đã được xác nhận

### 2.1. Baseline benchmark hiện tại

Artifact [`Agent/outputs/trendpulse_holdout_eval.json`](Agent/outputs/trendpulse_holdout_eval.json) ghi nhận:

| Hệ thống | Net Winner Top 10 | Net orders | Return traps | Ghi chú |
|---|---:|---:|---:|---|
| Pure V2 ML | `5/10` | `72` (`37.5%`) | `1` | baseline định lượng |
| Hybrid V2 Agent | `6/10` | `77` (`40.1%`) | `0` | kết quả tốt nhất đang có |
| TrendPulse Agent | `5/10` | `70` (`36.5%`) | `0` | 1 lần chạy live judge |

Điểm đáng giữ của TrendPulse là loại được một return trap và tạo portfolio đa dạng hơn. Điểm chưa đạt là chưa vượt được Hybrid V2 trên Net Winner hay net orders. Do đó TrendPulse hiện là một **risk/timing layer đang thử nghiệm**, chưa phải replacement cho Hybrid V2.

### 2.2. Điều kiện benchmark làm giới hạn kết luận

1. Test pool có 100 design nhưng chỉ có 13 Net Winner. Một thay đổi 1–2 item có thể làm Top-10 thay đổi 10–20 điểm phần trăm.
2. [`eval_trendpulse_test.py`](Agent/eval_trendpulse_test.py) dùng `as_of = "2026-12-24"` cố định và load một `trend_pack` hiện tại. Nó phù hợp để smoke test hiện trạng, **chưa phải historical replay**.
3. `build_shortlist_dossiers()` đã cắt `deduped[:25]` trước khi TrendPulse được gắn vào dossier. Vì vậy benchmark hiện tại không đo khả năng TrendPulse cứu các item nằm ngoài Top-25.
4. Trend pack hiện tại ghi rõ:
   - `google_trends = seasonal_prior_fallback`;
   - `reddit_discussions_fetched = 0`;
   - `web_articles_fetched = 0`.
5. `llm_live_count = 25` chỉ chứng minh 25 lần gọi judge đã trả kết quả từ backend; không chứng minh VLM đã nhìn ảnh. Theo audit, nguồn ảnh là `0/25`.
6. Branch `KBT-TrendPulse` hiện không chứa Source 4 exporter/loader của `fable_method`. Các claim `6 calls/26 keywords`, `174 shops` và `Vel_MCP_safe` phải được coi là thiết kế/đối chiếu từ branch khác, chưa phải capability của branch hiện tại.

### 2.3. Các lỗi code trong roadmap là có cơ sở

| Vấn đề | Bằng chứng hiện tại | Mức độ |
|---|---|---|
| Cắt shortlist trước trend/seasonality | [`dossier_builder.py:343-352`](Agent/dossier_builder.py#L343-L352) sort theo V2 rồi cắt `deduped[:shortlist_k]`; chỉ sau đó mới gọi `assess_seasonality()` | **Confirmed / P0** |
| Batch dossier thiếu parity với live dossier | `build_shortlist_dossiers()` chỉ xuất V2, rules, seasonality, visual slot; không xuất price sweep, unit economics và post-mortem RAG như live engine | **Confirmed / P0** |
| Isotonic calibrator đang fail-safe im lặng | [`live_infer_engine.py:302-324`](Agent/live_infer_engine.py#L302-L324) giả định `coldstart` là dict và gọi `.get()`; schema thực tế cần được kiểm tra trước khi fit, exception bị nuốt và có thể luôn rơi vào sigmoid fallback | **Confirmed / P0** |
| Token matching dễ match nhầm | [`trend_updater.py:708-718`](Agent/trend_updater.py#L708-L718) tính token overlap trên các từ cấu trúc như `long`, `sleeve`, `top`, `jumpsuit`, `women` | **Confirmed / P0** |
| Regex size-fit gán quá rộng | [`dossier_builder.py:367-372`](Agent/dossier_builder.py#L367-L372) và [`live_infer_engine.py:1141-1150`](Agent/live_infer_engine.py#L1141-L1150) coi mọi `jumpsuit` là tight/cup fit | **Confirmed / P0** |
| Benchmark không test funnel discovery | [`eval_trendpulse_test.py:107-128`](Agent/eval_trendpulse_test.py#L107-L128) nhận sẵn 25 dossier sau V2 shortlist rồi mới attach TrendPulse | **Confirmed / P0** |
| Live GT chưa được chứng minh trong artifact | [`seasonal_trend_packs.json`](Agent/seasonal_trend_packs.json) hiện có `seasonal_prior_fallback`, không phải live Google Trends | **Confirmed / P0** |
| Source 4 không nằm trên branch hiện tại | `git ls-tree` của `KBT-TrendPulse` không có `Agent/export_kbt_mcp.py` hoặc `fable_method.md` | **Confirmed / P1** |

Các lỗi này nên được sửa trước khi tinh chỉnh hệ số. Tuning điểm trước khi sửa lỗi logic sẽ làm metric trên một run đẹp hơn nhưng khó tái lập và khó biết đang cải thiện mô hình hay chỉ đổi thứ tự item.

---

## 3. Góp ý đối với `advance_trenpulse.md`

### 3.1. Phần nên giữ nguyên

1. **Cost-tiered funnel:** đúng với giới hạn runtime và chi phí. Không chạy VLM trên 1.000 item.
2. **Hai bucket `core` và `discovery`:** cần thiết để tránh V2 score tĩnh cắt mất các mẫu có tín hiệu mùa vụ tốt.
3. **Dossier parity:** cùng một candidate phải nhận cùng khối evidence ở batch và live.
4. **Snapshot theo `as_of`:** bắt buộc nếu muốn nói đến trend timing hoặc walk-forward.
5. **Separation giữa Level A và Level B:** Level A dùng dữ liệu hiện có; Level B chỉ mở khi có panel traffic/time series đủ dày.
6. **CI hai tầng:** deterministic gate trước, live LLM gate sau.
7. **Human approval:** hệ thống là decision support, không tự động nhập hàng hay tự tăng ngân sách.

### 3.2. Phần cần sửa trước khi triển khai

#### A. Không dùng hard gate cho mọi tín hiệu yếu

`canh_bao_som`, shop hạng D, `diem_goi_y`, hoặc một kết quả MCP snapshot không nên tự động loại toàn bộ candidate nếu chưa có coverage, freshness và bằng chứng độc lập. Nên phân loại:

- `HARD_BLOCK`: luật cấu trúc có support đủ, kinh tế chắc chắn âm, hoặc vi phạm lead-time rõ ràng.
- `RISK_PENALTY`: tín hiệu cảnh báo nhưng còn uncertainty.
- `MANUAL_REVIEW`: thiếu cost, thiếu ảnh, thiếu source hoặc source stale.

Shop D và cảnh báo đỏ có thể là hard block khi dữ liệu có đủ phiên bản snapshot và đã chứng minh precision; trước đó nên nằm ở risk guard.

#### B. `Vel_MCP_safe` chỉ là discovery feature, không phải truth

MCP snapshot hiện có dấu hiệu nhiễu: `diem_goi_y` tương quan yếu/âm với outcome KBT và có item giá rất thấp, gắn nhầm dịp hoặc ít dữ liệu. `Vel_MCP_safe` nên:

- chỉ làm bonus nhỏ trong `K_discovery`;
- có `source`, `observed_at`, `coverage`, `status` và `fallback_reason`;
- bị tắt hoàn toàn khi snapshot không đạt freshness/coverage;
- được đánh giá riêng ở ablation A3;
- không được vượt qua `Negative-Rule Lock` hoặc break-even guard.

Không nên đưa `Vel_MCP_safe` vào một score tổng có hệ số cố định trước khi có kết quả out-of-time.

#### C. Break-even floor phải phụ thuộc economics thật

Các ngưỡng `$12`, `$15`, `$3` trong roadmap là guard hữu ích để stress test, nhưng chưa thể coi là luật kinh tế phổ quát nếu `cost_usd`, platform fee, shipping, ad cost và return loss chưa đầy đủ.

Đề xuất:

- Nếu có `cost_usd`: tính `expected_profit` và `break_even_return_rate` theo cost thật.
- Nếu không có `cost_usd`: dùng conservative ceiling từ một profile chi phí được version hóa, gắn `cost_assumption_id`.
- Nếu không đủ dữ liệu: không tuyên bố “lãi”; trả `ECONOMICS_UNKNOWN`, hạ confidence và yêu cầu manual review.
- Hard block chỉ dùng khi biên âm rõ ràng dưới mọi kịch bản hợp lý; còn lại là penalty.

#### D. `G_core` cần canonical ontology, không chỉ thêm regex

`G_core` là hướng sửa đúng cho token-overlap, nhưng phải có test phản ví dụ:

- `70s striped t-shirt` không match `sheer mesh long sleeve top`;
- `maternity casual jumpsuit` không tự bị coi là bodycon/cup fit;
- `lace bodysuit` phải bị chặn nếu luật cấu trúc `Bodysuit + Ren` có đủ support và formula âm;
- `lace babydoll lingerie` vẫn match nếu title không có đúng từ `Valentine` nhưng thuộc đúng category/attribute.

Nên lưu cả `matched_core_attributes`, `conflicts`, `similarity_components` và `match_rule_version` trong output. Không nên chỉ lưu một keyword cuối cùng.

#### E. NMF chưa phải ưu tiên trước khi data contract ổn định

NMF/embedding có thể giúp discovery, nhưng không giải quyết các lỗi nền như shortlist cut, fallback trend, dossier thiếu economics và matching sai. NMF chỉ nên được thêm sau khi A0/A1 chạy ổn định; nếu đưa vào cùng release với MCP velocity thì không còn khả năng quy attribution.

#### F. LLM không được làm policy engine

LLM có thể:

- đọc ảnh;
- tóm tắt evidence;
- sinh hook/keyword;
- xếp hạng trong một candidate set đã được gate.

LLM không được:

- bỏ qua `HARD_BLOCK`;
- biến dữ liệu fallback thành live evidence;
- tự suy ra cost/profit khi thiếu input;
- cộng điểm vượt cap mà không có reason code;
- trả decision hợp lệ nếu schema hoặc evidence provenance không hợp lệ.

---

## 4. Hướng kiến trúc nên chốt

### 4.1. Nguyên tắc điểm số

Tách rõ bốn thành phần, không cộng lẫn ngay từ đầu:

```text
V2_Base(x)          = Net Winner likelihood + return-risk adjustment
Trend_Discovery(x)  = time-aligned signal, có origin/freshness
MCP_Risk(x)         = shop/warning evidence, có coverage
Economics_Guard(x)  = expected profit / break-even / missing-cost state
```

Score đề xuất ở Level A:

```text
Rank(x) = V2_Base(x)
        + capped(Trend_Discovery(x))
        + capped(MCP_Discovery(x))
        - Return_Risk_Penalty(x)
        - Economics_Penalty(x)
```

Các điều kiện sau là policy, không phải điểm:

```text
HARD_BLOCK → không cho LLM/portfolio override
MANUAL_REVIEW → không được gắn PRIORITY_TEST nếu thiếu evidence
DISCOVERY   → chỉ giúp item ngoài vùng V2 đi vào shortlist kiểm tra
```

Trend bonus phải bằng `0` khi `data_origin` là fallback không được kiểm định cho ngữ cảnh đó. Fallback seasonal prior có thể phục vụ calendar hint, nhưng không nên được trình bày như quan sát Google Trends.

### 4.2. Dữ liệu bắt buộc cho mỗi signal

Mọi signal đưa vào dossier nên có schema tối thiểu:

```json
{
  "value": 0.0,
  "source": "google_trends|kbt_mcp|internal_kbt|knowledge_base",
  "data_origin": "live|snapshot|seasonal_prior|fallback|missing",
  "observed_at": "2026-12-24T08:58:33Z",
  "as_of": "2026-12-24",
  "coverage": 1.0,
  "freshness_days": 0,
  "confidence": "high|medium|low|unknown",
  "version": "signal-schema-v1"
}
```

Mỗi run cần có `run_manifest` chứa:

- commit SHA;
- `as_of` và target wear window;
- hash của raw data snapshot;
- hash của trend pack/MCP export;
- model bundle signature;
- prompt/rubric version;
- model/provider;
- seed;
- API status và fallback reason;
- ablation ID.

Nếu không có manifest, không thể audit tại sao cùng một candidate có quyết định khác nhau giữa hai ngày.

### 4.3. Dossier parity

Tạo một hàm xây evidence chung, được gọi từ cả batch và live. Dossier tối thiểu phải có cùng các khối:

1. `stage1_veto` và reason codes;
2. `quantitative_signals` và calibrated probability;
3. `price_sensitivity_sweep`;
4. `unit_economics`;
5. `neighborhood_return_post_mortem`;
6. `seasonality_and_timing`;
7. `external_trend_pulse`;
8. `source_provenance`;
9. `visual_status`;
10. `novelty_assessment`;
11. `rules/formulas`;
12. `missing_evidence`.

Không cho judge nhận một schema khác nhau giữa holdout, batch CSV và live `/api/infer`.

---

## 5. Kế hoạch triển khai đề xuất

### Sprint 0 — Measurement lock và leakage harness

**Mục tiêu:** tạo baseline có thể lặp lại trước khi đổi logic.

- Thêm CLI flags cho [`Agent/eval_trendpulse_test.py`](Agent/eval_trendpulse_test.py): `--as-of`, `--trend-pack`, `--use-llm`, `--seed`, `--ablation`, `--run-id`.
- Không load một trend pack global khi chạy historical replay.
- Xuất `Agent/outputs/runs/<run_id>/run_manifest.json`.
- Hash toàn bộ input snapshot và output decisions.
- Viết assertion rằng ground truth chỉ được join sau Stage 3.
- Chốt A0: Pure V2 + OOF calibration + dossier parity.

**Điều kiện hoàn thành:** cùng input/commit/seed cho ra cùng shortlist và reason codes; chạy `use_llm=False` không gọi network.

### Sprint 1 — Sửa lỗi nền và parity

Ưu tiên theo thứ tự:

1. Sửa calibrator để chỉ fit trên OOF prediction của Train (`883` mẫu), không đọc nhãn Test.
2. Bắt lỗi schema rõ ràng; không `except Exception: pass` với fallback im lặng.
3. Đồng bộ batch/live dossier.
4. Sửa `is_tight_or_cup_fit` bằng taxonomy có exception cho `maternity`, `loungewear`, `relaxed`, `wide leg`; thêm unit tests.
5. Tách structural stop words và thêm `G_core` tests.
6. Gắn `data_origin`/coverage/freshness cho trend pack.
7. Giữ trend bonus ở `0` nếu pack chỉ là seasonal prior.

**Điều kiện hoàn thành:** A0 tái lập baseline; không có leakage assertion fail; không có discrepancy giữa batch và live ở các khối evidence.

### Sprint 2 — Funnel blindspot với hai bucket

- Giữ pool `M=60` hoặc một giá trị được chọn từ validation, không hard-code chỉ vì một Test split.
- `K_core`: giữ các item có V2/economics/risk tốt.
- `K_discovery`: cứu item ngoài Top-25 khi có trend signal hợp lệ và không dính structural negative lock.
- Gating phân tầng:
  - non-apparel/vi phạm lead-time rõ: có thể hard block;
  - cảnh báo shop/MCP: ban đầu là penalty hoặc manual review;
  - economics chắc chắn âm: hard block;
  - cost thiếu: `ECONOMICS_UNKNOWN`, không hard block tự động.
- Đo `Recall@25`, `Recall@35`, `Recall@45` trước và sau từng gate.

**Điều kiện hoàn thành:** A1 không làm giảm baseline trên locked holdout; mọi item bị loại phải có reason code và audit list.

### Sprint 3 — Bật nguồn ngoài từng bước

Chạy ablation độc lập:

- **A1:** seasonal prior + logic mới, không live external API.
- **A2:** thêm live Google Trends, chỉ dùng khi `gt_live_count` đạt coverage tối thiểu.
- **A3:** thêm MCP safe signals.
- **A4:** thêm NMF/embedding nếu A1–A3 đã có attribution rõ.

Không gộp A2+A3+A4 trong lần đầu. Nếu A3 không thắng A2 ngoài thời gian train và confidence interval bao phủ 0, bỏ `Vel_MCP_safe` khỏi ranking và chỉ giữ dữ liệu MCP làm risk/context.

### Sprint 4 — VLM/LLM và shadow mode

- Fetch ảnh chỉ cho Top-25/28 sau deterministic funnel.
- Cache bằng `sha256` + `pHash`, có version model/prompt.
- Nếu không có ảnh: không được trả `PRIORITY_TEST` với confidence cao; gắn `MANUAL_VISUAL_CHECK_REQUIRED`.
- Schema validator, retry tối đa 2 lần, temperature release bằng `0.0`.
- Chạy `R=3` để đo ổn định Top-10, `agent_delta`, reason codes.
- Shadow mode tối thiểu 14 ngày trước khi dùng quyết định cho listing/ngân sách.

### Level B — Chưa mở cho đến khi đủ dữ liệu

Chỉ xây Panel Global CatBoost/Tabular-MuQAR khi đồng thời có:

1. `active`, stockout và price theo ngày cho ít nhất 80% SKU đang chạy;
2. traffic/click 30 ngày ở cấp cụm với density đủ dùng;
3. nhãn hoàn có buffer maturity ít nhất 35 ngày;
4. low-rank/regularization và pooling cấp cụm;
5. thắng Level A ở ít nhất 3 mốc walk-forward, có paired bootstrap CI không âm và shadow mode đạt yêu cầu.

---

## 6. Protocol đánh giá và ngưỡng release

### 6.1. Nhóm metric bắt buộc

Không dùng một metric Top-10 duy nhất. Mỗi run phải báo:

- `Recall@25/@35/@45` Net Winner;
- `Return Trap rate` ở Top-10 và Top-25;
- `net_orders_captured` và share;
- `gross_orders_captured` chỉ để tham khảo;
- `PR-AUC` cho Net Winner;
- `Brier score` và `ECE` cho xác suất OOF;
- `Return-Adjusted Expected Profit` khi có cost thật;
- stale/off-season rate;
- signal coverage/freshness/fallback rate;
- latency và API cost;
- LLM Top-10 Jaccard, MAD của `agent_delta`, schema failure rate.

`6/10 Net Winner` chỉ là một outcome sample, không phải release gate độc lập.

### 6.2. Hai trục backtest

#### Holdout cold-start

- Giữ một holdout cuối cùng không được dùng để chọn threshold/hệ số.
- Dùng nhiều outer seed hoặc repeated stratified split cho development.
- Bootstrap phải báo khoảng tin cậy; không chỉ báo point estimate.
- Tất cả ngưỡng `τ`, `c_vel`, weight, floor phải được chọn trên development/OOF, sau đó freeze.

#### Historical walk-forward

Ở mỗi mốc `t_k`:

- trend series chỉ được kết thúc tại `t_k`;
- knowledge/MCP snapshot phải có `observed_at <= t_k`;
- `cat_shift` chỉ dùng event trước `t_k`;
- outcome return phải có maturity buffer 35 ngày;
- không được dùng `seasonal_trend_packs.json` tạo ngày 24/12 để đánh giá một mốc cũ.

### 6.3. Release gate đề xuất

Một release Level A chỉ được bật khi:

1. leakage assertions pass 100%;
2. A0 tái lập baseline và không làm hỏng Dossier parity;
3. A1/A2/A3 được đánh giá riêng;
4. không có structural negative item lọt qua hard gate;
5. discovery bucket tăng recall mà không làm trap rate vượt ngưỡng baseline;
6. trend fallback không được tính như live signal;
7. kết quả ổn định trên nhiều seed và walk-forward;
8. mọi decision có source provenance và reason code;
9. LLM không thể override hard policy;
10. có rollback flag về Pure V2/Hybrid V2.

Các ngưỡng số cụ thể như `Recall@25 >= 9/13`, `Jaccard >= 0.80` hay `Stale < 5%` nên được giữ như **mục tiêu kiểm thử**, nhưng phải bổ sung confidence interval và baseline-relative rule. Không nên coi chúng là bằng chứng đủ nếu chỉ chạy trên một holdout 13 positive.

---

## 7. Danh sách việc ưu tiên thực tế

### P0 — làm trước mọi tuning

- [ ] Sửa `_fit_isotonic_calibrator()` theo Train-OOF, không đọc Test labels.
- [ ] Đồng bộ batch/live dossier.
- [ ] Refactor eval để không dùng trend pack hiện tại cho historical replay.
- [ ] Thêm snapshot manifest và signal provenance.
- [ ] Sửa token matching bằng `G_core` + conflict tests.
- [ ] Sửa regex `jumpsuit`/size-fit và viết regression tests.
- [ ] Phân biệt rõ `live`, `snapshot`, `seasonal_prior`, `fallback`, `missing`.

### P1 — sau khi P0 pass

- [ ] Implement `M → K_core + K_discovery`.
- [ ] Thêm economic guard và `ECONOMICS_UNKNOWN`.
- [ ] Gắn hard block/risk penalty/manual review riêng.
- [ ] Chạy A0 → A1 trên locked holdout.
- [ ] Thêm live SerpApi batch nếu branch này thật sự nhận dependency đó; không claim capability từ `fable_method` khi chưa merge.

### P2 — chỉ sau ablation

- [ ] Stitch Source 4 MCP với config path qua environment.
- [ ] `Vel_MCP_safe` dưới dạng discovery-only feature.
- [ ] NMF/embedding anchor.
- [ ] Top-25 image cache và Step-0 VLM.
- [ ] LLM R=3 stability release gate.

### P3 — dài hạn

- [ ] Daily panel `product × date`.
- [ ] Active/stockout/click/conversion logs.
- [ ] Return maturity ETL.
- [ ] Level B forecast và Video-to-SHEIN radar.

---

## 8. Kết luận cuối

Bài toán thật của KBT không phải “dự đoán trend” riêng lẻ. Bài toán là **ra quyết định nhập/bán có điều chỉnh bởi thời điểm, hoàn hàng và lợi nhuận trong điều kiện dữ liệu thưa**.

Vì vậy thứ tự đúng là:

```text
Tính đúng và chống leakage
→ Evidence parity + snapshot
→ V2 baseline ổn định
→ Discovery funnel có kiểm soát
→ Economics/risk guard
→ Trend live với provenance
→ VLM/LLM ở vòng cuối
→ Shadow mode
→ Panel forecasting khi đủ dữ liệu
```

Nếu phải chọn một nguyên tắc duy nhất để bảo vệ hệ thống, đó là:

> **Trend được phép mở thêm cơ hội để kiểm tra, nhưng không được phép biến một mẫu có bằng chứng âm hoặc kinh tế không khả thi thành “nên bán”.**

`advance_trenpulse.md` nên được giữ làm roadmap kỹ thuật tham vọng; `evaluate.md` này là lớp điều kiện release: sửa lỗi trước, đo từng cơ chế riêng, và chỉ mở rộng khi dữ liệu chứng minh được hiệu quả ngoài một lần chạy holdout.
