# KBT-TrendPulse End-to-End Architecture Specification (`v3.2 + v4.0 + v5.0 Unified`)

> **Tài liệu chốt kiến trúc chính thức & sẵn sàng triển khai code** — Hợp nhất xương sống **v3.2** (3-layer pipeline, Layer 1 Gate, TrendPulse, Multi-Agent Debate Top 50), **v4.0** (`Marqo-FashionSigLIP 768-d`, 3-Head CatBoost, KNN-30, SVD-32, OOF Ridge, Isotonic Calibration trên `28,367` mẫu chuẩn hóa), và **v5.0** (Temporal Year-Invariant Circular ML, Empirical Bayes $\alpha(W)$, Portfolio Mix & 3-Fold Expanding-Window Backtest).
>
> **Ngày kiểm toán & chốt spec:** `2026-12-29` (`2026-12-29T09:13Z`) · **Trạng thái:** Ready for Training Implementation *(ngay khi crawl `C:\SHEIN_Camoucat_Lite\data_crawl.csv` hoàn tất)* · **Phạm vi chỉ thị:** Chỉ cập nhật tài liệu đặc tả `C:\dataproduct\time_method.md`.

---

## 1. Executive Overview & Empirical Time Audit

### 1.1 Câu trả lời thẳng về dữ liệu hiện tại
**Kết luận kiểm toán:** Dữ liệu hiện tại **ĐỦ** để huấn luyện động cơ thời gian cho **Q2–Q4** (Tháng 4–12) và momentum ngắn hạn, nhưng **CHƯA ĐỦ** nếu chỉ dùng thuần ML trên dữ liệu đơn nội bộ cho **Q1 (Tháng 1–3)** do vùng mù tuyệt đối Tháng 1–2 và độ phủ cực mỏng ở Tháng 3 (`5` đơn từ `2026-03-25`).

### 1.2 Kiểm kê dữ liệu thực chứng & đường dẫn chuẩn xác (`2026-12-29T09:13Z`)

| Tài sản dữ liệu / Báo cáo | Đường dẫn chuẩn xác trên hệ thống | Quy mô & Trạng thái thực tế tại `2026-12-29T09:13Z` |
|---|---|---|
| **Master Dataset** | `C:\dataproduct\data\master\kbt_master_31k.parquet` | `31,134` SKUs × `82` cột (`9,408,291` bytes; snapshot `2026-12-29 15:28:35` local). **Lưu ý:** Snapshot này mới có `7,797 / 31,134` (`25.0%`) SHEIN enriched (`2,824 / 7,196` = `39.24%` trên nhóm `orders >= 3`). |
| **Master Summary** | `C:\dataproduct\data\master\kbt_master_31k_summary.json` | `5,401` bytes — tóm tắt phân bố danh mục, trend, timing. |
| **KBT Bridge JSON** | `C:\dataproduct\data\kbt_bridge\sku_performance_all.json` | `14,447,507` bytes — `31,134` SKUs gốc (18 cột KBT Bridge + `0` nulls). |
| **Order Timing CSV** | `C:\dataproduct\data\kbt_bridge\kbt_31k_goods_ids_thoi_gian_ra_don.csv` | `1,640,640` bytes — `31,027` SKUs × `4` cột (`goods_id`, `so_don`, `don_dau_gmt7`, `don_cuoi_gmt7`). |
| **Order Detail CSV** | `C:\dataproduct\data\kbt_bridge\kbt_31k_goods_ids_chi_tiet_don.csv` | `6,807,741` bytes — **`102,948` đơn chi tiết** (`93,811` `order_id` độc nhất; `31,026` `goods_id` có đơn; **`1,469` shops không rỗng**; từ `2026-03-25 18:12:22` → `2026-12-29 14:33:37`). |
| **Active SHEIN Crawl** | `C:\SHEIN_Camoucat_Lite\data_crawl.csv` | `58,191,907` bytes — `31,027` SKUs × `45` cột (**đang cào trực tiếp** bởi crawler đa luồng; `last shein_crawled_at = 2026-12-29T09:13:09Z`): **`21,754 / 31,027` (`70.1%`)** đã enriched (`9,273` còn `'0'`). |
| **Live Infer Pool** | `C:\dataproduct\data\camoucat_crawl\data_infer.csv` | `5,149` SKUs × `24` cột (tập sản phẩm mới để chấm điểm Top 50). |
| **v4.0 Benchmark Report** | `C:\dataproduct\KBTBridgeTrain\REPORT_V4_31K.md` | `3,273` bytes — báo cáo chuẩn hóa mô hình v4.0 trên `28,367` canonical designs. |
| **v4.0 Holdout Metrics** | `C:\dataproduct\KBTBridgeTrain\holdout_1500_evaluation.json` | `6,912` bytes — kết quả Holdout `1,500` mẫu chưa từng thấy (`0%` trùng tên, `0%` leakage). |

### 1.3 Bảng kiểm toán theo tháng từ `102,948` đơn chi tiết (`kbt_31k_goods_ids_chi_tiet_don.csv`)

| Tháng | Tổng đơn | SKUs bán được | Shops thực tế *(không rỗng)* | Ghi chú độ phủ & sai khác `summary.json` |
|---|---:|---:|---:|---|
| **2026-01 → 2026-02** | **0** | **0** | **0** | **Vùng mù tuyệt đối (Q1 Blind Spot)** |
| 2026-03 | 5 | 5 | 2 | Quá thưa (từ `2026-03-25`); `summary.json` ghi `3` (`+1` shop chuỗi rỗng `""`) |
| 2026-04 | 178 | 117 | 43 | Phương sai rất lớn; `summary.json` ghi `44` (`+1` shop `""`) |
| 2026-05 | 1,543 | 856 | 99 | Bắt đầu sóng đầu Hè; `summary.json` ghi `100` (`+1` shop `""`) |
| 2026-06 | 5,622 | 2,082 | 198 | Rõ sóng Hè / Đồ bơi; `summary.json` ghi `199` (`+1` shop `""`) |
| 2026-07 | 9,973 | 4,542 | 320 | Đỉnh Hè (Đồ bơi: `2,225` đơn / `2,219` mutually-exclusive); `summary.json` ghi `321` (`+1` shop `""`) |
| 2026-08 | 11,347 | 5,758 | 559 | Chuyển pha Hè → Thu (khớp chính xác `summary.json`) |
| 2026-09 | 11,177 | 6,035 | 817 | Chuẩn bị sóng Halloween (khớp chính xác `summary.json`) |
| 2026-10 | **22,822** | 8,804 | 1,112 | Đỉnh Halloween (Hóa trang: `4,357` đơn vs T6 `7`, T7 `26`, T8 `37`) |
| 2026-11 | 18,183 | 8,548 | **1,145** | Đỉnh số lượng shops + Black Friday / Chuyển Đông |
| 2026-12 *(đến 29/12)* | **22,098** | 9,458 | 1,096 | Đỉnh Giáng Sinh / Nội y (`3,918` regex / `2,469` mutually-exclusive) & Bodysuit (`1,375` regex / `1,253` mutually-exclusive) |

### 1.4 4 phát hiện cốt lõi quyết định kiến trúc
1. **Tính mùa vụ rất thật và biên độ rất mạnh:**
   - **Đồ bơi (`Swimwear`)** đạt đỉnh Tháng 7 (`2,225` đơn; `2,219` khi phân loại mutually-exclusive) rồi giảm mạnh xuống `352–414` đơn/tháng trong Q4.
   - **Hóa trang (`Costume`)** bùng nổ ở Tháng 10 với `4,357` đơn (so với `7` ở T6, `26` ở T7, `37` ở T8).
   - **Nội y (`Lingerie`) & Bodysuit** tăng tốc mạnh ở Q4 (`3,980 / 2,770 / 3,918` đơn Lingerie và `1,006 / 730 / 1,375` đơn Bodysuit ở T10/T11/T12 theo regex; `2,469` và `1,253` ở T12 khi gán danh mục mutually-exclusive).
2. **Vòng đời sản phẩm ngắn và phân hóa rõ (kiểm chứng trên `4,742` SKUs có `so_don_db >= 5` trong `kbt_master_31k.parquet`; `4,766` trong `chi_tiet_don.csv`):**
   - Trung vị `active_span_days` = **`64.0` ngày** (`P25 = 32.0`, `P75 = 107.0`).
   - Tỷ lệ đơn tập trung trong **30 ngày đầu (`orders_first_30d`)**: **`56.0%` pooled** / **`59.3%` per-SKU mean**.
   - Tỷ lệ đơn tập trung trong **7 ngày đầu (`orders_first_7d`)**: **`23.0%` pooled** / **`29.7%` per-SKU mean** *(cập nhật chính xác thay cho mức ước lượng `20%` trước đây)*.
   - **`1-Month Spike`** (`peak_month_share_pct >= 70%`): **`1,622` SKUs (`34.2%`)** — phụ thuộc cực mạnh vào cửa sổ thời điểm ra đơn.
   - **`Evergreen`** (`peak_month_share_pct < 50%`): **`1,375` SKUs (`29.0%`)** — bán ổn định quanh năm.
3. **Nhiễu tăng trưởng sàn cực lớn (Platform Growth Confounding):**
   - Số shop thực tế (không rỗng) tăng **`26.6×`** từ Tháng 4 → Tháng 11 (`43 → 1,145` shops), và tổng đơn tăng **`128.2×`** từ Tháng 4 → Tháng 10 (`178 → 22,822` đơn). Đồng thời `61.3%` (`63,103 / 102,948`) đơn tập trung ở Q4 và `83.2%` (`85,627 / 102,948`) ở T8–T12. Nếu train trực tiếp trên `raw_orders`, mô hình sẽ hiểu nhầm tính mùa vụ thành hiệu ứng mở rộng quy mô sàn.
4. **Chưa đủ 1 chu kỳ YoY (`< 12` tháng) & Hiện tượng Right-Censoring:**
   - Thiếu hoàn toàn dữ liệu T1–T2 (New Year, Valentine 14/02, Winter Clearance, Early Spring). Mọi dự báo cho Q1/2027 từ DB nội bộ đều là **OOD (Out-of-Distribution)**.
   - Có **`5,409` SKUs** ra đơn lần đầu sau `2026-11-29 23:59:59` (`don_dau_gmt7 > 2026-11-29 23:59:59`) bị **right-censored** cho nhãn 30 ngày (so với **`25,183` SKUs** đủ 30 ngày và **`542` SKUs** không có bản ghi timing; `25,183 + 5,409 + 542 = 31,134`, lưu ý so sánh chuỗi thiếu `23:59:59` làm rớt `160` dòng ngày `2026-11-29`).

### 1.5 Cam kết bảo toàn xương sống v3.2 + v4.0 (Preservation Contract)
Kiến trúc hợp nhất tuyệt đối **không đập bỏ** các thành phần đã chứng minh hiệu quả ở v3.2 và v4.0:
- **Baseline v4.0 chuẩn (`C:\dataproduct\KBTBridgeTrain\holdout_1500_evaluation.json` & `REPORT_V4_31K.md`):**
  - Từ `31,021` SKUs hợp lệ → gộp trùng `norm_name` còn **`28,367` canonical designs** (`26,867` Train / `1,500` Holdout Test, `0%` trùng tên, `0%` leakage).
  - Baseline (`Danh mục × Giá`): `ROC-AUC = 0.4937`, `Spearman = -0.0506`, `Top 50 NW = 11 (1.12×)`, `Top 50 Profit = $2,776.73 (1.12×)`.
  - `v4 CatBoost (No Embedding)`: `ROC-AUC = 0.6559`, `Spearman = +0.1717`, `Top 50 NW = 27 (2.75×)`, `Top 50 Profit = $5,411.01 (2.18×)`.
  - **`v4 Full (26.8k + Marqo-FashionSigLIP 3-Head)`:** **`ROC-AUC = 0.6700`**, **`Spearman = +0.2303`**, `Spearman(NetOrders) = +0.2890`, `Top 50 NW = 24 (2.44×)`, `Top 50 Traps = 6 (12.0%)`, **`Top 50 Profit = $5,593.54 (2.26× Lift)`**, `Top 100 NW = 39 (1.98×)`, **`Top 100 Profit = $9,463.80 (1.91× Lift)`**.
- **Bảo toàn quy tắc Layer 1 Gate (v3.2):** Giữ nguyên Fuzzy Clone Dedup (`0.78 / 22%`), 3-Tier Policy Matrix, và **giữ nguyên việc gỡ bỏ hard-floor âm theo giá SHEIN** (`dossier_builder.py` L178–180 trả `ECONOMICS_UNKNOWN` thay vì `HARD_FLOOR_NEGATIVE` để không loại nhầm hàng SHEIN `$5–$11` bán gấp `3–5×` trên TikTok Shop US).

---

## 2. Adversarial Critique & Resolution Matrix

Bảng dưới đây tổng hợp toàn bộ **12 lỗ hổng kỹ thuật, bẫy leakage và edge case** đã được phản biện chéo trước khi chốt kiến trúc 6 tầng:

| # | Rủi ro / Lỗ hổng phản biện (Edge Case / Leakage) | Bằng chứng định lượng & Hệ quả nếu bỏ qua | Quyết định giải quyết bắt buộc trong kiến trúc 6 tầng |
|---|---|---|---|
| **1** | **Q1 Blind Spot & OOD Support (`N_eff_total`) + Wrap-Around** | T1–T2 có `0` đơn; T3 chỉ `5` đơn. Nếu dùng Circular KNN hẹp (`45d`) trên `don_dau_gmt7 <= Aug 1 / Aug 31 / Oct 1`, `45–55%` Cohort A bị `0` hàng xóm; ngược lại nếu không chặn tháng thưa, đuôi cuối T12 (Noel) hoặc T3 (`2026-03-25`, `N_eff = 5.51` ở `Feb 20`) sẽ tràn sang Q1! | **Bounded Circular von Mises KNN (`\|Δ_circ\| <= 65d`, `κ = 6`) + Dual OOD Gate:** Mở rộng băng thông lên `±65d, κ=6` (cho `100%` coverage backtest: `min_in = 779/495/920`, `min_tot_neff = 33.85/20.65/40.34`). Bật `is_temporal_ood = 1` (ép `α(W) = 0`) nếu `N_eff_total < 5.0` **HOẶC** tháng mục tiêu `m_target ∈ {1, 2, 3, 4}` có tổng đơn năm trước `< 500` (Jan=0, Feb=0, Mar=5, Apr=178), kích hoạt rollover `75% Evergreen / 25% Breakout` ở Top 50. |
| **2** | **Right-Censoring (Cắt cụt phải nhãn 30d)** | Có **`5,409` SKUs** có `don_dau_gmt7 > 2026-11-29 23:59:59` chưa đủ vòng đời 30 ngày so với `2026-12-29` (`25,183` SKUs đủ 30d + `542` null; lưu ý so sánh chuỗi thiếu `23:59:59` sẽ làm rớt `160` dòng `2026-11-29`). Train nhãn 30d trên nhóm này sẽ gán nhãn thấp giả tạo cho hàng mới T12. | **Strict Maturity Filter:** Engine B (mục tiêu 30d) dùng mốc timestamp chuẩn `<= train_end 23:59:59` (loại cứng toàn bộ `5,409` mẫu `> 2026-11-29 23:59:59` ở full snapshot). Tháng 12 chỉ dùng để kiểm thử horizon ngắn (`7d/14d`). |
| **3** | **Platform Growth Confounding (`26.6× / 128.2×`)** | Shops tăng `43 → 1,145` (`26.6×`), đơn tăng `178 → 22,822` (`128.2×`). Train trên `raw_orders` khiến mô hình tưởng Q4 bán dễ hơn T4 hàng trăm lần; nếu chỉ dùng positive-order rows thì mất mẫu cạnh tranh `0`-đơn. | **Scale-Free `RankPct_m` + Zero-Order Universe:** Trong mỗi tháng $m$, xếp hạng phần trăm trên tập $U_m$ bao gồm CẢ SKU bán được trong tháng $m$ LẪN các SKU đã launch trước đó (uncensored) nhưng có `orders_m == 0` (mid-rank cho tie `0`). Kèm trọng số tháng $w_m = \min(1.0, \text{ActiveShops}(m)/500)$. |
| **4** | **Engine A Q3–Q4 Seasonal Double-Counting** | `61.3%` đơn rơi vào Q4 và `83.2%` ở T8–T12 → `Evergreen_Base` (Engine A) vô tình chứa bias nghiêng về hàng Q3–Q4. Nếu nhân thẳng với `Seasonal_Lift` thô sẽ cộng hưởng kép (double-count) hàng Thu/Đông. | **Time-Residualized `S_KBT`:** Residualize điểm mùa vụ nội bộ bằng cách trừ đi All-Season KNN rank `r_knn_all(x)` (`κ=0`) quanh tâm `0.50`: $S_{\text{KBT}}(x,W) = \text{clip}(0.50 + r_{\text{season}} - r_{\text{knn\_all}}, 0, 1)$. Giữ nguyên `IsotonicRegression` của Engine A không bị biến dạng. |
| **5** | **Partial/Ongoing SHEIN Crawl & `build_master_31k_dataset.py` thiếu `data_crawl.csv` + Lệch `542 / 435`** | `kbt_master_31k.parquet` (`15:28`) mới enriched `25.0%` (`7,797/31,134`), còn `C:\SHEIN_Camoucat_Lite\data_crawl.csv` (`09:13Z`) đạt `70.1%` (`21,754/31,027`). Hiện tại `Agent/build_master_31k_dataset.py` (`load_shein_enrichment_map`) chưa đọc `data_crawl.csv`! Ngoài ra có `30,592` ID trùng khớp, **`542` ID chỉ có trong master** (trùng khít `542` dòng null `don_dau_gmt7`, chỉ `1` có `orders >= 3`) và **`435` ID chỉ có trong `data_crawl.csv`/`thoi_gian_ra_don.csv`** (trong đó `53` SKUs có `orders >= 4`, lên tới `max orders = 12`). | **Chặn Launch Training trước khi Crawl xong + Sửa Ingestion:** Cập nhật `load_shein_enrichment_map` trong `Agent/build_master_31k_dataset.py` để ingest `data_crawl.csv` (ưu tiên `shein_crawled_at` mới nhất), rebuild `kbt_master_31k.parquet`, giữ nguyên `NaN` (Missingness-Safe) cho mọi trường SHEIN chưa có. Engine A dùng tập canonical đầy đủ; Engine B dùng **`25,183` SKUs** có `don_dau_gmt7 <= 2026-11-29 23:59:59`. |
| **6** | **Cross-Modal `z_align` Bias (`e_mm` vs `e_txt`) & Lệch Backbone `ViT-B-32` vs `SigLIP`** | Trộn `e_mm = 0.65*e_img + 0.35*e_txt` (khi có ảnh) với `e_txt` (khi thiếu ảnh) tạo modality gap khi nhân vô hướng với prompt văn bản $e_h^{\text{text}}$ trong $z_{\text{align}}$. Đồng thời `visual_feature_extractor.py` & `refresh_trend_and_embeddings.py` vẫn dùng `ViT-B-32 (512-d)` trong khi v4.0 dùng `Marqo-FashionSigLIP (768-d)`. | **Same-Modality `z_align_txt` Guard & Vector Unification:** Khóa $z_{\text{align\_txt}}(x, W)$ chỉ tính trên `e_txt` (100% đồng nhất modality), bổ sung feature `modality_flag ∈ {0, 1}` và tính song song nhánh `e_txt` KNN fallback. Bắt buộc migrate `visual_feature_extractor.py` và `refresh_trend_and_embeddings.py` sang `hf-hub:Marqo/marqo-fashionSigLIP (768-d)`. |
| **7** | **Post-Launch Leakage ở `shein_rating` & `shein_review_count`** | `shein_rating` và `shein_review_count` được cào tại `2026-12-26..29` — phản ánh review tích lũy **SAU** khi sản phẩm bán từ T4–T11/2026 (`3,301` SKUs có giá trị). Đưa vào tập train lịch sử sẽ làm rò rỉ độ hot tương lai. | **Strict Train Exclusion:** Tuyệt đối **LOẠI BỎ** `shein_rating`, `shein_review_count` khỏi vector `X` của Engine A & Engine B khi huấn luyện lịch sử; chỉ sử dụng tại **Layer 3 Live Serve / Multi-Agent Debate** (Agent 2 Skeptic). |
| **8** | **Lãi ròng âm (`637` SKUs) & Sai lệch `229` dòng ở `y_net_winner`** | `kbt_master_31k.parquet` có `1,905` SKUs `margin_usd <= 0` và **`637` SKUs có `net_profit_total_usd < 0`** (min `-216.36`) — gọi `np.log1p` trực tiếp sẽ ra `NaN`/`-inf`. Ngoài ra `y_net_winner` theo `effective_refund_rate_pct < 28.0` có **`5,704`** mẫu dương (`18.3%`), còn theo `refund_count/orders < 0.28` có **`5,475`** mẫu (`Δ = 229` dòng). | **Target Clamping & Canonical Label Freeze:** Head 2 (`cb_prof`) bắt buộc dùng `np.log1p(np.maximum(0.0, net_profit_total_usd))`. Chuẩn hóa nhãn v5.0 dùng thống nhất `effective_refund_rate_pct < 28.0` ở mức SKU và Bayesian-smoothed `ret_eb < 0.28` ở mức canonical cluster (`norm_name`). |
| **9** | **`norm_name` Multi-Month Clusters (`1,031`) & Multi-Item Baskets (`7,530` đơn)** | `31,134` SKUs gộp thành `28,483` cụm `norm_name`, trong đó **`1,031` cụm** có nhiều SKU với `first_order_month` khác nhau. Ngoài ra `chi_tiet_don.csv` (`102,948` dòng) có `93,811` `order_id` độc nhất (`7,530` đơn mua ghép `9,137` line-items). | **Entity-Grouped Split Integrity:** Mọi SKU chung `norm_name` bắt buộc nằm cùng 1 fold (GroupKFold / Entity Split). Khi tính `orders_first_30d`, neo tại `don_dau_gmt7` sớm nhất của từng đại diện thiết kế và không để clone tương lai rò rỉ vào tập train/KNN của fold trước. |
| **10** | **Thiếu timestamp hoàn hàng & margin theo từng đơn trong `chi_tiet_don.csv`** | `chi_tiet_don.csv` chỉ có `(goods_id, order_id, order_time_gmt7, shop)`, **không có** `refund_flag` hay `margin_usd` theo từng đơn lẻ (chỉ có tổng tích lũy theo SKU ở `sku_performance_all.json`). | **Order-Velocity Temporal Training + Explicit Economic Proxy:** Engine B train trên `RankPct_m` (số đơn/tháng) và `orders_first_30d`; đánh giá backtest sử dụng bộ chỉ số proxy minh bạch (`ProxyNetOrders`, `ProxyNetProfit`, `ProxyNW`) và ghi rõ giới hạn này trong báo cáo kiểm toán. |
| **11** | **Xung đột hằng số Lead-Time (`10d` vs `16d` vs `18d`) & Cutoff** | `dossier_builder.py` dùng `~9–12d` (`< 9d` Xmas cutoff), `time_features.py` & `trend_updater.py` dùng `DEFAULT_LEAD_TIME_DAYS = 16`, còn `time_method.md` dùng `L = 18d` & `14d` cutoff. | **Single Source of Truth Constants:** Chốt chuẩn toàn hệ thống **`LEAD_TIME_DAYS = 18`** và **`HARD_CUTOFF_DAYS = 14`** (đồng bộ qua `time_features.py`, `dossier_builder.py`, `trend_updater.py`) để Layer 3 và Layer 4 không bao giờ lệch trạng thái hết hạn lễ. |
| **12** | **Boilerplate `shein_description` & trùng lặp `shein_title` trong `64`-token SigLIP** | Kiểm chứng trực tiếp trên `21,249` mô tả ở `data_crawl.csv`: regex cũ `r"^Free Returns.*?Free Shipping.*?\.?\s*"` để sót chuỗi `"✓. "` trên `21,247` dòng (`100%`), và `clean_desc` lặp lại `shein_title` trên `21,247 / 21,249` dòng (`100%`), đẩy `27.8%` prompt vượt quá `64` token. | **Full Checkmark Regex & Title Deduplication:** Dùng regex `r"^Free Returns[^.\n]*Free Shipping[^.\n]*\.\s*"` + `r"\s*-\s*[^-]+ at SHEIN\.?$"` và cắt phần trùng đầu `title_clean` khỏi `clean_desc` thành `clean_desc_extra`, giữ `97.8%` prompt lọt gọn trong `64` token (`2.2%` overflow). |

---

## 3. End-to-End 6-Layer System Architecture

### 3.1 Sơ đồ luồng tổng thể (6-Layer End-to-End Pipeline)

```mermaid
flowchart TD
    subgraph L1["Layer 1: Data & Crawl Integration"]
        S1["sku_performance_all.json (31,134 SKUs)"] --> MERGE["build_master_31k_dataset.py (+ data_crawl.csv 31,027)"]
        S2["C:\SHEIN_Camoucat_Lite\data_crawl.csv (SHEIN Pre-Sale)"] --> MERGE
        S3["chi_tiet_don.csv (102,948 orders) + thoi_gian_ra_don.csv"] --> MERGE
        MERGE --> MASTER["kbt_master_31k.parquet (82 cols) | Panel (25,183 uncensored) | Clean Live Pool"]
    end

    subgraph L2["Layer 2: Feature & Multimodal Embedding (Marqo-FashionSigLIP 768-d)"]
        MASTER --> TXT["Text Cleaner (Strip Boilerplate, 64-tok) -> e_txt (768-d) + Dual TF-IDF + 50 Flags"]
        MASTER --> IMG["Image Pipeline (shein_main_image / Top-K gallery + PIL) -> e_img (768-d)"]
        TXT --> FUSE["Multimodal Fusion: e_mm = L2(0.65*e_img + 0.35*e_txt) | Fallback e_mm = e_txt (has_image=0)"]
        IMG --> FUSE
        MASTER --> TEMP["Year-Invariant Fourier k=1..3 + Holiday Dist (L=18d) + GT 52w + Reddit/MCP"]
    end

    subgraph L3["Layer 3: Layer 1 Gate (v3.2 Economic & Policy Pre-Filter)"]
        FUSE --> GATE["Fold-Internal Stat Veto Gate + Brand-Stripped Fuzzy Dedup (0.78 / 22%)"]
        GATE --> POL["3-Tier Policy: HARD_BLOCK / RISK_PENALTY / MANUAL_REVIEW (Keep ECONOMICS_UNKNOWN, NO neg price floor)"]
    end

    subgraph L4["Layer 4: Layer 2 ML Core (Engine A × Engine B + Empirical Bayes α(W))"]
        POL --> ENGA["Engine A (v4.0 Evergreen): 3-Head CatBoost (P_win, E_prof, P_ret) + KNN-30 (κ=0) + SVD-32 + OOF Ridge + Isotonic"]
        ENGA --> EBASE["Evergreen_Base(x) ∈ [0.02, 1.00] + P_win_cal"]

        POL --> ENGB["Engine B (v5.0 Temporal): Bounded Circular KNN (|Δdoy|≤65d, κ=6) + Kronecker Ridge (SVD_32 ⊗ φ_circ)"]
        ENGB -->|"Dual OOD Gate (N_eff_total < 5.0 or m_target∈{1..4} & <500) -> α=0; Residualize vs r_knn_all"| SKBT["S_KBT(x, W) ∈ [0, 1]"]
        TEMP --> SPRIOR["External Prior: Same-Modality z_align_txt(e_txt) + GT 52w (G_core) + MCP/FV -> S_Prior(x, W)"]
        SKBT --> BLEND["Empirical Bayes: S_season = α(W)*S_KBT + (1-α(W))*S_Prior | α(W)=N/(N+τ)"]
        SPRIOR --> BLEND
        BLEND --> LIFT["Seasonal_Lift(x, W) = clip(exp(...), 0.10, 2.50) * h_cut(x, W) (HARD_CUTOFF_DAYS = 14)"]

        EBASE --> FINAL["Final_Score(x, t) = Evergreen_Base(x) × Seasonal_Lift(x, W(t))"]
        LIFT --> FINAL
    end

    subgraph L5["Layer 5: Layer 3 Portfolio & Multi-Agent Debate Rerank (Top 50)"]
        FINAL --> ROUTE["K_core + K_discovery Shortlist (M=100..220) + Full 360° Dossier"]
        ROUTE --> DEBATE["3-Agent Debate: 0.40 quant_norm [55,95] + 0.30 A1 Viral + 0.15 A2 Risk/Veto + 0.15 A3 Chair"]
        DEBATE --> MIX["Portfolio Mix Top 50: 45-50% Evergreen | 35-40% Rising Seasonal (≤20%/holiday) | 10-15% Breakout (OOD 75%/25% rollover)"]
    end

    subgraph L6["Layer 6: Temporal Backtest & Monitoring"]
        MIX --> BT["3-Fold Expanding-Window Backtest (30d Embargo: Sep / Oct / Nov) | Go-Live Gates"]
        BT --> LOOP["Weekly Auto-Update: refresh_trend_and_embeddings.py + data_crawl.csv + chi_tiet_don -> α(W) tự tiến hóa"]
    end
```

### 3.2 Bản đồ bảo toàn & kết nối Backbone v3.2 + v4.0 (`Preservation Map`)

| Module hiện hữu (Đường dẫn chính xác) | Vai trò gốc (v3.2 / v4.0) | Hợp đồng bảo toàn & Kết nối vào Kiến trúc 6 tầng |
|---|---|---|
| `C:\dataproduct\Agent\live_infer_engine.py` | Vận hành v3.2: `MULTI` (50 flags), `COLORS`, `brand_of`, `price_band`, `enrich_semantic_text`, `_fit_isotonic_calibrator`, `calibrate_net_winner_prob`, `veto_rule_defs`. | **Bảo toàn 100%** hàm tiền xử lý từ khóa, bộ cờ 50 thuộc tính và `IsotonicRegression(y_min=0.02, y_max=0.92)` train-OOF. Chuyển nguồn train từ file Excel `983` mẫu cũ sang `28.4k` canonical designs từ `kbt_master_31k.parquet`; mở rộng `veto_rule_defs` theo ngưỡng tỷ lệ fold `28.4k`. |
| `C:\dataproduct\recommend_engine.py` | Khung pipeline 3 tầng v3.2 & statistical pocket veto rules. | **Bảo toàn** luồng 3 tầng (`Layer 1 Gate -> Layer 2 ML -> Layer 3 Rerank`) và cơ chế statistical pocket veto (tái khai thác bên trong từng fold train với `n_train_fold >= 40`, `hit_rate_nw <= 3.0%`). |
| `C:\dataproduct\Agent\dossier_builder.py` | `fuzzy_dedup_candidates`, `compute_unit_economics_guard`, `evaluate_policy_tier`, `detect_tight_or_cup_fit`, `assess_seasonality`, routing `K_core / K_discovery`, xây 360° dossier. | **Bảo toàn 100%** fuzzy dedup (`0.78 / 22%`), 3-tier Policy Matrix và **giữ nguyên logic `ECONOMICS_UNKNOWN` (gỡ bỏ `HARD_FLOOR_NEGATIVE` trên giá SHEIN)**. Đồng bộ hằng số `LEAD_TIME_DAYS = 18` và `HARD_CUTOFF_DAYS = 14`. |
| `C:\dataproduct\Agent\trend_updater.py` | Thu thập & chấm 26 từ khóa GT 52w (`gt_recent_4w`, `gt_yoy_lead`, `gt_yoy_ratio`, `gt_wow_growth_pct`, `gt_multiscale_burst`, `gt_entropy`), Reddit/Web/KB pain points, MCP/Fashion-Vault bonuses, `G_core` conflict guard. | **Bảo toàn toàn bộ** tín hiệu ngoại sinh làm đầu vào cho `S_Prior(x, W)` ở Layer 4 và hồ sơ xu hướng ở Layer 5. Đồng bộ `LEAD_TIME_DAYS = 18` và `HARD_CUTOFF_DAYS = 14`. |
| `C:\dataproduct\Agent\refresh_trend_and_embeddings.py` & `C:\dataproduct\Agent\visual_feature_extractor.py` | Cache embedding từ khóa trend, `extract_pil_features`, `ZERO_SHOT_PROBE_PAIRS`, `build_visual_feature_table`, `compute_train_only_visual_similarity`. | **Bảo toàn** PIL features, 6 contrastive probes và Missingness-Safe `np.nan`; **nâng cấp bắt buộc** encoder từ `ViT-B-32 (512-d)` sang `hf-hub:Marqo/marqo-fashionSigLIP (768-d)` để đồng nhất hoàn toàn không gian vector với `embeddings_fashionsiglip.npz`. |
| `C:\dataproduct\KBTBridgeTrain\train_kbt_bridge_v4.py` & `C:\dataproduct\KBTBridgeTrain\infer_data_infer_v4.py` | **Engine A (v4.0):** `APPAREL_FIRST_CATEGORY`, `norm_name`, `batched_dense_knn(k=30)`, `TruncatedSVD(32)`, 5-fold Dual TF-IDF Ridge & Embedding Ridge, Centroid Margin, **3-Head CatBoost** (`cb_cls`, `cb_prof`, `cb_ret`), composite `raw_v4`. | **Bảo toàn làm xương sống Evergreen_Base(x)** trong Layer 4. Mở rộng vector đầu vào từ text-only `768-d` sang multimodal `e_mm (768-d)` khi crawl xong và giữ `np.maximum(0.0, net_profit_total_usd)` trước `np.log1p`. |
| `C:\dataproduct\KBTBridgeTrain\extract_fashionsiglip_embeddings.py` | Trích xuất L2-normalized `Marqo-FashionSigLIP (768-d)` lưu `embeddings_fashionsiglip.npz`. | **Bảo toàn & Nâng cấp** từ `encode_text` thuần túy sang trích xuất song song `e_txt`, `e_img` và `e_mm = L2Norm(0.65*e_img + 0.35*e_txt)` (kèm fallback `e_mm = e_txt`). |
| `C:\dataproduct\Agent\merge_multiagent_top50.py`, `Agent/multimodal_judge.py`, `Agent/infer_data_infer_top50.py` | Chấm VLM dossier (`judge_single_live_dossier`), hợp nhất phiếu 3 Agent (`0.40 quant_norm + 0.30 A1 + 0.15 A2 + 0.15 A3`), `APPROVE_SCALE / APPROVE_TEST`, `style_cluster` caps (`7 / 11`), xuất Top 50 HTML/CSV/JSON. | **Bảo toàn nguyên vẹn** công thức đồng thuận & ngưỡng quyết định ở Layer 5; thay `rank_key` đầu vào bằng `Final_Score(x, t)` của Layer 4 và gắn thêm `Portfolio Mix` + Q1 OOD `75%/25%` rollover. |
| `C:\dataproduct\Agent\build_master_31k_dataset.py`, `Agent/shein_feature_enrichment.py`, `Agent/time_features.py`, `Agent/walkforward_replay.py` | Build parquet `82` cột, `resolve_shein_reference_prices`, forward target window + cyclical encoding, retrospective walk-forward stability (`\|TS\| < 3.75`). | Cập nhật `build_master_31k_dataset.py` ingest thêm `C:\SHEIN_Camoucat_Lite\data_crawl.csv`; giữ `shein_feature_enrichment.py` (`ref_price_usd`); đồng bộ `time_features.py` về `LEAD_TIME_DAYS = 18`; dùng `walkforward_replay.py` (`\|TS\| < 3.75`) trong Layer 6. |

---

### 3.3 Chi tiết từng tầng kiến trúc (Layers 1 → 6)

#### Layer 1: Data & Crawl Integration
1. **Schema hợp nhất (`kbt_master_31k.parquet`: `31,134` rows × `82` columns):**
   - **Primary Join Key:** `goods_id` (`str`, `31,134` unique, `0` nulls, `0` duplicates).
   - **KBT Bridge Base (`18` cols, `0` nulls):** `goods_id`, `title`, `niche` *(chú ý: `21,497` = `69.0%` mang nhãn `"Khác (Other)"`, do đó bắt buộc dùng `APPAREL_FIRST_CATEGORY` + `shein_category`)*, `orders`, `orders_prev_window`, `monthly_velocity`, `score`, `tier`, `refund_count`, `effective_refund_rate_pct`, `risk`, `fulfill_price`, `revenue_avg`, `margin_usd`, `margin_pct`, `has_oos`, `n_shops`, `shops`.
   - **Derived Targets (`4` cols, `0` nulls — TUYỆT ĐỐI CHỈ LÀ NHÃN `Y`, CẤM ĐƯA VÀO `X`):** `net_orders = max(0, orders - refund_count)`, `net_profit_total_usd = net_orders * margin_usd`, `y_net_winner` (`5,704` dương = `18.3%` theo rule chuẩn `effective_refund_rate_pct < 28.0`), `y_return_trap` (`1,492` dương = `4.8%`, `orders >= 3 & y_net_winner == 0`).
   - **SHEIN Pre-Sale Enrichment (`22` cols):** `has_shein_enrich`, `shein_source`, `shein_title`, `shein_price`, `shein_original_price`, `shein_currency`, `shein_brand`, `shein_sku`, `shein_rating`, `shein_review_count`, `shein_availability`, `shein_category`, `shein_colors`, `shein_sizes`, `shein_n_colors`, `shein_n_sizes`, `shein_main_image`, `shein_images`, `shein_n_gallery_imgs`, `shein_description`, `shein_url`, `shein_crawled_at`.
   - **KBT `7d/30d/90d` Snapshots + `trend_status` (`19` cols):** `orders_{7,30,90}d`, `orders_prev_{7,30,90}d`, `delta_{7,30,90}d`, `growth_{7,30,90}d_pct`, `refund_{7,30,90}d`, `refund_rate_{7,30,90}d` (`29,053` / `26,134` / `26,134` nulls khi `orders_Xd == 0`), `trend_status` (`DORMANT` `26,134`, `ACTIVE_LOW` `3,282`, `NEW_WAVE` `652`, `STEADY` `499`, `RISING_HOT` `386`, `COOLING` `181`).
   - **DB Order Timing & Detail (`18` cols — `542` nulls, `30,592` matched; `top_shop_db` `551` nulls):** `so_don_db`, `don_dau_gmt7`, `don_cuoi_gmt7`, `first_order_month`, `last_order_month`, `active_span_days`, `days_since_last_order`, `active_order_days`, `orders_first_7d`, `orders_first_30d`, `db_n_shops`, `peak_day`, `peak_day_orders`, `peak_month`, `peak_month_orders`, `peak_month_share_pct`, `top_shop_db`, `monthly_orders_json`.
   - **Unified Price (`1` col, `0` nulls):** `ref_price_usd = coalesce(shein_price, fulfill_price)`.
2. **Hợp nhất `data_crawl.csv` (`45` cols) & Xử lý sai khác tập hợp (`542 / 435`):**
   - Sửa `load_shein_enrichment_map()` trong `C:\dataproduct\Agent\build_master_31k_dataset.py` để đọc thêm `C:\SHEIN_Camoucat_Lite\data_crawl.csv` (`31,027` rows × `45` cols), phân giải xung đột theo `shein_crawled_at` mới nhất giữa các nguồn (`crawlora_kbt_catalog.json`, `data_infer.csv`, `crawl_by_ids_*`, `data_crawl.csv`).
   - **Sai khác tập hợp đã xác minh:** Giữa `31,134` SKUs trong `sku_performance_all.json`/`kbt_master_31k.parquet` và `31,027` SKUs trong `data_crawl.csv`/`thoi_gian_ra_don.csv`, có `30,592` ID khớp nhau (`7,195 / 7,196` ở nhóm `orders >= 3`), **`542` ID chỉ có ở Master** (chính xác là `542` dòng null `don_dau_gmt7`, chỉ `1` SKU có `orders >= 3`), và **`435` ID chỉ có ở `data_crawl.csv`/`thoi_gian_ra_don.csv`** (trong đó **`53` SKUs có `orders >= 4`, lên tới `max orders = 12`** trong `thoi_gian_ra_don.csv`).
   - **Phân luồng dữ liệu Train:** Engine A dùng toàn bộ canonical designs (`norm_name` deduped); Engine B **loại cứng** `542` dòng null `don_dau_gmt7` và `5,409` dòng right-censored (`don_dau_gmt7 > 2026-11-29 23:59:59`), train trên **`25,183` SKUs** có đủ cửa sổ 30d (`25,183 + 5,409 + 542 = 31,134`; bắt buộc dùng mốc `23:59:59` để không làm rớt `160` SKU ngày `2026-11-29`).
3. **Quy tắc Missingness-Safe & Chống Leakage Crawl:**
   - Giữ `has_shein_enrich ∈ {0, 1}`. Mọi trường SHEIN định lượng/phân loại khi thiếu phải là `np.nan` (tuyệt đối không điền `0`).
   - **Cấm dùng `shein_rating` & `shein_review_count` trong tập train lịch sử `X`** (do cào tại `2026-12-26..29`, sau thời điểm bán T4–T11/2026). Chỉ dùng 2 trường này ở Layer 5 (Agent 2 Risk Skeptic khi live serve).
4. **Entity Grouping (`norm_name`) & Construction của Launch-Anchored Panel:**
   - Nhóm mọi SKU chung `norm_name` vào cùng 1 thực thể (`28,483` cụm từ `31,134` SKUs; `1,031` cụm trải nhiều tháng). Mọi chia tách Train/Val/Test bắt buộc là **Entity-Grouped Split** (`0%` trùng `norm_name` giữa các tập).
   - Engine B xây **Launch-Anchored + Monthly Active Panel** $(x_i, t_m)$: mỗi thiết kế neo tại `don_dau_gmt7` sớm nhất cho `orders_first_30d`, đồng thời tạo lát cắt hàng tháng $m \in [\text{2026-05} \dots \text{2026-11}]$ cho các thiết kế còn vòng đời hoạt động với trọng số mẫu $w_m = \min(1.0,\; \text{ActiveShops}(m)/500.0)$. Chỉ mục KNN lịch sử tại thời điểm `t_k` chỉ chứa mẫu có `don_dau_gmt7 <= t_k - 30d`.

---

#### Layer 2: Feature & Multimodal Embedding Layer (`Marqo-FashionSigLIP 768-d`)
*(Nâng cấp trực tiếp `C:\dataproduct\KBTBridgeTrain\extract_fashionsiglip_embeddings.py` và đồng bộ `visual_feature_extractor.py` + `refresh_trend_and_embeddings.py` từ `ViT-B-32` sang `hf-hub:Marqo/marqo-fashionSigLIP 768-d`.)*

1. **Làm sạch & Mã hóa Văn bản (`e_txt ∈ R^768`):**
   - `title_clean = coalesce(shein_title, title)`.
   - Làm sạch `shein_description` bằng regex deterministic trước khi nhúng *(kiểm chứng trên `21,249` dòng `data_crawl.csv`: tránh sót `"✓. "` và tránh lặp `shein_title` gây tràn `27.8%` prompt > 64 tokens)*:
     - Cắt trọn dòng checkmark prefix: `r"^Free Returns[^.\n]*Free Shipping[^.\n]*\.\s*"`
     - Cắt suffix: `r"\s*-\s*[^-]+ at SHEIN\.?$"`
     - Khử trùng tiêu đề: loại bỏ tiền tố khớp chính xác/prefix với `title_clean` khỏi `clean_desc` để thu được phần thuộc tính bổ sung `clean_desc_extra`, cùng `leaf_cat` (2 cấp cuối của `shein_category`).
   - Đóng gói prompt chuẩn hóa vừa khít giới hạn **`64` tokens** của `Marqo-FashionSigLIP` (`97.8%` prompt lọt gọn trong `64` token, chỉ `2.2%` overflow):
     `text_input = f"{leaf_cat}: {title_clean}"` *(chỉ nối thêm `f". {clean_desc_extra}"` khi `clean_desc_extra` khác rỗng sau bước khử trùng tiêu đề)*.
   - Encode & chuẩn hóa L2: $\mathbf{e}_{\text{txt}}(x) = \text{L2Norm}\big(\text{model.encode\_text}(\text{tok}(\texttt{text\_input}))\big) \in \mathbb{R}^{768}$.
   - Song song giữ nguyên bộ feature chữ viết v3.2/v4.0: Dual TF-IDF (`word 1-2` + `char_wb 3-5`) trên `enrich_semantic_text(title_clean)`, `50` cờ `MULTI`, và `APPAREL_FIRST_CATEGORY` (ưu tiên ánh xạ từ `shein_category` nếu có).
2. **Tải, Lọc trùng & Mã hóa Ảnh (`e_img ∈ R^768` + PIL Features):**
   - Tải ảnh từ `shein_main_image` (nếu lỗi, lấy URL hợp lệ đầu tiên từ `shein_images` phân tách bằng `|`) về `C:\dataproduct\data\product_images\<goods_id>.jpg` (RGB JPEG, quality 90), lưu `sha256` và `dhash_64` qua `camoucat_ingestor.py` & `visual_feature_extractor.py`.
   - **Pooling đa góc nhìn (Top-K Gallery):** Nếu `shein_images` có $\ge 2$ ảnh hợp lệ khác nhau, gán trọng số **`0.75`** cho ảnh chính (`shein_main_image`) và chia đều **`0.25`** cho tối đa 2 ảnh chi tiết tiếp theo đã tải thành công, sau đó chuẩn hóa L2. Mặc định 1 ảnh dùng trọng số `1.0`.
   - Encode qua visual backbone `Marqo-FashionSigLIP`: $\mathbf{e}_{\text{img}}(x) = \text{L2Norm}(\text{model.encode\_image}(\text{preprocess}(\text{img}))) \in \mathbb{R}^{768}$.
   - Trích xuất 4 feature PIL nhẹ (`vis_resolution_mp`, `vis_aspect_ratio`, `vis_brightness_mean`, `vis_bg_clutter_score`) + `has_image ∈ {0, 1}` + 6 zero-shot contrastive probes trong `ZERO_SHOT_PROBE_PAIRS` (chuyển sang text embedding `Marqo-FashionSigLIP 768-d`).
3. **Hợp nhất Đa phương thức & Cơ chế Fallback khi thiếu Media:**
   - **Trường hợp đầy đủ ảnh (`has_image == 1`):**
     $$\mathbf{e}_{\text{mm}}(x) = \text{L2Norm}\big(0.65\,\mathbf{e}_{\text{img}}(x) + 0.35\,\mathbf{e}_{\text{txt}}(x)\big) \in \mathbb{R}^{768}$$
     Đồng thời ghi nhận độ nhất quán ảnh–chữ `cos_img_txt = dot(e_img, e_txt)` và cờ `modality_flag = 1`.
   - **Trường hợp thiếu ảnh hoặc tải/decode thất bại (`has_image == 0`):**
     $$\mathbf{e}_{\text{mm}}(x) = \mathbf{e}_{\text{txt}}(x), \quad \texttt{has\_image} = 0, \quad \texttt{modality\_flag} = 0, \quad \texttt{vis\_*} = \texttt{np.nan}$$
   - **Modality Alignment Guard:** Vì $\mathbf{e}_{\text{img}}$ và $\mathbf{e}_{\text{txt}}$ vẫn có độ lệch tâm (modality gap) nhỏ trong không gian SigLIP:
     1) Đưa `modality_flag` vào feature bảng của CatBoost để mô hình tự tách phân bố.
     2) Duy trì song song nhánh **Text-Only KNN (`e_txt`)** và khóa `z_align` ở Layer 4 chạy thuần trên $\mathbf{e}_{\text{txt}}$ để các SKU thiếu ảnh không bị phạt oan do lệch modality.
4. **Đặc trưng Thời gian Bất biến Năm (`Year-Invariant`) & Tín hiệu Ngoại sinh:**
   - Dịch cửa sổ bán thực tế theo chuẩn thống nhất **`LEAD_TIME_DAYS = 18`**:
     $$W(t) = [t + 18\text{d},\; t + 48\text{d}], \qquad t_{\text{target}} = t + 18\text{d}$$
   - Tuyệt đối **không** dùng `year` hay `unix_timestamp`. Quy đổi góc ngày trong năm $\theta(t_{\text{target}}) = \frac{2\pi \cdot \text{doy}(t_{\text{target}})}{365.25}$:
     $$\phi_{\text{circ}}(W) = \big[\sin(k\theta),\; \cos(k\theta)\big]_{k=1}^{3} \in \mathbb{R}^6$$
   - Khoảng cách vòng tròn có dấu tại tâm `t_target` và khoảng cách đến ngày lễ từ ngày infer `t`:
     $$\Delta_{\text{circ}}(t_{\text{target}}, h) = \big((\text{doy}(t_{\text{target}}) - \text{doy}(h) + 182.625) \bmod 365.25\big) - 182.625, \qquad \texttt{days\_to\_event}(t, h) = \big(\text{doy}(h) - \text{doy}(t)\big) \bmod 365.25 \in [0, 365.25)$$
   - Asymmetric Pre-Holiday Kernel trên 10 dịp lễ Mỹ $H = \{\text{New Year, Valentine 14/2, St. Patrick 17/3, Easter/Spring Break, Prom/Grad, Memorial/Summer, 4th July, Back-to-School, Halloween 31/10, BFCM/Christmas/NYE}\}$ *(vì `Δ_circ(t_target, h)` đã dịch sẵn `+18d = LEAD_TIME_DAYS`, tuyệt đối KHÔNG cộng thêm `+ L` lần thứ hai)*:
     $$\texttt{is\_pre\_holiday\_window}(t, h) = \mathbb{I}\big[14 \le \texttt{days\_to\_event}(t, h) \le 75\big]$$
     $$g_h(W) = \exp\!\left(-\frac{\Delta_{\text{circ}}(t_{\text{target}}, h)^2}{2\sigma_h^2}\right) \cdot \texttt{is\_pre\_holiday\_window}(t, h) \qquad (L = 18\text{d},\; \texttt{HARD\_CUTOFF\_DAYS} = 14)$$
     *(Ví dụ: xét Valentine 14/02 tại ngày infer `t = 2027-01-14`, `days_to_event = 31 >= 14` → nằm gọn trong cửa sổ pre-holiday kích hoạt, và đạt đỉnh khi `t_target == h`, tức `t == h - 18d`.)*
   - Tín hiệu Google Trends 52w US (`gt_recent_4w`, `gt_yoy_lead`, `gt_yoy_ratio`, `gt_wow_growth_pct`, `gt_multiscale_burst`, `gt_entropy`, `yoy_future_demand_ratio`, `slope_4w`, `slope_8w`, `accel_4w_vs_8w`), `G_core` conflict/peaking guards, Reddit/Web pain points và MCP `kbt-du-doan` / Fashion-Vault bonuses.

---

#### Layer 3: Layer 1 Gate (Preserved v3.2 Economic & Data-Clean Pre-Filter)
*(Lưu ý: `train_kbt_bridge_v4.py` bản benchmark chưa gắn `veto_rule_defs`; trong pipeline hợp nhất, Layer 3 kế thừa và scale đầy đủ bộ lọc v3.2 từ `recommend_engine.py`, `live_infer_engine.py` và `dossier_builder.py`.)*

1. **Statistical Veto Gate (Scaled từ `983` → `28.4k` canonical pool):**
   - Khai thác các túi rủi ro cực cao (`veto_rule_defs`) **strictly bên trong từng fold train** trên tập canonical `~22.8k–26.8k` mẫu với ngưỡng quy đổi theo quy mô mới: `n_train_fold >= 40` và `hit_rate_nw <= 3.0%` (ví dụ: set basic `$45–$60`, bodysuit tay dài gân bó tỷ lệ hoàn cao).
   - Các mẫu dính Veto Gate bị loại ở bước shortlist hoặc nhân hệ số phạt `× 0.18`.
2. **Brand-Stripped Fuzzy Clone Deduplication:**
   - Gọi `fuzzy_dedup_candidates(sim_threshold=0.78, price_close <= 0.22)` để gộp các listing sao chép cùng thiết kế, chỉ giữ đại diện có điểm định lượng cao nhất.
3. **3-Tier Policy Matrix (`evaluate_policy_tier`):**
   - **`HARD_BLOCK`:**
     - Nhóm phi thời trang (`Trang trí / quà` hoặc khớp `NON_APPAREL_PAT`).
     - Hết hàng nguồn (`shein_availability == "OutOfStock"` hoặc `sold_out == True`) — kiểm tra theo quy tắc Missingness-Safe (chỉ kích hoạt khi cột khác `NaN`, vì `data_infer.csv` hiện có `availability = NaN` trên toàn bộ `5,149` dòng; chỉ nguồn như `data_crawl.csv` / Crawlora mới có nhãn tồn kho).
     - Hết hạn giao hàng lễ (`EXPIRED_BEFORE_ARRIVAL`, chuẩn hóa theo `HARD_CUTOFF_DAYS = 14`): **CHỈ kích hoạt** cho sản phẩm gắn dịp lễ cụ thể khi đang sát lễ không kịp ship US (`0 <= days_to_event(t, h) < 14`) HOẶC vừa qua lễ trong cửa sổ ân hạn `0 < (doy(t) - doy(h)) mod 365.25 <= 14`. Ngoài khoảng `[h - 75d, h + 14d]`, sản phẩm mùa vụ nhận nhãn `OFF_SEASON` (giảm điểm qua `Seasonal_Lift -> 0.10` và gán `HOLD_OFF_SEASON` ở Layer 5) chứ **không bị `HARD_BLOCK` nhầm suốt 6 tháng sau lễ**.
     - `EXACT_NEGATIVE` khi người dùng truyền `cost_usd` cụ thể và lãi ròng kỳ vọng `< $3.00/đơn`.
   - **QUY TẮC BẮT BUỘC BẢO TOÀN — Gỡ bỏ Hard-Floor âm trên giá SHEIN (`dossier_builder.py` L178–180):**
     - Khi `cost_usd` là `None` (tức giá đầu vào là `ref_price_usd` từ SHEIN US), sản phẩm giá `< $12` (1 món) hoặc `< $15` (2+ món) **KHÔNG ĐƯỢC GÁN `HARD_FLOOR_NEGATIVE` / `HARD_BLOCK`**. Thay vào đó, gán `economics_status = "ECONOMICS_UNKNOWN"` (chế độ `target_cost_ceiling_estimate`, chuyển sang `MANUAL_REVIEW`) để bảo vệ các mẫu SHEIN `$5–$11` thường đạt biên lãi rất tốt khi bán gấp `3–5×` trên TikTok Shop US.
   - **`RISK_PENALTY`:** Khớp `has_structural_negative_lock` (ví dụ `Bodysuit + Ren` 0% NW lịch sử).
   - **`MANUAL_REVIEW`:** Thiếu ảnh (`has_image == 0`), `ECONOMICS_UNKNOWN`, `TREND_NON_LIVE`, `TREND_CONFLICT`, hoặc `TREND_PEAK_RISK`.

---

#### Layer 4: Layer 2 ML Core (`Engine A` × `Engine B` + `Empirical Bayes α(W)`)
Vì `83.2%` đơn hàng rơi vào T8–T12, Engine A học trên nhãn tích lũy sẽ có bias nghiêng nhẹ về Q3–Q4. Layer 4 chống double-counting bằng cách **residualize** động cơ thời gian Engine B quanh mức nền `1.0`.

1. **Engine A — Evergreen Base v4.0 (`Evergreen_Base(x) ∈ [0.02, 1.00]`):**
   - Giữ nguyên kiến trúc 3-Head CatBoost của `train_kbt_bridge_v4.py`:
     - **Head 1 (`cb_cls`):** `CatBoostClassifier` dự báo `P_win_raw = P(y_net_winner = 1)` (với `effective_refund_rate_pct < 28.0` / `ret_eb < 0.28`).
     - **Head 2 (`cb_prof`):** `CatBoostRegressor` dự báo `E_profit_raw` trên mục tiêu đã chặn âm **`np.log1p(np.maximum(0.0, net_profit_total_usd))`**.
     - **Head 3 (`cb_ret`):** `CatBoostRegressor` dự báo `P_ret` (tỷ lệ hoàn dự báo).
   - Đặc trưng cho 3-Head CatBoost (fit strict OOF trên Train): `TruncatedSVD(32)` trên `e_mm`, Dual TF-IDF OOF Ridge, Embedding OOF Ridge, All-Season Dense Cosine KNN-30 (`κ = 0`, trọng số giá `0.80 + 0.20*exp(-0.35*|Δlp|)`), NW-vs-Trap Centroid Margin (`emb_cent_margin`), 50 cờ `MULTI`, giá & `modality_flag`.
   - Calibration bất biến: 5-fold Train-OOF `IsotonicRegression(y_min=0.02, y_max=0.92, out_of_bounds="clip")` xuất `P_win_cal(x)` cho Dossier.
   - **Công thức điểm nền Evergreen:**
     $$\text{Evergreen\_Raw}(x) = \Big(0.55\,\text{norm}_{01}\big(P_{\text{win\_raw}}(x)\big) + 0.45\,\text{norm}_{01}\big(E_{\text{profit\_raw}}(x)\big)\Big) \cdot \text{clip}\!\big(1.0 - 0.65\,\text{clip}(P_{\text{ret}}(x), 0.02, 0.70),\; 0.35,\; 1.0\big)$$
     $$\text{Evergreen\_Base}(x) = \text{clip}\!\big(\text{norm}_{01}(\text{Evergreen\_Raw}(x)),\; 0.02,\; 1.00\big)$$
     *(Trong đó `norm_01` chuẩn hóa theo phân vị `[q02, q98]` của tập Train. Khi chạy 3-Fold Backtest, log đối chứng thêm biến thể có trọng số nghịch đảo mật độ tháng ra đơn của Engine A để xác nhận không đánh mất mốc `ROC-AUC = 0.6700`.)*

2. **Engine B — Temporal Year-Invariant v5.0 (`Seasonal_Lift(x, W) ∈ [0.10, 2.50]`):**
   - **Nhãn chuẩn hóa quy mô sàn (`RankPct_m` có xử lý `0`-đơn):**
     Trong mỗi tháng $m \in [\text{2026-05} \dots \text{2026-11}]$, tập đánh giá $U_m$ bao gồm **cả** các SKU có `orders_m >= 1` **lẫn** các SKU đã launch trước đó (đủ điều kiện uncensored) có `orders_m == 0`. Toàn bộ mẫu `orders_m == 0` nhận mid-rank $0.5 \cdot (N_{\text{zero}, m} / |U_m|)$, còn mẫu bán được nhận phân vị tăng dần trên $[N_{\text{zero},m}/|U_m|,\; 1.0]$. Nhờ vậy `RankPct_m` đo chính xác xác suất vượt mặt thị trường cùng tháng.
   - **Bounded Circular von Mises KNN (`|Δ_circ| <= 65d`, `κ = 6`) & Bayesian-Shrunk `r_knn`:**
     Với hạt nhân von Mises $K_{\text{vM}}(\theta_q, \theta_r; \kappa) = \exp\!\big(\kappa\,[\cos(\theta_q - \theta_r) - 1]\big)$ tại $\kappa = 6$:
     $$S_{\text{temp}}\big((x_q, W), (x_r, t_r)\big) = \max\big(0, \cos(\mathbf{e}_q, \mathbf{e}_r)\big)^2 \cdot \exp\!\left(-\frac{|\ln p_q - \ln p_r|}{0.35}\right) \cdot K_{\text{vM}}(\theta_q, \theta_r; 6) \cdot \mathbb{I}\big[|\Delta_{\text{circ}}(t_q, t_r)| \le 65\big]$$
     $$r_{\text{knn}}(x_q, W) = \frac{\sum_{r \in \text{Top30}} S_{\text{temp}}(q, r)\, R_r + \lambda_{\text{knn}} \cdot 0.50}{\sum_{r \in \text{Top30}} S_{\text{temp}}(q, r) + \lambda_{\text{knn}}}, \qquad \lambda_{\text{knn}} = 1.0$$
     *(Đảm bảo an toàn chia `0`: khi $\sum S_{\text{temp}} = 0$, $r_{\text{knn}} = 0.50$. Kiểm chứng thực nghiệm trên `kbt_master_31k.parquet` qua Fold 1/2/3 (`train <= Aug 1 / Aug 31 / Oct 1`): băng thông hẹp `45d` để `45–55%` Cohort A bị `0` hàng xóm, trong khi `65d, κ=6` đạt **`100%` độ phủ** với `min_in = 779 / 495 / 920` hàng xóm và `min_tot_neff = 33.85 / 20.65 / 40.34`).*
     Độ hỗ trợ tổng hợp theo thời gian được định nghĩa là $N_{\text{eff\_total}} = \sum_{r:\,|\Delta_{\text{circ}}(t_q, t_r)| \le 65} K_{\text{vM}}(\theta_q, \theta_r; 6)$.
     **Dual OOD Gate:** Hệ thống bật `is_temporal_ood = 1` (ép $\alpha(W) = 0$) nếu thỏa **1 trong 2 điều kiện**:
     (a) $N_{\text{eff\_total}} < 5.0$, **HOẶC**
     (b) **Missing/Sparse Calendar-Month Guard** khi vận hành thực tế (`m_target ∈ {1, 2, 3, 4}` và tổng đơn lịch sử cùng tháng năm trước `< 500`, tức T1=0, T2=0, T3=5, T4=178 — chặn hoàn toàn việc đuôi T12 Noel tràn sang T1 và chặn đuôi T3 ngày `2026-03-25` với `N_eff = 5.51` tắt nhầm OOD vào ngày `Feb 20`). Khi Q1–Q2/2027 tích lũy đủ `>= 500` đơn/tháng, bộ chặn này tự động tắt.
   - **OOF Ridge Kronecker Interaction:** Huấn luyện Ridge (L2 mạnh, 5-fold OOF theo thực thể `norm_name`) trên tích Kronecker $\text{SVD}_{32}(\mathbf{e}_{\text{mm}}) \otimes \phi_{\text{circ}}(W)$ ($32 \times 6 = 192$ tham số) dự báo $R_{i,m} \to r_{\text{ridge}}(x, W) = \text{clip}(\texttt{oof\_seasonal\_score}, 0.0, 1.0)$.
   - **Time-Residualized Internal Score (`S_KBT(x, W) ∈ [0, 1]`):**
     $$S_{\text{KBT}}(x, W) = \text{clip}\!\Big(0.50 + \big(0.65\,r_{\text{knn}}(x, W) + 0.35\,r_{\text{ridge}}(x, W)\big) - r_{\text{knn\_all}}(x),\; 0.0,\; 1.0\Big)$$
     *(Trừ `r_knn_all(x)` từ KNN toàn mùa `κ = 0` trên tập lịch sử `<= train_end` giúp triệt tiêu bias Q3–Q4 của sản phẩm nền.)*
   - **Cross-Modal-Safe External Prior (`S_Prior(x, W) ∈ [0, 1]`):**
     - **Zero-Shot Calendar Alignment đồng nhất Modality:**
       $$z_{\text{align\_txt}}(x, W) = \sum_{h \in H} g_h(W) \cdot \cos\!\big(\mathbf{e}_{\text{txt}}(x),\; \mathbf{e}_h^{\text{text}}\big)$$
       *(Chỉ dùng $\mathbf{e}_{\text{txt}}$ so với prompt $\mathbf{e}_h^{\text{text}}$, tuyệt đối không trộn $\mathbf{e}_{\text{mm}}$ vào phép tính này).* Chuẩn hóa Z-score trên Train và qua sigmoid: $p_z = \sigma(z_{\text{align\_txt\_z}})$.
     - **Google Trends 52w (`s_gt ∈ [0, 1]`):** Khi khớp cụm từ khóa `G_core` (`tau_match = 0.16`) AND `gt_origin == "live"` AND không bị `CONFLICT`/`PEAKING`:
       $$s_{\text{gt}} = \text{clip}\!\big(0.45\,\sigma((\text{gt\_yoy\_lead}-45)/20) + 0.35\,\sigma((\text{gt\_multiscale\_burst}-1.0)/0.25) + 0.20\,\sigma((\text{yoy\_future\_demand\_ratio}-1.0)/0.25),\; 0.0,\; 1.0\big)$$
       Ngược lại, gán `s_gt = 0.15` nếu `OFF_SEASON` và `0.50` ở trạng thái trung tính.
     - **Hợp nhất External Prior (đã loại bỏ MCP `kbt-du-doan` để tránh phụ thuộc vào mô hình nội bộ đơn giản hơn):**
       $$S_{\text{Prior}}(x, W) = \text{clip}\!\big(0.50\,p_z + 0.50\,s_{\text{gt}},\; 0.0,\; 1.0\big)$$
   - **Empirical Bayes Hybrid Blend, Hard Cutoff & Điểm tổng hợp cuối:**
     $$\alpha(W) = (1 - \texttt{is\_temporal\_ood}) \cdot \frac{N_{\text{orders}}(W)}{N_{\text{orders}}(W) + \tau} \qquad (\tau = 4{,}000\text{ toàn sàn},\; \tau_c = 150\text{ theo danh mục})$$
     *(Trong Backtest mở rộng 2026 trên các tháng liền kề dày đặc `m_target ∈ {9, 10, 11}`, dùng `N_orders_local(W)` trong cửa sổ `[t_target - 65d, t_target]` trên `train <= train_end` → `α(W) ≈ 0.71–0.88` và `N_eff_total >= 20.65`, bảo đảm Engine B được kiểm thử thực chất trên cả 3 Fold. Trong vận hành live khi các tháng Q1–Q2 tích lũy đủ `>= 500` đơn/tháng, `N_orders(W) = N_orders(m_target)` tự động kích hoạt).*
     $$S_{\text{season}}(x, W) = \alpha(W) \cdot S_{\text{KBT}}(x, W) + \big(1 - \alpha(W)\big) \cdot S_{\text{Prior}}(x, W) \in [0, 1]$$
     $$\text{Seasonal\_Lift}(x, W) = \text{clip}\!\Big(\exp\!\big(1.8 \cdot (S_{\text{season}}(x, W) - 0.50)\big),\; 0.10,\; 2.50\Big) \cdot h_{\text{cut}}(x, W)$$
     trong đó $h_{\text{cut}}(x, W) = 0.0$ khi sản phẩm gắn dịp lễ cụ thể $h$ rơi vào cửa sổ trễ tàu `EXPIRED_BEFORE_ARRIVAL` (`0 <= days_to_event(t, h) < 14` hoặc `0 < (doy(t) - doy(h)) mod 365.25 <= 14`), ngược lại bằng $1.0$ *(nhờ đặt `* h_cut` ngoài `clip(..., 0.10, 2.50)`, `h_cut = 0.0` trả đúng `0.0` thay vì bị kẹp lên `0.10`; ngoài `[h - 75d, h + 14d]`, sản phẩm lễ bị hạ xuống mức `OFF_SEASON` ≈ `0.10`)*.
     $$\text{Final\_Score}(x, t) = \text{Evergreen\_Base}(x) \times \text{Seasonal\_Lift}\big(x, W(t)\big)$$

---

#### Layer 5: Layer 3 Portfolio & Multi-Agent Debate Rerank (Top 50)
Hợp nhất nguyên vẹn cơ chế v3.2 (`Agent/merge_multiagent_top50.py` + `Agent/dossier_builder.py` + `Agent/multimodal_judge.py`) với Portfolio Mix v5.0:

1. **Candidate Pool Routing (`M = 100–220`):**
   - Chọn Top `100` (hoặc `220` trước khi gộp clone/policy) ứng viên đã qua Layer 3, sắp xếp theo `Final_Score(x, t)` qua 2 luồng của `dossier_builder.py`: **`K_core`** (nền Evergreen + Seasonal an toàn) và **`K_discovery`** (giải cứu mẫu `EMERGING` / `RISING_SEASONAL` có tín hiệu live GT/Fashion-Vault, `predicted_return_risk <= 28.5%`, `allow_discovery_bucket == True`).
   - Dựng 360° Dossier đầy đủ cho từng ứng viên (`Evergreen_Base`, `P_win_cal`, `Seasonal_Lift`, `Final_Score`, `is_temporal_ood`, Return Post-Mortem RAG, 5-point Price Sweep, Unit Economics, TrendPulse + pain points, và ảnh sản phẩm thực tế).
2. **3-Agent Closing Debate & Thang điểm `consensus_score`:**
   - Chuẩn hóa `Final_Score(x, t)` trên toàn bộ shortlist `[rk_min, rk_max]` về thang v3.2 (`merge_multiagent_top50.py`):
     $$\texttt{quant\_norm} = 55.0 + 40.0 \cdot \frac{\text{Final\_Score} - \text{rk}_{\min}}{\max(10^{-9},\; \text{rk}_{\max} - \text{rk}_{\min})} \in [55, 95]$$
   - **Công thức đồng thuận (bảo toàn 100% trọng số v3.2):**
     $$\texttt{consensus\_score} = 0.40 \cdot \texttt{quant\_norm} + 0.30 \cdot \texttt{a1\_viral\_score} + 0.15 \cdot \texttt{safety\_s} + 0.15 \cdot \texttt{port\_s}$$
     với `safety_s = clip(75.0 + 2.5 * a2_risk_delta, 12.5, 100.0)` và `port_s = clip(65.0 + 2.33 * a3_portfolio_delta, 40.0, 100.0)`.
   - **Ràng buộc an toàn:** Nếu `a2_veto == True` (ví dụ `shein_rating` thấp bất thường ở live serve hoặc rủi ro hoàn ẩn) → **loại thẳng khỏi Top 50**. Mọi `agent_delta` của VLM/LLM bị kẹp biên độ (`[-18, +10]`, hoặc `±1.0` nếu `has_image == False`) và không bao giờ mở khóa được `HARD_BLOCK`.
   - **Ngưỡng quyết định (bảo toàn `merge_multiagent_top50.py`):**
     - `APPROVE_SCALE`: `consensus_score >= 83.0` AND `a2_risk_delta >= 0`
     - `APPROVE_TEST`: `consensus_score >= 75.0` AND `a2_risk_delta >= -6`
     - `TEST_WITH_SIZE_GUARD`: các mẫu còn lại đạt ngưỡng Top 50.
3. **Phân bổ Portfolio Mix Top 50, Diversity Caps & Q1 OOD Rollover:**
   - Sắp xếp ứng viên hợp lệ giảm dần theo `consensus_score` và gán vào **1 trong 3 bucket** theo thứ tự ưu tiên loại trừ lẫn nhau:
     1. **`Breakout Micro-Trend` (mục tiêu `5–8` SKUs = `10–15%`):** `trend_state == "EMERGING"` AND `(trend_discovery_bonus > 0 or fv_discovery_bonus > 0)` AND `predicted_return_risk <= 28.5%`.
     2. **`Rising Seasonal / Holiday Spike` (mục tiêu `18–20` SKUs = `35–40%`, trần cứng `<= 10` SKUs = `<= 20%` cho mỗi dịp lễ đơn lẻ):** `is_seasonal_item == True` AND `is_pre_holiday_window(t, h)` (`14 <= days_to_event(t, h) <= 75`, ưu tiên vùng vàng `[16d, 42d]`) AND `Seasonal_Lift >= 1.15`. Các mẫu gắn lễ ngoài `[h - 75d, h + 14d]` bị giữ lại dưới dạng `HOLD_OFF_SEASON` (`Seasonal_Lift ~ 0.10`).
     3. **`Evergreen Core` (mục tiêu `22–25` SKUs = `45–50%`):** các ứng viên đạt chuẩn còn lại (thường có `Seasonal_Lift ∈ [0.90, 1.15]`).
   - **Diversity Caps:** Giữ nguyên giới hạn cụm thiết kế đã xác minh từ `merge_multiagent_top50.py` (`cap = 7` cho `basic_underwire_wireless`, `cap = 11` cho các `style_cluster` khác).
   - **Q1 OOD Automatic Rollover & Overflow Fallback:** Khi `is_temporal_ood == 1` (hoặc số ứng viên `Rising Seasonal` đạt chuẩn `< 18` SKUs), số slot `Rising Seasonal` còn trống tự động chuyển giao **`75%` sang `Evergreen Core` và `25%` sang `Breakout Micro-Trend`** cho đến khi đủ `50` SKUs. Chỉ khi tổng số ứng viên hợp lệ trên tất cả bucket sau rollover vẫn `< 50` thì mới lấy bổ sung từ hàng đợi `overflow` (các mẫu từng bị giữ lại bởi `style_cluster` cap, giữ nguyên logic `overflow.pop(0)` của `merge_multiagent_top50.py`).

---

#### Layer 6: Temporal Backtest & Monitoring Protocol
**Cấm tuyệt đối** Random Split hoặc Stratified K-Fold thông thường khi kiểm chứng mô hình thời gian.

1. **3-Fold Expanding-Window Backtest với Embargo 30 ngày chuẩn xác:**
   - Quy tắc chống leak nhãn 30d: `train_end = val_start - 31 ngày`, `embargo = [val_start - 30 ngày, val_start - 1 ngày]`.
   - **Refit-Inside-Fold Rule:** Toàn bộ `TruncatedSVD(32)`, TF-IDF, OOF Ridge, Kronecker Ridge, Target Encoders, Circular KNN index và Isotonic Calibrator **BẮT BUỘC** fit lại từ đầu chỉ trên tập `don_dau_gmt7 <= train_end` (nhóm theo `norm_name`).

| Fold | Tập Train (cắt cứng `don_dau_gmt7 <= train_end`) | Cửa sổ Embargo (`30` ngày) | Tập Validation (`[val_start, val_end]`) | Mục tiêu kiểm chứng |
|---|---|---|---|---|
| **Fold 1** | `2026-03-25` → `2026-08-01` | `2026-08-02` → `2026-08-31` | **`2026-09-01` → `2026-09-30`** | Chuyển pha Hè → Thu |
| **Fold 2** | `2026-03-25` → `2026-08-31` | `2026-09-01` → `2026-09-30` | **`2026-10-01` → `2026-10-31`** | Bắt sóng đột biến Halloween (`4,357` đơn) |
| **Fold 3** | `2026-03-25` → `2026-10-01` | `2026-10-02` → `2026-10-31` | **`2026-11-01` → `2026-11-30`** | Hạ nhiệt Halloween → chuyển BFCM / Đông |

   *(Tháng `2026-12` chỉ dùng làm kiểm tra phụ horizon ngắn `7d/14d` do bị right-censoring với nhãn `30d`.)*

2. **Hai tập đánh giá nhân quả (Causal Cohorts) & Định nghĩa Proxy Kinh tế:**
   - **Cohort A (Cold-Start Launch Cohort — chính):** Các thiết kế `norm_name` có ngày ra đơn đầu tiên rơi vào tháng kiểm chứng (`don_dau_gmt7 ∈ [val_start, val_end]`). Vì Cohort A đánh giá doanh số trong 30 ngày đầu `[don_dau_gmt7, don_dau_gmt7 + 30d]`, thời điểm chọn hàng/chấm điểm nhân quả là **`as_of = don_dau_gmt7 - 18d`**, sao cho **`t_target = as_of + 18d = don_dau_gmt7`** (khớp chính xác cửa sổ 30d `orders_first_30d_val` trích từ `chi_tiet_don.csv`, không bị lệch pha `+18d`). Quy mô xác minh theo từng fold: **`3,633 / 5,477 / 4,770` canonical clusters** (đã loại các bản sao `norm_name` đa tháng `94 / 121 / 77` trùng với Train để giữ `0%` entity overlap).
   - **Cohort B (Active-Month Ranking — bổ trợ):** Toàn bộ các thiết kế đang hoạt động (bao gồm cả `0`-đơn active) + cold-start trong `[val_start, val_end]`, chấm tại đầu tháng trên `orders_in_month_m` và `RankPct_m`. Quy mô xác minh: **`12,990 / 18,467 / 23,237` canonical clusters** (trong đó các mẫu mới ra trong cửa sổ embargo `[train_end + 1, val_start - 1]` được phép nằm trong mẫu số đánh giá thị trường của Cohort B với nhãn `orders_in_month_m`, trong khi tập Train vẫn khóa cứng `<= train_end`).
   - **Công thức Proxy Kinh tế & Giới hạn minh bạch:** Do `chi_tiet_don.csv` không chứa timestamp hoàn hàng và biên lãi từng đơn, backtest đánh giá bằng bộ proxy vòng đời cấp SKU từ `sku_performance_all.json`:
     - `ProxyNetOrders = Orders_W * (1 - effective_refund_rate_pct / 100.0)`
     - `ProxyNetProfit = max(0.0, ProxyNetOrders * max(0.0, margin_usd))`
     - `ProxyNW = int(Orders_W >= 3 and ProxyNetOrders >= 2 and effective_refund_rate_pct < 28.0)`
     *(Ghi rõ trong mọi báo cáo nghiệm thu rằng `effective_refund_rate_pct` — vốn có Bayesian smoothing nên đôi khi lệch biên phân loại so với `refund_count / orders`, ví dụ `goods_id=572178401` — và `margin_usd` — với `1,326` SKUs có khác biệt `>$5` so với `net_profit_total_usd` đã clamp — là proxy kinh tế vòng đời toàn cục ở cấp SKU cho tới khi hệ thống có log hoàn hàng/margin theo từng đơn).*

3. **Ngưỡng nghiệm thu Go-Live (Hiệu chuẩn theo `REPORT_V4_31K.md` & `time_method.md`):**

| Chỉ số đánh giá | Ngưỡng Go-Live bắt buộc | Mốc tham chiếu (`holdout_1500_evaluation.json` / v3.2) |
|---|---|---|
| **Evergreen Baseline Integrity (`ROC-AUC`)** | `>= 0.6700` | `0.6700` (`v4 Full` 1,500 Holdout) |
| **Spearman trên Lãi ròng thực tế** | `>= +0.2303` *(vượt v4.0 trên từng fold)* | `+0.2303` (`v4 Full` 1,500 Holdout) |
| **Within-Month `ΔNDCG@50`** | **`> +0.02`** trên **cả 3 Fold** so với v4.0 phi thời gian | v4.0 baseline trong từng tháng |
| **`Profit Lift@Top50`** | `>= 2.26×` *(không giảm lãi Evergreen Core)* | `2.26×` (`$5,593.54`, `v4 Full` Top 50) |
| **`NW Lift@Top50`** | `>= 2.44×` | `2.44×` (`24/50` NW, `v4 Full` Top 50) |
| **Off-Season Leakage Rate@Top50** | **`< 4.0%`** ($\le 1$ mẫu trái mùa/hết hạn lễ trong Top 50) | `< 4.0%` (`time_method.md` / `walkforward_replay.py`) |
| **Walk-Forward Stability (`\|TS\|`)** | **`< 3.75`** (`walkforward_replay.py`) | Tracking Signal GTM-Transformer check |

4. **Vòng lặp giám sát & tự cập nhật hàng tuần (Self-Closing Loop):**
   - Mỗi tuần chạy theo lịch:
     1. `Agent/refresh_trend_and_embeddings.py` (cập nhật Google Trends 52w, Reddit/Web pain points, MCP `kbt-du-doan`, tái mã hóa từ khóa bằng `Marqo-FashionSigLIP 768-d`).
     2. Đồng bộ `chi_tiet_don.csv`, `sku_performance_all.json`, và `data_crawl.csv` → chạy `Agent/build_master_31k_dataset.py` rebuild `kbt_master_31k.parquet`.
     3. Ghi log phân bố `Evergreen / Seasonal / Breakout`, `Off-Season Leakage Rate`, `|TS|`, và giá trị $\alpha(W)$ theo từng tháng. Khi dữ liệu thật Q1–Q2/2027 tích lũy dần, Empirical Bayes $\alpha(W)$ tự động nâng trọng số nội bộ mà không cần sửa kiến trúc, khép kín hoàn toàn chu kỳ 365 ngày vào Q1/2028.

---

## 4. Implementation-Ready 3-Phase Execution Roadmap

### Pha 1 — Chuẩn bị & Vận hành Q1/2027 (Ngay lập tức, 1–2 ngày)
- Chốt cấu hình hằng số dùng chung `LEAD_TIME_DAYS = 18` và `HARD_CUTOFF_DAYS = 14` trên `Agent/time_features.py`, `Agent/dossier_builder.py`, và `Agent/trend_updater.py`.
- Bảo toàn Engine A v4.0 (`v4_bridge_bundle.pkl`, `ROC-AUC = 0.6700`, `Top 50 Lift = 2.26×`) kết hợp **Layer 3 Policy Matrix** (`ECONOMICS_UNKNOWN` cho hàng SHEIN giá rẻ, không hard-floor âm) và **Engine B Prior-Mode ($\alpha(W) = 0$)** gồm: `z_align_txt` (chỉ chạy trên `e_txt` của `Marqo-FashionSigLIP`) + Google Trends 52w `gt_yoy_lead` + Hard Cutoff `T_event - 14d` + Portfolio Mix với Q1 OOD `75%/25%` rollover cho sóng **Valentine 14/02 & Xuân 2027**.

### Pha 2 — Post-Crawl Launch Checklist & Train Temporal v5.0 (Ngay khi `data_crawl.csv` chạy xong)
Thực hiện tuần tự đúng 6 bước sau khi crawler `C:\SHEIN_Camoucat_Lite\data_crawl.csv` đạt `100%` (hoặc mốc đóng băng dữ liệu đã chốt):
1. **Cập nhật & Rebuild Master Dataset:** Bổ sung `C:\SHEIN_Camoucat_Lite\data_crawl.csv` vào `load_shein_enrichment_map()` trong `C:\dataproduct\Agent\build_master_31k_dataset.py` (resolve theo `shein_crawled_at` mới nhất), chạy build lại `C:\dataproduct\data\master\kbt_master_31k.parquet` và kiểm tra báo cáo `kbt_master_31k_summary.json` (`has_shein_enrich`, `542`/`435` delta, `25,183` uncensored `<= 2026-11-29 23:59:59`).
2. **Đồng bộ Encoder & Trích xuất Multimodal Embedding:** Migrate `Agent/visual_feature_extractor.py` và `Agent/refresh_trend_and_embeddings.py` từ `ViT-B-32` sang `hf-hub:Marqo/marqo-fashionSigLIP (768-d)`. Tải ảnh `shein_main_image`/`shein_images`, strip boilerplate + khử trùng tiêu đề `shein_description` (`64`-token), và chạy `extract_fashionsiglip_embeddings.py` xuất `e_txt`, `e_img`, `e_mm` (kèm fallback `e_mm = e_txt`, `has_image = 0`, `vis_* = np.nan`).
3. **Train Engine A (Multimodal v4.0) & Engine B (Temporal v5.0):** Train Engine A (loại `shein_rating / review_count`, clamp `np.maximum(0.0, net_profit_total_usd)`) và Engine B (`RankPct_m` có `0`-đơn, Bounded Circular von Mises KNN `|Δdoy| <= 65d, κ=6`, Bayesian-shrunk `r_knn`, OOF Ridge Kronecker `SVD_32 ⊗ φ_circ`, residualized `S_KBT`, `S_Prior` không double-shift `g_h`, Empirical Bayes $\alpha(W)$ với Dual OOD Gate).
4. **Kiểm chứng 3-Fold Expanding-Window Backtest:** Chạy kiểm thử nghiêm ngặt trên Fold 1 (`2026-09`), Fold 2 (`2026-10`), Fold 3 (`2026-11`) với 30d embargo và refit hoàn toàn bên trong từng fold.
5. **Kiểm tra Go-Live Gates:** Xác nhận đạt đồng thời `ROC-AUC >= 0.6700`, `Spearman >= +0.2303`, `ΔNDCG@50 > +0.02` trên cả 3 fold, `Profit Lift@Top50 >= 2.26×`, `NW Lift@Top50 >= 2.44×`, `Off-Season Leakage Rate < 4.0%`, và `|TS| < 3.75` (`walkforward_replay.py`).
6. **Chạy Production Inference Top 50:** Chạy inference trên `data_infer.csv` (`5,149` SKUs) qua Layer 3 → Layer 4 → Layer 5 (`merge_multiagent_top50.py` / `infer_data_infer_top50.py`) xuất Top 50 Gallery + JSON/CSV.

### Pha 3 — Tự động khép kín vòng tròn 12 tháng (`Q1–Q2/2027 → Q1/2028`)
- Vận hành pipeline cập nhật hàng tuần (`refresh_trend_and_embeddings.py` + `chi_tiet_don` + `build_master_31k_dataset.py`).
- Theo dõi sự dịch chuyển tự động của $\alpha(W) = \frac{N_{\text{orders}}(W)}{N_{\text{orders}}(W) + \tau}$ khi đơn hàng thật của Q1–Q2/2027 đi vào DB, chuyển dần từ 100% External Prior ($\alpha \to 0$) sang Historical KBT ML ($\alpha > 0.70–0.85$) và hoàn thiện chu kỳ YoY 365 ngày vào Q1/2028.
