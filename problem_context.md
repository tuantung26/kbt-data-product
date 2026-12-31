# Bối Cảnh Bài Toán & Kiến Trúc Hệ Thống — KBT-TrendPulse v5.1

> **Tài liệu định nghĩa bài toán chuẩn mực (Problem Framing & System Architecture Context)**  
> **Dự án:** KBT-TrendPulse v5.1 (`C:\dataproduct`) · **Phạm vi:** Hệ thống dự báo, chấm điểm đa phương thức và tuyển chọn Top-K sản phẩm thời trang (SHEIN US → thị trường Mỹ / TikTok Shop / KBT Dropshipping)  
> **Cập nhật kiểm toán dữ liệu:** `2026-12-30` (đối chiếu trực tiếp trên `kbt_master_31k.parquet`, `chi_tiet_don.csv`, `result_report.md` và `time_method.md`).

---

## 1. Bối Cảnh Kinh Doanh & Định Nghĩa Bài Toán Cốt Lõi

### 1.1 Mô hình vận hành thực tế (SHEIN US → TikTok Shop US / KBT Dropshipping)
Trong mô hình bán hàng dropshipping/POD thời trang xuyên biên giới tại thị trường Mỹ (US), đội ngũ vận hành liên tục quét hàng nghìn đến hàng chục nghìn mẫu sản phẩm mới từ danh mục **SHEIN US** để chọn ra một nhóm nhỏ sản phẩm tiềm năng (**Top-K**, thường `K = 20..50` mẫu/đợt) đưa lên bán trên hệ sinh thái shop US (TikTok Shop / KBT).

Hiệu quả tài chính của mô hình này bị chi phối bởi **ba quy luật thực chiến**:
1. **Chi phí cơ hội cao trên mỗi slot list hàng:** Mỗi shop chỉ có thể tập trung nguồn lực sản xuất nội dung, seeding, và ngân sách test ads cho một số lượng hữu hạn sản phẩm mới mỗi tuần. List nhầm sản phẩm không ra đơn làm lãng phí thời gian và ngân sách marketing.
2. **Bất đối xứng lợi nhuận cực lớn (Heavy-Tailed Profit):** Một số ít sản phẩm "trúng sóng" (Net Winners) tạo ra phần lớn doanh thu và lợi nhuận ròng, trong khi đa số sản phẩm chỉ phát sinh `1–2` đơn hoặc không có lãi.
3. **Bẫy hoàn hàng ăn mòn biên lợi nhuận:** Trong ngành thời trang nữ US (đặc biệt là váy ôm, bodysuit, đồ lót, đồ bơi), sản phẩm dễ viral chưa chắc có lãi — nhiều mã bán rất chạy nhưng tỷ lệ hoàn lên tới `25–45%` do lỗi form/size/chất liệu khiến **lợi nhuận ròng âm**.

### 1.2 Quy tắc vận hành thời gian (`LEAD_TIME_DAYS = 0`, `HARD_CUTOFF_DAYS = 10`)
Ở phiên bản sản xuất **v5.1**, quy tắc cửa sổ bán được chốt theo đúng thực tế vận hành list-and-sell của KBT:
- **`LEAD_TIME_DAYS = 0`:** Sản phẩm được chọn tại ngày `as_of` sẽ được list lên và **bắt đầu bán ngay lập tức** trong cửa sổ 30 ngày kế tiếp:
  $$W(\texttt{as\_of}) = [\texttt{as\_of},\; \texttt{as\_of} + 30\text{ ngày}]$$
  *(Lưu ý kiến trúc: bản đặc tả lý thuyết ban đầu v5.0 từng thử nghiệm `LEAD_TIME_DAYS = 18` cho mô hình nhập kho/vận chuyển truyền thống; sang v5.1 sản xuất đã chuẩn hóa về `LEAD_TIME_DAYS = 0` cho luồng list trực tiếp và giữ khả năng tham số hóa `--lead-time-days` khi cần.)*
- **`HARD_CUTOFF_DAYS = 10`:** Chỉ áp dụng ngưỡng cắt cứng (Hard-Cutoff) cho các **dịp lễ có hạn giao hàng cứng** (*Christmas, Halloween, Valentine, St. Patrick, 4th of July...*). Nếu ngày bán `as_of` đã vào sát ngày lễ (`< 10 ngày` trước lễ) hoặc vừa quá lễ, người mua US không thể nhận hàng kịp dịp lễ → hệ thống tự động chặn/phạt mạnh các sản phẩm gắn dịp lễ đó để tránh tồn đọng và hoàn hàng do giao trễ.

### 1.3 Bản chất toán học của bài toán: Cold-Start Top-K Profit-Aware Ranking
Đây **KHÔNG phải** là bài toán phân loại nhị phân cân bằng (*Balanced Binary Classification*) nơi mục tiêu là tối ưu `Accuracy` toàn cục. Bản chất toán học thực sự của bài toán là **Cold-Start Top-K Profit-Aware Ranking có điều kiện theo thời điểm bán $t$**:

Cho một tập ứng viên hoàn toàn mới $\mathcal{C}_t = \{x_1, x_2, \dots, x_N\}$ cào từ SHEIN US tại thời điểm $t = \texttt{as\_of}$ (chỉ có thông tin **Pre-Sale**: ảnh, tiêu đề, mô tả, danh mục, giá niêm yết, số size/màu), tìm tập con $S^* \subset \mathcal{C}_t$ gồm $|S^*| = K$ sản phẩm độc nhất (không trùng lặp thiết kế) sao cho tối đa hóa **tổng lợi nhuận ròng kỳ vọng trong cửa sổ bán $W(t)$**:

$$S^*(t) = \arg\max_{\substack{S \subset \mathcal{C}_t,\; |S| = K \\ \text{Dedup}(S),\; \text{Diverse}(S)}} \sum_{x \in S} \mathbb{E}\Big[\text{NetProfit}\big(x,\; W(t)\big) \;\Big|\; \mathbf{X}_{\text{pre-sale}}(x),\; \mathcal{H}_{<t},\; \mathcal{E}(t)\Big]$$

Với hàm mục tiêu thực tế trong hệ thống được phân rã thành:
1. **Tối ưu đầu bảng (Top-K Precision & Profit Lift):** Điều quan trọng nhất là chất lượng của **Top 50** (chiếm `~3.3%` tập ứng viên), đo bằng `NDCG@50`, `Net-Winner Lift@50`, và `Net-Profit Lift@50`.
2. **Kiểm soát rủi ro hoàn hàng (Return-Trap Avoidance):** Tách riêng xác suất hoàn $\hat{P}(\text{Return} \mid x)$ để phạt nặng các mẫu thuộc nhóm bẫy hoàn (`orders >= 3` nhưng `effective_refund_rate_pct >= 28%`).
3. **Loại bỏ hàng trái mùa (Zero Off-Season Leakage):** Đảm bảo tỷ lệ sản phẩm trái mùa hoặc quá hạn dịp lễ trong Top-K tiến về **`0.0%`**.

---

## 2. 8 Đặc Thù & Thách Thức Cốt Lõi Của Bài Toán (Why This Problem Is Hard)

Bài toán tuyển chọn sản phẩm thời trang xuyên biên giới chứa đựng đồng thời **8 thách thức học máy và dữ liệu thực tế** mà các mô hình tabular truyền thống thường thất bại:

### 2.1 Strict Cold-Start (Lạnh tuyệt đối ở thời điểm dự báo)
- Khi một sản phẩm mới xuất hiện trên SHEIN US, nó có **0 lịch sử bán trên KBT** (`orders`, `shops`, `margin_usd`, `refund_count`, `active_span_days` đều chưa tồn tại).
- Thậm chí các trường có sẵn trên trang SHEIN như `shein_rating` và `shein_review_count` **bị cấm sử dụng khi train lịch sử** vì chúng được cào vào cuối tháng `12/2026` — phản ánh lượng đánh giá tích lũy *sau khi* sản phẩm đã bán nhiều tháng (**Post-Launch Leakage**). Toàn bộ mô hình ML phải dự báo thuần túy từ đặc trưng **100% Pre-Sale**.

### 2.2 Survivorship & Selection Bias (Thiên lệch sống sót trong tập 31K)
- Kiểm toán trực tiếp trên `kbt_master_31k.parquet` (`31,134` SKUs) cho thấy:
  - **`0` SKUs (`0.00%`)** có `orders == 0`.
  - `18,679` SKUs (`60.00%`) có `1` đơn; `5,259` SKUs (`16.89%`) có `2` đơn; `7,196` SKUs (`23.11%`) có `>= 3` đơn.
- Tập 31K chỉ ghi nhận các mẫu **từng phát sinh ít nhất 1 đơn hàng** (chưa có bảng log các sản phẩm đã list nhưng `0` đơn thuần túy).
- **Hệ quả & Cách xử lý:**
  - Xác suất dự báo thô từ tập 31K đại diện cho xác suất có điều kiện $P(\text{Win} \mid \text{Listed \& }\ge 1\text{ order})$, không phải xác suất tuyệt đối trên toàn vũ trụ SHEIN.
  - Do đó bài toán phải được định hình theo hướng **Ranking tương đối (Top-K Lift)** kết hợp hiệu chuẩn `IsotonicRegression` (`[0.02, 0.92]`) và xây dựng nhãn theo tháng `RankPct_m` có bổ sung **Zero-Order Universe** (gán hạng cho các SKU đã launch trước tháng $m$ nhưng có `0` đơn trong tháng $m$).

### 2.3 Train–Infer Price Domain Shift & Proxy Currency Trap
- **Lệch miền giá Train vs Infer:** Dữ liệu Train từ KBT Bridge API dùng `fulfill_price` (giá nhập + phí vận chuyển, **100% USD chuẩn**, trung vị `\$15.33`, IQR `\$12.32–\$18.54`), trong khi dữ liệu Infer cào trực tiếp từ SHEIN chỉ có **giá niêm yết (chưa cộng ship)**.
- **Bẫy ngoại tệ Proxy (Proxy Currency Trap):** Kiểm toán thực tế trên `kbt_master_31k.parquet` phát hiện **`29,493 / 29,559` (`99.78%`)** mẫu SHEIN cào qua proxy cũ bị dính hệ số ngoại tệ (`shein_fx_factor > 1.05`), chỉ còn **`66`** mẫu giữ giá USD sạch; tương tự ở kho `data_infer.csv` (`5,149` mẫu) chỉ có `479` mẫu giữ giá USD thật.
- **Giải pháp v5.1 Clean-Price (PA1 + PA3):**
  - **Loại bỏ hoàn toàn giá bẩn:** Train chỉ dùng `fulfill_price` (USD thuần từ KBT), xóa bỏ `shein_price` bị lẫn tiền tệ (`FX > 1.05 → NaN`) và bỏ `shein_discount_pct`. Ở bước Infer, mọi mẫu lỗi tiền tệ đặt thành `NaN` (Missingness-Safe) thay vì chia ngược hệ số.
  - **PA3 (Category Shipping Offset):** Quy đổi giá SHEIN USD sạch sang `est_fulfill_usd` bằng cách cộng phí ship ước lượng theo ngành hàng (*Nội y/Phụ kiện `+\$3.5`*, *Áo/Bodysuit/Chân váy `+\$4.5`*, *Váy/Quần/Jumpsuit/Set `+\$5.5`*).
  - **PA1 (Scale-Invariant Price Percentiles):** Đưa vào các đặc trưng vị thế giá tương đối bất biến phí ship: `price_pct_in_cat ∈ [0, 1]`, `price_z_in_cat`, và `price_pct_global`.

### 2.4 Annual Circular Seasonality, Platform Growth Confounding & Q1 Blind Spot
- **Chu kỳ mùa vụ lặp theo ngày-tháng (Year-Invariant):** Nhu cầu đồ bơi (đỉnh Tháng 7: `2,225` đơn), hóa trang Halloween (đỉnh Tháng 10: `4,357` đơn vs `7` đơn Tháng 6), nội y/bodysuit Q4 (`3,918` / `1,375` đơn Tháng 12) lặp lại theo **Day-of-Year (DOY)** chứ không phải xu hướng tuyến tính theo năm. Tuyệt đối không dùng `year` hay `unix_timestamp` làm feature.
- **Nhiễu tăng trưởng sàn cực lớn:** Từ Tháng 4 → Tháng 11/2026, số shop hoạt động tăng **`26.6×`** (`43 → 1,145` shops) và tổng đơn tăng **`128.2×`** (`178 → 22,822` đơn ở T10); `61.3%` đơn rơi vào Q4. Nếu học trên số đơn thô sẽ nhầm lẫn tăng trưởng sàn với mùa vụ.
- **Vùng mù dữ liệu Q1 (Q1 Data Sparsity) & Right-Censoring:**
  - Lịch sử đơn chi tiết (`102,948` đơn) mới phủ **`2026-03-25` → `2026-12-29`**: hoàn toàn **0 đơn ở Tháng 1–2**, chỉ `5` đơn ở Tháng 3 và `178` đơn ở Tháng 4.
  - Có `5,409` SKUs ra đơn lần đầu sau `2026-11-29 23:59:59` bị cắt cụt phải (Right-Censored) chưa đủ cửa sổ quan sát 30 ngày.
  - **Giải pháp:** Kết hợp **Empirical Bayes $\alpha(W)$** với **Dual OOD Gate** (ép $\alpha \to 0$ khi rơi vào vùng mù Q1 hoặc mật độ láng giềng `N_eff_total < 5.0`), tự động chuyển sang tín hiệu ngoại sinh **Google Trends US 52 tuần** + **10 Holiday Semantic Prompts**.

### 2.5 Multimodal Dominance (Thị giác chi phối sức dự báo)
- Trong thời trang, hai chiếc áo có tiêu đề gần giống hệt nhau (*"Women's Solid Ribbed Crop Top"*) có thể chênh nhau hàng chục lần về doanh số chỉ vì **phom dáng, đường cắt, tông màu, họa tiết, góc chụp và độ chỉn chu của ảnh**.
- Kết quả thực nghiệm trên Holdout `1,500` chứng minh khi bổ sung ảnh + text bằng **`Marqo-FashionSigLIP 768-d`** (`e_mm = L2Norm(0.65·e_img + 0.35·e_txt)`), `ROC-AUC` tăng mạnh từ `0.6700` (v4.0) → `0.7203` (v5.0 Text+Meta) → **`0.7404`** (v5.1 Multimodal), và phần lớn Top Feature Importances thuộc về các tín hiệu embedding thị giác–ngữ nghĩa (`emb_knn_nw`, `emb_knn_max_sim`, `emb_knn_top5_sim`, `svd_*`, `vis_resolution_mp`, `shein_n_gallery_imgs`), chiếm **`~60–71%`** tổng sức dự báo.

### 2.6 Near-Duplicate Design Leakage (Rò rỉ thiết kế cận trùng)
- Trên SHEIN và KBT, cùng một mẫu thiết kế thường được bán bởi nhiều shop/listing khác nhau với tiêu đề gần giống hệt nhau (`31,134` SKUs thực chất chỉ tương ứng **`28,483` thiết kế chuẩn hóa** theo `norm_name`, trong đó `1,031` cụm trải dài qua nhiều tháng).
- Nếu chia Train/Test ngẫu nhiên theo SKU, mô hình sẽ "học thuộc lòng" thiết kế từ tập Train và cho điểm ảo cực cao ở Test (**Data Leakage**).
- **Giải pháp bắt buộc:**
  - **Entity-Grouped Split:** Mọi SKU chung `norm_name` phải nằm trọn trong cùng 1 tập (`0%` overlap giữa Train và Test).
  - **Fuzzy Clone Dedup (`0.78 / 22%`)** khi xuất Top-K để danh mục đầu ra không bị lặp cùng một mẫu áo từ nhiều link khác nhau.

### 2.7 Return-Driven Profit Erosion (Xói mòn lợi nhuận do hoàn hàng)
- Trong tập 31K, có **`1,492` Return Traps** (`4.79%` toàn tập, nhưng chiếm tới **`20.73%`** trong nhóm `7,196` SKUs bán chạy `orders >= 3`!) và **`637` SKUs bị lỗ ròng** (`net_profit_total_usd < 0`, tệ nhất `-\$216.36`).
- Nếu chỉ dự báo tổng số đơn (`orders`), mô hình sẽ ưu tiên đúng những mã dễ dính hoàn cao (như đồ bó/ren/size khó).
- **Giải pháp:** Mô hình hóa tách biệt **3 đầu ra (3-Head CatBoost)**: `P(Net Winner)`, `E[log1p(max(0, NetProfit))]`, và **`P(Return)`**, áp hệ số phạt trực tiếp theo tỷ lệ hoàn dự báo trong `Evergreen_Base`, đồng thời giữ cơ chế **A2 Return Risk & Veto Skeptic** ở Tầng 3.

### 2.8 Domain Skew: Thời trang nữ (~91.8%) vs Hàng phi thời trang
- Kiểm toán trên `29,559` SKUs có `shein_category` cho thấy **`91.79%`** là **thời trang nữ** (*Women Apparel, Lingerie, Swimwear, Dresses, Bodysuits, Curve/Plus...*) và **`95.10%`** là thời trang nói chung.
- Encoder cốt lõi **`Marqo-FashionSigLIP`** được pre-train chuyên biệt cho thời trang. Do đó hệ thống đạt độ chính xác tối ưu trên **thời trang nữ US**; khi gặp hàng phi thời trang (đồ gia dụng, trang trí, điện tử, phụ kiện quà tặng), hệ thống chủ động áp luật **`HARD_BLOCK` (`NON_APPAREL_PAT`)** ở Layer 1 Gate để tránh dự báo sai miền.

---

## 3. Bản Đồ Dữ Liệu & Data Lineage (Data Landscape)

### 3.1 Tổng hợp 5 nguồn dữ liệu cốt lõi

| # | Nguồn dữ liệu | Đường dẫn / Thành phần | Quy mô thực tế | Độ phủ & Chất lượng | Giới hạn đã biết |
|---|---|---|---|---|---|
| **1** | **KBT Bridge API** (`7d / 30d / 90d / all`) | `data\kbt_bridge\sku_performance_all.json` → `kbt_master_31k.parquet` (`84` cột) | **`31,134` SKUs** (`28,483` thiết kế độc nhất `norm_name`) | `0` nulls trên `18` cột gốc; `fulfill_price` 100% USD chuẩn (`\$15.33` median); tổng lãi ròng `\$1,289,205` | Không có SKU `0` đơn (Survivorship Bias); cột `niche` gốc bị gán `"Khác (Other)"` tới `69.0%` (`21,497` SKUs) |
| **2** | **DB Order Timing & Detail** | `data\kbt_bridge\kbt_31k_goods_ids_chi_tiet_don.csv` & `thoi_gian_ra_don.csv` | **`102,948` đơn chi tiết** (`93,811` `order_id`, `1,469` shops) | Khớp **`30,592 / 31,134` SKUs (`98.26%`)**; phủ `2026-03-25` → `2026-12-29` (GMT+7) | Thiếu hoàn toàn T1–T2 (`0` đơn), T3 chỉ `5` đơn; thiếu `refund_flag` & `margin` theo từng đơn lẻ; `5,409` SKUs bị right-censored sau `2026-11-29` |
| **3** | **SHEIN Camoucat Enrichment** | `SHEIN_Camoucat_Lite\data_crawl.csv` + `data\camoucat_crawl\data_infer.csv` | **`29,559`** mẫu Train enriched; **`5,149`** mẫu Live Infer pool | Độ phủ Train **`94.94%`** (`shein_title`, `category`, `sizes`, `colors`, `description`, `images`) | **`99.78%`** (`29,493/29,559`) giá `shein_price` cũ bị sai tiền tệ proxy (`FX > 1.05`) → đã thanh lọc sang `NaN`; `shein_rating`/`review_count` là post-launch (cấm train) |
| **4** | **Ảnh sản phẩm & Embeddings** | `data\product_images\` + `KBTBridgeTrain_v5\embeddings_v5_multimodal.npz` | **`30,971` ảnh tải về**; **`33,632` SKUs** vector `768-d` | **`95.36%`** Train (`27,160/28,483`) và **`99.67%`** Live Infer (`5,132/5,149`) có đủ Ảnh + Text | `4.64%` mẫu Train thiếu ảnh phải fallback sang `e_txt` (`modality_flag = 0`) |
| **5** | **Google Trends US 52w & Lịch lễ Mỹ** | `Agent\refresh_trend_and_embeddings.py` + `Agent\trend_updater.py` | **26 từ khóa thời trang US (52 tuần)** + **10 dịp lễ Mỹ** | Bù đắp hoàn hảo cho vùng mù Q1 (T1–T3) và xác nhận xung lực ngắn hạn (`slope_4w/8w`, `yoy_lead`) | Mang tính vĩ mô theo nhóm từ khóa (không tới mức từng SKU); cần refresh định kỳ hằng tuần |

### 3.2 Data Lineage — Luồng hình thành tập Master & Production

```mermaid
flowchart LR
    subgraph Sources["5 Nguồn Dữ Liệu Gốc"]
        KBT["1. KBT Bridge API\n(31,134 SKUs, USD fulfill_price)"]
        ORD["2. DB Order Detail\n(102,948 đơn, T3–T12/2026)"]
        SH["3. SHEIN Camoucat\n(29,559 Train + 5,149 Infer)"]
        IMG["4. Product Images\n(30,971 ảnh JPG)"]
        GT["5. Google Trends US 52w\n(26 keywords + 10 Holidays)"]
    end

    KBT --> MASTER["kbt_master_31k.parquet\n(31,134 × 84 cols)"]
    ORD --> MASTER
    SH --> MASTER

    MASTER --> CLEAN["Canonical Dedup (28,483 designs)\n+ Clean-Price PA1/PA3\n+ Strict Pre-Sale Filter"]
    IMG --> EMB["Marqo-FashionSigLIP 768-d\ne_mm = L2(0.65·e_img + 0.35·e_txt)"]
    CLEAN --> EMB

    EMB --> ENGA["Engine A: Evergreen\n(28,483 designs)"]
    EMB --> ENGB["Engine B: Temporal\n(23,014 uncensored designs)"]
    GT --> ENGB

    ENGA --> BUNDLE["v5_1_mm_temporal_bundle.pkl\n+ Live UI (8766 / 8767)"]
    ENGB --> BUNDLE
```

---

## 4. Chiến Lược & Kiến Trúc Xử Lý (Solution Strategy & Architectural Rationale)

### 4.1 Vì sao chọn kiến trúc 3 Tầng vận hành?
Thay vì nhồi mọi logic vào một mô hình hộp đen duy nhất hoặc phụ thuộc hoàn toàn vào LLM (chậm, tốn chi phí, thiếu năng lực thống kê trên 31K mẫu), KBT-TrendPulse v5.1 tách bạch **3 tầng vận hành** theo nguyên tắc *nhanh ở vòng ngoài, sâu ở vòng trong*:

```mermaid
flowchart TD
    IN["URL Danh mục SHEIN US hoặc Kho 5,149 mẫu"] --> T1

    subgraph T1["Tầng 1: Clean Crawl & Multimodal Representation"]
        C1["SHEIN_Camoucat_Lite\n(Khóa USD sạch; lỗi tỷ giá -> NaN)"]
        C2["Marqo-FashionSigLIP 768-d\n(e_img + e_txt -> e_mm; cắt boilerplate 64-tok)"]
        C1 --> C2
    end

    T1 --> T2

    subgraph T2["Tầng 2: Temporal Multimodal Scoring v5.1 (Luôn chạy, $0 API)"]
        G1["Layer 1 Gate: Chặn phi thời trang, Holiday Cutoff 10d, Fuzzy Dedup 0.78/22%"]
        E1["Tầng 2a — Engine A (Evergreen)\n3-Head CatBoost (P_win, E_profit, P_ret)\n+ Visual-Text KNN-30 + SVD-32 + PA1/PA3"]
        E2["Tầng 2b — Engine B (Temporal)\nCircular DOY von Mises KNN (|Δ|≤65d, κ=6)\n+ Google Trends US 52w + Holiday Prompts\n+ Empirical Bayes α(W) & Dual OOD Gate"]
        F1["Final_Score = Evergreen_Base × Seasonal_Lift\n+ Portfolio Mix (Evergreen / Seasonal / Breakout)"]
        G1 --> E1
        G1 --> E2
        E1 --> F1
        E2 --> F1
    end

    T2 -->|"Top-K sản phẩm (K=20..50)"| T3

    subgraph T3["Tầng 3: AI Agent Team Phản Biện (TÙY CHỌN trên UI 8767)"]
        A1["A1 Viral Scout\n(Sức hút thị giác & Trend)"]
        A2["A2 Return Risk & Veto Skeptic\n(Soi rủi ro hoàn, size/vải, VETO bẫy)"]
        A3["A3 Portfolio Chair\n(APPROVE_SCALE / APPROVE_TEST / VETO)"]
        A1 --> A3
        A2 --> A3
    end
```

**Lý giải lựa chọn kiến trúc từng thành phần:**
- **Tầng 1 (Clean Crawl + `Marqo-FashionSigLIP 768-d`):** Giải quyết tận gốc bài toán *Proxy Currency Trap* (chỉ nhận giá USD sạch) và *Multimodal Dominance* (biểu diễn thống nhất ảnh + văn bản thời trang trên cùng không gian `768-d`, giữ nguyên `97.8%` prompt gọn trong giới hạn `64 tokens`).
- **Tầng 2a (Engine A — Evergreen CatBoost + Visual-Text KNN + PA1/PA3):** Tách riêng năng lực bán hàng nền tảng không phụ thuộc mùa vụ. Dùng 3-Head CatBoost để cân bằng đồng thời xác suất thắng (`cb_cls`), biên lợi nhuận (`cb_prof`, chặn âm `max(0, net_profit)`), và rủi ro hoàn (`cb_ret`), kết hợp phân vị giá PA1/PA3 để xóa hoàn toàn lệch miền giá Train–Infer.
- **Tầng 2b (Engine B — Circular Day-of-Year + Google Trends + Holiday Cutoff):** Giải quyết *Annual Seasonality*, *Platform Growth Confounding* (nhãn `RankPct_m` có Zero-Order Universe), và *Q1 Blind Spot* nhờ cơ chế **Empirical Bayes $\alpha(W) = \frac{N}{N+\tau}$** tự động chuyển đổi giữa lịch sử KBT (`S_KBT`, đã residualize chống double-counting Q4) và tín hiệu ngoại sinh (`S_Prior` từ Google Trends 52w + Holiday Prompts).
- **Tầng 3 (AI Agent Team phản biện tùy chọn):** Chỉ kích hoạt trên tập nhỏ Top-K đã được định lượng lọc sẵn, bổ sung khả năng suy luận ngữ nghĩa sâu về chất liệu, phom dáng dễ hoàn và tính thẩm mỹ thị giác mà bảng biểu chưa nắm hết — đồng thời có cơ chế `rule_fallback` khi offline/lỗi LLM để hệ thống không bao giờ gián đoạn.

### 4.2 Nguyên tắc đánh giá chống rò rỉ dữ liệu (Leakage-Free Evaluation Protocol)
Mọi cải tiến của v5.1 đều phải vượt qua **3 lớp kiểm chứng độc lập** với kỷ luật `0%` trùng thiết kế `norm_name`, `0%` feature hậu bán hàng, và fit lại toàn bộ KNN/SVD/Ridge/CatBoost bên trong từng tập Train:
1. **Frozen Multi-Stratified Test `1,500` có Thời gian:** Phân tầng đồng thời theo `(first_order_month × y_net_winner × category × price_band)` với độ lệch phân phối tối đa **< `0.68` điểm phần trăm** (`Net Winner` lệch `0.66pp`, `Ngành` max `0.68pp`, `Tháng T4–T12` max `0.59pp`, `Giá` max `0.23pp`).
2. **Entity-Grouped Holdout `1,500` Benchmark:** Đo trực tiếp mức tăng trưởng từng phiên bản (`v4.0` → `v5.0 Text-Only` → `v5.1 Clean-Price Multimodal`).
3. **3-Fold Expanding-Window Backtest (Embargo `30 ngày`):** Mô phỏng chính xác thực tế dự báo tương lai trên **T9 (`3,658` mã)**, **T10 Halloween (`5,507` mã)**, và **T11 BFCM/Đông (`4,778` mã)** với khoảng đệm cấm nhìn 30 ngày giữa Train và Test.

### 4.3 Bảng kết quả thực tế đã kiểm chứng (v5.1 Clean-Price Multimodal)

| Bộ kiểm chứng | Chỉ số đánh giá | Baseline / v4.0 | **KBT-TrendPulse v5.1** | Mức cải thiện / Ý nghĩa kinh doanh |
|---|---|---:|---:|---|
| **Holdout `1,500`** | `ROC-AUC` (Net Winner) | `0.6700` *(v4.0)* | **`0.7404`** | **`+0.0704` (+7.04pp)** |
| **Holdout `1,500`** | `Spearman` (Lãi ròng thật) | `+0.2303` *(v4.0)* | **`+0.2666`** | **`+15.8%`** độ tương quan xếp hạng |
| **Holdout `1,500`** | Top 50 Net Winners | `24/50` (`2.44×`) | **`37/50` (`74%` · `3.91×`)** | **`+13` sản phẩm thắng** mỗi 50 mã list |
| **Holdout `1,500`** | Top 50 Lãi ròng thật | `\$5,594` (`2.26×`) | **`\$9,240` (`4.13×`)** | **`+65.2%`** lợi nhuận ròng so với v4.0 |
| **Frozen Stratified `1,500`** | `NDCG@50` | `0.2338` *(Engine A)* | **`0.2616`** | **`+0.0278`** (vượt cổng Go-Live `+0.02`) |
| **Frozen Stratified `1,500`** | Top 50 (`3.3%` SP) — Đơn & Lãi | `9.2` NW · `\$2,108` *(Random)* | **`29/50` NW (`3.16×`) · `436` đơn (`3.04×`) · `\$6,150` lãi (`2.92×`)** | Lời thêm **`+\$4,042`/50 mã**; giảm hoàn từ `14.1%` xuống **`9.2%`** |
| **3-Fold Backtest (T9/T10/T11)** | Tỷ lệ hàng trái mùa (Off-Season) | `12%–22%` *(Engine A)* | **`0.0%` cả 3 Fold** | Xóa sạch rủi ro list hàng trái mùa / quá hạn lễ |
| **3-Fold Backtest (T9/T10/T11)** | Top 50 Lãi 30d & Lift | — | **T9: `\$4,984` (`2.80×`) · T10: `\$2,677` (`1.58×`, NW `3.46×`) · T11: `\$4,897` (`2.51×`)** | Ổn định qua cả mùa chuyển giao, Halloween và BFCM |

---

## 5. Rủi Ro Tồn Đọng & Lộ Trình Nâng Cấp (Known Gaps & Next-Gen Roadmap v6+)

Dù v5.1 đã đạt hiệu năng sản xuất mạnh và loại bỏ được các bẫy rò rỉ/tiền tệ lớn nhất, hệ thống vẫn còn **4 khoảng trống cấu trúc** cần giải quyết trong lộ trình **v6+**:

| # | Rủi ro / Khoảng trống hiện tại | Tác động thực tế | Lộ trình nâng cấp v6+ |
|---|---|---|---|
| **1** | **Thiếu tập mẫu `0-đơn` (Listed-but-Unsold)** | Tập 31K có `0` mẫu không bán được (`orders == 0`), gây Survivorship Bias khi chấm điểm các sản phẩm cực xấu chưa từng lọt vào DB KBT. | Kết xuất định kỳ bảng log **SKU đã list lên shop nhưng phát sinh `0` đơn sau 14–30 ngày** từ KBT backend, nạp trực tiếp vào tập âm của Engine A & Engine B để hiệu chuẩn lại xác suất tuyệt đối `P(Win)`. |
| **2** | **Khoảng trống dữ liệu thực tế Q1 (Tháng 1–2)** | Chưa đủ 1 vòng tròn YoY 365 ngày; dự báo Q1/2027 đang dựa chủ yếu vào External Prior (`α → 0` với Google Trends & Holiday Prompts). | Vận hành pipeline cập nhật đơn hàng hàng tuần suốt Q1–Q2/2027; theo dõi cơ chế Empirical Bayes $\alpha(W)$ tự động nâng tỷ trọng dữ liệu nội bộ lên `> 0.70` khi DB T1–T3 tích lũy đủ, tiến tới khép kín chu kỳ YoY hoàn chỉnh vào Q1/2028. |
| **3** | **Thiên lệch miền Thời trang nữ (`91.8%`)** | `Marqo-FashionSigLIP` và tập 31K tối ưu cho thời trang nữ; mở rộng sang đồ gia dụng, mỹ phẩm, phụ kiện điện tử sẽ gặp domain shift mạnh. | Tách nhánh mô hình và bổ sung encoder đa miền tổng quát (ví dụ `SigLIP-SO400M` / `OpenCLIP` general) kết hợp router theo ngành hàng nếu doanh nghiệp mở rộng danh mục ngoài thời trang. |
| **4** | **Chưa khép kín vòng lặp Online Feedback** | Hiện đánh giá chủ yếu dựa trên offline holdout/backtest; chưa tự động ghi nhận kết quả thật (CTR, CVR, ROAS, tỷ lệ hoàn thực tế, Net Profit) của các lô Top-K đã list từ UI `8767`. | Xây dựng bảng **Online Decision & Outcome Ledger**: gắn `run_id` + `goods_id` cho mọi mã `APPROVE_SCALE / APPROVE_TEST` được xuất CSV, đối chiếu tự động với doanh số/hoàn hàng thực sau `7d / 14d / 30d` để phục vụ Online Learning & tự động tinh chỉnh trọng số Portfolio Mix. |
