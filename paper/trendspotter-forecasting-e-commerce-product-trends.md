# TrendSpotter: Forecasting E-commerce Product Trends

> **File gốc:** [trendspotter-forecasting-e-commerce-product-trends.pdf](file:///c:/dataproduct/paper/trendspotter-forecasting-e-commerce-product-trends.pdf)  
> **Trạng thái ghi chú:** Đầy đủ toàn bộ nội dung (Sections 1–8, Tables 1–3, Figures 1–5).

---

## 1. Thông tin bài báo (Metadata)

- **Tiêu đề:** TrendSpotter: Forecasting E-commerce Product Trends
- **Tác giả:** Gayatri Ryali, Shreyas S, Sivaramakrishnan Kaveri, Prakash Mandayam Comar (Amazon.com Inc., Bengaluru, India)
- **Hội nghị / Năm:** Proceedings of the 32nd ACM International Conference on Information and Knowledge Management (CIKM ’23), October 21–25, 2023, Birmingham, United Kingdom. DOI: `10.1145/3583780.3615503`
- **Bài toán cốt lõi:** Xây dựng hệ thống production toàn trình (end-to-end) để **(1) định nghĩa toán học** sản phẩm đang trend, **(2) dự báo sớm** sản phẩm sắp trend trong tuần tới (tránh hiển thị trend đã nguội/stale), và **(3) cá nhân hóa hiển thị** sản phẩm trend trên Home Page và Search Page của sàn thương mại điện tử (Amazon India).
- **Đóng góp chính:**
  1. Định nghĩa nhãn trend dựa trên kiểm định thống kê: chứng minh tăng trưởng click theo tuần tuân theo **phân phối Cauchy** (với tham số phụ thuộc số click tuần trước), lấy phân vị thứ 90 kèm 2 điều kiện lọc (C1, C2) để chống false positive do hết hàng/tái nhập hàng và sản phẩm ít traffic.
  2. Xây dựng mô hình 1D-CNN **TrendSpotter** (cải tiến từ **InceptionTime** + nhánh **Future Timestamp Module** + **Modified Quantile Loss `L_q`** bất đối xứng) cho cả bài toán phân loại (classification) và hồi quy (regression).
  3. Thiết kế cơ chế cá nhân hóa danh mục trend dựa trên **NPMI (Normalized Pointwise Mutual Information)** giữa các product categories.
  4. Chứng minh hiệu quả thực tế qua 2 vòng A/B testing (Weblab) trên Amazon India: nhãn thống kê tăng doanh số **+59 bps** tổng hợp (+17 bps Home, +42 bps Search); mô hình ML TrendSpotter tăng thêm **+14 bps sales**, **+13 bps paid units / +14 bps conversion**, và **~250 bps CTR** so với baseline thống kê.

---

## 2. Tổng quan luồng hệ thống & Kiến trúc (End-to-End Pipeline)

```text
================================================================================
STAGE 1: DEFINING TRENDS (Statistical Ground-Truth Labeling)
================================================================================
  [User Keyword-Search Clicks on ASINs] (chỉ lấy search clicks, bỏ ads/promo noise)
     - Eligible Filter at time t:
         C1: c_7(a, t-7)/7 >= c_30(a, t-30)/30   (chống hàng mới restock)
         C2: c_7(a, t-7) >= c_b                  (loại sản phẩm traffic quá thấp)
     - Ground-truth Label for future window (t, t+7):
         g_7(a, t) = c_7(a, t) / c_7(a, t-7)  ~  Cauchy(x0(k), gamma(k))
         C3: g_7(a, t) >= tau_g = Q_90% = x0(k) + gamma(k)*tan(0.4*pi)
         --> Binary label y_a in {0, 1} (<= 10% eligible ASINs)
         --> Continuous label g_a (click growth)

================================================================================
STAGE 2: PREDICTING TRENDS (TrendSpotter 1D-CNN Architecture)
================================================================================
  [Branch A: Historical Time-Series up to t]       [Branch B: Future Timestamps (t, t+7)]
    (Clicks, Purchases, Moving Mean/Std,             (Future Date, Day-of-Week, Month...)
     Past Temporal, Metadata)                                     |
             |                                                    v
             v                                          Embedding Layer per Feature
   +-------------------------------------+                        |
   | Stacked Trend-Inception Modules     |                        v
   | (with Residual Skip Connections)    |                   Concatenate
   |  Each module (Fig. 3a):               |                        |
   |   - Parallel 1D-Conv (k=1, 3, 7)    |                        v
   |   - Concatenate                     |                Fully Connected Layers
   |   - Batch Normalization + ReLU      |                        |
   |   - Average Pooling (NOT MaxPool)   |                        |
   +-------------------------------------+                        |
             |                                                    |
             +-----------------------+----------------------------+
                                     | Concatenate
                                     v
                           Fully Connected Layers
                                     |
                    +----------------+----------------+
                    |                                 |
                    v                                 v
        [Classification Variant]            [Regression Variant]
         Loss: BCE                           Loss: L1 + L_q (Modified Quantile)
         Output: P(trending)                 Output: Predicted click growth g_hat
                    |                                 |
                    +----------------+----------------+
                                     | Thresholding
                                     v
                        Predicted Trending ASINs (t, t+7)

================================================================================
STAGE 3: SURFACING & PERSONALIZATION (NPMI Category Affinity)
================================================================================
  - Home Page: User category interaction vector I_u (log-attenuated)
               x Category-to-Trending-Category NPMI Matrix N^T
               --> Affinity vector A_u = N^T * I_u --> Top-K Trending Categories
               (Cold-start new users: Most clicked trending categories)
  - Search Page: Trending products in the category of the current search query
```

---

## 3. Công nghệ, Mô hình & Toán học chi tiết

### 3.1. Định nghĩa thống kê cho Trending Product (Definition 3.1)
- **Lựa chọn tín hiệu (Signal Selection):** Chọn **Keyword-Search ASIN Clicks** làm tín hiệu chính vì:
  - *Purchases* quá thưa (sparse) và bị nhiễu bởi giá, giảm giá, ưu đãi.
  - *Search impressions* nhiễu bởi quảng cáo, khuyến mãi.
  - *Keyword-search clicks* phản ánh trung thực nhất ý định tìm mua chủ động của khách hàng.
- **Tăng trưởng click theo tuần ($w = 7$ ngày):**
  $$g_w(a, t) = \frac{c_w(a, t)}{c_w(a, t - w)}$$
  với $c_w(a, t)$ là số click của sản phẩm $a$ trong cửa sổ $(t, t+w)$.
- **Phân phối Cauchy & Ngưỡng phân vị 90%:**
  - Phân phối $g_w(a, t)$ phụ thuộc vào số click kỳ trước $k = c_w(a, t-w)$ và khớp tốt với phân phối **Cauchy** có tham số vị trí $x_0(k)$ và thang đo $\gamma(k)$ (kiểm chứng bằng Histogram & QQ plots trong Figure 1).
  - Phân vị thứ 90 của phân phối Cauchy:
    $$Q(k) = x_0(k) + \gamma(k)\tan(0.4\pi)$$
  - Thực nghiệm cho thấy $Q(k)$ xấp xỉ hằng số $Q_g$ qua các mức $k$, nên đặt ngưỡng $\tau_g = Q_g$.
- **3 Điều kiện xác định sản phẩm Trend (Definition 3.1):**
  - **C1 (Chống false positive do restock/unsuppression):** Trung bình click tuần trước $\ge$ trung bình click 30 ngày qua:
    $$\frac{c_7(a, t-7)}{7} \ge \frac{c_{30}(a, t-30)}{30}$$
  - **C2 (Chống nhiễu low-volume):** Tổng click tuần trước phải vượt mức sàn $c_b$ (vd: loại trường hợp tăng từ 10 lên 20 click = +100%):
    $$c_7(a, t-7) \ge c_b$$
  - **C3 (Vượt ngưỡng tăng trưởng):**
    $$g_7(a, t) \ge \tau_g$$
- **Điểm yếu của mô hình thống kê thuần:** Chỉ phát hiện được sau khi trend đã diễn ra ở tuần trước (độ trùng lặp giữa sản phẩm trend tuần trước và sản phẩm thực sự trend tuần này chỉ đạt **~10–12%** → hiển thị trend nguội sau sự kiện như Halloween).

### 3.2. Kiến trúc mạng TrendSpotter (1D-CNN + Future Timestamp Module)
- **Nhánh 1 — Stacked Trend-Inception Modules (có Residual Connections):**
  - Cải tiến từ **InceptionTime** (Ismail Fawaz et al., 2020).
  - Mỗi module cho chuỗi thời gian đi song song qua **3 lớp Conv1D** với kích thước kernel **`(1, 3, 7)`** — thiết kế có chủ đích để trích xuất đặc trưng theo ngày (1), nửa tuần (3) và cả tuần (7), khớp với nhãn tăng trưởng hàng tuần.
  - Đầu ra 3 nhánh được **Concatenate → Batch Normalization → ReLU → Average Pooling** *(lưu ý: văn bản trang 3 bỏ sót chữ ReLU nhưng sơ đồ kiến trúc **Figure 3a** trang 4 vẽ rõ `Batch norm + ReLU + avg pooling`; chọn **Average Pooling** thay vì Max Pooling để không mất thông tin tổng hợp chuỗi thời gian)*.
  - Xếp chồng nhiều module xen kẽ với **Residual Connections**.
- **Nhánh 2 — Future Timestamp Module:**
  - Nhận các đặc trưng lịch đã biết trước cho cửa sổ dự báo $(t, t+7)$: ngày, thứ trong tuần, tháng...
  - Mỗi đặc trưng đi qua một **Embedding Layer** riêng → **Concatenate** → **Fully Connected Layers**.
- **Kết hợp:** Concatenate đầu ra của Trend-Inception cuối và Future Module → Fully Connected Layers → đầu ra dự báo xác suất (Classification) hoặc giá trị tăng trưởng click $\hat{g}_a$ (Regression).

### 3.3. Modified Quantile Loss Function ($L_q$)
- **Classification:** Dùng Binary Cross-Entropy (`BCE`).
- **Regression:** Đề xuất hàm loss bất đối xứng kết hợp `L1 + L_q` để **phạt nặng hơn khi dự báo thấp (under-predict) với sản phẩm trend** ($y_a=1$, sợ bỏ sót thành non-trend) và **phạt nặng hơn khi dự báo cao (over-predict) với sản phẩm không trend** ($y_a=0$, sợ báo nhầm thành trend):
  $$L_q = \sum_a \max\big(0.9\, y_a (g_a - \hat{g}_a),\, 0\big) + \min\big(0.1\, y_a (g_a - \hat{g}_a),\, 0\big)$$
  *(Lưu ý ghi chú về công thức in trong paper: biểu thức in trong Section 4.2 viết $y_a \in \{0, 1\}$, nếu $y_a = 0$ thì cả hai số hạng đều bằng 0; có khả năng trong code thực tế $y_a \in \{-1, +1\}$ hoặc có hạng tử riêng cho $1 - y_a$ — khi triển khai cần viết rõ nhánh cho cả $y_a=1$ và $y_a=0$ đúng theo mô tả văn bản: penalty 0.9 cho under-predict khi $y_a=1$ và over-predict khi $y_a=0$!)*

### 3.4. Cá nhân hóa danh mục Trend bằng NPMI (Section 6)
- **User Category Interaction Vector** $I_u \in \mathbb{R}^{|\mathcal{C}|}$ (dùng `log(1 + n)` để giảm độ áp đảo của các danh mục quá phổ biến):
  $$I_u[i] = \frac{\log(1 + n(u, c_i))}{\sum_{\hat{c} \in \mathcal{C}} \log(1 + n(u, \hat{c}))}$$
- **Trending Categories** $\mathcal{C}_T$: Các danh mục có ít nhất $m$ sản phẩm (ASIN) đang trend.
- **Tính xác suất chuyển tiếp & đồng xuất hiện giữa 2 danh mục** $c_1, c_2$:
  $$P(U=u \mid C=c) = \frac{\log(1+n(u,c))}{\sum_{\hat{u}\in\mathcal{U}} \log(1+n(\hat{u},c))}, \quad P(C=c \mid U=u) = \frac{\log(1+n(u,c))}{\sum_{\hat{c}\in\mathcal{C}} \log(1+n(u,\hat{c}))}$$
  $$P(C=c) = \frac{\sum_{u\in\mathcal{U}} n(u,c)}{\sum_{\hat{c}\in\mathcal{C}}\sum_{u\in\mathcal{U}} n(u,\hat{c})}$$
  $$P(C=c_2 \mid C=c_1) = \sum_{u\in\mathcal{U}} P(U=u \mid C=c_1) P(C=c_2 \mid U=u)$$
  $$P(C=c_1, C=c_2) = P(C=c_1 \mid C=c_2) P(C=c_2)$$
- **NPMI Score** $\in [-1, 1]$ (ma trận $N \in \mathbb{R}^{|\mathcal{C}| \times |\mathcal{C}_T|}$):
  $$\text{NPMI}(c_1, c_2) = \frac{\log P(C=c_1) + \log P(C=c_2)}{\log P(C=c_1, C=c_2)} - 1$$
  *(Ghi chú: công thức in trên PDF bị lỗi gõ thành tích $\log P(c_1)\log(c_2)$, công thức NPMI chuẩn toán học là $\frac{\text{PMI}(c_1, c_2)}{-\log P(c_1, c_2)} = \frac{\log P(c_1) + \log P(c_2)}{\log P(c_1, c_2)} - 1$).*
- **User Affinity Vector với Trending Categories:**
  $$A_u = N^\top I_u \in \mathbb{R}^{|\mathcal{C}_T|}$$
  Chọn Top-$K$ danh mục trend có điểm $A_u$ cao nhất để hiển thị cho user $u$.

---

## 4. Dữ liệu, Đặc trưng & Huấn luyện

- **Kho dữ liệu:** ~**800.000 sản phẩm** với **500 ngày** lịch sử.
- **4 nhóm đặc trưng đầu vào:**
  1. **Product signals:** lịch sử clicks, purchases...
  2. **Statistical features:** moving mean, moving standard deviation của các tín hiệu sản phẩm.
  3. **Temporal features:** day of week, month, date...
  4. **Metadata:** product category, title...
- **Lọc & Cân bằng dữ liệu:**
  - Tại mỗi timestamp $t$, chỉ giữ các sản phẩm thỏa điều kiện `C1` & `C2`.
  - Theo định nghĩa phân vị 90%, tối đa **10%** sản phẩm đủ điều kiện có nhãn `trending = 1` (mất cân bằng cao, lệch phải mạnh).
  - Lấy mẫu **~1 triệu điểm dữ liệu (1M)** từ 2 lớp trending và non-trending để train.
- **Tập Test Offline:** Dữ liệu gần nhất trải dài **hơn 1 năm**, gồm **>1 triệu điểm dữ liệu**.
- **Thư viện huấn luyện:** Dùng thư viện **`tsai`** (Oguiza, 2022) để train các SoTA baselines như `TST`, `InceptionTime`.

---

## 5. Thực nghiệm, Metric & Kết quả chi tiết

### 5.1. Offline Benchmark (Table 1 — PRAUC tương đối so với LSTM)

| Stream | Algorithm | Loss Function | PRAUC (Relative vs LSTM) |
|---|---|---|---:|
| **Regression** | LSTM | L1 | Baseline (`0`) |
| **Regression** | InceptionTime | L1 | `+4.81` |
| **Regression** | XGBoost | L1 | `+5.70` |
| **Regression** | TST (Time Series Transformer) | L1 | `+6.17` |
| **Regression** | TrendSpotter | L1 | `+8.23` |
| **Regression** | TrendSpotter | $L_q$ | `+8.21` |
| **Regression** | **TrendSpotter** | **L1 + $L_q$** | **`+8.48`** |
| **Classification** | LSTM | BCE | Baseline (`0`) |
| **Classification** | InceptionTime | BCE | `+6.12` |
| **Classification** | TST | BCE | `+8.48` |
| **Classification** | XGBoost | BCE | `+8.54` |
| **Classification** | **TrendSpotter** | **BCE** | **`+8.75`** |

### 5.2. Online A/B Testing (Amazon India)
- **Vòng 1 — Statistical Trend Widget vs Control (4 tuần):**
  - Home Page: **+17 bps** sales, **+15 bps** conversion.
  - Search Page: **+42 bps** sales, **+8 bps** conversion (mạnh hơn Home do có tín hiệu query category tức thời).
  - Tổng hợp 2 thí nghiệm: **+59 bps** incremental sales lift.
- **Vòng 2 — ML Treatments vs Statistical Control (28 ngày, cuối tháng 10, trùng Halloween & Children's Day — Table 2):**
  - `T1`: XGBoost baseline; `T2`: TrendSpotter.
  - Mean CTR tăng **~250 bps** cho cả 2 mô hình ML so với thống kê.

| Metric | Cohort | Baseline XGBoost (T1) | TrendSpotter (T2) |
|---|---|---:|---:|
| **Sales** | All | `0 bps` | **`+14 bps`** |
| **Sales** | Fashion | `+8 bps` | **`+10 bps`** |
| **Sales** | Wireless | `+25 bps` | **`+85 bps`** |
| **Sales** | Consumables | **`+47 bps`** | `+40 bps` |
| **Conversion** | All | `+8 bps` | **`+14 bps`** |
| **Conversion** | Fashion | **`+18 bps`** | `+17 bps` |
| **Conversion** | Wireless | `+12 bps` | **`+56 bps`** |
| **Conversion** | Consumables | `+19 bps` | **`+41 bps`** |

### 5.3. Phân tích chất lượng Trend (Early vs. Stale Coverage — Table 3)
So sánh số lượng sản phẩm và danh mục liên quan sự kiện của TrendSpotter so với Heuristic thống kê (1 tuần trước sự kiện = Early, 1 tuần sau sự kiện = Stale):

| Theme / Event | Early Products | Early Categories | Stale Products (giảm là tốt) | Stale Categories (giảm là tốt) |
|---|---:|---:|---:|---:|
| **Halloween** | `+10.0%` | `+33.3%` | `-92.3%` | `-33.3%` |
| **Children's Day** | `+230.7%` | `+200.0%` | `-88.9%` | `0.0%` |
| **Christmas** | `+7.3%` | `+60.0%` | `-90.4%` | `-75.0%` |
| **Valentine's Day** | `+103.9%` | `+150.0%` | `-95.04%` | `-75.0%` |

- **4 ưu điểm thực tế quan sát được:**
  1. **Loại bỏ stale trends:** Ngừng hiển thị đồ Halloween đúng ngày 31/10 (trong khi thống kê kéo dài tới 7/11).
  2. **Bắt trend sớm (Early):** Bắt đồ Children's Day (14/11) từ 7/11 (thống kê tới 10/11 mới bắt và kéo dài tới sau 20/11).
  3. **Đa dạng danh mục (Diversity):** Mùa đông / mùa cưới không chỉ bắt quần áo mà bắt cả phụ kiện, chăn, máy sưởi, trang sức, đồ trang trí.
  4. **Nhạy với niche trends:** Bắt được đồ FIFA World Cup, F1 merchandise, và đèn/dầu/nhang trước lễ hội đèn địa phương — những thứ bị heuristic ngưỡng cứng bỏ sót.

---

## 6. Chi tiết triển khai, Hạn chế & Rủi ro

- **Điểm thiếu chi tiết trong paper:**
  - Không nêu giá trị cụ thể của ngưỡng $c_b$, $\tau_g$, số lượng Trend-Inception blocks xếp chồng, số filters, learning rate, chiều embedding của Future Module, cách mã hóa metadata (`title`, `category`) đưa vào 1D-CNN, hay ngưỡng cắt xác suất/tăng trưởng khi inference.
  - Không báo cáo con số PRAUC tuyệt đối (chỉ báo cáo mức chênh tương đối so với LSTM).
- **Hạn chế bài toán:**
  - **Không giải bài toán pure cold-start** (yêu cầu điều kiện C1, C2: phải có lịch sử click ít nhất 30 ngày và vượt sàn $c_b$).
  - Chỉ tối ưu cho độ hot (click growth), không xét biên lợi nhuận, giá vốn, tồn kho hay tỷ lệ hoàn hàng.

---

## 7. Checklist công nghệ / thành phần có thể áp dụng

| Thành phần / Kỹ thuật | Dùng cho việc gì | Điều kiện dữ liệu | Độ phức tạp & Lưu ý áp dụng |
|---|---|---|---|
| **Định nghĩa nhãn Trend bằng Cauchy 90th Percentile + C1/C2** | Tạo nhãn ground-truth khách quan, tự động cho sản phẩm đang lên trend mà không cần gán nhãn tay | Lịch sử clicks/views/searches theo ngày của sản phẩm ($\ge 30$ ngày) | Thấp; C1 chống false positive do restock, C2 chống nhiễu low-volume |
| **TrendSpotter 1D-CNN (Multi-scale Conv1D `k=1,3,7` + AvgPool + Residual + Future Calendar Branch)** | Dự báo sớm sản phẩm sắp bùng nổ trong 7 ngày tới thay vì chờ nó bùng nổ xong mới biết | Chuỗi thời gian ngày của sản phẩm + lịch sự kiện/mùa tương lai | Trung bình; có thể dựng nhanh bằng PyTorch hoặc thư viện `tsai` |
| **Asymmetric Modified Quantile Loss (`L1 + L_q`)** | Phạt nặng lỗi bỏ sót sản phẩm sắp trend (false negative) và báo nhầm (false positive) trong hồi quy | Nhãn tăng trưởng liên tục + nhãn nhị phân trend | Thấp; cần sửa lại dấu `y_a` cho đúng 2 nhánh $y_a=1$ và $y_a=0$ khi code |
| **NPMI Category-to-Category Affinity** | Gợi ý/mở rộng danh mục trend liên quan cho người dùng hoặc khám phá danh mục bán chéo | Lịch sử click user–category | Thấp; công thức đại số tuyến tính $A_u = N^\top I_u$, rất nhanh ở production |
| **Đánh giá Early vs. Stale Coverage quanh sự kiện** | Đo xem mô hình có bắt trend kịp trước lễ/mùa và cắt kịp sau lễ/mùa hay không | Danh sách sự kiện theo lịch + danh mục liên quan | Thấp; metric kinh doanh cực kỳ hữu ích bên cạnh PRAUC |
