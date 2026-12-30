# Tổng hợp Phương án Ứng dụng từ 9 Paper Khoa học vào Hệ thống Dự báo & Agent KBT

> **Mục tiêu tài liệu:** Chọn lọc, chuyển hóa và ghép nối các công nghệ, thuật toán và phát hiện thực nghiệm giá trị nhất từ **9 bài báo trong thư mục `paper/`** vào bài toán thực tế của **KBT** (chọn sản phẩm thời trang nữ SHEIN US bán trên TikTok Shop US — tối ưu **Đơn ròng / Net Winner**, tránh **Bẫy hoàn cao**, bắt **Trend theo thời điểm** dù dữ liệu YoY nội bộ hạn hẹp, khai thác **Pain Point khách Mỹ** mà không làm phức tạp input người dùng, và **sinh Keyword hành động**).

---

## 1. Bản đồ đối chiếu: Bài toán thực tế của KBT vs. 9 Paper

### 1.1. Đặc thù & Ràng buộc thực tế của KBT hiện tại
1. **Quy mô dữ liệu nội bộ nhỏ–vừa:** `983` mẫu thiết kế gốc (gộp từ `1.169` SKU sạch), phân bố lệch mạnh (`13,0%` Net Winner, `7,2%` Bẫy hoàn cao, `79,8%` bán 1–2 đơn).
2. **Dữ liệu thời gian ngắn & thiếu YoY:** Chỉ có snapshot tổng hợp ~6 tháng + `663` dòng đơn hoàn/hủy (`Sổ đối chiếu`) + `110` dòng backtest 9 mốc; chưa có chuỗi click/view/đơn thành công hàng ngày xuyên suốt nhiều năm.
3. **Đầu vào Cold-Start tối giản:** Khi thẩm định mẫu mới, người dùng chỉ có **`Tên sản phẩm` + `Giá bán` + `1 ảnh sản phẩm` + `Ngày dự kiến mở bán`** (không có ảnh đa góc, không muốn nhập tay 15–20 ô phức tạp).
4. **Nền tảng V2/V3 đã chạy tốt làm lõi:** Phễu 2 Chốt (`Veto Gate` + `CatBoost/RuleFit/KNN`) kết hợp `2-Pass VLM` (`DeepSeek-V4.1-Flash`), `Return Post-Mortem RAG`, `5-Point Price Sweep`, `Unit Economics`, và `Bull vs Bear Judge` đã đạt **`6/10 (60%)` Net Winner, `0` Bẫy hoàn cao, gom `40,1%` đơn ròng** trên tập Test mù 100%.
5. **Điểm khuyết lớn nhất hiện tại:** Chưa có **tín hiệu Trend ngoại sinh theo thời điểm** (bù đắp thiếu YoY), chưa có **hệ thống thu thập & nén Pain Point từ bài viết/thảo luận khách Mỹ**, chưa **hiệu chỉnh xác suất chuẩn (Calibration)** cho quyết định kinh tế, chưa có **động cơ sinh Keyword 3 chiều** và chưa **khử trùng lặp clone theo ảnh**.

### 1.2. Ma trận ánh xạ 9 Paper → Giá trị áp dụng cho KBT

| # | Paper | File ghi chú | Mức độ phù hợp KBT | Kỹ thuật cốt lõi lấy ra áp dụng | Không nên bê nguyên |
|---:|---|---|---:|---|---|
| 1 | **KeyTrend** (ICLR ’26 WS) | [pdf.md](file:///c:/dataproduct/paper/pdf.md) | **Rất cao (P0)** | LLM Product-focused sinh từ khóa *intermediate-specificity*; Dual-Geo Google Trends (`US + Global`); Lag 1–4w + WoW growth; **Correlation Stability Filter** chọn `K ∈ [15, 25]` | Không dùng thuần cho aggregate shop-level mà chuyển sang cấp cụm thuộc tính/ngành |
| 2 | **GTM-Transformer & VISUELLE** (JoF ’24) | [2109.09824v6.md](file:///c:/dataproduct/paper/2109.09824v6.md) | **Rất cao (P0)** | **Google Trends 52 tuần lùi về trước** (phát hiện 75,7% tín hiệu nằm ở **tuần 30–52 trước ngày bán = cùng mùa năm ngoái!**); **10× Multiple Sampling** khử nhiễu GT; metric **Tracking Signal (TS)** & **First-Order Dollar Discrepancy** | Không train Transformer end-to-end trên 983 mẫu; không nối 52 cột GT thô vào cây GBDT |
| 3 | **Snapchat Topical Trend** (SIGIR ’26) | [2604.27131v1.md](file:///c:/dataproduct/paper/2604.27131v1.md) | **Rất cao (P0)** | **Multi-Scale Burst Detection** (`lift` + **Weighted Harmonic Mean** chống spike ảo); kiến trúc **Phân tầng chi phí 4 bước** (rẻ toàn sàn → lọc toán học → LLM gộp trùng/lọc nhiễu → MLLM chỉ chạy trên top tinh tuyển); nguyên tắc dùng **tín hiệu tạo nội dung** tránh viewer-bias | Không cần hạ tầng ASR/OCR toàn nền tảng ở giai đoạn hiện tại |
| 4 | **MuQAR** (IJMIR ’22) | [2204.04014v2.md](file:///c:/dataproduct/paper/2204.04014v2.md) | **Cao (P1)** | Tư duy **Quasi-Autoregression (`[A + X]`, zero-out target cols in `X`)** mượn chuỗi xu hướng của thuộc tính sản phẩm + thuộc tính cạnh tranh; **Automatic Image Captioning** mô tả vị trí chi tiết từ ảnh; **TF-IDF + K-Means** gom cụm giảm sparsity | Không train mạng `ConvLSTM+X` nặng trên 983 mẫu (chuyển sang dạng Tabular QAR features cho CatBoost) |
| 5 | **Fashion Forward** (ICCV ’17) | [1705.06394v3.md](file:///c:/dataproduct/paper/1705.06394v3.md) | **Cao (P1)** | **Semantic Visual Attributes + Text** (đập tan raw CNN embeddings vốn bị nhiễu pose); **Multimodal NMF** khám phá 15–25 phong cách ẩn; **Exponential Smoothing (EXP)** 1 tham số cho chuỗi ngắn; **Style Lifecycle Taxonomy** (Trending / Classic / Out-of-fashion / Re-emerging) | Không dùng backbone AlexNet cũ; không fit NMF trên cả tập Test (gây leakage) |
| 6 | **StreetStyle** (Cornell ’17) | [1706.01869v1.md](file:///c:/dataproduct/paper/1706.01869v1.md) | **Cao (P1)** | **Isotonic Regression Probability Calibration** khử bias xác suất; **Space-Time Entropy** phân tách hàng bán quanh năm vs đột biến mùa vụ; nguyên tắc **Lead-Lag** (Google Trends đi trước hành vi mặc thực tế trên social) | Không cần pipeline Face++/DPM upper-body vì ảnh SHEIN là ảnh sản phẩm/studio |
| 7 | **TrendSpotter** (Amazon CIKM ’23) | [trendspotter-forecasting-e-commerce-product-trends.md](file:///c:/dataproduct/paper/trendspotter-forecasting-e-commerce-product-trends.md) | **Trung bình–Cao (P2)** | **Nhãn Trend khách quan (Cauchy Q90 + C1 chống restock + C2 chống low-volume)**; **Asymmetric Quantile Loss (`L1 + L_q`)** phạt bất đối xứng; metric **Early vs. Stale Event Coverage**; **NPMI Category Affinity** mở rộng ngách bán chéo | Không dùng cho pure cold-start (yêu cầu $\ge 30$ ngày lịch sử click); chỉ bật cho **Tab 3 / Pha 2** khi có log 4Seller |
| 8 | **MovingFashion** (SEAM Match-RCNN) | [2110.02627v4.md](file:///c:/dataproduct/paper/2110.02627v4.md) | **Trung bình (P1 + P3)** | **Perceptual Hash + RANSAC Similarity Transform** khử trùng lặp ảnh sản phẩm SHEIN giữa các shop (áp dụng ngay); **Lấy mẫu 10 frames tập trung 1/4 đầu (6 giây đầu)** & **Order-Invariant Multi-Frame Matching** (áp dụng Pha 3 khi quét video TikTok viral → khớp về kho SHEIN) | Chưa cần train Video-to-Shop RCNN nếu chưa có luồng crawl video TikTok |
| 9 | **Multimodal-T5 Fusion** (SAC ’26) | [3748522.3779842.md](file:///c:/dataproduct/paper/3748522.3779842.md) | **Tham khảo (P3)** | Nguyên tắc **Pairwise Fusion lấy `Text` làm cầu nối** (`Temporal-Text`, `Text-Texture`) + **Residual Skip Connections** giữ lại đặc trưng gốc từng modality khi nối thêm embedding ảnh/trend | Không dùng AR Decoder cho cold-start (chính GTM-Transformer chứng minh Non-AR thắng AR `4.4%` WAPE); lưu ý mâu thuẫn nội tại Fig. 1 vs Eq. Sec 3.3 |

---

## 2. Chi tiết 5 Phương án Tối ưu Đề xuất cho KBT

### Phương án 1 (P0 — Giải triệt để bài toán Trend theo Thời điểm, Thiếu YoY & Sinh Keyword): `KeyTrend-GTM-Burst Engine`
*Kế thừa trực tiếp từ: **KeyTrend** (`pdf.md`) + **GTM-Transformer** (`2109.09824v6.md`) + **Snapchat** (`2604.27131v1.md`).*

#### Bài toán giải quyết
- Dữ liệu YoY nội bộ của KBT quá mỏng (chưa đủ 12 tháng × nhiều năm).
- Cần bắt kịp micro-trend Mỹ theo thời điểm `as_of + 15~20 ngày` (trừ hao lead-time ship & chạy camp) mà **không bắt người dùng nhập thêm bất kỳ ô nào**.
- Cần sinh **Keyword** tự động ở cả 2 đầu: (a) truy vấn Google Trends / Web Search và (b) Keyword SEO TikTok US / Sourcing thay thế.

#### Cơ chế kỹ thuật cụ thể
1. **Tự động sinh & lọc bộ Từ khóa Google Trends (`KeyTrend`):**
   - Dùng **Product-focused Prompting** với LLM (`DeepSeek-V4.1-Flash` trong `.env`) trên các cụm thiết kế của KBT, ép nguyên tắc **Intermediate-Specificity** (độ cụ thể trung bình: ví dụ `"satin lace cami top"`, `"ruched bodycon mini dress"`, `"zipper cosplay bodysuit"`, `"floral mesh mock neck top"` — tránh quá chung như `"women top"` và tránh quá hẹp có 0 lượt tìm).
   - Chạy **LLM Consolidation & Generality Filter** (theo *Snapchat Step 3*) để gộp từ khóa đồng nghĩa và loại từ khóa quá chung chung.
   - Query Google Trends ở **2 cấp địa lý (`US` + `Worldwide`)**, áp dụng **Multiple Sampling (lấy trung bình 3–5 lần query)** (theo *GTM-Transformer*) để khử nhiễu lấy mẫu ngẫu nhiên của Google Trends.
   - Khi có đủ chuỗi thời gian nội bộ (hoặc dùng `Sổ đối chiếu` / `Dữ liệu backtest`), áp **Correlation-Based Stability Filter** (Pearson + Spearman trên raw/diff/weekly, kiểm tra đồng dấu Train vs Val, giữ `K = 15–25` từ khóa ổn định nhất).
2. **Bù đắp thiếu YoY bằng Cửa sổ 52 Tuần & Multi-Scale Burst Score (`GTM-Transformer` + `Snapchat`):**
   - Tận dụng phát hiện vàng của *GTM-Transformer*: **kéo đủ 52 tuần Google Trends lùi về trước** để lấy chính xác đoạn **`lag 30–42 tuần` (cùng mùa năm ngoái)** — đây là nguồn YoY miễn phí độ phủ 100% cho mọi sản phẩm mới!
   - **Không đưa 52 số thô vào CatBoost** (tránh lỗi làm giảm hiệu năng như `Cat-MM-RNN+G`). Thay vào đó nén thành **6 chỉ số định lượng cô đọng**:
     1. `gt_yoy_window_level`: mức tìm kiếm trung bình ở cửa sổ `Target_Wear_Window` của năm trước (`lag 46–52 tuần` điều chỉnh theo lead-time 15 ngày).
     2. `gt_recent_4w_level`: độ nóng hiện tại 4 tuần gần nhất tại Mỹ.
     3. `gt_yoy_growth_ratio`: tỷ số `(4 tuần gần nhất năm nay) / (4 tuần cùng kỳ năm trước)` — đo xem năm nay trend này **đang lên hơn hay thoái trào hơn năm ngoái**.
     4. `gt_wow_growth`: tốc độ tăng trưởng tuần-qua-tuần (WoW).
     5. **`gt_multiscale_burst_score`** (công thức chính xác từ *Snapchat Eq. 1–4*):
        $$\text{lift}(N, t) = \frac{u(t)}{\frac{1}{N}\sum_{i=t-N+1}^{t} \max_{j=i-N+1}^{i} u(j)}, \qquad \text{burst}(t) = \frac{\sum_{N \in \{4, 8, 16\}} e^{-\lambda N}}{\sum_{N} \frac{e^{-\lambda N}}{\text{lift}(N, t)}}$$
        Dùng **Weighted Harmonic Mean** qua 3 cửa sổ `4w / 8w / 16w` để chỉ cho điểm cao khi xu hướng tăng bền vững ở mọi thang thời gian, tự loại bỏ spike ảo 1 tuần!
     6. `gt_seasonality_entropy` (từ *StreetStyle*): đo độ tập trung theo tháng của từ khóa (Entropy thấp = hàng thời vụ gắt cần canh đúng ngày; Entropy cao = hàng bán quanh năm evergreen).
3. **Động cơ Sinh Keyword 3 Chiều (`3-Way Actionable Keyword Strategy`):**
   - **Đầu vào (Upstream):** `research_query_keywords` dùng gọi Google Trends & Web Search.
   - **Đầu ra khi NÊN BÁN (`PRIORITY_TEST` / `TEST_WITH_SIZE_GUARD` / `TEST_SMALL`):** `tiktok_us_seo_keywords` (5–6 từ khóa tiếng Anh bản địa chuẩn tìm kiếm Mỹ theo đúng mùa sắp tới) + `pain_point_video_hooks` (2–3 câu hook giải quyết thẳng nỗi sợ hoàn hàng).
   - **Đầu ra khi LOẠI (`SKIP_RISK` / `HOLD_OFF_SEASON`):** `pivot_sourcing_keywords` (3 cụm từ khóa gợi ý team sourcing tìm mẫu thay thế đúng sóng đang lên, né đúng vùng Veto).

---

### Phương án 2 (P0 — Giải bài toán Đọc Bài viết Ngoài lấy Pain Point mà Input vẫn siêu gọn): `2-Cadence Market & Pain-Point Scout`
*Kế thừa trực tiếp từ: **Snapchat 4-Step Funnel** (`2604.27131v1.md`) + **KBT V3 Return Post-Mortem RAG**.*

#### Cơ chế kỹ thuật cụ thể
1. **Tách đôi 2 Nhịp Độ (`2-Cadence Decoupled Pipeline`):**
   - **Nhịp 1 (Chạy định kỳ 1 lần/tuần hoặc khi bấm nút "Cập nhật Trend"):**
     - **Market & Pain-Point Scout Agent** tự đọc 2 nguồn:
       - Nguồn nội bộ/tự thả: thư mục `C:\dataproduct\knowledge_base\` (team thả bài báo thời trang, báo cáo trend TikTok US, ghi chú thị trường dạng `.md`, `.txt`, `.pdf`).
       - Nguồn Internet tự động: Web Search API nhẹ (`Tavily` / `Serper.dev` — tìm thảo luận Reddit `r/femalefashionadvice`, `r/MidsizeFashion`, blog thời trang Mỹ, review tổng hợp) + Google Trends US.
     - Nén toàn bộ thành 1 file chuẩn hóa siêu gọn **`Agent/seasonal_trend_packs.json`** theo từng `(Cửa sổ 30 ngày tới × Danh mục)`, theo đúng cấu trúc **Bộ 3 không nhiễu (`Aspect → US Customer Pain Point → Visual Check & Video Hook`)**.
   - **Nhịp 2 (Chấm từng sản phẩm ở Tab 7 — Input giữ nguyên chỉ `Tên + Giá + Ảnh`):**
     - Hệ thống tự móc gói `seasonal_trend_packs.json` đúng ngày & danh mục ghép ngầm vào hồ sơ 360° (`0` ô nhập thêm, `0s` độ trễ).
     - **Adaptive On-Demand Search (Bước 2.5):** Chỉ khi sản phẩm rơi vào ngách mới chưa có tiền lệ (`novelty_assessment == NOVEL_NICHE_LOW_PRECEDENT`, `KNN sim < 0.22`), Agent mới tự sinh 2 query tìm nhanh bài viết đúng ngách đó trước khi chấm Bước 3!

---

### Phương án 3 (P1 — Nâng trần độ chính xác Cold-Start & Kinh tế Đơn vị): `MuQAR-Lite + Fashion-Forward Attributes + Isotonic Calibration`
*Kế thừa trực tiếp từ: **MuQAR** (`2204.04014v2.md`) + **Fashion Forward** (`1705.06394v3.md`) + **StreetStyle** (`1706.01869v1.md`).*

#### Cơ chế kỹ thuật cụ thể
1. **Nâng cấp Bước 0 VLM theo *Fashion Forward* & *MuQAR*:**
   - Giữ nguyên nguyên tắc vàng của *Fashion Forward*: **không dùng raw CNN embedding đứng riêng** (rất nhạy pose/nền), mà dùng **Semantic Visual Attributes** (đã có 50 cờ) + bổ sung **Structured Image Caption** (học theo *MuQAR* dùng OFA, ta dùng chính `DeepSeek-V4.1-Flash` ở Bước 0 sinh thêm mô tả cấu trúc vị trí chi tiết, vd: *"ruffled mock neck, sheer floral jacquard sleeves, opaque lined torso"* — vừa giúp KNN tìm mẫu chính xác hơn, vừa giúp kiểm tra lỗi xuyên thấu/cấn khóa).
2. **Quasi-Autoregression dạng Tabular (`QAR-Tabular [A + X]` theo *MuQAR*):**
   - Với mỗi sản phẩm mới, tính cặp tín hiệu xu hướng từ Google Trends + `Sổ đối chiếu` 5 tuần:
     - `[A]` (*Target Attribute Momentum*): trung bình `gt_multiscale_burst_score` và `gt_yoy_growth_ratio` của các thuộc tính sản phẩm đó mang (`Danh mục`, `Chất liệu`, `Dáng`, `Màu`).
     - `[X]` (*Exogenous Category Context*): tỷ trọng xu hướng tương đối so với các thuộc tính khác cùng ngành (đã loại bỏ chính thuộc tính `[A]` để chống leakage) → giúp mô hình biết thuộc tính này đang **cướp thị phần** hay **bị thay thế** bởi xu hướng khác trong ngành!
3. **Khám phá Phong cách Ẩn & Vòng đời Phong cách (`Multimodal NMF + EXP` theo *Fashion Forward*):**
   - Fit **Non-negative Matrix Factorization (NMF, `K = 15–20` styles)** **chỉ trên tập Train** lên ma trận nối `[50 Attributes ; Top TF-IDF Terms]` → mỗi sản phẩm có vector phân phối style $p(s_k \mid x)$ dễ diễn giải.
   - Theo dõi quỹ đạo tỷ trọng từng style theo tuần và dự báo bằng **Exponential Smoothing (1 tham số $\alpha$)** để tự động gắn nhãn vòng đời **`Trending / Classic / Out-of-fashion / Re-emerging`** hiển thị ngay trên Tab 5 và truyền vào Agent!
4. **Hiệu chỉnh Xác suất bằng Isotonic Regression (`StreetStyle`):**
   - Fit `sklearn.isotonic.IsotonicRegression(out_of_bounds='clip')` trên điểm OOF của `CatBoost` và `RuleFit` để chuyển điểm xếp hạng thành **xác suất `P_calibrated(Net Winner)` không bị bias**.
   - Nhờ có xác suất đã hiệu chỉnh chuẩn, ta tính được **Expected Profit USD** đáng tin cậy khi người dùng nhập `Giá vốn SHEIN`:
     $$\mathbb{E}[\text{Profit}] = P_{\text{cal}}(\text{Win}) \cdot \text{ExpectedNetOrders}_{\text{win}} \cdot \text{UnitMargin} - \text{ExpectedReturnLoss}$$
5. **Khử trùng lặp Ảnh Sản phẩm giữa các Shop SHEIN (`MovingFashion` Appendix A.1):**
   - Thêm bước **Perceptual Hash (`imagehash.phash`) + kiểm chứng hình học** cho các mẫu có ảnh để phát hiện bản clone khác tên hoàn toàn nhưng dùng chung 1 ảnh gốc SHEIN (bổ sung cho `fuzzy_dedup_candidates` hiện tại vốn chỉ so khớp theo chữ).

---

### Phương án 4 (P2 — Khi nâng cấp Tab 3 & có dữ liệu Traffic 7–30 ngày từ 4Seller / TikCRM): `TrendSpotter-KBT`
*Kế thừa trực tiếp từ: **TrendSpotter** (`trendspotter-forecasting-e-commerce-product-trends.md`).*

1. **Định nghĩa nhãn "Sản phẩm đang cất cánh" khách quan (Definition 3.1):**
   - Thay vì tự đặt ngưỡng tay `don >= 3`, khi có dữ liệu `views/clicks/orders` theo ngày, áp đúng 3 điều kiện lọc:
     - `C1`: trung bình 7 ngày gần nhất $\ge$ trung bình 30 ngày (chống báo ảo hàng mới restock/mở lại listing).
     - `C2`: tổng traffic/click tuần trước $\ge c_b$ (chống nhiễu low-volume từ 2 lên 4).
     - `C3`: tỷ lệ tăng trưởng vượt phân vị 90% Cauchy (`Q90`).
2. **Hàm Loss Bất Đối Xứng (`Asymmetric Quantile Loss L1 + L_q`):**
   - Trong hồi quy nhu cầu (`CatBoostRegressor` / `HistGBDT` / `1D-CNN`), dùng hàm loss phạt nặng hơn (`0.9` vs `0.1`) khi **dự báo thiếu đối với sản phẩm sắp nổ đơn** (tránh bỏ lỡ Winner) và khi **dự báo quá lố đối với sản phẩm ế** (tránh ôm hàng/đốt ads).
3. **Bổ sung Metric Kinh doanh `Early vs. Stale Event Coverage` + `Tracking Signal (TS)`:**
   - Đo cụ thể tỷ lệ sản phẩm dịp lễ được hệ thống khuyến nghị **trước lễ 2–4 tuần (Early)** so với tỷ lệ bị đề xuất **trễ hạn ship (Stale)** — mục tiêu kéo `Stale` xuống `< 5%` giống *TrendSpotter* (`-90%` đến `-95%`).
   - Báo cáo thêm **Tracking Signal (`TS`)** (từ *GTM-Transformer*) trên Tab 1 & Tab 3 để giám sát xem mô hình có đang bị thiên lệch dự báo quá lạc quan hay quá bi quan không (giữ $|TS| < 3.75$).
4. **NPMI Cross-Category / Cross-Attribute Expansion:**
   - Khi có lịch sử đồng mua/đồng xem của khách hàng, tính ma trận **NPMI** ($A_u = N^\top I_u$) để tự động đề xuất các ngách phụ kiện/sản phẩm bán kèm đang cộng hưởng với danh mục đang trend.

---

### Phương án 5 (P3 — Dài hạn khi tích hợp Crawl Video TikTok Viral US): `Social Video-to-SHEIN Radar`
*Kế thừa trực tiếp từ: **MovingFashion** (`2110.02627v4.md`) + **Snapchat** (`2604.27131v1.md`).*

- Khi KBT có luồng thu thập video thời trang nữ đang nổi trên TikTok US (tính theo **số lượng Creator đăng bài — Content Creation Signal** như *Snapchat* để tránh viewer-bias):
  - Lấy mẫu **`T = 10` frames tập trung vào 1/4 đầu (6 giây đầu)** của video theo phát hiện thực nghiệm của *MovingFashion*.
  - Dùng **Order-Invariant Multi-Frame Visual Matching** (CLIP/FashionCLIP + Attention Pooling bỏ qua thứ tự thời gian để miễn nhiễm cắt cảnh TikTok) đối chiếu với kho ảnh SHEIN/GeekBI → tự động phát hiện chính xác **mã SHEIN nào đang được nhiều KOC Mỹ mặc quay video nhất** trước khi nó kịp bão hòa trên TikTok Shop!

---

## 3. Những cạm bẫy từ Paper TUYỆT ĐỐI KHÔNG NÊN áp dụng máy móc cho KBT

| Cạm bẫy trong Paper | Vì sao không hợp với KBT hiện tại | Cách xử lý đúng của KBT |
|---|---|---|
| Train end-to-end **GTM-Transformer / Multimodal-T5 / ConvLSTM+X** trên 983 mẫu | Dữ liệu train các paper này từ `5.080` đến `14 triệu` mẫu; trên `983` mẫu, Deep Transformer cực kỳ dễ overfit & nhạy seed (chính *KeyTrend* cũng phải loại N-BEATS/TFT) | Giữ **`CatBoost + RuleFit + KNN`** làm xương sống định lượng; chuyển tín hiệu GT & ảnh thành **tabular/semantic features gọn** |
| Dùng **Raw CNN Embeddings** (`ResNet/VGG FC7`) trực tiếp vào mô hình | *Fashion Forward* chứng minh raw CNN làm sai số tệ hơn `-188%` đến `-1452%` vì nhạy tư thế người mẫu & background | Dùng **VLM Semantic Attributes (50 cờ) + Structured Visual Caption** ở Bước 0 |
| Nối **52 cột Google Trends thô** hoặc **Random Keywords** chưa lọc | *GTM-Transformer* (`Cat-MM-RNN+G`) và *KeyTrend* (`Random GT`) đều chứng minh làm **tệ hơn cả không dùng GT** | Nén thành **6 chỉ số cô đọng** (YoY lag 30–42w, Burst Score, Growth) + áp **Stability Filter** |
| Dùng **Autoregressive (AR) Decoding** cho dự báo cold-start nhiều tuần | *GTM-Transformer* chứng minh AR thua Non-AR `4.4%` WAPE do cộng dồn lỗi từ tuần 1 | Dùng **One-shot / Direct Forecasting** (dự báo trực tiếp cho từng horizon) |
| Chạy theo thuần **Doanh số / Clicks** như 9 paper mà quên **Hoàn hàng & Giá vốn** | Cả 9 paper đều không có `return_rate` và `cost`; trên TikTok Shop US bán nhiều mà hoàn `45%` (đầm Maxi/Xẻ tà/Voan) là **lỗ nặng** | Giữ cứng trục **Net Winner + Chốt 1 Veto + Return Post-Mortem RAG + Price Sweep + Break-even Economics** của KBT |

---

## 4. Kiến trúc Tổng thể Tối ưu Đề xuất (`KBT V4 Master Architecture`)

```text
====================================================================================
NHỊP NỀN ĐỊNH KỲ (1 lần/tuần — Không làm phức tạp input người dùng!)
====================================================================================
  [1] KeyTrend LLM Keyword Generator (Intermediate-Specificity, Dual-Geo US+Global)
         --> Query Google Trends 52w (Multiple Sampling)
         --> Tính 6 chỉ số: YoY (lag 30-42w), Recent 4w, YoY Ratio, WoW,
                            Snapchat Multi-Scale Burst Score, Entropy
  [2] Market & Pain-Point Scout (Web/Reddit Search + `knowledge_base/`)
         --> Nén thành bảng 3 cột: [Chi tiết -> Pain Point khách Mỹ -> Visual Check/Hook]
  [3] Fashion-Forward NMF (K=15-20 styles trên Train) + EXP Lifecycle Classifier
         --> Lưu toàn bộ vào `Agent/seasonal_trend_packs.json`
                                       |
=======================================+============================================
NHỊP CHẤM ĐIỂM TỪNG SẢN PHẨM / BATCH CSV (Input người dùng CHỈ CẦN: Tên + Giá + Ảnh)
====================================================================================
  [Bước 0] VLM Perception (`DeepSeek-V4.1-Flash` đọc Ảnh + Tên):
             • Điền Closed-Schema 50 Semantic Attributes (<= 7 cờ chủ đạo)
             • Sinh MuQAR-style Structured Visual Caption + Visual Search Keywords
             • Perceptual Hash kiểm tra trùng ảnh clone với 983 mẫu cũ
                                       |
                                       v
  [Bước 1 & 2] Quantitative Engine + Context RAG (~0.05s/mẫu):
             • Chốt 1: Statistical Veto Gate
             • Chốt 2: CatBoost + RuleFit + KNN (đã có QAR-Tabular GT [A+X] features)
             • Isotonic Regression Calibration --> P_cal(Net Winner) chuẩn xác suất
             • 5-Point Counterfactual Price Sweep + Break-Even Unit Economics
             • Return Post-Mortem RAG (`Sổ đối chiếu` + `Sheet 5c/6b`)
             • Tự động ghép `seasonal_trend_packs.json` theo (as_of + 15d, Danh mục)
             • (Chỉ khi KNN sim < 22%): Adaptive On-Demand Search tìm thêm 2-3 bài ngách mới
                                       |
                                       v
  [Bước 3] Dialectical Multimodal Closing Agent (Bull vs Bear):
             • Tổng hợp toàn bộ bằng chứng ML + Trend 52w + Pain Point ngoài + Soi ảnh
             • Xuất: Quyết định + Mốc giá tối ưu + Cảnh báo Size + Bộ Keyword 3 Chiều
                     (TikTok US SEO & Video Hooks nếu NÊN BÁN; Pivot Sourcing Keywords nếu BỎ)
```

---

## 5. Lộ trình Triển khai Theo Thứ tự Tối ưu (ROI cao nhất làm trước)

| Pha | Gói triển khai | Nguồn Paper | Điều kiện dữ liệu / API | Tác động kỳ vọng |
|---|---|---|---|---|
| **Pha 1 (Làm ngay — Tác động lớn nhất)** | 1. **KeyTrend + GTM 52w + Snapchat Burst**: module kéo & nén Google Trends US 52 tuần (lấy YoY `lag 30–42w` + `Multi-Scale Burst Score`) vào `seasonal_trend_packs.json`<br>2. **Knowledge Base & Pain-Point Compiler**: thư mục `knowledge_base/` + Web Search (`Tavily`/`Serper` hoặc fallback miễn phí)<br>3. **Động cơ Sinh Keyword 3 Chiều** ngay trên Tab 7 & Batch CSV | `pdf.md`, `2109.09824v6.md`, `2604.27131v1.md` | Dùng ngay `.env` hiện tại (+ `pytrends` / tùy chọn `TAVILY_API_KEY` free tier) | Giải quyết trực tiếp bài toán **Trend theo thời điểm, thiếu YoY, Pain Point khách Mỹ & sinh Keyword** mà giữ input siêu gọn |
| **Pha 2 (Nâng trần ML & Kinh tế)** | 1. **Isotonic Calibration** cho xác suất `Net Winner` của CatBoost/RuleFit<br>2. **Structured Visual Caption** (MuQAR-style) ở Bước 0 VLM<br>3. **Fashion-Forward NMF (15–20 styles) + EXP Lifecycle** trên Tab 5<br>4. **Perceptual Hash Image Dedup** chống clone ảnh<br>5. Thêm KPI **Tracking Signal (TS)** & **Early vs. Stale Coverage** | `2204.04014v2.md`, `1705.06394v3.md`, `1706.01869v1.md`, `2110.02627v4.md` | **100% dùng dữ liệu sẵn có**, không cần thêm API | Giảm sai lệch xác suất kinh tế, tăng độ chính xác KNN cho mẫu tên ngắn, chống clone ảnh |
| **Pha 3 (Khi có Log 4Seller 30 ngày)** | 1. Gán nhãn **TrendSpotter (Cauchy Q90 + C1/C2)** cho sản phẩm đang bán<br>2. **Asymmetric Loss (`L1 + L_q`)** cho mô hình dự báo Tab 3<br>3. **NPMI Category/Attribute Affinity** gợi ý mở rộng danh mục bán chéo | `trendspotter-*.md` | Log views/clicks/orders hàng ngày $\ge 30$ ngày từ 4Seller/TikCRM | Bắt sớm sản phẩm đang cất cánh sau 5–7 ngày mở bán, cắt hàng stale nhanh hơn |
| **Pha 4 (Mở rộng săn Trend TikTok)** | **Video-to-SHEIN Radar**: lấy 10 frames (ưu tiên 6 giây đầu) của video TikTok US đang nổi → khớp về mã SHEIN bằng Multi-Frame Attention Matching | `2110.02627v4.md`, `2604.27131v1.md` | Luồng crawl video TikTok US + kho ảnh SHEIN/GeekBI | Tự động phát hiện sản phẩm đang viral thực sự trên TikTok US trước đối thủ |
