# Tài liệu Kỹ thuật Toàn diện: Xử lý Dữ liệu, Hệ thống Thuật toán & Lộ trình Cải tiến (KBT Product Recommendation V2)

Tài liệu này lưu trữ toàn bộ quy trình xử lý dữ liệu, thiết kế đặc trưng (Feature Engineering), chi tiết toán học và siêu tham số của tất cả thuật toán đang vận hành trong `C:\dataproduct`, cùng các hướng cải tiến tiếp theo.

---

## 1. Tổng quan Bài toán & Kiểm kê Dữ liệu Gốc

### 1.1. Bối cảnh nghiệp vụ
- **Mô hình kinh doanh**: Tuyển chọn sản phẩm thời trang nữ từ **SHEIN US** để đăng bán trên **TikTok Shop US**.
- **Mục tiêu cốt lõi**:
  1. **Với mẫu mới chưa từng bán (Cold-Start)**: Dự đoán mẫu nào có khả năng trở thành sản phẩm bán tốt và giữ được đơn ròng sau hoàn/hủy (**Recommend**), mẫu nào chắc chắn bán kém hoặc rủi ro hoàn cao (**Không nên bán / Chặn sớm**).
  2. **Với cấp độ dòng hàng**: Rút ra các **Công thức sản phẩm** và **Luật IF–THEN (Rule-Base)** minh bạch để đội ngũ seller đi săn hàng đúng ngách, đúng tầm giá.
  3. **Với mẫu đã đang bán**: Dự báo nhu cầu & rủi ro hoàn 60 ngày tới, phân loại rõ 4 hành động (**Đẩy mạnh Scale · Sửa listing/bảng size · Đổi shop thay thế · Cắt bỏ**).

### 1.2. Dữ liệu nguồn trong `C:\dataproduct`
- `KBT_Bao_cao_2026-12-21.xlsx` (và bản snapshot hôm trước `2026-12-20.xlsx`):
  - Sheet `5c. Theo mã + tick`: **1.221 dòng mã SHEIN** (2.570 đơn, 545 hoàn, 117 hủy), gồm `ma_shein`, `ten` (tên tiếng Anh), `gia_ban_tb`, `don`, `hoan`, `huy`, `don_du_han`, `hoan_du_han`, 12 cột nhóm lý do hoàn, `giao_p50`, `giao_p90`, `tick_tu_don`.
  - Sheet `Điểm shop SHEIN` (130 shop), `3. Lệch SHEIN vs khách` (132 mã), `2. Cảnh báo sớm` (19 mã), `Shop thay thế` (24 dòng), `Sổ đối chiếu` (663 sự kiện hoàn/hủy có `ngay_dat` từ `2026-10-12` đến `2026-12-20`).
- `KBT_Phan_tich_2026-12-21_0911.xlsx`:
  - Sheet `Dữ liệu backtest`: **110 dòng theo 9 mốc thời gian (`moc`)** từ `2026-06-29` đến `2026-10-19`, chứa số liệu trước mốc (`don`, `hoan`, `huy`, `prior`) và 60 ngày sau mốc (`don_sau`, `hoan_sau`, `thuc_te_sau`).
- `KBT_Diem_shop_SHEIN_2026-12-21_0911 (2).xlsx`: bản chi tiết chấm điểm nhà cung cấp SHEIN.

### 1.3. Đặc tính phân phối dữ liệu (Đuôi dài & Bẫy hoàn cao)
- Phân phối số đơn cực lệch (Pareto / Long-tail): trên 1.169 mã sạch (`gia_ban_tb > 0`), trung vị chỉ là **1 đơn/mã** (`65,9%` mã chỉ bán đúng 1 đơn; `18,0%` bán 2 đơn; chỉ `16,1%` đạt $\ge 3$ đơn và `7,6%` đạt $\ge 5$ đơn).
- Tỷ lệ hoàn toàn tập cao (**~21,5% trên SKU, ~25,8% trên mẫu thiết kế có đơn đủ hạn**), đơn hoàn về trễ (~35 ngày).

---

## 2. Toàn bộ Quy trình Xử lý Dữ liệu & Chống Rò rỉ (Data Processing Pipeline)

Toàn bộ bước xử lý được cài đặt đồng bộ trong `recommend_engine.py` và `rule_model.py`.

### Bước 2.1. Làm sạch cơ bản
1. Chuyển kiểu số (`pd.to_numeric(..., errors='coerce').fillna(0)`) cho `don`, `hoan`, `huy`, `gia_ban_tb`, `don_du_han`, `hoan_du_han`, `giao_p50`, `giao_p90`.
2. Loại bỏ 52 mã có `gia_ban_tb <= 0` hoặc thiếu tên sản phẩm; chuẩn hóa `id` (`ma_shein` bỏ đuôi `.0`) và khử trùng lặp `ma_shein` → thu được **1.169 mã SKU sạch**.

### Bước 2.2. Gộp cụm sản phẩm đăng trùng tên (`Title-Cluster Deduplication`)
- **Vấn đề phát hiện trong dữ liệu gốc**: Trong 1.169 mã SKU chỉ có **983 tên sản phẩm duy nhất** — có tới **320 mã SKU (27,4%) đăng trùng tên** trên 134 mẫu thiết kế (do nghiệp vụ nhân bản `clone-to-shops` khi một mẫu bán tốt), dẫn tới **39 mẫu thiết kế bị mâu thuẫn nhãn trực tiếp** (cùng một tên sản phẩm vừa có mã $\ge 3$ đơn, vừa có mã $1$ đơn).
- **Cách xử lý**:
  1. Chuẩn hóa tên thiết kế: `norm_name = ten.strip().lower()` và gộp khoảng trắng thừa.
  2. Sắp xếp SKU giảm dần theo `don` để giữ `id` của SKU chủ lực làm mã đại diện.
  3. Cộng gộp theo `norm_name` về **983 mẫu thiết kế gốc**:
     - $\text{don} = \sum \text{don}_k$, $\text{hoan} = \sum \text{hoan}_k$, $\text{huy} = \sum \text{huy}_k$
     - $\text{don\_du\_han} = \sum \text{don\_du\_han}_k$, $\text{hoan\_du\_han} = \sum \text{hoan\_du\_han}_k$
     - Giá bán trung bình gia quyền theo đơn:
       $$\text{gia\_ban\_tb} = \frac{\sum (\text{don}_k \times \text{gia\_ban\_tb}_k)}{\max(1, \sum \text{don}_k)}$$
     - Đơn ròng thực giữ:
       $$\text{don\_rong} = \max(0, \text{don} - \text{hoan} - \text{huy})$$

### Bước 2.3. Quy tắc Chống rò rỉ dữ liệu (Zero-Leakage Rules)
Khi dự đoán Cold-Start (sản phẩm mới chưa bán), hệ thống **cấm tuyệt đối** việc đưa các biến sau vào ma trận đặc trưng $X$:
1. Mọi biến kết quả bán/hoàn/giao hàng: `don`, `hoan`, `huy`, `don_rong`, `don_du_han`, `hoan_du_han`, `giao_p50`, `giao_p90`, `tick_tu_don`, 12 cột lý do hoàn, cảnh báo sớm.
2. **`sku_count` (`so_ma_cung_ten`)**: vì hành vi nhân bản ra nhiều SKU là *hệ quả* sau khi mẫu đã bán chạy.
3. **`has_shop` / `mall_id` / `diem_shop` trong workbook hiện tại**: kiểm định thống kê cho thấy trong file Excel hiện có, `mall_id` chỉ được ghi ở các bảng hậu kiểm hoàn/đối chiếu (`Sổ đối chiếu`, `3. Lệch SHEIN vs khách`), khiến nhóm có `mall_id` có tỷ lệ $\ge 3$ đơn cao gấp ~4 lần nhóm không có (`46,0%` vs `12,1%` — *Survivorship / Selection Bias*). Do đó các biến shop chỉ được phép dùng ở **Bảng hành động cho mã đã đang bán (Tab 3)**, bị loại hoàn toàn khỏi Cold-Start (Tab 1 & Tab 4).

### Bước 2.4. Thiết kế Biến mục tiêu (`Net Winner` vs `Bẫy hoàn cao`)
Thay vì học theo tổng đơn thô `don >= 3` (vốn chứa **71/199 = 35,7%** mẫu bán được đơn nhưng hoàn rất cao gây lỗ), hệ thống dùng tỷ lệ hoàn làm mượt **Empirical Bayes**:
$$\text{ret\_eb}_i = \frac{\text{hoan\_du\_han}_i + 5 \cdot r_0}{\text{don\_du\_han}_i + 5}$$
(với $r_0 \approx 25{,}8\%$ là tỷ lệ hoàn nền trên các đơn đủ hạn). Từ đó chia 983 mẫu thiết kế thành 3 lớp rõ bản chất kinh doanh:
1. **`Net Winner` (`y_net_winner = 1`)**: $\text{don} \ge 3 \;\land\; \text{don\_rong} \ge 2 \;\land\; \text{ret\_eb} < 28\%$ (**128 mẫu = 13,0%**).
2. **`Bẫy hoàn cao` (`y_return_trap = 1`)**: $\text{don} \ge 3$ nhưng không đạt chuẩn `Net Winner` (**71 mẫu = 7,2%**).
3. **`Không nên bán` (`0`)**: $\text{don} \le 2$ (**784 mẫu = 79,8%**).

Ngoài ra tính thêm chỉ số **Lợi nhuận ròng proxy** để đánh giá chất lượng xếp hạng:
$$\text{net\_profit\_proxy}_i = \max\big(0,\; 0{,}35 \cdot \text{don\_rong}_i \cdot \text{gia\_ban\_tb}_i - 0{,}15 \cdot \text{hoan}_i \cdot \text{gia\_ban\_tb}_i\big)$$

### Bước 2.5. Chia tập Train / Test & Out-of-Fold (OOF)
- **Cold-Start & Rule-Base**: Chia phân tầng (Stratified theo 3 lớp trên với `seed = 42`) thành đúng **100 mẫu thiết kế Test** (13 `Net Winner`, 7 `Bẫy hoàn cao`, 80 `Đơn thấp`, tổng **192 đơn ròng**) và **883 mẫu thiết kế Train**. Nhờ Bước 2.2, **0% tên sản phẩm trùng nhau** giữa Train và Test.
- **Time-Series Backtest**: Chia theo mốc thời gian thực (`moc <= 2026-09-21`: 7 mốc đầu = **77 dòng Train**; `moc >= 2026-10-05`: 2 mốc tương lai cuối = **33 dòng Test**).
- Mọi đặc trưng thống kê có sử dụng nhãn trên tập Train đều được tính bằng **5-Fold Stratified Out-of-Fold (OOF)** hoặc **Leave-One-Out** để mô hình cây không học thuộc lòng nhãn Train.

---

## 3. Hệ thống Trích xuất Đặc trưng (Feature Engineering)

Từ 2 thông tin tiền bán hàng duy nhất có ở 100% sản phẩm là **`ten` (tiếng Anh)** và **`gia_ban_tb`**, hệ thống sinh các nhóm đặc trưng sau:

1. **Phân loại Danh mục (`danh_muc` — 14 nhóm)**:
   - Quét regex theo thứ tự ưu tiên từ đặc thù đến tổng quát: *Trang trí/quà → Hóa trang → Đồ bơi → Jumpsuit/romper → Định hình (shapewear) → Bodysuit → Nội y/đồ ngủ → Bộ đồ (set) → Váy liền → Chân váy → Quần → Áo → Phụ kiện → Khác*.
2. **Thương hiệu listing (`thuong_hieu`) & Màu sắc (`mau_trong_ten`)**:
   - Tách token in hoa $\ge 3$ ký tự ở 2 từ đầu tên sản phẩm (loại trừ từ khóa chung như `WOMEN`, `SEXY`, `PLUS`, `NEW`…).
   - Bắt 20 màu tiếng Anh cơ bản (`black`, `white`, `red`, `green`, `pink`, `burgundy`, `champagne`…).
3. **46 Cờ thuộc tính thời trang đa nhãn (`flag_cols`)**:
   - Chia làm 6 chiều: **Dịp sử dụng** (8 cờ), **Chất liệu** (10 cờ), **Phong cách** (9 cờ), **Dáng / chi tiết** (10 cờ), **Độ dài** (3 cờ), **Tay / cổ áo** (10 cờ), kèm `plus_size`, `so_mon` (số món trong bộ `2pcs`, `4-piece`…), `so_tu_ten`, `n_flags`.
4. **Chuẩn hóa từ đồng nghĩa thời trang (`clean_text` — Fashion Synonym Grouping)**:
   - Gắn thêm 9 thẻ ngữ nghĩa chuẩn hóa vào văn bản đã bỏ tên brand (`sem_sparkle`, `sem_party`, `sem_bodycon`, `sem_costume`, `sem_sheer`, `sem_intimate`, `sem_formal`, `sem_knit`, `sem_basic`) để gom các từ cùng trường nghĩa (vd. `sequin / glitter / rhinestone / shimmer` → `sem_sparkle`).
5. **Đặc trưng Giá tương đối theo Ngành hàng**:
   - `khoang_gia` (7 bậc: `<15`, `15–25`, `25–35`, `35–45`, `45–60`, `60–80`, `≥80`), `log_price = log(1 + gia_ban_tb)`.
   - `price_rel_cat`: tỷ số `gia_ban_tb` chia cho giá trung vị của chính `danh_muc` đó trên tập Train.
   - `price_z_cat`: điểm chuẩn hóa Z-score của `log_price` bên trong từng `danh_muc` (giúp mô hình hiểu \$38 là *đắt* với Nội y nhưng là *rẻ* với Váy dạ hội).
6. **Biến tương tác phân loại 2 chiều (`2-Way Categorical Interactions`)**:
   - `dm_x_kg` (`danh_muc | khoang_gia`), `dm_x_mat` (`danh_muc | chất liệu chính`), `dm_x_dip` (`danh_muc | dịp chính`), cùng mã hóa OOF Empirical Bayes `brand_eb_net` và `dmkg_eb_nw`.
7. **Biểu diễn Văn bản Đa cấp độ (Word + Char N-gram TF-IDF → SVD + Supervised Ridge + Cosine KNN)**:
   - Kết hợp **Word TF-IDF** (`1–2 gram`, `max_features=1400`, `sublinear_tf=True`) và **Character-WB TF-IDF** (`3–5 char gram`, `max_features=1800`) chỉ fit trên tập Train.
   - Rút gọn 24 chiều bằng **TruncatedSVD**.
   - Huấn luyện **2 mô hình Ridge Regression OOF** (`alpha=6.0` và `alpha=10.0`) chiếu thẳng ma trận chữ 3.200 chiều thành 2 điểm số ngữ nghĩa: `ridge_net_text` (tiềm năng đơn ròng) và `ridge_ret_text` (nguy cơ hoàn từ chữ trong tên).
   - **Cosine Similarity KNN ($K = 15$)** kết hợp độ giống chữ, độ gần giá và cùng danh mục:
     $$\text{Sim}(i, j) = \big(0{,}65 \cos_{\text{word}} + 0{,}35 \cos_{\text{char}}\big) \times \Big(0{,}70 + 0{,}20\,e^{-0{,}35|\log p_i - \log p_j|} + 0{,}10\,\mathbb{I}[\text{dm}_i = \text{dm}_j]\Big)$$
     Trích 4 biến láng giềng (dùng leave-one-out trên Train): `knn_net_logdon`, `knn_nw_prob`, `knn_ret_eb`, `knn_sim`.

---

## 4. Chi tiết Tất cả các Thuật toán Đã Sử dụng

### 4.1. Phễu 2 Chốt V2 cho Cold-Start (`recommend_engine.py` — Tab 1)

Kiến trúc bất đối xứng tách bài toán thành **Chốt chặn loại trừ cứng** và **Bộ xếp hạng đa góc nhìn 2 nhánh**:

#### Chốt 1 — High-Precision Statistical Veto Gate (Cổng loại trừ sớm)
- Tự động quét mọi thuộc tính đơn và cặp 2 thuộc tính trên 883 mẫu Train.
- Giữ lại các luật có **độ phủ lớn nhưng gần như không có `Net Winner` nào**:
  - Luật 1 điều kiện: $n_{\text{train}} \ge 19$ và $\text{Net Winner} = 0$.
  - Luật 2 điều kiện: $n_{\text{train}} \ge 19$ và $\text{Net Winner} = 0$ (hoặc $n_{\text{train}} \ge 45$ và $\text{Net Winner} \le 1$).
- Kết quả tìm được 7 luật chặn lớn; trên 100 mẫu Test chặn sớm 16 mẫu với độ chính xác không phải Net Winner đạt **87,5% (14/16)**. Mẫu dính Veto bị gắn cờ `veto_flag = 1` và chịu hệ số phạt `× 0.18` ở điểm cuối để không lọt vào Top Recommend.

#### Chốt 2 — Two-Head Multi-View Ranker (5-Fold Stratified Ensemble)
- **Nhánh A — Dự báo sức bán ròng (chỉ huấn luyện cây trên các mẫu Train không bị Chốt 1 Veto để tập trung phân giải vùng tiềm năng)**:
  1. **CatBoostClassifier** (`iterations=320`, `learning_rate=0.035`, `depth=5`, `l2_leaf_reg=8.0`, `auto_class_weights='SqrtBalanced'`): nhận trực tiếp 7 cột `cat_features` và cột văn bản `text_features=['clean_text']` (tự sinh đặc trưng BoW/BM25/Target-Statistics bên trong cây đối xứng). Dự đoán $P(\text{Net Winner})$.
  2. **CatBoostRegressor** (`iterations=320`, `learning_rate=0.035`, `depth=5`, `l2_leaf_reg=8.0`): học mục tiêu đơn ròng có phạt hoàn $\log\big(1 + \text{don\_rong} \cdot \mathbb{I}[\text{ret\_eb} < 0{,}30] + 0{,}2\,\text{don\_rong} \cdot \mathbb{I}[\text{ret\_eb} \ge 0{,}30]\big)$.
  3. **RuleFit L2-Logistic Classifier** (`LogisticRegression(C=0.12, class_weight='balanced')`): học trên ma trận các luật tổ hợp 1–2 điều kiện có Lift Empirical Bayes $\ge 1{,}25\times$ hoặc $\le 0{,}78\times$.
  - Ghép chuẩn hóa phân vị `[2%, 98%]` (`norm01`):
    $$\text{HeadA}_i = 0{,}35\,\text{norm01}(p_{\text{CB\_cls}}) + 0{,}25\,\text{norm01}(\hat{y}_{\text{CB\_reg}}) + 0{,}40\,\text{norm01}(p_{\text{RuleFit}})$$

- **Nhánh B — Dự báo rủi ro hoàn trước khi bán ($\hat{r}_i$)**:
  - Kết hợp 70% **CatBoostRegressor** (`iterations=240`, `depth=4`, `l2_leaf_reg=10.0`, học mục tiêu `ret_eb` trên toàn bộ Train) + 30% **Semantic Ridge Return** (`ridge_ret_text`).

- **Hàm hợp nhất điểm Phễu 2 Chốt V2 (quy về thang `0–100`)**:
  $$\text{RawScore}_i = \text{HeadA}_i \times \text{clip}(1 - 0{,}75\,\hat{r}_i,\; 0{,}30,\; 1{,}0) \times \begin{cases} 0{,}18 & \text{nếu dính Chốt 1 Veto} \\ 1{,}00 & \text{ngược lại} \end{cases}$$

- **Hiệu năng kiểm chứng trên 100 mẫu thiết kế Test (100% không leak)**:
  - **ROC-AUC (`Net Winner`)**: **0,728** (vs GBDT 1 tầng cũ `0,622`).
  - **Spearman (Đơn ròng)**: **0,318** (gấp **5,4×** GBDT 1 tầng cũ `0,059`).
  - **Top 10 Recommend**: trúng **5/10 = 50% `Net Winner` (Lift 3,85×)**, gom **37,5% tổng đơn ròng** (vs GBDT cũ `7,3%`). Riêng Top 5 đầu bảng trúng **4/5 (80%) `Net Winner`**.
  - **Top 15 Recommend**: trúng **6/15 = 40% `Net Winner` (Lift 3,08×)**, gom **43,2% tổng đơn ròng (83/192 đơn)**.
  - **Top 20 Recommend**: bắt **7/13 (53,8%) tổng số `Net Winner`**, gom **47,9% tổng đơn ròng**.

---

### 4.2. Khai phá & Chấm điểm Công thức sản phẩm (`recommend_engine.py` — Tab 2)
- Quét 3 họ công thức có $n_{\text{train}} \ge 7$: `Danh mục × Khoảng giá`, `Danh mục × Thuộc tính`, và `Thương hiệu listing`.
- Dùng **Empirical Bayes Smoothing** cho cả đơn ròng trung bình (`prior m = 8`) và tỷ lệ hoàn (`prior m = 12`):
  $$\text{NetEB}_g = \frac{\sum_{i \in g} \text{don\_rong}_i + 8\,\mu_{\text{net}}}{n_g + 8}, \qquad \text{Lift}_g = \frac{\text{NetEB}_g}{\mu_{\text{net}}}$$
- Điểm công thức: $\text{Raw}_g = \text{Lift}_g \times \max(0{,}2,\; 1 - 1{,}1\,\text{RetEB}_g) \times (0{,}85 + 0{,}15 \min(1, n_g/20))$, chuẩn hóa về `0–100`.
- Phân loại: `Nên săn / Nên bán` ($\text{Lift} \ge 1{,}25$ và $\text{RetEB} \le 26{,}5\%$), `Nên tránh` ($\text{Lift} \le 0{,}78$ hoặc $\text{RetEB} \ge 31\%$), còn lại `Trung tính`.

---

### 4.3. Dự báo Chuỗi thời gian 60 ngày & Bảng Hành động (`recommend_engine.py` — Tab 3)
- **Dự báo 60 ngày tới (Time-Split 7 mốc Train → 2 mốc tương lai Test)**:
  - Dùng **HistGradientBoostingRegressor** (`learning_rate=0.04`, `max_leaf_nodes=7`, `min_samples_leaf=8`, `l2_regularization=5.0`, `max_iter=120`, `categorical_features=['danh_muc']`).
  - Đầu vào tại mốc $t$: `don`, `log_don_prev`, `hoan`, `huy`, `hoan_rate_prev`, `huy_rate_prev`, `prior`, `month`, `gia_ban_tb`, `danh_muc`, `reviewNum`, `diem_shein_bayes`, `log_mallSold`, `shop_tuoi_nam`.
  - Kết quả trên 2 mốc tương lai (33 dòng): MAE nhu cầu giảm **57%** (**8,05 đơn** vs Naive **18,55 đơn**); MAE hoàn đạt **5,0 điểm %** (vs Naive **7,2 điểm %**); ROC-AUC cảnh báo hoàn $\ge 20\%$ đạt **1,000**.
- **Bảng hành động cho 192 mã đang bán**:
  1. **Đổi shop thay thế**: có mặt trong `Shop thay thế` với `chenh_so_hien_tai > 0`.
  2. **Cắt bỏ / Không nên bán**: Cảnh báo sớm mức `Đỏ`, hoặc `ret_eb >= 33%` (không phải lỗi size), hoặc `Shop hạng D` kèm `ret_eb >= 25%`.
  3. **Sửa listing / bảng size**: `don >= 5`, `ret_eb >= 22%` và tỷ trọng hoàn do `Size nhỏ + Size to >= 35%` (hoặc bị đánh dấu `Nghi lỗi LISTING`).
  4. **Nên đẩy mạnh (Scale)**: `don >= 5`, `ret_eb < 22%`, không thuộc Shop hạng D.
  5. **Theo dõi thêm**: các mã còn lại đang tích lũy đơn.

---

### 4.4. Rút luật Trắng IF–THEN (`rule_model.py` — Tab 4)
Chạy trên cùng **983 mẫu thiết kế gốc** với **130 đặc trưng nhị phân tiền bán hàng** (gồm khoảng giá + danh mục + brand + màu + 46 thuộc tính + độ dài tên/số món/plus size):
1. **Decision Tree (CART `max_depth=4`, `min_samples_leaf=18`, `class_weight='balanced'`)**: duyệt từ gốc xuống từng nút lá để xuất mệnh đề `IF ... VÀ ... THEN ...` không chồng chéo (ROC-AUC **0,650**).
2. **Subgroup Rule Mining + RuleFit**:
   - Quét mọi luật 1 điều kiện và cặp 2 điều kiện có $n_{\text{train}} \ge 10$, tính tỷ lệ `Net Winner` Empirical Bayes (`prior m = 8`), tách **Luật dương (+)** ($\text{Lift}_{\text{EB}} \ge 1{,}25$) và **Luật âm (−)** ($\text{Lift}_{\text{EB}} \le 0{,}78$).
   - Đưa ma trận luật vào **LogisticRegression L2 (`C = 0.12`, `class_weight='balanced'`)** → đạt **ROC-AUC = 0,719**, **Accuracy = 82%**, Top 15 gom **33,3% tổng đơn ròng** (Lift **2,22×**).

---

### 4.5. Phân tích Dịch chuyển Xu thế theo Thời gian (`recommend_engine.py` — Tab 5)
- Gom 663 sự kiện trong `Sổ đối chiếu` theo tuần đặt hàng (`W-SUN`, 10 tuần từ `2026-10-12` đến `2026-12-20`).
- Chuẩn hóa sang **Tỷ trọng % trong tuần** ($\text{Share}_{c, w} = n_{c, w} / \sum_{c'} n_{c', w}$) để triệt tiêu hiện tượng giảm số lượng thô ở các tuần gần ngày báo cáo do đơn hoàn cần ~35 ngày mới quay về.
- So sánh tỷ trọng 5 tuần đầu vs 5 tuần cuối ($\Delta = \text{Share}_{\text{cuối}} - \text{Share}_{\text{đầu}}$): gắn nhãn `Đang lên ↑` ($\Delta \ge +1{,}5$ đ%), `Đang giảm ↓` ($\Delta \le -1{,}5$ đ%), `Ổn định →`.

---

## 5. Còn Điều gì Có thể Cải thiện Tiếp? (Lộ trình V3)

### Nhóm A — Cải thiện thêm ngay trên thuật toán & dữ liệu hiện có
1. **Khử trùng lặp mờ (Fuzzy / Semantic Deduplication thay vì chỉ khớp tên 100%)**:
   - Hiện mới gộp các SKU có tên giống hệt 100%. Thực tế khi clone listing, seller thường đổi tên thương hiệu đầu dòng hoặc đảo vài từ (ví dụ mã `529222900` xuất hiện với 2 tên khác nhau `VERLEIN Deep V-Neck...` và `VELORA Semi-Sheer...`). Gộp cụm theo Cosine Similarity văn bản đã bỏ brand (`> 0.88`) + chênh lệch giá `< 15%` sẽ làm sạch triệt để các bản clone biến thể.
2. **Đánh giá & chọn trọng số bằng Repeated Cross-Validation toàn tập (10×5-Fold trên cả 983 mẫu)**:
   - Một tập Test 100 mẫu chỉ có 13 `Net Winner` nên dao động ngẫu nhiên 1–2 mẫu cũng làm lệch chỉ số. Đánh giá OOF trên toàn bộ 983 mẫu (và học trọng số ghép ensemble bằng Nested CV / Stacking) sẽ ổn định hơn gán trọng số cố định.
3. **Nhân hệ số "Độ nóng mùa vụ hiện tại" (Dynamic Seasonal Prior từ Tab 5 vào Tab 1)**:
   - Điểm Cold-Start hiện phản ánh sức bán trung bình của cả quý (nên vẫn chấm điểm cao cho đồ *Hóa trang Halloween* dựa trên đỉnh tháng 10). Nhân điểm V2 với hệ số xu thế 4 tuần gần nhất sẽ tự động hạ nhóm *đã qua mùa* (Halloween) và đẩy nhóm *đang vào sóng* (Váy tiệc / Lễ cuối năm / Valentine).
4. **Tách đôi mô hình Rủi ro hoàn (Head B) thành "Hoàn do Lỗi chất lượng/Shop" vs "Hoàn do Lệch size"**:
   - Sản phẩm dự báo bán rất chạy nhưng dễ lệch size không nên bị phạt chìm điểm như hàng kém chất lượng, mà nên được giữ ở nhóm Recommend kèm nhãn cảnh báo *"Cần đo & ghi rõ Size Chart Mỹ khi đăng"*.
5. **Tối ưu trực tiếp hàm mục tiêu Xếp hạng (`CatBoost YetiRank` / `PairLogitPairwise`) + Nhúng câu Pretrained (`bge-small-en`)**:
   - Thay hàm loss phân loại/hồi quy bằng hàm loss xếp hạng theo bậc `net_profit_proxy`, tập trung tối đa độ chính xác cho Top 5–10 vị trí đầu bảng.

### Nhóm B — Đột phá khỏi trần thông tin (Bổ sung Tín hiệu Mới & Multimodal Agent)
6. **Đưa Thị giác Ảnh sản phẩm vào mô hình (`FashionCLIP` / `FashionSigLIP`)**:
   - Thời trang nữ trên TikTok Shop quyết định phần lớn bằng thị giác (độ bắt sáng, phom dáng, màu thật trên ảnh). Tải ảnh đại diện theo `ma_shein` và trích vector ảnh ghép vào Chốt 2 sẽ phân biệt được những mẫu có tên và giá giống nhau nhưng độ cuốn hút thị giác khác hẳn nhau.
7. **Ghép "3 cột mồi lửa" có sẵn trong hệ sinh thái công cụ KBT**:
   - **Tốc độ bán trên SHEIN US (`ban_7_ngay`, `ban_30_ngay` từ GeekBI)**: tín hiệu thị trường Mỹ bên ngoài mạnh nhất cho bài toán chọn mẫu mới.
   - **Phễu hiển thị & tuổi listing (`impressions`, `ctr`, `add-to-cart`, `listingCreatedAt` từ 4Seller Compass 7 ngày)**: tách biệt hoàn toàn *"mẫu đăng lâu nhiều view nhưng không ai mua"* khỏi *"mẫu mới đăng chưa được phân phối view"*.
   - **`mall_id` đầy đủ cho 100% mã ngay từ khâu lấy nguồn**: biến điểm/hạng shop SHEIN thành đặc trưng đầu vào hợp lệ không bị thiên lệch chọn mẫu.
8. **Phễu Hybrid với Multimodal Agent ở vòng chốt cuối *(ĐÃ TRIỂN KHAI TẠI `Agent/` — Tab 6)***:
   - **Cấu trúc code**: `Agent/dossier_builder.py`, `Agent/multimodal_judge.py`, `Agent/agent_pipeline.py`.
   - **Luồng 3 tầng**:
     1. *Tầng 1*: Lọc bỏ các mẫu dính Chốt 1 Veto (154 mẫu toàn tập) + **Khử trùng lặp mờ bỏ tên Brand** (Jaccard $\ge 0{,}78$ hoặc SequenceMatcher $\ge 0{,}85$ kèm giá lệch $\le 22\%$, gộp thêm 55 bản clone khác brand).
     2. *Tầng 2*: Xếp hạng bằng điểm liên tục không cắt trần (`raw_rank_score`) để lấy **Top 25 ứng viên sạch**, lắp hồ sơ bằng chứng 360° (điểm V2, tách tỷ trọng hoàn lệch size `pred_size_share_pct` vs chất lượng, luật IF–THEN khớp, công thức khớp, 2 mẫu KNN lịch sử, xu thế 5 tuần, kiểm tra hạn ship ~10 ngày so với lịch lễ Mỹ từ ngày `as_of`, và ảnh tại `Agent/images/<id>.jpg`). Tuyệt đối ẩn kết quả thực tế (`actual_orders`, `actual_label`) khỏi Agent.
     3. *Tầng 3*: **Multimodal Agent** (chạy trực tiếp với **Gemini / OpenAI VLM** khi đặt `GEMINI_API_KEY` / `OPENAI_API_KEY` + ảnh sản phẩm, hoặc chạy **Structured Evidence Agent** tái lập offline) điều chỉnh `agent_delta ∈ [-18, +10]`, gắn nhãn hành động (`PRIORITY_TEST`, `TEST_WITH_SIZE_GUARD`, `TEST_SMALL`, `HOLD_OFF_SEASON`, `SKIP_RISK`) và áp trần đa dạng hóa (`max 4 mẫu/danh mục`, `max 2 mẫu/brand`) để chốt **Top 10 cuối cùng**.
   - **Kết quả hậu kiểm trên 100 mẫu thiết kế Test**:
     - Khi chạy **Heuristic Offline (`structured_evidence_agent`)**: đạt **5/10 (50%, Lift 3,85×) `Net Winner`**, gom **37,5% tổng đơn ròng**, loại bỏ Bẫy hoàn cao từ 1 xuống **0**.
     - Khi chạy **Infer LLM thật 100% mù đáp án (`llm_blind_subagent_inference` trên hồ sơ đã ẩn mã ID `HOLD_01..25`)**: nâng tỷ lệ trúng lên **6/10 (60,0%, Lift 4,62×) `Net Winner`**, gom **77/192 = 40,1% tổng đơn ròng (Lift 4,01×)** và giữ **0 Bẫy hoàn cao** (nhờ LLM phát hiện luật âm chuyên biệt `Bodysuit + Ren: 0/18` để loại bỏ bẫy điểm ML `#563103406`, loại bỏ `#59714051` trái mùa Halloween giá cao, và kéo mẫu `#560721904` từ hạng ML #15 có KNN twin `0,98` lên hạng #7 — thực tế đạt 5 đơn ròng / 6 đơn).
9. **Chiến lược vận hành 2 Pha (Ngày 0 Lọc Rác → Ngày 5–7 Bắt Sóng Sớm)**:
   - Ngày 0 dùng Chốt 1 Veto + Công thức sản phẩm để chặn ~30–35% mẫu xấu trước khi đăng; sau 5–7 ngày mở bán dùng mô hình chuỗi thời gian đọc tín hiệu `CTR + giỏ hàng + đơn đầu tiên` để quyết định nhân bản (`clone-to-shops`) hay gỡ bỏ thu hồi slot.


10. **Kiến trúc Live Infer & Batch Infer V3 — "2-Pass VLM Sandwich + Return Post-Mortem RAG + Price Sweep" *(ĐÃ TRIỂN KHAI — Tab 7 & `live_infer_server.py` / `Agent/batch_infer_csv.py`)***:
    - **Bước 0 — VLM Multimodal Perception (`extract_visual_features_vlm`)**: Đọc `Ảnh + Tên` theo từ điển đóng (`13 Danh mục`, `20 Màu`, `50 cờ thuộc tính`, khống chế trần $\le 7$ cờ chủ đạo để không gây lệch phân phối `n_flags`) + sinh `visual_search_keywords` nạp thẳng vào `CatBoost + RuleFit + KNN` (giải quyết triệt để các tiêu đề cụt/thiếu chất liệu, cổ áo, phom dáng).
    - **Return Post-Mortem RAG (`live_context_rag_v3.pkl`)**: Tự động tổng hợp 12 nhóm nguyên nhân hoàn (`Sheet 5c`), điểm nóng lệch size (`Sheet 6b`) và trích nguyên văn phàn nàn tiếng Anh của khách Mỹ từ `Sổ đối chiếu` (663 dòng) trên 15 mẫu KNN gần nhất.
    - **Counterfactual Price-Sensitivity Sweep**: Quét tự động 5 mốc giá quanh giá dự kiến / dải giá gốc để phát hiện vách đá Veto và gợi ý mốc giá bán tối ưu + trần giá nhập SHEIN hòa vốn (`Unit Economics`).
    - **Dialectical Bull-vs-Bear Rubric + OOD Novelty Guard + Episodic Memory (`Agent/lessons_memory.json`)**: Bắt buộc Agent lập luận đối kháng 2 mặt (`bull_case_vi` vs `bear_case_vi`), cảnh báo khi độ tương đồng KNN $< 20\%$ (ngách mới chưa có tiền lệ) và nạp động bài học thực chiến theo từng ngành hàng.


---

## 6. Kiến trúc V4 (Đề xuất) — Giải quyết Bài toán Trend theo Thời điểm, Dữ liệu YoY Hạn hẹp, Bài viết Pain Point & Sinh Keyword 3 Chiều

### 6.1. Bối cảnh & Nút thắt cần giải quyết
- **Thời trang TikTok Shop US biến động mạnh theo tuần/dịp lễ:** đứng ở thời điểm `as_of`, do mất ~10–15 ngày vận chuyển sang Mỹ + lên video/camp, sản phẩm phải đánh đúng **cửa sổ mặc thực tế (`Target_Wear_Window = as_of + 15~20 ngày`)**.
- **Dữ liệu cùng kỳ năm trước (YoY) của công ty hạn hẹp:** ít mã lịch sử ở cùng tháng năm ngoái, đồng thời micro-trend thời trang thay đổi giữa các năm.
- **Cần thêm nguồn bài viết/thảo luận bên ngoài** (Reddit, blog thời trang Mỹ, review tổng hợp, Google Trends US) để nắm **pain point thật sự** của khách hàng Mỹ.
- **Ràng buộc vận hành:** **KHÔNG được làm phình input của người dùng** (người chấm mẫu vẫn chỉ nhập tối giản `Tên + Giá + Ảnh`) và không nhồi nguyên văn bài báo dài vào từng lượt infer gây chậm, tốn token và nhiễu ngữ cảnh.
- **Yêu cầu đầu ra hành động:** ngoài phán quyết bán/bỏ, Agent phải sinh được **Keyword** phục vụ tìm kiếm, tối ưu SEO listing hoặc chuyển hướng sourcing khi cần.

### 6.2. Kiến trúc Tách Đôi 2 Nhịp Độ (`2-Cadence Decoupled Architecture`)

```text
[NHỊP 1: ĐỊNH KỲ TUẦN/THÁNG — Chạy 1 lần, dùng chung cho hàng trăm mẫu]
  (as_of + 15~20 ngày) ──► (1) US Retail & Weather Lead-Time Calendar (cố định)
                       ──► (2) Data YoY công ty gom cấp Thuộc tính × Tháng (Empirical Bayes)
                       ──► (3) Market Scout Agent: Web/Reddit/Google Trends + `knowledge_base/`
                                         │
                                         ▼
                        [Trend & Pain-Point Compiler Agent]
                     Lưu cache gọn: `Agent/seasonal_trend_packs.json`
            (Độ nóng mùa vụ + Micro-trends + Bảng Pain-Point 3 cột + Seed Keywords)
                                         │
=========================================┼=========================================
                                         │ (Tự động ghép ngầm theo Ngày + Danh mục)
[NHỊP 2: CHẤM TỪNG SẢN PHẨM — Input người dùng GIỮ NGUYÊN: Tên + Giá + Ảnh]
  Ảnh + Tên + Giá ──► Bước 0: VLM đọc Ảnh điền Feature + từ khóa thị giác
                  ──► Bước 1–2: Model ML V2 + Price Sweep + Sổ đối chiếu RAG
                  ──► Bước 2.5 (Adaptive RAG — chỉ bật khi mẫu Lạ / KNN sim < 22%):
                               Tự sinh 2–3 Query tìm thêm bài viết ngách hẹp (~3s)
                  ──► Bước 3: Closing Agent (Hồ sơ ML + Trend Pack + Pain Points)
                                         │
                                         ▼
                      [PHÁN QUYẾT + BỘ KEYWORD HÀNH ĐỘNG 3 CHIỀU]
```

### 6.3. Cơ chế xử lý 4 thành phần cốt lõi

1. **Bù đắp dữ liệu YoY hạn hẹp bằng Phân tầng 3 Lớp (`Hierarchical Seasonal Prior`):**
   - **Lớp 1 — Lịch bán lẻ & khí hậu Mỹ có trừ hao Lead-time (`as_of + 15~20 ngày`):** tự động xác định cửa sổ mua sắm kế tiếp (vd. cuối tháng 12 → đánh sóng *Valentine 14/2*, *Galentine's*, *Winter Layering*, *Resort tránh rét*; cắt thẳng đồ Noel/NYE đã trễ ship).
   - **Lớp 2 — Data YoY nội bộ gom ở cấp `Thuộc tính vật lý × Tháng`:** gom theo `Chất liệu × Độ dài tay × Dáng` thay vì theo từng mã SKU rời rạc; áp dụng làm mượt Empirical Bayes — tháng nào tập nội bộ có $< 20$ mẫu thì tự hạ trọng số về $0$ để tránh học nhiễu từ mẫu nhỏ.
   - **Lớp 3 — Tín hiệu thị trường Mỹ thời gian thực (`External Trend Proxy`):** kết hợp Google Trends US (tốc độ tăng tìm kiếm 30 ngày) và các bài tổng hợp trend năm hiện tại để xác định biến thể/màu sắc/phom dáng nào đang lên ngôi năm nay.

2. **Chuẩn hóa bài viết ngoài thành Bảng Pain Point 3 Cột (`Aspect → Pain Point → Check/Fix`):**
   - Nguồn dữ liệu: tự động qua Search API nhẹ (`Tavily` / `Serper.dev` cho Reddit `r/femalefashionadvice`, `r/MidsizeFashion`, blog thời trang US) + thư mục **`knowledge_base/`** để team thả trực tiếp bài báo, báo cáo trend TikTok US (`.md`, `.txt`, `.pdf`).
   - Không đưa văn bản thô dài vào prompt chấm mẫu; `Compiler Agent` nén trước thành bộ 3 cấu trúc:
     - *Chi tiết thiết kế* (vd: `Satin Camisole`, `Mesh Mock-Neck`, `Ruched Bodycon Mini`)
     - *Pain point thật của khách Mỹ* (vd: lộ nội y/nhăn khi ship xa, cổ lưới cứng gây ngứa, váy mini quá ngắn khi ngồi với chiều cao nữ Mỹ)
     - *Tiêu chí kiểm chứng trên ảnh & Hook hóa giải trên listing/video*.

3. **Giữ Input siêu gọn bằng Tìm kiếm Thích ứng (`Adaptive On-Demand RAG`):**
   - ~85% sản phẩm thuộc danh mục quen thuộc dùng ngay `seasonal_trend_packs.json` đã nén sẵn (`0` ô nhập thêm, `0s` độ trễ tìm kiếm).
   - Chỉ khi gặp mẫu thuộc ngách mới chưa có tiền lệ (`novelty_assessment == NOVEL_NICHE_LOW_PRECEDENT`, `top_knn_similarity < 0.22`), Bước 2.5 mới tự động sinh truy vấn tìm nhanh 2–3 bài viết/review đúng ngách đó trước khi Bước 3 chốt phán quyết.

4. **Động cơ Sinh Keyword Hành động 3 Chiều (`3-Way Keyword Strategy`):**
   - **Khi NÊN TEST (`PRIORITY_TEST` / `TEST_WITH_SIZE_GUARD` / `TEST_SMALL`):** xuất `TikTok US Listing SEO Keywords` (5–6 cụm từ khóa chuẩn tiếng Anh bản địa theo mùa sắp tới, thay thế tên dịch máy của SHEIN) + `Pain-Point Killer Video Hooks` (vd. `"double-lined bust"`, `"non-itchy stretchy mesh"`, `"true to US size"`).
   - **Khi BỊ LOẠI (`SKIP_RISK` / `HOLD_OFF_SEASON`):** xuất `Pivot Sourcing Keywords` — 3 cụm từ khóa gợi ý để team sourcing tìm ngay mẫu thay thế cùng phân khúc nhưng né được bẫy Veto/hoàn cao và khớp đúng sóng thời điểm.
   - **Khi thiếu dữ liệu ngách mới:** xuất `Market Research Queries` để hệ thống hoặc nhân sự tra cứu nhanh trên Google / Reddit / TikTok Creative Center.

### 6.4. Lộ trình triển khai 3 bước gọn nhẹ
- **Bước A (Không cần thêm API ngoài):** xây `US Seasonal Lead-Time Calendar` 12 tháng + thư mục `knowledge_base/` (kèm bộ Pain Point nền thời trang nữ US) + nâng cấp đầu ra Agent thêm khối `keyword_strategy` 3 chiều.
- **Bước B (Tự động cập nhật bài viết Internet):** tích hợp Search API (`TAVILY_API_KEY` hoặc `SERPER_API_KEY` trong `.env`, có fallback không cần key) + nút **"Cập nhật Gói Trend & Pain-Point Thời Điểm"** trên Dashboard.
- **Bước C (Khi bổ sung file Excel đơn cũ các năm trước):** tạo thư mục `historical_yoy/` để tự động tính hệ số mùa vụ cấp `Thuộc tính × Tuần/Tháng` bằng Empirical Bayes nạp vào Lớp 2.
