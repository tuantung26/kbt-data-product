# Tổng hợp paper cho bài toán KBT: dự đoán sản phẩm bán chạy và lợi nhuận

**Phạm vi:** đọc toàn bộ 9 paper trong folder `paper`, gồm các section, bảng, hình/chú thích và appendix có thể trích xuất được.  
**Mục tiêu tổng hợp:** rút ra cách dùng ML, time-series, multimodal, trend detection và Agent cho bài toán KBT: **chọn sản phẩm nên bán, dự đoán nhu cầu và tối đa hóa lợi nhuận kỳ vọng**.

> **Kết luận ngắn:** Không có paper nào giải trọn vẹn bài toán “chọn sản phẩm đem lại lợi nhuận cao nhất”. Các paper chủ yếu giải từng mảnh: nhận diện style, cold-start sales/popularity, phát hiện trend, sinh keyword Google Trends hoặc nhận diện sản phẩm trong video. KBT nên kết hợp các mảnh này với dữ liệu giá vốn, phí, quảng cáo, tồn kho, hoàn/hủy và exposure để tạo một hệ thống demand + profit optimization.

---

## 1. `1705.06394v3.pdf` — Fashion Forward: Forecasting Visual Style in Fashion

### Thông tin bài báo

- **Tác giả:** Ziad Al-Halah, Rainer Stiefelhagen, Kristen Grauman.
- **Venue/năm:** ICCV 2017; bản arXiv v3 ghi ngày 09/08/2020.
- **Bài toán:** dự báo độ phổ biến của các **latent visual styles** trong thời trang trong horizon 1–2 năm, thay vì dự báo trực tiếp doanh số từng item.

### Dữ liệu

Ba tập Amazon do McAuley et al. cung cấp:

- Dresses: 19.582 sản phẩm, 55.956 giao dịch.
- Tops&Tees: 26.848 sản phẩm, 67.338 giao dịch.
- Shirts: 31.594 sản phẩm, 94.251 giao dịch.
- Tổng khoảng 80.000 sản phẩm, giai đoạn 01/2008–12/2013.
- Mỗi item có ảnh, mô tả ngắn, tags và ngày giao dịch.
- DeepFashion được dùng để pretrain attribute extractor: hơn 200.000 ảnh và 1.000 semantic attributes.

### Chia dữ liệu

- Train: 2008–2011.
- Validation: 2012.
- Test: 2013.
- Độ phân giải trajectory: theo tháng.
- Số latent styles mặc định `K=30`, thử khoảng `K=15–85`.

### Phương pháp

Pipeline gồm ba bước:

1. **Học visual attributes**
   - CNN kiểu AlexNet: 5 convolutional layers + 3 fully-connected layers + sigmoid.
   - Học 1.000 attributes từ DeepFashion.
   - Loss binary cross entropy, Adam, learning rate 0,001, weight decay 5e-4.
   - AUC trên held-out DeepFashion khoảng 83%.

2. **Phát hiện latent style**
   - Bayesian/online-MCMC NMF: `A ≈ W × H`.
   - `W`: xác suất attribute theo style.
   - `H`: xác suất style theo item.
   - Style là tổ hợp của nhiều attributes, không phải một tag đơn lẻ.
   - Có thể ghép visual attributes với text/tags bằng augmented matrix.

3. **Dự báo popularity trajectory**
   - Popularity của style ở tháng `t` là trung bình xác suất style trên các giao dịch tháng đó.
   - Dùng exponential smoothing:

```text
l_t = α y_t + (1 − α) l_(t−1)
```

   - `α` được chọn trên validation.

### Baseline và kết quả

Các baseline: mean, last, drift, AR, AR+seasonality, VAR, ARIMA, TLNN, FFNN.

| Dataset | Model tốt nhất | MAE | MAPE |
|---|---|---:|---:|
| Dresses | EXP | 0,0146 | 6,54 |
| Tops&Tees | EXP | 0,0145 | 5,36 |
| Shirts | EXP | 0,0088 | 3,16 |

EXP tốt hơn các model phức tạp. Seasonality và correlation giữa style không cải thiện ổn định, có thể vì chuỗi ngắn và số tham số lớn.

### Ablation biểu diễn

EXP được đánh giá bằng KL divergence giữa phân phối forecast và thực tế. So với Tags:

- Visual attributes cải thiện mạnh nhất.
- Attributes + Text đạt cải thiện khoảng 67–85% tùy dataset.
- Kết hợp Attributes + Tags + Text đạt cải thiện khoảng 68–85%.
- CNN feature chung như FC7/M3 kém hơn semantic attributes.

Top-10/25/50 attribute forecast giao nhau với ground truth khoảng 84–90%.

### Hạn chế và rủi ro leakage

- Dự báo style popularity, không dự báo doanh số, doanh thu hay lợi nhuận.
- Không có giá, discount, margin, quảng cáo, tồn kho.
- DeepFashion và Amazon khác domain, có nguy cơ domain shift.
- NMF/style vocabulary nếu fit trên toàn bộ giai đoạn có thể làm rò rỉ cấu trúc tương lai vào forecast quá khứ; production phải fit theo cutoff.
- Giao dịch phản ánh popularity của sản phẩm, category mix và marketing chứ không chỉ style.
- MAPE có thể không ổn định khi giá trị thực gần 0.

### Áp dụng cho KBT

Có thể dùng để:

- trích visual attributes từ ảnh sản phẩm;
- gộp các mẫu thành latent style cluster;
- tạo trajectory trend theo style/category;
- phát hiện style đang nổi, classic, outdated hoặc re-emerging;
- dùng style signal làm prior cho sản phẩm mới chưa có lịch sử.

Không thể dùng trực tiếp để tính lợi nhuận. KBT phải thêm giá bán, giá vốn, phí, ads, tồn kho, hoàn/hủy và forecast units/profit riêng.

---

## 2. `1706.01869v1.pdf` — StreetStyle: Exploring World-Wide Clothing Styles from Millions of Photos

### Thông tin và mục tiêu

- **Tác giả:** Kevin Matzen, Kavita Bala, Noah Snavely.
- **Năm:** 2017 preprint.
- **Bài toán:** khám phá attribute và latent style của quần áo từ ảnh Instagram/Flickr theo không gian và thời gian. Đây là paper về visual trend measurement, không phải sales forecasting.

### Dữ liệu

- Hơn 100 triệu ảnh Instagram từ 44 thành phố trên 6 châu lục.
- Flickr100M dùng để mở rộng phân bố địa lý.
- Lấy mẫu đều theo các cửa sổ 5 ngày từ 06/2013–06/2016.
- 37,7 triệu ảnh có person detection thành công.
- Sau crop/lọc còn khoảng 14,5 triệu ảnh người.
- Bộ gán nhãn STREETSTYLE-27K: 27.000 ảnh, 12 attributes, mỗi attribute có 5 annotator MTurk và chấp nhận khi 3/5 đồng ý.

### Attributes

Có các nhóm:

- jacket, collar, scarf, necktie, hat, glasses, multilayer;
- màu sắc;
- clothing category;
- sleeve length;
- neckline;
- pattern.

### Phương pháp

- Face++ và DPM detector tìm người/crop phần đầu và torso.
- GoogLeNet pretrained ImageNet, fine-tune multi-head attributes.
- Embedding 1.024 chiều từ layer áp chót.
- Mỗi attribute có một head riêng.
- L2-normalize embedding → PCA giữ 90% variance, còn khoảng 165 chiều.
- GMM covariance diagonal với 400 cluster để phát hiện style.
- Frequency của attributes/style được tính theo thành phố, tuần, tháng và quốc gia.
- Isotonic regression dùng để calibration xác suất attribute.

### Kết quả classifier

Accuracy / mean-class accuracy:

- Jacket: 0,869 / 0,848.
- Clothing category: 0,661 / 0,627.
- Sleeve: 0,794 / 0,788.
- Neckline: 0,831 / 0,766.
- Pattern: 0,853 / 0,772.
- Color: 0,688 / 0,568.
- Hat: 0,959 / 0,917.
- Glasses: 0,982 / 0,945.

Class imbalance làm accuracy thông thường dễ gây hiểu nhầm. Ví dụ necktie “No” dễ đoán hơn “Yes”, nên calibration và mean-class accuracy quan trọng.

### Quan sát trend

- Màu trắng tăng mạnh quanh tháng 9; màu đen có profile ngược và cao vào tháng 1.
- Đỏ giảm khoảng 1% theo năm nhưng có spike ở Halloween/Christmas/Chinese New Year.
- Bắc bán cầu có nhiều jacket hơn; seasonal profile đảo ở Nam bán cầu.
- Google Trends và Instagram có xu hướng tương tự ở một số attribute, nhưng Google thường phát hiện sớm hơn.
- Các cluster có tính địa phương như áo vàng ở Bogota mùa World Cup hoặc style khu vực Lagos/Singapore.

### Hạn chế và bias

- Instagram không đại diện cho dân số hay doanh số.
- Bias do platform, broadband, tuổi, văn hóa, khách du lịch và ảnh posed.
- Chỉ dùng upper body, bỏ qua nhiều thông tin của quần/váy.
- Detector/classifier và nhãn crowdsourcing có lỗi.
- GMM trên toàn bộ nhiều năm không được dùng trực tiếp cho prospective forecasting nếu không fit theo thời gian.
- Correlation với Google Trends chỉ mang tính mô tả, không chứng minh nhân quả.

### Áp dụng KBT

Dùng làm blueprint cho:

1. visual attribute extractor có calibration;
2. visual embedding cho product similarity;
3. GMM/NMF style clustering;
4. trend theo vùng/thời gian;
5. feature cold-start khi title chưa đủ thông tin.

Không xem social style frequency là sales/profit ground truth. Cần ghép visual signal với product sales, exposure, giá, stockout, margin và return risk.

---

## 3. `2109.09824v6.pdf` — Well Googled is Half Done: Multimodal Forecasting of New Fashion Product Sales with Image-based Google Trends

### Bài toán

Dự báo sales cho sản phẩm thời trang mới chưa có lịch sử, dùng:

- ảnh sản phẩm;
- category/color/fabric text;
- ngày phát hành;
- Google Trends.

Dự báo 12 tuần, tập trung đánh giá 6 tuần đầu để hỗ trợ sản xuất/tồn kho.

### Dữ liệu VISUELLE

- 5.577 sản phẩm mới.
- 6 seasons, 10/2016–12/2019.
- Nhà bán lẻ fast-fashion Nunalie, 100 cửa hàng.
- Mỗi item có chuỗi sales 12 tuần.
- Ảnh nền trắng, product-only.
- Category 27, color 10, fabric 58.
- Google Trends cho category/color/fabric trong 52 tuần trước release.

Điểm quan trọng: paper giả định 0–6 tuần đầu không discount, không pre-sale, không reorder và không stockout. Đây là giả định rất khó giữ nguyên tại KBT.

### Kiến trúc

- Image: ResNet-50 pretrained ImageNet → vector 2.048 chiều → projection.
- Text: BERT embeddings cho category/color/fabric → projection.
- Release date: embedding ngày/tuần/tháng/năm.
- Trend: chuỗi Google Trends 52×3 → projection + positional encoding → Transformer encoder với locality mask.
- Fusion image/text/date → product representation.
- Decoder cross-attention giữa product representation và trend representation.
- Output 12 tuần sales.
- Loss MSE, optimizer Adafactor.
- Non-autoregressive: dự báo toàn bộ curve cùng lúc.
- Biến thể GTM-Transformer** thêm FashionIQ shape attributes.

### Split và metric

- Chronological split tốt hơn random split:
  - 5.080 train;
  - 497 test gần nhất.
- Không nêu validation split rõ ràng.
- Metrics: WAPE, MAE, tracking signal, ERP/edit distance.

### Kết quả 6 tuần

| Model | WAPE | MAE |
|---|---:|---:|
| Attribute KNN | 59,8 | 32,7 |
| Image KNN | 62,2 | 34,0 |
| GBoosting | 64,1 | 35,0 |
| X-Att-RNN | 59,5 | 32,3 |
| GTM-Transformer | 55,2 | 30,2 |
| GTM-Transformer** | **54,2** | **29,6** |

Ablation cho thấy:

- Image là single modality tốt nhất.
- Trend là nguồn tín hiệu thứ hai.
- Text đơn lẻ yếu hơn.
- Image + text + trend tốt nhất.
- Thêm Google Trends vào image+text giảm WAPE khoảng 1,5 điểm phần trăm.
- Autoregressive variant kém hơn non-AR khoảng 4,4% trong bảng ablation.

### First-order inventory

GTM có MAE tích phân 6 tuần 262,3, tốt nhất so với các baseline. Paper quy đổi thành sai lệch chi phí khoảng 3,24 triệu USD trên giả định cost 25 USD/item, nhưng đây là inventory cost discrepancy, chưa phải profit.

### Hạn chế/leakage

- Chỉ một retailer ở Italy.
- Ảnh nền trắng, khác ảnh sản phẩm KBT/TikTok.
- Không có margin/profit.
- Tuần >6 chịu tác động của replenishment, discount và retirement.
- Không rõ normalization sales theo product có dùng toàn bộ series trước split hay không.
- Google Trends normalization/query time cần tái lập strict as-of.
- Không có validation protocol và CI.
- Text/tag có thể được chỉnh sau thời điểm forecast.

### Áp dụng KBT

Đây là paper sát nhất với cold-start KBT. Có thể dùng:

```text
ảnh + title/attributes + ngày đăng + giá + trend
→ forecast units 7/14/30 ngày
→ forecast return risk
→ optimizer profit
```

Phải bổ sung giá vốn, phí, ads, stock, traffic, channel, shop, lead time và returns. Đánh giá bằng chronological split, product/season holdout và profit metric.

---

## 4. `2110.02627v4.pdf` — MovingFashion: A Benchmark for the Video-to-Shop Challenge

### Bài toán

Video-to-shop retrieval: nối video social/e-commerce có người mặc sản phẩm với ảnh sản phẩm trong gallery. Không dự báo sales trực tiếp, nhưng là tiền đề để lấy visual trend signal từ TikTok/UGC.

### Dữ liệu

- 5,854 triệu annotated frames.
- 15.045 video-shop pairs.
- Khoảng 14,8K video.
- 190 video có nhiều item.
- 14 clothing classes theo DeepFashion2.
- Regular: 10.132 Net-A-Porter promo videos.
- Hard: 4.723 Instagram/TikTok videos nhiều nhiễu, nhiều người, occlusion, split-screen.
- Shop image thường nền trơn hoặc ảnh post/video.
- Split 90/10 theo class.
- Dedupe bằng perceptual hash + RANSAC/pixel difference.
- Blur faces.

### Phương pháp SEAM Match-RCNN

- Detector + single-frame matching head pretrained street-to-shop.
- Feature 256 chiều.
- Chọn pivot detection, propagate qua frames bằng matching score.
- Multi-frame Matching Head dùng Non-local Block self-attention giữa frames.
- Attention weights tổng hợp descriptor nhiều frame.
- Không nhấn mạnh temporal continuity vì video có shot change/zoom/pose.
- Test chọn 10 frames bằng Restricted Random Sampling phủ toàn video.

### Kết quả

Top-K accuracy trên MovingFashion:

- MaxConf: T1 0,29.
- AsymNet: T1 0,42.
- SEAM full: T1 **0,49**, T5 **0,80**, T10 **0,89**, T20 **0,94**.
- Regular: T1 0,55, T5 0,86, T10 0,94, T20 0,97.
- Hard: T1 0,30, T5 0,62, T10 0,76, T20 0,87.

Non-local block đóng góp lớn nhất trong ablation. Correlation giữa texture và kết quả retrieval có Spearman rho khoảng 0,72.

### Hạn chế và leakage

- Hard set giảm mạnh vì pose/background/occlusion.
- Dễ nhầm khi logo/texture phức tạp.
- Split pair có thể để cùng product xuất hiện train/test.
- Oracle-like GT tracklet localization trong đánh giá.
- Shop image thường paired trực tiếp với video nên retrieval dễ hơn prospective discovery.
- Top-K retrieval accuracy không phải sales/profit.

### Áp dụng KBT

Dùng để:

1. nhận diện mẫu trong video viral;
2. map video/creator/post về SKU;
3. tạo visual embedding;
4. đo số creator, video, engagement theo SKU;
5. bổ sung visual trend sớm cho cold-start.

Cần product-group split, dedupe creator/video, kiểm soát exposure, stockout và quảng cáo. Viral exposure không đồng nghĩa lợi nhuận.

---

## 5. `2204.04014v2.pdf` — Multimodal Quasi-Autoregression: Forecasting the Visual Popularity of New Fashion Products

### Bài toán

Forecast popularity của thiết kế garment mới, giúp designer/retailer giảm tồn. Popularity không phải revenue/margin/sales trực tiếp.

### Ý tưởng MuQAR

- FusionMLP xử lý visual, textual, categorical, date và demographic.
- QAR dùng chuỗi popularity của attributes thuộc sản phẩm (`A`) và exogenous attributes khác (`X`), theo logic NARX.
- Target attributes được zero khỏi X để chống leakage.
- QAR thử LSTM, Feedback-LSTM, CNN, ConvLSTM, Transformer, DA-RNN.
- Final forecast ghép FusionMLP và QAR.

### Dữ liệu

#### VISUELLE

- 5.577 garments.
- Chuỗi sales 12 tuần.
- Image, text, category/fabric/color, Google Trends.
- 5.080 train, 497 eval.

#### SHIFT15m

- 15.218.721 outfits.
- 193.574 users.
- 2.335.598 garments.
- 2010–2020.
- Likes được chia đều cho từng garment trong outfit — giả định mạnh.
- 10,72% sparse category series, có interpolation.

#### Mallzee

- 5.412.193 records, 571.333 products.
- 14 demographics, 22 category, 109 fine-grained attributes.
- Popularity được tạo từ likability × reachability.
- Category/attribute series sparse rồi được interpolation.

#### Amazon Home & Kitchen

- 3.002.786 samples sau filter.
- 965 category được gom thành 300 cluster TF-IDF K-means.
- Target là star rating, không phải sales.

### Evaluation

- Established products: nhiều record, dùng train.
- New products: chỉ xuất hiện một lần, dùng validation/test.
- Metrics: MAE, PCC, Binary Accuracy, Accuracy/AUC.
- VISUELLE có thêm WAPE.

### Kết quả

Trong VISUELLE input 52→6:

- FusionMLP text/image: WAPE 53,50–55,15.
- MuQAR tốt nhất: WAPE **52,63**, MAE **28,75**.
- Improvement báo cáo khoảng 4,65% WAPE và 4,8% MAE so với baseline mạnh.

Trong ablation:

- Visual-only tốt hơn text-only ở nhiều setup.
- Image + text tốt hơn từng modality.
- A+X có lợi tùy dataset, không ổn định.
- Không có QAR architecture thắng mọi dataset.

### Hạn chế/leakage

- Popularity target chịu ảnh hưởng exposure, ranking, user audience.
- Interpolation có thể tạo tín hiệu giả.
- Category series có thể dùng dữ liệu tương lai nếu không rebuild theo cutoff.
- SHIFT phân bổ likes đều cho garment là giả định không thực tế.
- Rating/like/popularity không phải profit.
- MSE/min-max có thể đánh giá thấp tail demand.

### Áp dụng KBT

Giữ kiến trúc:

```text
visual + text + category + date
+ target-group history
+ external trend
→ demand forecast
```

Nhưng thay popularity target bằng units, revenue, margin hoặc contribution profit. Dùng product/time blocked split và stockout-aware target.

---

## 6. `2604.27131v1.pdf` — LLM-Enhanced Topical Trend Detection at Snapchat

### Bài toán

Phát hiện emerging topical trends trong short-video social platform gần realtime, sau đó surface qua ranking/search. Không phải sales/profit forecasting.

### Dữ liệu

- Snapchat global short videos/Snaps.
- Paper không công bố số record, sampling, latency/cost hoặc ground-truth đầy đủ.
- Mỗi video có image frames, visual tags, ASR transcript, OCR, caption/hashtags.

### Pipeline

1. **Topic extraction**
   - BLIP2/CLIP tạo visual tags.
   - ASR, OCR, metadata text.
   - LLM sinh topic phrase/entity tự do.

2. **Burst detection**
   - Đếm unique users posting topic, tránh một user spam.
   - Dùng moving max và moving average baseline.
   - Tính lift nhiều scale:

```text
lift(N,t) = numuser(t) / mean_recent_max(N,t−1)
```

   - Weighted harmonic mean với trọng số giảm theo scale.
   - Loại topic dưới ngưỡng số unique users.

3. **Post-processing**
   - Sensitive/unsafe filter.
   - Generality filter loại topic quá chung.
   - Threshold thích nghi theo content type.
   - Canonicalization merge các biến thể semantic.

4. **Enrichment**
   - MLLM phân tích một tập representative videos nhỏ.
   - LLM viết summary/details/category/metadata.
   - Kết quả feed ranking/search.

### Kết quả

- Human review: 1.278 mẫu.
- Precision **92,8%**.
- Không báo cáo recall vì không có ground truth toàn cục.
- Threshold production khoảng 1,8 cho precision khoảng 92%.
- A/B online:
  - Spotlight story view US: +0,86%.
  - Non-friend story view time: +0,15%.
  - Content like rate: +11,5%.
  - Ranking timeliness: +1,89%.
  - Search timeliness: +2,38%.
  - Post abandonment: −1,28%.
  - Popular account open: +26%.

### Hạn chế

- Precision-only, không có recall/F1/absolute coverage.
- Viewer signal bị loại, nên posting trend không luôn phản ánh purchase intent.
- Bot/coordinated campaign/creator size vẫn gây bias.
- LLM/VLM hallucination, semantic merge lỗi, prompt drift và cultural bias.
- A/B gains không chứng minh topic score gây ra profit.
- Không có temporal holdout và chi tiết split đầy đủ.

### Áp dụng KBT

Có thể chuyển thành pipeline:

```text
video/social content
→ image/OCR/ASR/caption understanding
→ map topic về SKU/category
→ unique creator/post burst theo nhiều scale
→ canonicalize alias và loại spam
→ demand/profit model
```

Phải bổ sung viewer engagement, search, click, add-to-cart, conversion, price, discount, inventory, margin, returns và geography. Trend score chỉ là feature, không phải quyết định cuối.

---

## 7. `pdf.pdf` — KeyTrend: Automated Keyword Synthesis via LLMs for Demand Forecasting with Google Trends

### Bài toán

Tự động sinh keyword Google Trends cho dự báo nhu cầu e-commerce thay vì chọn keyword thủ công. Đây là demand forecasting cho shipment aggregate, không phải item-level profit.

### Dữ liệu

Bốn client logistics Canada:

| Dataset | Ngày | Shipments | Trung bình/ngày | Test |
|---|---:|---:|---:|---:|
| A — clothing | 408 | 117.165 | 291,5 | 82 ngày |
| B — cosmetics | 499 | 88.538 | 177,4 | 100 ngày |
| C — sporting equipment | 730 | 38.862 | 57,0 | 146 ngày |
| D — women clothing | 238 | 43.817 | 189,7 | 48 ngày |

Website catalog/title/description/category được dùng để sinh keyword. Wayback snapshots được dùng khi có thể để giảm current-content leakage.

### Pipeline

1. Product-focused LLM sinh khoảng 200 keyword/dataset.
2. Google Trends global và Canada.
3. Weekly GT forward-fill thành daily.
4. Tạo lag 1–4 tuần, growth WoW, calendar/season.
5. Chuẩn hóa bằng μ/σ train-only.
6. Correlation filter trên train:
   - Pearson/Spearman;
   - raw/difference/weekly aggregate;
   - lag 0–28 ngày;
   - yêu cầu cùng dấu train/validation;
   - chọn top K ổn định.
7. XGBoost train 60%, validate 20%, retrain 80%, test 20%.

### Kết quả

SMAPE thấp hơn là tốt hơn.

- XGB không GT: A 59,67; B 61,51; C 57,97; D 59,57.
- XGB + KeyTrend K25: A 55,07; B 56,28; C 55,64; D 59,29.
- Cải thiện: −4,60; −5,23; −2,33; −0,28 điểm phần trăm.
- KeyTrend thắng random keyword trong 11/12 ô sensitivity.
- K ổn định khoảng 15–30.
- K quá thấp thiếu signal, quá cao dễ nhiễu.

Baselines: Seasonal Naive, ETS, Chronos, TimesFM, XGB. Không model nào thắng mọi dataset:

- ETS tốt ở A.
- TimesFM tốt ở B/D.
- XGB+GT tốt ở C.
- TimesFM ổn định nhất qua nhiều dataset.

### Hạn chế/leakage

- Chỉ 4 dataset aggregate shipment, một forwarder Canada.
- Shipment không phải product units/revenue/profit.
- Chỉ một temporal split, không rolling-origin.
- Google Trends backfill/revision và forward-fill có thể tạo leakage hoặc autocorrelation giả.
- Keyword selection nhiều lần trên nhiều lag/K/geo có rủi ro data mining.
- LLM prompt/model drift.
- Geo và relative GT scale thay đổi.
- Không có causal claim.

### Áp dụng KBT

Dùng như external-demand module:

```text
product catalog
→ LLM/deterministic keyword candidates
→ GT as-of
→ lag/growth/season features
→ stability filter train/validation
→ model demand/profit
```

Phải filter theo category/market/channel, rolling retrain và so với no-GT/random-GT. Target KBT nên là units/profit, không phải shipment.

---

## 8. `3748522.3779842.pdf` — Multimodal-T5 Fusion Transformer for New Fashion Product Sales Forecasting

### Thông tin

- **Tác giả:** Saebom Lee, NamGyu Jung, Chang Choi.
- **Venue:** ACM SAC ’26, 23–27/03/2026.
- **Bài toán:** cold-start demand forecasting cho fast-fashion item mới, dự báo 6 tuần.

### Dữ liệu

- VISUELLE/Nunalie: 5.577 item, 6 seasons, 2016–2019.
- Text metadata: category, subcategory, color, fabric, season, brand, style.
- Front-view RGB background-removed image.
- Weekly sales/price/discount.
- Weekly Google Trends category/color/fabric.
- Giữ item có ít nhất 26 tuần sales history.
- Sales normalize per product.
- Trend align theo launch week, missing mean substitution/zero padding.

### Kiến trúc

Bốn modality: Trend, Temporal, Text, Texture.

1. Mỗi modality qua Transformer encoder + positional encoding.
2. Fuse Temporal–Text và Text–Texture.
3. Stage 2 fuse hai representation với residual `HTemporal + HText + HTexture`.
4. Fusion block: BatchNorm → Dense → ReLU → Dropout → Dense.
5. Nối HTrend.
6. Transformer decoder cross-attention → output 6 tuần.
7. Có AR decoder variant.

### Kết quả

| Model | Input 52, MAE/WAPE | Input 28, MAE/WAPE |
|---|---:|---:|
| M2TFM | 29,28 / 52,61 | 29,75 / 54,13 |
| M-T5 non-AR | 26,61 / 55,3 | 10,47 / 19,38 |
| M-T5 AR | **10,07 / 17,85** | **10,03 / 16,53** |

AR tốt hơn non-AR, nhưng bảng có bất thường rất lớn giữa input 52 và 28, đặc biệt WAPE/MAE non-AR. Cần xem đây là protocol khác, typo hay khác preprocessing trước khi tin mạnh vào con số.

### Hạn chế/leakage

- Random product 80/20, dễ optimistic nếu season/brand/category tương tự nằm ở cả hai bên.
- Không nêu validation, optimizer, learning rate, epoch, seed.
- “Up to 26 weeks” mâu thuẫn với thí nghiệm input 52.
- Sales normalization có thể dùng full series và leak scale tương lai.
- Không rõ trend availability tại forecast as-of.
- Ảnh controlled background, khác domain KBT.
- Không có modality ablation, CI, profit/inventory metric.

### Áp dụng KBT

Ý tưởng fusion hữu ích cho:

```text
image + title/attributes + price + release date + trend + early sales
→ demand 7/14/30 ngày
```

KBT phải thêm cost, fees, ads, stock, traffic, channel, supplier lead time và return risk; forecast profit riêng. Bắt buộc chronological split, product-season holdout và as-of normalization.

---

## 9. `trendspotter-forecasting-e-commerce-product-trends.pdf` — TrendSpotter

### Bài toán

Phát hiện, dự báo và surface sản phẩm trending hàng tuần. Trend dựa trên search-origin clicks, không phải trực tiếp purchase/profit.

### Trend definition

- Weekly click count `c_w(a,t)`.
- Growth ratio giữa tuần hiện tại và tuần trước.
- C1: previous-week avg clicks ≥ past-30d avg.
- C2: previous-week clicks ≥ baseline.
- C3: growth ≥ threshold τg, lấy từ 90th percentile conditional trên prior clicks.
- Fit click-growth Cauchy theo prior clicks.
- Loại rebound do stockout/restock và tiny-count growth.

### Data

- Khoảng 800K products.
- Khoảng 500 ngày signals.
- Sampling khoảng 1 triệu data points; positive trend ≤10%.
- Input: click/purchase history, moving mean/std, calendar, category/title.

### Model

TrendSpotter là 1D CNN kiểu InceptionTime:

- Conv1D kernels 1,3,7.
- Concatenate → BatchNorm → average pooling.
- Stacked residual modules.
- Future timestamp embeddings.
- Regression click growth hoặc classification trend probability.
- Regression loss: L1, quantile asymmetric loss, L1+Lq.
- Classification: BCE.

### Offline results

Metric PRAUC tương đối so với LSTM:

- Regression TrendSpotter L1+Lq: **+8,48**.
- Classification TrendSpotter: **+8,75**.
- XGBoost classification: +8,54.
- TST: +8,48.

Không có absolute PRAUC, CI hoặc threshold precision/recall đầy đủ.

### Online results

- Heuristic overlap với sản phẩm thực sự trending cùng tuần chỉ khoảng 10–12%.
- Statistical detector A/B: home sales +17 bps, search sales +42 bps.
- TrendSpotter vs control: sales all +14 bps, conversion all +14 bps trong một test 28 ngày ở India.
- CTR uplift được báo cáo khoảng +250 bps, nhưng click/CTR không đồng nghĩa profit.

### Personalization

- User-category interaction vector.
- Category affinity bằng NPMI.
- Top-K trending categories/products được surface theo user.

### Hạn chế/leakage

- Click chịu exposure, ranking, ad, placement, stock và price.
- Metadata/title có thể bị sửa sau timestamp.
- Threshold Cauchy/percentile phải fit rolling historical only.
- Exact train/validation/test disjointness không rõ; adjacent windows cùng ASIN có thể leak.
- A/B bị giới hạn trong 28 ngày và một market/event context.
- Không có profit/margin.

### Áp dụng KBT

Dùng để tạo label:

```text
bán chạy trong 7 ngày tới
= tăng trưởng tương đối cao + đủ baseline + không stockout
```

Thêm units, revenue, gross profit, return, availability, traffic, price và ads. Dùng asymmetric/quantile loss để ưu tiên không bỏ lỡ winner nhưng kiểm soát false positive. Metric nên là PRAUC tuyệt đối, Precision@K, Recall@K, calibration và profit@K.

---

# Tổng hợp so sánh 9 paper

| Paper | Bài toán chính | Input mạnh nhất | Output | Mức sát KBT |
|---|---|---|---|---|
| Fashion Forward | visual style forecast | ảnh + visual attributes + transactions | style popularity | Trung bình |
| StreetStyle | visual attribute/style discovery | social images + geo/time | attributes/style trends | Thấp–trung bình |
| Well Googled | cold-start sales | ảnh + text + date + Google Trends | 12-week sales | **Rất cao** |
| MovingFashion | video-to-shop retrieval | video frames + shop image | product retrieval | Bổ trợ |
| MuQAR | new-product popularity | visual/text/category/date + temporal attributes | popularity | Cao nhưng target proxy |
| Snapchat Trend | emerging topic detection | video + ASR + OCR + metadata | trend topic/burst | Bổ trợ trend |
| KeyTrend | keyword GT demand forecast | LLM keywords + GT + calendar | aggregate shipment | Cao cho external signal |
| Multimodal-T5 | cold-start fashion sales | trend + temporal sales + text + image | 6-week sales | Cao nhưng paper có bất thường |
| TrendSpotter | next-week trend | clicks + moving stats + calendar + metadata | trend probability/growth | Cao cho early signal |

---

# Kiến trúc đề xuất cho KBT

## 1. Data layer

Cần tạo snapshot theo:

```text
product_id × listing_id × shop_id × observed_at
```

Tối thiểu:

- title, category, attributes, image;
- price, discount, cost, fees;
- impressions, views, clicks, add-to-cart, conversion;
- orders, net orders, revenue;
- returns, cancels, reasons;
- stock availability/stockout;
- supplier/shop/lead time;
- ads;
- Google Trends/social trend;
- listing created/active/stopped time.

## 2. Feature/extraction layer

### Text/image

- LLM hoặc rule extraction cho category/attribute.
- Visual attribute classifier có calibration.
- Image/text embedding.
- Product identity/entity resolution.
- Fuzzy/embedding dedup nhưng giữ `product_design_id` và `listing_id` riêng.

### Style/trend

- NMF/GMM latent style.
- Category × price × attribute trajectories.
- Social/video product retrieval.
- Canonical topic/keyword consolidation.
- Unique creator/post burst và Google Trends.

### Time-series

- moving average/std;
- lag 1/7/14/28 ngày;
- growth WoW;
- season/event;
- listing age;
- stockout indicator;
- traffic → conversion decomposition.

## 3. Prediction layer

### Model A — Cold-start demand

Dùng khi sản phẩm chưa có hoặc có rất ít sales:

```text
image + text + category + price + date + style + GT/social trend
→ P(order ≥ threshold)
→ orders_7d/14d/30d
```

Baseline bắt buộc:

- category × price mean;
- KNN product similarity;
- Gradient Boosting/XGBoost;
- Seasonal Naive/ETS/TimesFM nếu có chuỗi nhóm.

### Model B — Product time-series

Dùng khi có đủ daily snapshots:

```text
past orders/traffic/conversion/price/stock
→ future demand
```

Dự báo theo hierarchy:

```text
shop total → category → attribute/price group → product
```

Không forecast riêng mã có chuỗi quá thưa.

### Model C — Trend detector

Tạo label next-week trend theo:

- growth tương đối;
- baseline clicks/orders đủ lớn;
- loại stockout/relist rebound;
- threshold fit historical only.

Dùng classification/ranking với asymmetric loss nếu ưu tiên bắt winner.

### Model D — Return/cancel risk

Đây là model phụ, không phải objective chính:

- p_return;
- p_cancel;
- size/quality risk;
- supplier risk;
- cohort maturity.

### Model E — Profit optimizer

```text
expected_successful_orders
= expected_orders × (1 − p_return − p_cancel)

expected_profit
= successful_orders × (price − cost − fees − fulfillment)
− returns × return_cost
− ad_cost
− holding/markdown_cost
```

Chạy nhiều kịch bản:

```text
product × source × price × quantity × horizon
```

Output:

- recommended price;
- test quantity;
- scale quantity;
- expected profit base/downside/upside;
- confidence;
- stop/scale condition.

## 4. Agent layer

Agent làm:

- điều phối tool/model;
- kiểm tra data freshness/coverage;
- đọc dossier evidence;
- canonicalize product/topic;
- giải thích recommendation;
- nêu uncertainty và missing data;
- hỏi người dùng;
- ghi decision log.

Agent không tự:

- bịa số;
- thay prediction bằng reasoning;
- gọi click là profit;
- tự mua hàng/publish listing/spend ads;
- dùng outcome hậu kiểm trong dossier tiền bán.

## 5. Quyết định portfolio

- `SCALE`: chỉ khi economics đầy đủ và model đã qua nhiều time-split.
- `TEST`: upside tốt nhưng uncertainty còn cao.
- `HOLD`: cần thêm data/ảnh/traffic/giá.
- `SKIP`: expected profit âm hoặc rủi ro supply cao.
- `FIX_LISTING`: demand signal tốt nhưng conversion/size/listing yếu.
- `SWITCH_SOURCE`: cùng design có shop khác contribution tốt hơn.

---

# Kế hoạch thực nghiệm cho KBT

## Phase 1 — Baseline không multimodal

- Dùng current 5c + features title/category/price.
- Benchmark category×price, KNN, GBDT.
- Product holdout chỉ đo cold-start.
- Báo cáo ROC-AUC, PR-AUC, MAE, WAPE, Precision@K, net orders captured.

## Phase 2 — Tạo daily snapshot

- Thu thập product×day orders, traffic, price, stock, listing status.
- Tạo target 7/14/30 ngày.
- Dùng chronological rolling split.
- Purge overlap giữa train/test windows.

## Phase 3 — Thêm external signals

- KeyTrend cho Google Trends.
- TrendSpotter-style burst từ search/click/social.
- Snapchat-style canonical topic + unique creator/post.
- So sánh no-GT, random-GT và selected-GT.

## Phase 4 — Thêm ảnh/video

- Image embedding + calibrated attributes.
- MovingFashion-style retrieval từ video về SKU.
- Dedupe creator/video/product.
- Kiểm tra product-group split.

## Phase 5 — Demand/profit

- Train demand model.
- Train return/cancel risk model.
- Bổ sung cost/fee/ads/holding cost.
- Chạy optimizer price/quantity/portfolio.
- Đánh giá `actual_profit@K`, `profit per capital`, `uplift vs current selection`.

## Phase 6 — Controlled online test

- 70% ngân sách: model winner.
- 20%: candidate tương tự winner.
- 10%: exploration trend mới.
- Có control group theo cách chọn hiện tại.
- Ghi decision/outcome ở 7/14/30 ngày.

---

# Checklist chống leakage bắt buộc

1. Mọi feature phải có `as_of_timestamp`.
2. Không dùng metadata/title/price/catalog được sửa sau cutoff.
3. Google Trends phải có lịch sử truy xuất và geo/query rõ ràng.
4. Threshold trend/percentile phải fit trên quá khứ, không fit toàn data.
5. Normalization phải train-only.
6. NMF/GMM/style vocabulary phải fit theo train cutoff.
7. Không để cùng product design/ảnh clone nằm ở train và test.
8. Time-series split phải purge overlapping forecast windows.
9. Stockout/relist/reorder phải được đánh dấu, không coi demand thấp là product kém.
10. Viewer clicks/likes phải tách khỏi units sold/profit.
11. Agent dossier tiền bán không được chứa `actual_orders`, `actual_label` hoặc future return.
12. VLM/LLM phải lưu model version, prompt hash, temperature và input hash.
13. Không dùng display score đã clamp để sort hoặc phân bổ vốn.
14. Paper result không được chuyển trực tiếp thành expected profit nếu chưa có cost/fee/margin.

---

# Kết luận cuối

Ba paper sát nhất với KBT:

1. **Well Googled is Half Done** — kiến trúc cold-start multimodal + Google Trends và chronological evaluation.
2. **MuQAR** — kết hợp visual/text/category/date với temporal attribute popularity.
3. **TrendSpotter** — phát hiện sản phẩm sắp trending bằng growth tương đối, baseline và asymmetric loss.

Các paper bổ trợ quan trọng:

- Fashion Forward/StreetStyle: visual attributes và latent style trend.
- MovingFashion: map video/social content về product/SKU.
- KeyTrend: tự động sinh và lọc keyword Google Trends.
- Snapchat Trend: burst/topic canonicalization ở production scale.
- Multimodal-T5: fusion nhiều modality cho cold-start, nhưng cần kiểm tra các bất thường trong protocol/kết quả.

Kiến trúc phù hợp nhất cho KBT là:

```text
catalog + image/video + sales + traffic + price + stock + trend
→ canonical product/style/topic layer
→ cold-start ML + hierarchical time-series + trend detector
→ return/cancel risk
→ price/source/quantity profit optimizer
→ Agent evidence/explanation
→ SCALE / TEST / HOLD / SKIP
→ online experiment + decision log + retrain
```

Mục tiêu cuối cùng không phải “dự đoán nhiều đơn nhất”, cũng không phải “ít hoàn nhất”, mà là:

```text
chọn đúng sản phẩm
× đúng giá
× đúng nguồn
× đúng số lượng
→ lợi nhuận kỳ vọng cao nhất dưới ràng buộc vốn và rủi ro
```
