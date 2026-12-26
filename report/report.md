# BÁO CÁO KẾT QUẢ CÔNG VIỆC
## Tìm hiểu Quy trình Vận hành & Xây dựng Hệ thống Dự báo Chọn hàng (`KBT-TrendPulse`)

- **Ngày báo cáo:** 26/12/2026
- **Phạm vi công việc:** Tìm hiểu toàn bộ quy trình bán hàng từ SHEIN US qua TikTok Shop US, cách vận hành & list hàng lên các shop, phân tích pain point của quy trình; từ đó xây dựng hệ thống phân tích & dự báo chọn hàng (`KBT-TrendPulse`) và kiểm thử triển khai thực tế trên **Shop số 73** và **Shop số 89**.
- **Trạng thái tổng quan:** Đã hoàn tất khảo sát quy trình & xác định pain point, hoàn thiện hệ thống Dashboard phân tích & dự báo, xây dựng mô hình `KBT-TrendPulse` phiên bản v3, kiểm thử thực nghiệm và triển khai list sản phẩm lên các shop được giao.

---

## Tóm tắt kết quả nổi bật

- **Nghiệp vụ & Vận hành (Phần A):** Nắm rõ quy trình đầu-cuối từ chọn nguồn hàng SHEIN US → định giá → list hàng lên TikTok Shop US → vận hành shop & xử lý hoàn hàng; hệ thống hóa 4 điểm nghẽn (pain points) lớn nhất làm cơ sở thiết kế giải pháp công nghệ.
- **Dữ liệu & Dashboard (Phần B):** Chuẩn hóa dữ liệu lịch sử (`1.169 SKU` → `983` mẫu thiết kế gốc + `9` mốc thời gian backtest), mở rộng 4 nguồn tín hiệu thị trường Mỹ (Google Trends 52 tuần, bài viết xu hướng/nỗi đau khách hàng, dữ liệu shop nội bộ và `354` sản phẩm đang bán chạy trên SHEIN US), đồng thời xây dựng 2 hệ thống Dashboard độc lập phục vụ phân tích và dự báo.
- **Kết quả qua các đợt kiểm thử mô hình (0% rò rỉ đáp án):**
  - **Đợt test đầu tiên (chọn 10 trong 100 sản phẩm):** Chỉ chọn 10% số lượng mẫu nhưng gom được **~40% tổng doanh thu** toàn tập test, trong đó bắt trúng case win nổi bật là **bộ hóa trang cảnh sát**.
  - **5 đợt test xoay vòng sau đó (chọn 10 trong 50 sản phẩm):** Cả **5/5 lần** đều chọn trúng case win bộ hóa trang cảnh sát; độ phủ sản phẩm bán chạy vào vòng rút gọn đạt **60,0%**, thị phần đơn ròng gom được đạt **45,1% (gấp 2,26 lần chọn ngẫu nhiên)**, cứu thêm **5 sản phẩm bán chạy** từ ngoài nhóm top ban đầu, cắt giảm mạnh bẫy hoàn hàng và đạt **0,0% tỷ lệ lọt hàng trái mùa** trên 9 mốc lịch sử.
- **Ứng dụng thực tế:** Chạy dự báo trên `123` sản phẩm mới đầu vào (loại `54` mẫu rủi ro cao/trái mùa/âm biên, chọn ra **Top 25 mẫu tốt nhất** kèm lãi ròng kỳ vọng sau hoàn) và tiến hành list sản phẩm lên **Shop số 73** và **Shop số 89**.

---

# PHẦN A. TÌM HIỂU QUY TRÌNH BÁN HÀNG, VẬN HÀNH SHOP & PAIN POINT

## A.1. Quy trình bán hàng từ SHEIN US qua TikTok Shop US
- **Tìm nguồn & chọn mẫu (Sourcing):** Rà soát hàng trăm đến hàng nghìn mẫu thời trang nữ trên SHEIN US theo danh mục, mùa vụ và xu hướng thị trường Mỹ để lọc ra nhóm sản phẩm tiềm năng đưa lên test.
- **Định giá & tính biên lợi nhuận:** Xây dựng giá bán trên TikTok Shop US dựa trên giá gốc SHEIN US, có tính đến phí sàn (~10%), chi phí vận chuyển, chi phí nội dung/quảng cáo và dự phòng chi phí xử lý hoàn hàng.
- **Vận chuyển & độ trễ thời gian (Lead-Time):** Thời gian từ khi chốt mẫu đến khi hàng tới tay khách và tạo hiệu ứng trên TikTok Shop US kéo dài khoảng **14–21 ngày**, đòi hỏi việc chọn mẫu phải đi trước xu hướng và lịch lễ Mỹ tối thiểu 2–3 tuần.
- **Bán hàng & hậu mãi:** Tối ưu hiển thị sản phẩm, theo dõi lượng đơn phát sinh, tỷ lệ hủy/hoàn hàng và phản hồi thực tế của khách hàng Mỹ (size, chất vải, phom dáng).

## A.2. Cách vận hành các shop và quy trình list hàng lên shop
- **Vận hành đa shop:** Quản lý danh mục sản phẩm phân bổ trên nhiều shop TikTok Shop US khác nhau, theo dõi sức khỏe shop, tỷ lệ hoàn và hiệu suất từng nhóm hàng.
- **Quy trình list hàng:** Chuẩn hóa tiêu đề tiếng Anh giàu từ khóa tìm kiếm, chọn danh mục chuẩn, kiểm tra giá bán/biến thể size-màu, chuẩn bị hình ảnh sản phẩm trực quan và đăng tải đồng bộ lên các shop được phân công (**Shop số 73** và **Shop số 89**).

## A.3. Các điểm nghẽn (Pain Points) của toàn bộ quy trình
1. **Lọc mẫu thủ công tốn thời gian & phụ thuộc cảm tính:** Số lượng sản phẩm ứng viên lên tới hàng nghìn mẫu nhưng chưa có lịch sử bán trước khi list (Cold-Start), rất khó đánh giá mẫu nào có xác suất thắng cao.
2. **Bẫy hoàn hàng (Return Trap) làm ăn mòn lợi nhuận:** Nhiều mẫu bán ra đơn gộp cao nhưng tỷ lệ khách Mỹ trả hàng lên tới 30–50% (do phom ôm chật, cúp ngực khó vừa, vải mỏng xuyên thấu), khiến bán càng nhiều càng dễ lỗ ròng.
3. **Trễ pha thời điểm & bẫy mua đúng đỉnh:** Do độ trễ vận chuyển 14–21 ngày, nếu chọn hàng theo cảm giác "hôm nay đang hot" thì khi hàng lên sàn xu hướng đã nguội hoặc đã qua mùa lễ.
4. **Dữ liệu phân mảnh, thiếu liên kết:** Thiếu dữ liệu tập trung về ảnh sản phẩm, giá vốn chuẩn, tồn kho biến thể và tín hiệu thị trường Mỹ theo thời gian thực để ra quyết định nhanh và nhất quán.

---

# PHẦN B. XÂY DỰNG & TRIỂN KHAI HỆ THỐNG DỰ BÁO CHỌN HÀNG (`KBT-TrendPulse`)

## B.1. Thu thập Dữ liệu, Phân tích (EDA) & Xây dựng Hệ thống Dashboard

### 1.1. Thu thập, làm sạch và chuẩn hóa dữ liệu
- **Dữ liệu lịch sử nội bộ:** Tổng hợp và chuẩn hóa dữ liệu báo cáo bán hàng, phân tích sản phẩm và điểm đánh giá shop, hợp nhất `1.169 SKU` thành `983` mẫu thiết kế gốc không trùng lặp cùng `110` bản ghi chuỗi thời gian trên `9` mốc lịch sử (từ tháng 6 đến tháng 10/2026).
- **Trích xuất đặc trưng tiền bán hàng:** Xây dựng bộ bóc tách tự động ~50 thuộc tính sản phẩm từ tên tiếng Anh (danh mục, chất liệu, độ dài, phom dáng, kiểu tay/cổ, dịp mặc, màu sắc, số món, thương hiệu) kết hợp chuẩn hóa giá bán tương đối theo từng danh mục.
- **Mở rộng nguồn dữ liệu thị trường Mỹ:**
  - **Xu hướng tìm kiếm (Google Trends US 52 tuần):** Theo dõi `26/26` nhóm từ khóa thời trang nữ Mỹ ở trạng thái dữ liệu thực (live).
  - **Tín hiệu bán chạy thực tế trên SHEIN US:** Thu thập và chuẩn hóa `354` mã sản phẩm duy nhất (lọc ra `197` mẫu chuẩn có giá từ \$15 trở lên kèm tốc độ bán 7 ngày/30 ngày và tải đầy đủ `354` ảnh sản phẩm).
  - **Thông tin shop & ngữ cảnh thị trường:** Kết nối dữ liệu đánh giá của hơn `130–170` shop SHEIN nội bộ (hạng A–D, cảnh báo hoàn sớm) cùng tổng hợp bài viết xu hướng và nỗi đau khách hàng thời trang nữ tại Mỹ.

### 1.2. Phân tích dữ liệu khám phá (EDA) & Xây dựng Dashboard
- **Phân tích chuyên sâu (EDA):** Đánh giá phân bố tỷ lệ sản phẩm bán chạy, hiệu chỉnh tỷ lệ hoàn theo phương pháp thống kê Empirical Bayes, khảo sát sự dịch chuyển nhu cầu theo từng danh mục qua thời gian và nhận diện các tổ hợp thuộc tính dễ gây bẫy hoàn hàng.
- **Xây dựng 2 hệ thống Dashboard độc lập:**
  1. **Dashboard Phân tích dữ liệu gốc:** Trực quan hóa toàn bộ cấu trúc danh mục, khung giá, chất liệu, phom dáng và tỷ lệ hoàn của kho hàng lịch sử.
  2. **Dashboard Dự báo & Chấm điểm sản phẩm:** Hiển thị kết quả phễu lọc, bộ luật bán chạy rút ra từ dữ liệu, bảng đối chiếu hiệu quả mô hình và tích hợp **công cụ chấm điểm trực tiếp** cho sản phẩm mới (nhập tên, giá dự kiến, ngày muốn bán, ảnh và giá vốn để nhận quyết định tức thời).
- **Tài liệu hóa & Công cụ minh họa:** Hoàn thiện tài liệu kiến trúc kỹ thuật và giao diện minh họa tương tác trực quan hóa phễu lọc quy mô vài nghìn SKU → Top 100.

---

## B.2. Xây dựng, Cải tiến & Kiểm chứng Mô hình Dự báo (`KBT-TrendPulse`)

### 2.1. Định nghĩa lại bài toán theo hướng thực chiến
- Sau khi thử nghiệm và loại bỏ các phương án nền sơ khởi có độ chính xác thấp, bài toán được chuẩn hóa về đúng bối cảnh **chọn hàng mới trước khi mở bán (Cold-Start)**: mô hình chỉ sử dụng thông tin tiền bán hàng (thuộc tính và giá), tuyệt đối không để rò rỉ lượt bán.
- Chuyển mục tiêu tối ưu từ *tổng số đơn gộp* sang **Đơn ròng sau hoàn (Net Winner)** và **Cắt giảm bẫy hoàn hàng (Return Trap)** để bảo vệ biên lợi nhuận thực tế.

### 2.2. Kiến trúc Phễu 3 tầng và các cải tiến trọng tâm
Hệ thống vận hành theo mô hình phễu 3 tầng linh hoạt theo quy mô đầu vào (từ vài nghìn sản phẩm đầu vào rút gọn về nhóm tiềm năng và chốt danh mục cuối cùng):

1. **Tầng 1 — Tiền xử lý & Lọc rủi ro tất định:** Gộp mẫu trùng thiết kế khác tên shop (ngữ nghĩa tiêu đề + dấu vân tay hình ảnh), áp dụng bộ lọc Veto học từ lịch sử, sàn hòa vốn giá bán (`< $12` đồ đơn / `< $15` bộ set) và chặn hàng mùa vụ đã trễ hạn giao sang Mỹ.
2. **Tầng 2 — Hội đồng Học máy & Phân tích Thời gian hướng tương lai:** Tách riêng **giỏ lõi nội tại** (đóng băng mô hình V2 gồm `CatBoost`, `RuleFit`, `Ridge TF-IDF/SVD`, `KNN`, dự báo tỷ lệ hoàn và hiệu chỉnh xác suất OOF Isotonic) với **giỏ săn xu hướng tương lai** (Google Trends 52 tuần, tốc độ bán SHEIN US, dịch cửa sổ thời điểm bán `+16 ngày` / tự nhập ngày muốn bán, lịch lễ Mỹ 12 tháng, khóa cứng khi tín hiệu xung đột hoặc đang sát đỉnh), kèm hạ tầng Thị giác máy tính sẵn sàng kích hoạt khi đủ dữ liệu ảnh.
3. **Tầng 3 — Hồ sơ 360°, Khóa an toàn & Tối ưu danh mục:** Tổng hợp bằng chứng định lượng, bài toán biên lợi nhuận và rủi ro lệch size; thẩm định 2 chiều (Ủng hộ vs. Phản biện) có khóa cứng cấm vượt rào Tầng 1 và giới hạn điểm khi thiếu ảnh; chốt danh mục cuối đa dạng theo danh mục/thương hiệu kèm gợi ý từ khóa TikTok US.

### 2.3. Kết quả kiểm chứng thực nghiệm & Ghi log vận hành
- **Hệ thống kiểm thử & ghi log tự động:** Xây dựng bộ kiểm thử tự động đạt **18/18 bài test pass** (kiểm tra chống rò rỉ dữ liệu, khóa chính sách, logic thời gian và xử lý thiếu ảnh) cùng hệ thống ghi nhận lịch sử tập trung cho mọi lần chạy.
- **Kiểm chứng chuỗi thời gian trên 9 mốc lịch sử (Walk-Forward Replay):** Tỷ lệ lọt hàng trái mùa đạt **0,0%** (đạt chuẩn `< 5%`), chỉ số ổn định `|TS| = 1,93` (đạt chuẩn `< 3,75`).
- **Kiểm chứng xoay vòng 5 tập đối chứng độc lập (Dual-View Benchmark):**

| Chỉ số đánh giá (Trung bình 5 đợt đối chứng) | Chọn ngẫu nhiên | **Hệ thống `KBT-TrendPulse` v3** |
|---|---:|---:|
| Độ phủ mẫu bán chạy vào vòng rút gọn | 50,0% | **60,0%** |
| Số mẫu bán chạy cứu được từ ngoài nhóm top (tổng 5 đợt) | 0 | **5 mẫu** |
| Thị phần đơn ròng gom được (Toàn tập) | 20,0% (`1,00×`) | **45,1% (`2,26×`)** |
| Doanh thu ròng trung bình/đợt (Toàn tập) | ~\$949 | **\$1.684,68** |
| **Doanh thu ròng ngoài mã ngoại lai (`Ex-Hero`)** | ~\$360 | **\$463,68** |
| Tổng số bẫy hoàn hàng dính phải (5 đợt) | ~10 | **4** |
| Độ đa dạng danh mục trung bình | — | **5,2 danh mục** |

---

## B.3. Test Với Dữ Liệu Thật & Triển Khai List Sản Phẩm Lên Shop Được Giao

### 3.1. Kiểm thử suy luận trên tập sản phẩm mới thực tế
- **Đầu vào:** Tiếp nhận `123` sản phẩm mới chưa có lịch sử bán (gồm tên sản phẩm và giá vốn gốc). Áp dụng công thức định giá `Giá bán dự kiến = Giá gốc × 3` và giữ nguyên giá gốc thật để tính toán lãi ròng kỳ vọng sau hoàn.
- **Kết quả sàng lọc:**
  - Chặn cứng ở Tầng 1: **`54` mẫu** (gồm các tổ hợp rủi ro hoàn cao theo lịch sử, mẫu Noel đã trễ hạn giao hàng sang Mỹ và phụ kiện giá quá thấp gây âm biên lợi nhuận).
  - Sàng lọc và xếp hạng `69` mẫu hợp lệ, xuất danh sách **Top 25 sản phẩm tốt nhất** kèm điểm tổng hợp, lãi ròng kỳ vọng (dao động từ `\$3,36` đến `\$12,34/đơn`), dự báo tỷ lệ hoàn, trạng thái xu hướng và khuyến nghị hành động cụ thể cho từng mẫu.

### 3.2. Triển khai list sản phẩm lên các shop được giao
- Đã tiến hành list các sản phẩm đề xuất lên **Shop số 73** và **Shop số 89**.

---

## B.4. Đánh giá Hiện trạng & Kế hoạch Tiếp theo

- **Phạm vi sẵn sàng áp dụng ngay (GO):** Hệ thống đã sẵn sàng vận hành như công cụ sàng lọc ứng viên quy mô lớn, cảnh báo rủi ro hoàn/trái mùa, tính toán biên lợi nhuận hòa vốn và hỗ trợ ra quyết định cho đội ngũ vận hành (có người duyệt cuối).
- **Các hạng mục cần bổ sung ở giai đoạn tiếp theo:**
  1. **Dữ liệu lịch sử bán hàng đầy đủ của KBT từ trước đó:** Mở rộng tập huấn luyện bằng toàn bộ dữ liệu bán hàng lịch sử trước đây của KBT (chỉ tuyển lọc dữ liệu sạch, đầy đủ thông tin và có ý nghĩa cho bài toán dự báo).
  2. **Dự án crawl dữ liệu đầy đủ ở quy mô lớn trên SHEIN:** Triển khai hệ thống thu thập dữ liệu quy mô lớn và đồng bộ trên SHEIN (ảnh sản phẩm, giá bán/giá gốc, đánh giá, biến thể tồn kho và tốc độ bán theo thời gian) để lấp khoảng trống dữ liệu ảnh, giá vốn và chuỗi thời gian.
  3. **Chuẩn hóa dữ liệu giá vốn đầu vào:** Đưa giá nhập thực tế vào toàn bộ các đợt sàng lọc để tối ưu trực tiếp theo lợi nhuận ròng từng đơn hàng.
