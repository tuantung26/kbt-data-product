# Báo Cáo Khai Phá Dữ Liệu & Quy Luật Thực Chiến — KBT-TrendPulse v5.1

> **Nguồn dữ liệu kiểm toán trực tiếp (100% số liệu đo từ file thật):**
> - Dữ liệu gốc: `C:\dataproduct\data\master\kbt_master_31k.parquet` (**31.134 SKU**, 84 cột, giai đoạn 2026-03 → 2026-12)
> - Model v5.1 Multimodal + Temporal: `C:\dataproduct\KBTBridgeTrain_v5\v5_1_mm_temporal_bundle.pkl` (115 features, 3 đầu CatBoost: `cb_cls`, `cb_prof`, `cb_ret`)
> - Báo cáo kiểm chuẩn: `frozen_test_1500_report.json` & `backtest_v5_1_mm_report.json`
> - Dữ liệu JSON phục vụ Dashboard: `C:\dataproduct\dashboard_insights\insights_data.json`

---

## 1. Tổng Quan Kinh Doanh & Quy Luật Pareto (Lệch Đuôi Dài Cực Mạnh)

### 1.1. Chỉ số toàn tập 31.134 SKU

| Chỉ số | Giá trị thực đo | Ghi chú kiểm toán |
|---|---:|---|
| Tổng số sản phẩm (SKU) | **31.134** | 14 nhóm danh mục `cat_v4` |
| Tổng số đơn gộp (`orders`) | **88.460** | TB **2,84 đơn/SKU**, Trung vị **1,0 đơn/SKU** |
| Tổng số đơn ròng (`net_orders`) | **74.723** | Sau trừ **13.737 đơn hoàn** |
| Tổng doanh thu gộp | **2.833.662,33 USD** | TB **33,35 USD/đơn** |
| Tổng lợi nhuận ròng (`net_profit_total_usd`) | **1.289.204,60 USD** | TB **41,41 USD/SKU**, Trung vị **20,46 USD/SKU** |
| Tỷ lệ hoàn TB theo SKU (`effective_refund_rate_pct`) | **14,09%** | Tỷ lệ hoàn có trọng số đơn (`refund/orders`): **15,53%** |
| **Tỷ lệ Net-Winner (`y_net_winner = 1`)** | **5.704 SKU (18,32%)** | Thực đo: `orders >= 3`, `net_orders >= 2`, `refund <= 27,78%` |
| **Tỷ lệ Return Trap (`y_return_trap = 1`)** | **1.492 SKU (4,79%)** | Thực đo: `orders >= 3` nhưng `refund >= 25,0%` (trung vị **33,33%**) |
| SKU **lỗ ròng** (`net_profit_total_usd < 0`) | **637 SKU (2,05%)** | Tổng lỗ **-4.495,30 USD** (TB **-7,06 USD/SKU**) |
| SKU **hòa vốn / hoàn sạch** (`net_profit_total_usd == 0`) | **3.240 SKU (10,41%)** | Trong đó **3.228 SKU (10,37%)** có `net_orders = 0` (hoàn 100%) |
| Tổng SKU **không sinh lời** (`net_profit <= 0`) | **3.877 SKU (12,45%)** | Cứ ~8 mã bán ra thì 1 mã hòa vốn hoặc lỗ |
| SKU có **biên giá bán âm** (`margin_usd < 0`) | **1.892 SKU (6,08%)** | Giá bán TB thấp hơn giá fulfill (định giá sai/giảm giá sâu) |

> **Phát hiện kiểm toán nhãn `y_net_winner`:** Trong 7.196 SKU bán được từ 3 đơn trở lên, có đúng **5.704 SKU** là `y_net_winner = 1` và **1.492 SKU** còn lại là `y_return_trap = 1` (bán `>= 3` đơn nhưng bị hoàn nặng `>= 25%`). Nói cách khác, **20,7% sản phẩm bán chạy (`>= 3` đơn) rơi vào bẫy hoàn hàng**.

### 1.2. Phân phối số đơn & Độ tập trung Pareto

| Nhóm số đơn | Số SKU | % SKU | % Tổng đơn | % Tổng lợi nhuận | Hoàn TB (%) | Lợi nhuận TB/SKU |
|---|---:|---:|---:|---:|---:|---:|
| **1 đơn** | 18.679 | **60,00%** | 21,12% | 24,73% | 14,26% | 17,07 USD |
| **2 đơn** | 5.259 | **16,89%** | 11,89% | 12,63% | 14,04% | 30,96 USD |
| **3–5 đơn** | 4.379 | 14,07% | 18,12% | 18,43% | 13,86% | 54,27 USD |
| **6–10 đơn** | 1.604 | 5,15% | 13,67% | 13,21% | 13,62% | 106,14 USD |
| **11+ đơn** | 1.213 | **3,90%** | **35,20%** | **31,01%** | **13,00%** | **329,53 USD** |

**Đường cong Pareto (xếp hạng theo tổng đơn):**
- **Top 1% (311 SKU, `>= 25` đơn):** chiếm **19,65% tổng đơn** và **16,52% tổng lợi nhuận**.
- **Top 5% (1.557 SKU, `>= 9` đơn):** chiếm **38,94% tổng đơn** và **34,66% tổng lợi nhuận**.
- **Top 10% (3.113 SKU, `>= 5` đơn):** chiếm **50,55% tổng đơn** và **45,84% tổng lợi nhuận**.
- **Top 20% (6.227 SKU, `>= 3` đơn):** chiếm **63,71% tổng đơn** và **59,22% tổng lợi nhuận**.

**Ý nghĩa kinh doanh:** **76,89% danh mục (23.938 SKU) chỉ bán được 1–2 đơn** ("bán lắt nhắt"), trong khi chỉ **3,90% nhóm Win mạnh (`11+` đơn)** đã mang về gần **1/3 toàn bộ lợi nhuận** với lợi nhuận trung bình **329,53 USD/SKU** (gấp **19,3 lần** nhóm 1 đơn). Đây là lý do bài toán chọn hàng KBT là bài toán **ranking tìm Top 5%–10%**, không phải bài toán tối ưu trung bình.

---

## 2. Bản Đồ 14 Danh Mục: Ai Sinh Lời, Ai Ngốn Chi Phí Hoàn?

| Danh mục (`cat_v4`) | Số SKU | % SKU | Win Rate (%) | Trap Rate (%) | Đơn TB | Hoàn TB (%) | Hoàn có TS (%) | Fulfill TB | LN/SKU | Tỷ lệ lỗ (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Bodysuit** | 694 | 2,23% | **26,95%** | 3,17% | 3,79 | **8,95%** | 10,71% | 13,84 USD | **55,42 USD** | **0,72%** |
| **Jumpsuit / romper** | 1.282 | 4,12% | **25,82%** | 3,28% | 3,67 | 11,57% | 11,66% | 16,16 USD | **54,10 USD** | 1,25% |
| **Nội y / đồ ngủ** | 2.798 | 8,99% | **22,98%** | **1,89%** | 3,09 | **7,31%** | **8,36%** | 12,83 USD | 45,03 USD | **0,79%** |
| **Hóa trang** | 981 | 3,15% | **22,63%** | **8,77%** | **5,13** | 14,93% | **21,56%** | 15,82 USD | **57,65 USD** | **3,98%** |
| **Đồ bơi** | 2.385 | 7,66% | 19,50% | 4,15% | 2,50 | 14,82% | 15,29% | 15,46 USD | 36,84 USD | **0,63%** |
| **Chân váy** | 1.052 | 3,38% | 17,97% | 5,51% | 2,75 | 14,07% | 15,27% | 16,51 USD | 37,18 USD | 3,42% |
| **Bộ đồ (set)** | 2.511 | 8,07% | 17,40% | 3,15% | 2,58 | 11,53% | 13,55% | 15,98 USD | 37,60 USD | 3,78% |
| **Áo** | 9.369 | **30,09%** | 17,22% | 3,64% | 2,68 | 12,72% | 13,10% | 15,10 USD | 42,22 USD | 1,47% |
| **Trang trí / quà** | 527 | 1,69% | 16,89% | 3,80% | 2,63 | 11,89% | 16,51% | 12,02 USD | 33,90 USD | 3,23% |
| **Khác** | 917 | 2,95% | 16,79% | 2,18% | 2,43 | 9,45% | 10,32% | 13,82 USD | 37,32 USD | 1,42% |
| **Váy liền** | 6.659 | **21,39%** | 16,29% | **9,30%** | 2,86 | **22,39%** | **24,08%** | **19,34 USD** | 39,84 USD | 2,73% |
| **Định hình (shapewear)** | 201 | 0,65% | 15,92% | 2,99% | 1,92 | 10,35% | 12,95% | 15,03 USD | 29,46 USD | 1,49% |
| **Quần** | 1.051 | 3,38% | **15,13%** | 2,85% | 2,36 | 11,39% | 12,78% | 16,92 USD | 36,48 USD | 3,43% |
| **Phụ kiện** | 707 | 2,27% | **13,86%** | 2,40% | 2,02 | 8,63% | 10,95% | 12,83 USD | **28,56 USD** | 2,83% |

**Nhận định cốt lõi:**
1. **Nhóm "Siêu hiệu quả" (Win cao + Hoàn thấp):** **Bodysuit** (Win 26,95%, Hoàn 8,95%, LN 55,42 USD/SKU), **Jumpsuit / romper** (Win 25,82%, Hoàn 11,57%, LN 54,10 USD/SKU) và **Nội y / đồ ngủ** (Win 22,98%, Hoàn thấp nhất toàn sàn chỉ **7,31%**, Trap chỉ 1,89%). Chất liệu co giãn, ôm linh hoạt hoặc freesize giúp triệt tiêu rủi ro lệch phom/size.
2. **Váy liền — "Con dao hai lưỡi" lớn nhất sàn:** Chiếm tới **21,39% danh mục (6.659 SKU)** nhưng có tỷ lệ hoàn cao nhất (**22,39% TB**, **24,08% có trọng số đơn**) và tỷ lệ Return Trap cao nhất (**9,30%** — gần gấp 5 lần Nội y).
3. **Hóa trang — "Đánh nhanh thắng lớn nhưng rủi ro kép":** Đơn TB cao nhất (**5,13 đơn/SKU**) và LN/SKU cao nhất (**57,65 USD**), nhưng Return Trap tới **8,77%** và tỷ lệ lỗ cao nhất (**3,98%**) do rủi ro trễ giao trước lễ Halloween/Noel.
4. **Phụ kiện & Quần — "Vùng trũng bán chậm":** Win Rate thấp nhất (**13,86%** và **15,13%**), đơn TB thấp (2,02–2,36 đơn), LN/SKU yếu.

---

## 3. Khai Phá Vùng Chết (Dead-Zones) & Vùng Vàng (Golden-Zones)

*(Toàn bộ tổ hợp đều lọc ngưỡng ý nghĩa thống kê `n >= 25` cho 2D và `n >= 30` cho Từ khóa × Danh mục & 3D)*

### 3.1. Top 10 Tổ Hợp DEAD-ZONE: Bán Thấp Nhất (`Từ khóa × Danh mục`, `n >= 30`)

| # | Tổ hợp (`Danh mục × Kiểu dáng/Chất liệu`) | Số SKU | Win Rate | Đơn TB | Hoàn TB | LN TB/SKU | Nguyên nhân kinh doanh |
|---|---|---:|---:|---:|---:|---:|---|
| 1 | **Chân váy × `sequin`** | 42 | **2,4%** | 1,43 | 15,5% | 19,55 USD | Kén dịp mặc, dễ rụng kim sa, ảnh long lanh hơn thực tế |
| 2 | **Jumpsuit / romper × `cargo/wide leg`** | 34 | **2,9%** | 1,62 | 17,1% | 26,31 USD | Phom cứng không co giãn, khó vừa cả eo lẫn chiều dài chân |
| 3 | **Phụ kiện × `beach/cover up`** | 61 | **3,3%** | 1,31 | 17,9% | 16,99 USD | Giá trị cảm nhận thấp, mua kèm chứ ít mua lẻ |
| 4 | **Phụ kiện × `lace`** | 54 | **3,7%** | 1,54 | 9,4% | 27,32 USD | Nhu cầu ngách nhỏ, khó tạo đơn lặp |
| 5 | **Hóa trang × `corset/bustier`** | 47 | **4,3%** | 2,09 | 19,4% | 23,59 USD | Phom corset cứng rất kén số đo vòng ngực/eo |
| 6 | **Phụ kiện × `cosplay/costume`** | 35 | **5,7%** | 1,57 | 9,8% | 23,46 USD | Khách ưu tiên mua full-set hóa trang hơn mua phụ kiện lẻ |
| 7 | **Quần × `cargo/wide leg`** | 163 | **6,1%** | 1,50 | 14,0% | 21,03 USD | Cạnh tranh cao, dễ chênh chiều dài ống quần (US sizing) |
| 8 | **Định hình (shapewear) × `active/yoga`** | 32 | **6,2%** | 1,78 | 4,7% | 22,58 USD | Đụng trực tiếp các brand gym uy tín, khó chuyển đổi |
| 9 | **Bodysuit × `plus size`** | 59 | **6,8%** | 1,66 | 6,6% | 28,55 USD | Tương phản mạnh với Bodysuit thường (26,95% Win) |
| 10 | **Quần × `denim/jeans`** | 127 | **7,1%** | 1,38 | 10,9% | 26,85 USD | Vải jean không co giãn, tỷ lệ khách ngại mua online cao |

### 3.2. Top 10 Tổ Hợp DEAD-ZONE: Bẫy Hoàn Nặng Nhất (`Từ khóa × Danh mục`, `n >= 30`)

| # | Tổ hợp (`Danh mục × Kiểu dáng/Chất liệu`) | Số SKU | Hoàn TB (%) | Win Rate | LN TB/SKU | Bản chất bẫy hoàn |
|---|---|---:|---:|---:|---:|---|
| 1 | **Váy liền × `embroidered`** | 81 | **38,0%** | 12,3% | 29,15 USD | Thêu thực tế thô/lệch hẳn ảnh studio |
| 2 | **Váy liền × `chiffon`** | 90 | **33,3%** | 15,6% | 35,92 USD | Vải mỏng, dễ nhăn, lộ nội y, không đứng phom |
| 3 | **Váy liền × `sequin`** | 298 | **32,3%** | 17,1% | 44,98 USD | Ngứa da, rụng hạt, mặc 1 lần đi tiệc rồi hoàn (wardrobing) |
| 4 | **Váy liền × `satin/silk`** | 359 | **27,0%** | 14,8% | 37,05 USD | Satin rẻ tiền dễ lộ khuyết điểm cơ thể và nhăn nhúm |
| 5 | **Váy liền × `prom/formal/evening`** | 1.115 | **26,9%** | 14,5% | 37,98 USD | **Tổ hợp nguy hiểm nhất theo quy mô** (1.115 SKU, wardrobing cực cao) |
| 6 | **Váy liền × `maxi/long`** | 600 | **25,7%** | 10,3% | 32,61 USD | Lệch chiều cao/phom dáng + Win Rate rất thấp (10,3%) |
| 7 | **Váy liền × `rhinestone/glitter`** | 182 | **25,4%** | 19,8% | 49,90 USD | Rơi đá/kim tuyến ngay khi mở gói |
| 8 | **Váy liền × `backless/open back`** | 1.168 | **25,1%** | 14,7% | 36,04 USD | Khó mặc vừa ngực/lưng nếu không có gọng đỡ tốt |
| 9 | **Váy liền × `corset/bustier`** | 108 | **24,8%** | 15,7% | 46,20 USD | Cúp ngực/eo cứng, lệch 2 cm là không kéo được khóa |
| 10 | **Váy liền × `floral`** | 633 | **24,7%** | 13,7% | 33,01 USD | Màu in hoa khác ảnh chỉnh sáng |

> **Cảnh báo đỏ:** **Cả 10/10 tổ hợp có tỷ lệ hoàn cao nhất toàn bộ dataset 31K đều thuộc danh mục `Váy liền`**! Đặc biệt là nhóm **Váy tiệc / Prom / Formal / Sequin / Chiffon / Satin / Maxi**.

### 3.3. Top 10 Tổ Hợp GOLDEN-ZONE: Tỷ Lệ Win & Lợi Nhuận Cao Nhất (`n >= 30`)

| # | Tổ hợp (`Danh mục × Kiểu dáng/Chất liệu`) | Số SKU | Win Rate | Đơn TB | Hoàn TB | LN TB/SKU | Lợi thế cốt lõi |
|---|---|---:|---:|---:|---:|---:|---|
| 1 | **Jumpsuit / romper × `cosplay/costume`** | 90 | **45,6%** | 6,44 | 16,1% | **92,13 USD** | Nhu cầu bùng nổ dịp Halloween, 1 mảnh tiện mặc |
| 2 | **Jumpsuit / romper × `mesh/sheer`** | 183 | **42,1%** | 4,97 | **8,2%** | **74,65 USD** | Vải lưới co giãn mạnh, hầu như không hoàn vì size |
| 3 | **Jumpsuit / romper × `mini/short`** | 36 | **41,7%** | 3,94 | 15,8% | 65,84 USD | Trẻ trung, không bị lỗi chiều dài ống như maxi |
| 4 | **Jumpsuit / romper × `pajama/lounge`** | 39 | **41,0%** | 2,97 | 11,1% | 41,07 USD | Phom rộng thoải mái, dễ mặc |
| 5 | **Bodysuit × `cosplay/costume`** | 46 | **39,1%** | **9,28** | 15,7% | **107,35 USD** | Đơn TB và LN/SKU dẫn đầu toàn bảng |
| 6 | **Jumpsuit / romper × `lace`** | 151 | **39,1%** | 4,21 | **5,8%** | 65,37 USD | Ren co giãn nhóm nội y/clubwear, hoàn siêu thấp |
| 7 | **Jumpsuit / romper × `bodysuit`** | 32 | **37,5%** | 3,47 | **7,2%** | 64,19 USD | Lai bodysuit ôm co giãn, fulfill thấp |
| 8 | **Váy liền × `graphic/print`** | 39 | **35,9%** | 3,15 | 12,7% | 41,68 USD | Váy thun in hình casual — **ngoại lệ vàng hiếm hoi của Váy liền** |
| 9 | **Jumpsuit / romper × `lingerie/sexy`** | 592 | **35,8%** | 4,85 | **9,1%** | **69,65 USD** | **Quy mô lớn (592 SKU)**, Win gần gấp đôi TB sàn, hoàn <10% |
| 10 | **Bodysuit × `ruched/draped`** | 40 | **35,0%** | 5,35 | **2,6%** | **89,33 USD** | Xếp ly tôn dáng che khuyết điểm, tỷ lệ hoàn gần như bằng 0 |

### 3.4. Tổ Hợp 3 Chiều (`Danh mục × Dải giá fulfill × Nhóm size`, `n >= 30`)

**Top 6 Vùng Chết 3D (Tránh tuyệt đối):**
1. `Váy liền × 35–50 USD × 3–4 size` (n=48): Win **2,08%**, Hoàn **33,43%**, LN 26,93 USD
2. `Váy liền × 25–35 USD × Thiếu size` (n=41): Win **2,44%**, Hoàn **35,80%**, LN **17,81 USD**
3. `Áo × 25–35 USD × 3–4 size` (n=68): Win **4,41%**, Hoàn **20,77%**, LN 26,45 USD
4. `Đồ bơi × 15–25 USD × Thiếu size` (n=38): Win **5,26%**, Hoàn 16,16%, LN 27,53 USD
5. `Bộ đồ (set) × 15–25 USD × Thiếu size` (n=75): Win **5,33%**, Hoàn 14,79%, LN 22,75 USD
6. `Váy liền × <15 USD × Thiếu size` (n=54): Win **5,56%**, Hoàn 19,26%, LN 37,23 USD

**Top 6 Vùng Vàng 3D (Ưu tiên săn hàng):**
1. `Jumpsuit / romper × <15 USD × 1–2 size (Freesize)` (n=125): Win **50,40%**, Hoàn **2,35%**, LN **61,03 USD**
2. `Áo × 15–25 USD × 1–2 size (Freesize)` (n=73): Win **49,32%**, Hoàn 10,17%, LN **130,01 USD**
3. `Bodysuit × <15 USD × 1–2 size (Freesize)` (n=67): Win **37,31%**, Hoàn **4,20%**, LN **63,47 USD**
4. `Nội y / đồ ngủ × <15 USD × 1–2 size (Freesize)` (n=302): Win **37,09%**, Hoàn **6,44%**, LN **71,26 USD**
5. `Bodysuit × <15 USD × 5+ size` (n=256): Win **31,25%**, Hoàn **7,86%**, LN 54,97 USD
6. `Hóa trang × 15–25 USD × 5+ size` (n=160): Win **30,00%**, Hoàn 17,23%, LN **86,05 USD**

---

## 4. Giải Phẫu Bẫy Hoàn Hàng (Return Traps)

1. **Nhóm "Bán nhiều nhưng hoàn > 25%" (`orders >= 5 & refund > 25%`):**
   - Gồm **632 SKU**, tạo **8.527 đơn** nhưng bị hoàn tới **3.310 đơn** (tỷ lệ hoàn có trọng số **38,82%**, TB **39,60%**).
   - **91,77%** trong nhóm này bị gắn nhãn Return Trap; biên lợi nhuận thực giảm xuống chỉ còn **18,47%** (so với mức TB 46,2% toàn sàn) và **7,12%** bị lỗ ròng dù bán rất chạy.
   - **Cơ cấu danh mục của 632 SKU bẫy hoàn:** Riêng **Váy liền chiếm 271 SKU (42,9%)** với 1.574 đơn hoàn (TB 41,86% hoàn); tiếp theo là **Áo (124 SKU)** và **Hóa trang (57 SKU, chiếm tới 5,81% tổng danh mục Hóa trang)**.
2. **Nhóm "Bán >= 3 đơn nhưng Lỗ Ròng" (`orders >= 3 & net_profit < 0`):**
   - Gồm **155 SKU** (865 đơn, 461 đơn hoàn — tỷ lệ hoàn có trọng số **53,29%**), tổng lỗ **-1.820,27 USD**.
   - Hai nguyên nhân kép: **(a)** Tỷ lệ hoàn vượt 50% (chi phí fulfill không thu hồi được) và **(b)** Giá bán thực thu TB chỉ **13,06 USD** trong khi giá fulfill TB tới **18,95 USD** (lỗ ngay từ biên gộp -5,89 USD/đơn).
3. **Điển hình bẫy hoàn / lỗ thực tế trong dữ liệu:**
   - `goods_id 568647126` (*Váy liền Gothic Witch Skeleton Maxi Dress*): **59 đơn, hoàn 41 đơn (67,8%)**, fulfill 25,81 USD, doanh thu TB 13,79 USD → **Lỗ -216,36 USD** (mã lỗ nặng nhất sàn).
   - `goods_id 567243251` (*Hóa trang Halloween Skeleton Maxi Dress*): **37 đơn, hoàn 20 đơn (54,05%)** → **Lỗ -58,31 USD**.
   - `goods_id 582629585` (*Bộ đồ / 3D Wooden Nativity Scene*): **109 đơn, hoàn 42 đơn (36,24%)** — hàng mùa vụ Giáng sinh dễ vỡ/giao trễ.

---

## 5. Động Lực Thời Gian & Mùa Vụ (Seasonality 2026-03 → 2026-12)

### 5.1. Tiến trình đơn hàng theo tháng (từ `monthly_orders_json`)

| Tháng | SKU mới lên (`first_order_month`) | Tổng đơn thực phát sinh | % Tổng đơn | SKU có đơn trong tháng | Đơn TB / SKU hoạt động |
|---|---:|---:|---:|---:|---:|
| 2026-03 | 5 (0,02%) | 5 | 0,00% | 5 | 1,00 |
| 2026-04 | 117 (0,38%) | 178 | 0,17% | 117 | 1,52 |
| 2026-05 | 815 (2,62%) | 1.543 | 1,51% | 856 | 1,80 |
| 2026-06 | 1.706 (5,48%) | 5.620 | 5,51% | 2.081 | 2,70 |
| 2026-07 | 3.603 (11,57%) | 9.959 | 9,77% | 4.534 | 2,20 |
| 2026-08 | 4.081 (13,11%) | 11.260 | 11,04% | 5.721 | 1,97 |
| 2026-09 | 4.048 (13,00%) | 11.052 | 10,84% | 5.973 | 1,85 |
| **2026-10** | **5.929 (19,04%)** | **22.589** | **22,15%** | 8.698 | **2,60** |
| **2026-11** | 5.068 (16,28%) | 17.935 | 17,59% | 8.436 | 2,13 |
| **2026-12** | 5.220 (16,77%) | **21.818** | **21,40%** | **9.327** | 2,34 |

### 5.2. Đỉnh mùa vụ của các chủ đề chính

| Chủ đề mùa vụ | Số SKU | Tổng đơn DB | Tháng đỉnh | % Đơn tập trung ở tháng đỉnh | Cửa sổ bán chính |
|---|---:|---:|---|---:|---|
| **Đồ bơi / Bikini** | 2.575 | 7.534 | **2026-07** | **30,38%** | T6 (22,7%) → T7 (30,4%) → T8 (16,3%) = **69,3% đơn** |
| **Halloween / Cosplay** | 2.078 | 10.043 | **2026-10** | **58,74%** | Riêng T9–T10 chiếm **68,4% đơn**; rơi thẳng sau 31/10 |
| **Christmas / Noel** | 2.915 | 9.168 | **2026-12** | **47,16%** | T11 (29,8%) + T12 (47,2%) = **76,9% đơn** |
| **Áo len / Hoodie / Mùa đông** | 3.691 | 9.533 | **2026-12** | **42,90%** | T10 (16,3%) → T11 (25,8%) → T12 (42,9%) = **85,0% đơn** |
| **Váy hè / Maxi / Floral** | 2.189 | 6.663 | 2026-10 | 20,35% | Trải đều T7–T12 (do quy mô sàn tăng mạnh ở Q4) |

### 5.3. Vòng đời sản phẩm (`active_span_days`)
- Toàn sàn (30.592 SKU có timestamp): Trung vị **1,0 ngày** (vì 60% chỉ bán 1 đơn), trung bình **21,79 ngày**, P90 = **75 ngày**.
- Nhóm **Net-Winner (`y_net_winner = 1`)**: Vòng đời trung vị **56 ngày** (TB **68,06 ngày**), nhưng **56,26% tổng đơn rơi vào ngay 30 ngày đầu tiên** (`orders_first_30d`) và trung vị **60,6% đơn tập trung vào đúng 1 tháng đỉnh** (`peak_month_share_pct`).
- **Hàm ý vận hành:** Với lead time nhập hàng **18 ngày** và ngưỡng hard-cutoff lễ **14 ngày**, nếu nhập hàng mùa vụ trễ hơn mốc 32 ngày trước lễ thì gần như chắc chắn kẹt tồn kho hoặc dính bão hoàn do giao trễ.

---

## 6. Ảnh Hưởng Của Giá Fulfill & Metadata SHEIN

### 6.1. Dải giá Fulfill (`fulfill_price` USD thuần) — Quy luật "Ngọt dưới 25 USD, Độc trên 35 USD"

| Dải giá fulfill | Số SKU | % SKU | Win Rate | Đơn TB | Hoàn TB | Margin TB | LN TB/SKU | Tỷ lệ lỗ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`< 15 USD`** | 14.715 | 47,26% | **19,39%** | 2,85 | **11,11%** | 17,21 USD | 40,58 USD | **1,73%** |
| **`15–25 USD`** | 14.661 | 47,09% | 17,98% | **2,91** | 16,11% | 17,22 USD | 42,33 USD | 2,08% |
| **`25–35 USD`** | 1.456 | 4,68% | **12,50%** | 2,24 | **21,48%** | 20,34 USD | 40,10 USD | 3,91% |
| **`35–50 USD`** | 263 | 0,84% | **12,17%** | 2,11 | **23,01%** | 26,41 USD | 44,32 USD | **5,70%** |
| **`50+ USD`** | 39 | 0,13% | **2,56%** | **1,31** | **38,97%** | 22,26 USD | 34,10 USD | **12,82%** |

> Khi giá fulfill vượt **25 USD**, tỷ lệ hoàn tăng gần gấp đôi (từ 11,1% lên 21,5%–39,0%), Win Rate rớt từ 19,4% xuống 12,5% (và chỉ còn 2,56% ở mốc 50+ USD), còn tỷ lệ lỗ vọt từ 1,73% lên **5,70%–12,82%**.

### 6.2. Số lượng size (`shein_n_sizes`) — Hiệu ứng chữ U ngược độc đáo (Freesize + Dải size rộng)

| Số lượng size | Số SKU | % SKU | Win Rate | Đơn TB | Hoàn TB | LN TB/SKU |
|---|---:|---:|---:|---:|---:|---:|
| **Thiếu size (0/NaN)** | 2.012 | 6,46% | **11,93%** | 3,09 | 15,50% | 41,63 USD |
| **1 size (Freesize / One-Size)** | 1.520 | 4,88% | **29,67%** | **4,12** | **7,95%** | **55,31 USD** |
| **2 size** | 426 | 1,37% | 16,90% | 2,62 | 10,76% | 32,49 USD |
| **3 size** | 917 | 2,95% | **12,87%** | 2,22 | 12,14% | **31,19 USD** |
| **4 size** | 7.925 | 25,45% | 15,17% | 2,28 | **15,88%** | 33,48 USD |
| **5 size** | 8.381 | 26,92% | 16,66% | 2,52 | 14,57% | 37,86 USD |
| **6 size** | 6.229 | 20,01% | **21,54%** | 3,30 | 13,01% | **48,51 USD** |
| **7+ size** | 3.724 | 11,96% | **23,71%** | **3,52** | 13,59% | **52,14 USD** |

**Giải thích cơ chế:**
1. **Nhóm `1 size`** (phần lớn là `one-size` đồ co giãn/lưới/nội y) đạt Win **29,67%** và hoàn chỉ **7,95%** vì loại bỏ hoàn toàn sai số chọn size.
2. **Với hàng chia size truyền thống (`3` → `7+` size):** Càng nhiều size, Win Rate tăng đều bậc thang từ **12,87% (3 size) → 23,71% (7+ size)**, LN/SKU tăng **+67%** (31,19 USD → 52,14 USD), đồng thời hoàn giảm từ 15,88% xuống 13,0%–13,6% vì khách chọn đúng cỡ hơn và nguồn cung SHEIN đủ size chứng tỏ sản phẩm là dòng chủ lực, ít đứt hàng.

### 6.3. Số ảnh gallery (`shein_n_gallery_imgs`), Màu sắc & Trạng thái Enrich
- **Thiếu SHEIN Enrich (`has_shein_enrich = 0`, 1.575 SKU = 5,06%):** Win Rate tụt mạnh chỉ còn **10,92%** (so với **18,72%** khi có enrich), tỷ lệ hoàn cao hơn (**17,38%** vs **13,91%**).
- **Số ảnh gallery:** Với nhóm crawl chuẩn (`4–6`, `7–10`, `11–15`, `16+` ảnh), nhóm **16+ ảnh** (10.307 SKU) đạt Win **18,77%** và LN **42,61 USD/SKU**, nhỉnh hơn nhóm 11–15 ảnh (Win 16,79%, LN 36,85 USD). *(Lưu ý cực quan trọng về thiên lệch nhóm `1–3 ảnh` ở Mục 8 bên dưới — không được nhầm lẫn!)*
- **Số màu (`shein_n_colors`):** Trong parquet hiện tại chỉ tồn tại 2 trạng thái: **Có 1 màu (70,68%)** đạt Win **19,09%** (LN 42,66 USD) và **Thiếu màu (29,32%)** chỉ đạt Win **16,47%** (LN 38,39 USD).

---

## 7. Sức Ảnh Hưởng Feature Trong Model v5.1 (3 Đầu CatBoost)

### 7.1. Tỷ trọng ảnh hưởng theo nhóm Feature (115 features)

| Nhóm Feature | `cb_cls` (Xác suất Win) | `cb_prof` (Lợi nhuận) | `cb_ret` (Tỷ lệ hoàn) | Vai trò trong v5.1 |
|---|---:|---:|---:|---|
| **SVD Multimodal (32-d)** | **44,07%** | **39,57%** | **49,95%** | Nén vector ảnh + text FashionSigLIP — chiếm gần 1/2 sức mạnh |
| **Multimodal Embedding & KNN** | **27,58%** | **27,91%** | **25,67%** | Tìm 30 hàng tương đồng thị giác/ngữ nghĩa lịch sử |
| **SHEIN Metadata** | 7,57% | 8,18% | 3,82% | `shein_n_sizes`, `shein_n_gallery_imgs`, `has_shein_enrich` |
| **Text / TF-IDF & Title** | 7,12% | 7,53% | 3,70% | Tín hiệu từ khóa OOF Ridge TF-IDF |
| **Price & Category** | 5,79% | 6,90% | **7,98%** | Danh mục & giá có trọng số cao hơn ở đầu dự đoán Hoàn |
| **Visual / Image Quality** | 5,93% | 7,11% | 4,07% | Độ phân giải ảnh (`vis_resolution_mp`), độ sạch nền, `cos_img_txt` |
| **Micro-Features (Style/KW)** | 1,95% | 2,81% | **4,82%** | Bổ trợ nhận diện chất liệu dễ hoàn (`sequin`, `formal`...) |

> **Kết luận kiến trúc:** **> 71%–75% sức mạnh dự đoán của cả 3 đầu CatBoost đến từ tín hiệu Multimodal (Ảnh + Văn bản FashionSigLIP: SVD-32 + Dense KNN + Ridge Embedding)**. Điều này giải thích bước nhảy vọt trên tập Holdout 1.500 SKU (`backtest_v5_1_mm_report.json`): **ROC-AUC tăng từ 0,6700 (v4 text-only) → 0,7404 (v5.1 multimodal)**, **Top-50 Net-Winner Lift tăng từ 2,44x → 3,91x** (37/50 mã Win!), và **Top-50 Profit tăng từ 5.593,54 USD → 9.239,76 USD (+65,2%, Lift 4,13x)**. Đồng thời, tầng Temporal Cutoff 14 ngày đưa tỷ lệ rò rỉ hàng trái mùa (`off_season_pct`) từ **12%–22% về đúng 0,0%** trên mọi fold.

### 7.2. Top 8 Feature mạnh nhất từng đầu Model

| Hạng | `cb_cls` (Win) | % | `cb_prof` (Lợi nhuận) | % | `cb_ret` (Hoàn hàng) | % |
|---|---|---:|---|---:|---|---:|
| 1 | `emb_knn_nw` | 5,81% | `emb_knn_prof` | 8,00% | `emb_knn_ret` | 7,73% |
| 2 | `emb_knn_max_sim` | 5,32% | `emb_knn_max_sim` | 4,33% | `emb_cent_margin` | 6,79% |
| 3 | `shein_n_sizes` | 4,22% | `shein_n_sizes` | 4,20% | `svd_15` | 2,82% |
| 4 | `emb_knn_top5_sim` | 3,60% | `vis_resolution_mp` | 3,72% | `svd_29` | 2,56% |
| 5 | `ridge_tfidf_nw` | 3,53% | `ridge_emb_prof` | 3,51% | `emb_knn_prof` | 2,44% |
| 6 | `ridge_emb_nw` | 3,37% | `ridge_tfidf_prof` | 3,34% | `svd_23` | 2,35% |
| 7 | `svd_7` | 2,89% | `emb_knn_top5_sim` | 2,95% | `svd_13` | 2,29% |
| 8 | `vis_resolution_mp` | 2,53% | `ridge_tfidf_nw` | 2,39% | `cat_v4` | 2,03% |

---

## 8. Kiểm Toán Chất Lượng Dữ Liệu & Các Thiên Lệch Cần Biết (Data Biases)

1. **Thiên lệch nguồn crawl gây ảo giác ở nhóm `1–3 ảnh gallery` (Confounding Bias — Phát hiện quan trọng!):**
   - Nhìn thô, nhóm `1–3 ảnh` (`n = 527`) có Win Rate tới **40,99%** và LN **97,04 USD/SKU**. Tuy nhiên, kiểm toán theo `shein_source` cho thấy **100% (527/527 SKU) của nhóm này đến từ nguồn `data_infer_listing`** — vốn chỉ lưu 1 ảnh đại diện cho các listing đã được tuyển chọn bán tốt sẵn (tương tự `crawlora_catalog`, n=766, Win=52,22%). Trong khi đó, các lô crawl đại trà `data_crawl_p1..p7` (n=21.723) có trung vị 14 ảnh và Win Rate 13,8%–15,4%.
   - **Bài học:** Không bao giờ suy diễn "ít ảnh thì bán tốt hơn"; cần luôn kiểm soát `shein_source` khi phân tích metadata.
2. **Bài học lỗi giá ngoại tệ từ Proxy Crawl (`shein_fx_factor`):**
   - Có tới **29.493 / 31.134 SKU (94,73%)** có `shein_fx_factor != 1.0` (trung vị **3,61x** — do proxy crawl SHEIN trả về giá nội tệ như SAR/AED/BRL thay vì USD), khiến `shein_price_raw` bị thổi phồng lên trung vị **36,84 USD** (gấp **2,46 lần** giá `fulfill_price` USD thuần trung vị **15,33 USD**).
   - Giải pháp PA3 trong v5.1 sử dụng trực tiếp `fulfill_price` USD thuần lúc Train (0% nhiễu tỷ giá) và quy đổi USD + `CAT_SHIP_OFFSET_USD` lúc Infer đã xử lý triệt để lỗ hổng này.
3. **Độ lệch ngành hàng (93,09% Thời trang vs 6,91% Phi thời trang):**
   - **Thời trang (28.983 SKU, 93,09%)**: Win 18,50%, LN 41,99 USD/SKU, Hoàn 14,41%.
   - **Phi thời trang — Phụ kiện, Trang trí/Quà, Khác (2.151 SKU, 6,91%)**: Win 15,85%, LN 33,60 USD/SKU, Hoàn thấp hơn (9,78%). Model v5.1 được huấn luyện tối ưu sâu cho Thời trang nữ; khi chấm hàng Phi thời trang cần thận trọng hơn.
4. **Khoảng trống dữ liệu Quý 1 (Q1 Gap):**
   - Tháng 1 và Tháng 2/2026 có **0 SKU**; Tháng 3 chỉ có **5 SKU**; Tháng 4 có **117 SKU**. Có tới **89,77% toàn bộ dữ liệu (27.949 SKU)** tập trung ở nửa cuối năm (T7–T12/2026). Do đó, khi dự báo cho mùa Xuân / Valentine / St. Patrick's Day ở Q1, Engine B phải dựa mạnh vào tầng Prior (Google Trends + Holiday Calendar) thay vì chỉ dựa vào KNN lịch sử KBT.
5. **Tỷ lệ thiếu trường dữ liệu:**
   - Thiếu `has_shein_enrich`: **1.575 SKU (5,06%)**
   - Thiếu thời gian đơn (`first_order_month`): **542 SKU (1,74%)**
   - Thiếu `shein_n_sizes`: **2.012 SKU (6,46%)**
   - Thiếu `shein_n_colors`: **9.130 SKU (29,32%)**
   - Thiếu `shein_rating` / `shein_review_count`: **27.571 SKU (88,56%)** (và v5.1 đã loại bỏ hoàn toàn 2 cột này để chống data leakage post-launch).

---

## 9. Checklist Quy Tắc Chọn / Loại Hàng Thực Chiến (Do & Don't Rules)

### NHÓM QUY TẮC NÊN CHỌN (DO — Ưu tiên nhập / đẩy test)

- [ ] **DO #1 — Săn "Vùng Vàng Co Giãn & Freesize":** Ưu tiên **Bodysuit**, **Jumpsuit / romper** (`mesh/sheer`, `lace`, `lingerie/sexy`, `ruched`, `cosplay`), và **Nội y / đồ ngủ** ở mức giá fulfill **`< 15 USD`**, đặc biệt bản **Freesize (1 size)** (Win 37%–50%, Hoàn chỉ 2%–8%).
- [ ] **DO #2 — Chọn hàng chia size đầy đủ (`>= 6 size`):** Với quần áo phân size truyền thống (Áo, Váy, Bộ đồ, Hóa trang), ưu tiên mã có **`6–7+ size`** (Win 21,5%–23,7%, LN 48–52 USD/SKU — cao hơn 1,5–1,8 lần nhóm 3–4 size).
- [ ] **DO #3 — Giữ giá fulfill trong "Vùng Ngọt" `< 25 USD`:** Lý tưởng nhất là **`< 15 USD`** (Win 19,4%, Hoàn 11,1%, Lỗ 1,7%) hoặc **`15–25 USD`** (Đơn TB cao nhất 2,91, LN 42,3 USD/SKU).
- [ ] **DO #4 — Nhập hàng mùa vụ đúng cửa sổ "Trước lễ 35–60 ngày":**
  - **Đồ bơi / Bikini:** Lên hàng từ cuối T4 – đầu T5 để đón đỉnh T6–T7 (69% đơn).
  - **Halloween / Cosplay:** Lên hàng cuối T8 – đầu T9 để đón đỉnh T10 (58,7% đơn).
  - **Áo len / Hoodie / Noel:** Lên hàng T10 để đón đỉnh T11–T12 (77%–85% đơn).
- [ ] **DO #5 — Tận dụng tín hiệu ảnh & KBT-TrendPulse v5.1 Top-50:** Ưu tiên mã có ảnh rõ nét (`vis_resolution_mp` tốt), đầy đủ thông tin SHEIN enrich và điểm `emb_knn_nw` / `Final_Score` v5.1 cao (Top-50 đạt **3,91x Win Lift** và **4,13x Profit Lift**).

### NHÓM QUY TẮC CẦN LOẠI / CẢNH BÁO ĐỎ (DON'T — Chặn lỗ & chặn hoàn)

- [ ] **DON'T #1 — Cấm nhập tràn lan "Váy tiệc giá cao":** Tuyệt đối cảnh giác với **`Váy liền` có từ khóa `embroidered` (38% hoàn), `chiffon` (33,3%), `sequin` (32,3%), `satin/silk` (27,0%), `prom/formal/evening` (26,9%), `maxi/long` (25,7%, Win chỉ 10,3%)**. Nếu vẫn muốn test, bắt buộc `fulfill < 20 USD` và đủ `>= 6 size`.
- [ ] **DON'T #2 — Chặn cứng dải giá fulfill `>= 35 USD` (đặc biệt `>= 50 USD`):** Mức `35–50 USD` có tỷ lệ lỗ **5,70%** và hoàn **23,0%**; mức `50+ USD` có Win chỉ **2,56%**, hoàn **38,97%** và lỗ **12,82%**. Tổ hợp `Váy liền × 35–50 USD × 3–4 size` là vùng chết tuyệt đối (Win 2,08%).
- [ ] **DON'T #3 — Loại các tổ hợp Dead-Zone phom cứng / khó bán:** Tránh **`Chân váy sequin`** (Win 2,4%), **`Jumpsuit/Quần cargo/wide leg`** (Win 2,9%–6,1%), **`Quần denim/jeans`** (Win 7,1%), **`Hóa trang corset/bustier`** (Win 4,3%), **`Phụ kiện beach/lace/cosplay`** (Win 3,3%–5,7%).
- [ ] **DON'T #4 — Không nhập mã thiếu metadata SHEIN / thiếu size:** Mã thiếu `shein_n_sizes` có Win chỉ **11,93%** (và rơi xuống **2,4%–5,8%** khi kết hợp với Váy liền/Bộ đồ/Đồ bơi).
- [ ] **DON'T #5 — Tuân thủ Hard-Cutoff 14 ngày trước lễ & Kiểm tra biên gộp trước khi chạy ads:** Không nhập/đẩy hàng lễ hội khi còn `< 32 ngày` (18 ngày lead time + 14 ngày cutoff). Luôn khóa sàn giá bán để đảm bảo `revenue_avg > fulfill_price * 1,6`, tránh lặp lại 1.892 SKU bị biên giá bán âm (`margin_usd < 0`).
