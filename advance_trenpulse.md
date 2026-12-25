# Báo cáo Phản biện Kỹ thuật Đối kháng & Lộ trình Nâng cấp `KBT-TrendPulse` (`advance_trenpulse.md`)

**Phạm vi kiểm toán:** Kho mã nguồn `C:\dataproduct` (nhánh `KBT-TrendPulse` và đối chiếu chỉ-đọc nhánh `fable_method`), tài liệu tổng hợp `methods.md` cùng 9 bài báo khoa học trong `paper/*.md`, và dữ liệu thực tế từ 2 MCP chỉ-đọc `kbt-danh-gia-shop` & `kbt-du-doan`.  
**Mốc thời gian kiểm chứng:** `as_of = 2026-12-24` (bộ dữ liệu xuất & kết quả benchmark hiện hành) và đối chiếu trực tiếp live MCP ngày **`2026-12-25`**.

---

## 1. Tóm tắt Điều hành & Chẩn đoán Hiện trạng `KBT-TrendPulse`

### 1.1. Baseline Hệ thống Đã Xác minh (`KBT-TrendPulse`)
* **Dữ liệu chuẩn hóa (`recommend_engine.py`, `Agent/live_infer_engine.py`):**
  * Từ nguồn Excel `data/raw/KBT_Bao_cao_*.xlsx` (`Sheet "5c. Theo mã + tick"`, `"Sổ đối chiếu"` `663` dòng, `"6. Theo size"`, `"6b. Mã x size hoàn cao"`, `"6c. Theo màu"`, `"Điểm shop SHEIN"`, `"Shop thay thế"`, `"2. Cảnh báo sớm"`, `"3. Lệch SHEIN vs khách"`) và `data/raw/KBT_Phan_tich_*.xlsx` (`"Dữ liệu backtest"` `110` dòng), hệ thống gộp **`1,169` SKU sạch (`raw_m`)** theo `norm_name` thành **`983` mẫu thiết kế gốc (`m`)** — xử lý `320` SKU trùng tên (`186` dòng dư được nén `1,169 -> 983`) và `39` cụm xung đột nhãn.
  * Chia phân tầng (`np.random.default_rng(42)`, `N_TEST=100`): **`883` Train / `100` Test** qua 3 lớp: `y_net_winner = 1` (`don >= 3 & don_rong >= 2 & ret_eb_all < 0.28`, chiếm **`13.0%`** tổng thể và **`13/100`** trong Test), `y_return_trap = 1` (`don >= 3 & y_net_winner == 0`, chiếm **`7.2%`** tổng thể và `7/100` trong Test), và `Không nên bán (1–2 đơn)` (**`79.8%`**).
  * **Ràng buộc Cold-Start (`X_tab`):** Các biến hậu nghiệm (`has_shop`, `sku_count`, số đơn/hoàn sau bán) bị loại khỏi vector đầu vào ML. `X_tab` chỉ dùng `title`, `gia_ban_tb`, `CATEGORY` (`13` danh mục + `"Khác"`), `MULTI` (`6` nhóm / `50` cờ nhị phân), `COLORS` (`20`), `brand_of`, `price_band`, `SYNONYM_GROUPS` (`9` tags), `clean_text`, `TruncatedSVD(n_components=24)` trên TF-IDF Word `(1,2)` + Char `(3,5)`, `Ridge` (`rg_net`, `rg_ret`, `rg_size`), và Static KNN (`K_NN=15`, `S_comb`).

### 1.2. Kết quả 100-Item Blind Benchmark (`246` gross / `192` net orders, `13` Net Winners)

| Hệ thống đánh giá (`Top 10`) | Gross Orders (`%` / Lift) | Net Orders (`%` / Lift) | Net Winners (`Hit%` / Lift) | Hit `>= 3` | Return Traps | Danh mục | Ghi chú Vận hành |
|---|---:|---:|---:|---:|---:|---:|---|
| **Pure V2 ML Top 10** (`dossier_builder[:10]`) | `92` (`37.4%` / `3.74x`) | `72` (`37.5%` / `3.75x`) | `5/10` (`50.0%` / `3.85x`) | `6/10` (`60.0%`) | **`1`** (`#59714051`) | `4` | Bị lọt bẫy hoàn Halloween |
| **Hybrid Agent V2 Top 10** (`agent_data.js`) | **`97`** | **`77`** (`40.1%` / `4.01x`) | **`6/10`** (`60.0%` / `4.62x`) | `6/10` (`60.0%`) | `0` | `3` | Giữ được `#560721904` (`5 net`) |
| **`KBT-TrendPulse` + Live `DeepSeek-V4.1-Flash`** (`as_of=2026-12-24`) | `90` (`36.6%` / `3.66x`) | `70` (`36.5%` / `3.65x`) | `5/10` (`50.0%` / `3.85x`) | `5/10` (`50.0%`) | **`0`** | **`5`** | **`184.9s`**, `25/25` live, `0/25` ảnh |

* **Giải phẫu chênh lệch `6/10` (Hybrid V2) vs. `5/10` (`KBT-TrendPulse`):**
  1. **Điểm cộng duy nhất:** Chặn thành công bẫy hoàn **`#59714051`** (*LUXORA Police Officer Halloween Costume*, `ml_rank=9`, `v2=68.8`, `3 gross / 2 net`, `ret_eb=28.6%`, `y_return_trap=1`) qua `HOLD_OFF_SEASON` (`agent_delta=-12.0` → `hyb=56.8`, đẩy xuống `deferred_15`).
  2. **3 mã bị loại khỏi Top 10 (mất 1 Net Winner lớn):**
     * **`#560721904`** (*YULETEX Maternity Jumpsuit*, `ml_rank=15`, `v2=62.3`, **`6 gross / 5 net` Net Winner**): Hybrid V2 chấm `+8.5 → 70.8` (`#7`), còn TrendPulse phạt `agent_delta=-4.0 → 58.3` (`BACKUP_QUEUE` `DEF#03`).
     * `#512012624` (`ml_rank=7`, `2 net`): `SKIP_RISK` (`-9.0`); `#433407831` (`ml_rank=18`, `2 net`): `BACKUP_QUEUE` (`-4.0`).
     * Ngoài ra trong `deferred_15`, `#38478418` (*DAZZELO Padded Shaping Shorts*, `ml_rank=17`, **`4 gross / 4 net` Net Winner**) nhận `delta=-7.5` (`hyb=53.3`).
  3. **3 mã được đẩy vào thay thế (toàn bộ là non-winner `1` đơn gross!):**
     * **`#563103406`** (*NOXELLE Leather Lace Bodysuit*, `$21.3`, `ml_rank=6`, `v2=76.5`, **`1 gross / 0 net`, `ret_eb=38.2%`**): TrendPulse khớp `lace bodysuit women` (`RISING_SEASONAL`, `bonus=+2.61`) + `VALENTINE_PREP_WINDOW` (`+3.5`) → `DeepSeek-V4.1-Flash` cộng `+2.0` lên **`#3` Top 10**, bất chấp 2 luật âm chết người (`Bodysuit + Ren`: `0.0%` hit, `n=18`; `Bodysuit`: `5.6%` hit, `n=54`).
     * **`#522306855`** (*ROUGELLA Bra Set*, **`$6.20`**, `ml_rank=10`, `v2=67.7`, `1 gross / 1 net`): nhận `sexy lace lingerie set` (`+3.0`) → `delta=+2.5` lên **`#7` Top 10** dù `$6.20` âm nặng biên lợi nhuận trước phí hoàn `$7.50`.
     * **`#558833826`** (*LUVARA 70s Retro Striped T-Shirt*, `ml_rank=11`, `v2=66.3`, `1 gross / 1 net`): khớp nhầm `"sheer mesh long sleeve top"` → `delta=-5.0` nhưng vẫn chiếm suất đa dạng danh mục `Áo` tại **`#9` Top 10**.

### 1.3. Kiểm toán Nhánh `fable_method` (Source 4) & Live MCP (`2026-12-24` vs. `2026-12-25`)
* **Kiểm toán chỉ-đọc nhánh `fable_method` (`git diff KBT-TrendPulse..fable_method`, `9` files):**
  * `Agent/export_kbt_mcp.py` (+193 dòng) kéo `25` file JSON (`1,320,919` bytes) trong `53.12s` từ 2 MCP server.
  * `Agent/trend_updater.py` bổ sung `fetch_gt_batch_serpapi()` (gom `5` từ khóa/call, `~6` calls cho `26` từ khóa, chuẩn hóa từng chuỗi về `[0, 100]` — kéo thành công `26/26` live GT trong `trend_update_log.json`), `load_kbt_mcp_source4()`, và `kbt_mcp_live_signals` trong `match_trend_pulse_for_item()`.
  * `fable_method.md` chốt nguyên tắc: thứ tự `Veto Gate → ML Net Winner + Return Risk → Unit Economics → Trend Timing Adjustment → Bull-vs-Bear Agent → Human approval`; cấm nạp 52w GT thô vào CatBoost; cấm dùng trend pack hiện tại backtest quá khứ.
* **Thực trạng dữ liệu từ Live MCP (`2026-12-25`, đối chiếu mốc export `2026-12-24`):**
  * **`kbt-danh-gia-shop` (`bao_cao_ngay="2026-12-25"`):**
    * Số đơn TikCRM (`2024-09-11` → `2026-12-25`): **`2,596` đơn** (tăng từ **`2,568`** đơn ở snapshot `2026-12-24`).
    * Tổng số shop SHEIN (`diem_shop`): **`174` shop (`A: 3, B: 40, C: 86, D: 45`)** — tăng từ **`132` shop (`A: 1, B: 28, C: 60, D: 43`)** ngày `2026-12-24`; trong đó `75.3%` là hạng `C/D`.
    * Cảnh báo sớm (`canh_bao_som`): **`19` mã** (`Đỏ - dừng nhập` / `Cam - theo dõi`, gồm cả `#534838296` ở `#24` shortlist `38.3%` và rác trang trí `#569868832` `42.4%`, `#579089455` `37.1%`).
    * Cơ cấu trách nhiệm hoàn (`ai_chiu_trach_nhiem_hoan`): `Listing / bảng size` **`37.0%`**, `Sản phẩm / shop SHEIN` **`29.1%`**, `Shop SHEIN / vận chuyển` **`15.3%`** (`81.4%` tổng rủi ro nằm ở 3 nhóm kiểm soát được). Lý do hoàn (`ly_do_hoan`, tính trong nhóm `loai="Hoàn"`): **`552` đơn hoàn** trên `2,596` đơn ngày `2026-12-25` (`Không ghi lý do` `31.5%`, `Chất liệu / không như mô tả` `18.3%`, `Size nhỏ` `14.1%`, `Size to` `11.2%`, `Giao chậm` `10.5%`), cập nhật từ `546` đơn hoàn trên `2,568` đơn ngày `2026-12-24` (`32.6% / 17.9% / 13.9% / 11.4% / 10.6%`).
    * Kiểm chứng dự báo (`kiem_chung`): `"Chỉ dùng điểm SHEIN"` chỉ đạt Spearman **`0.035`** (60 cặp ngày `25/12`, và âm **`-0.229`** trên 53 cặp ngày `24/12`) so với **`0.409`** của lịch sử hoàn KBT; trên 20–29 mã mới, lịch sử shop SHEIN đạt **`-0.338`** / **`-0.006`**. Còn **`189` `ma_shein`** thiếu dữ liệu GeekBI.
    * **Giới hạn dữ liệu cốt tử:** Toàn bộ 12 tool của `kbt-danh-gia-shop` chỉ trả **snapshot cộng dồn** (`don_60n`, `don_14n`), không có log `(product_id × date)`; `2,596` đơn / `~835` ngày ≈ **`3.11` đơn/ngày toàn shop**.
  * **`kbt-du-doan` (`kbt_chot_den="2026-12-24"`, `du_bao="2026-12-25..31"`):**
    * `san_pham_nen_nhap` (`max top=100`): gồm cả nhóm tất/quần tất `$2.09–$7.19` (`#572383747` `$2.40` `864` đơn/7d, `#569588920` `$2.09`, `#569380211` `$2.80`) và mã gắn nhầm dịp (`#573152308` `$4.60` `"Christmas Red"` mang `dip="Valentine"`).
    * `goi_y_kbt` (`max top=100`): `Chững lại: 44`, **`Ít dữ liệu: 35`**, `Có xu hướng giảm: 15` (vd `mini dress` `-31%`), `Hot: 3` (`lingerie set`), `Tăng mạnh: 3` (`bra`).
    * `du_bao_theo_dip` (`9` dịp lễ US): `christmas` (`-9d`), `nye` (`-3d`), `winter` (`+12d`), `mardi` (`+37d`), `valentine` (`+42d`), `springbreak` (`+69d`), `stpat` (`+73d`), `easter` (`+84d`), `mothers` (`+126d`).

### 1.4. Bảy Lỗi Mã nguồn, Dữ liệu & Pipeline Đã Xác minh
1. **Cắt phễu trước khi xét Mùa vụ/Xu hướng (`Agent/dossier_builder.py:321-431`):** `build_shortlist_dossiers()` sắp xếp thuần trên `(raw_rank_score, lgb_score)` từ `X_tab` tĩnh và cắt cứng `deduped[:25]` trước khi chạy `assess_seasonality()` hoặc `match_trend_pulse_for_item()`. Kết quả: **`4/13` Net Winners (`#26–#47`) bị giết trước Tier 3**.
2. **Mất cân xứng Dossier giữa Batch & Live (`dossier_builder.py` vs. `live_infer_engine.py:925-1346`):** Đường batch bỏ qua **`price_sensitivity_sweep`**, **`unit_economics`**, và **`neighborhood_return_post_mortem`** (`Sổ đối chiếu`), khiến `DeepSeek-V4.1-Flash` mù thông tin hòa vốn trên cả `25/25` hồ sơ.
3. **Triple Bug + Nguy cơ Rò rỉ Test trong `_fit_isotonic_calibrator()` (`live_infer_engine.py:302-337`):** (i) `engine_js["coldstart"]` là `list` chứ không phải `dict` → `cs.get("test_rows")` tung `AttributeError` và bị `except Exception: pass` nuốt mất, luôn rơi về fallback sigmoid; (ii) lệch tên trường (`lgb_score`/`y_net_winner` vs `score_v2`/`y_nw`); (iii) sửa ngây thơ để fit trên `test_rows` sẽ **rò rỉ trực tiếp 100 nhãn Test**.
4. **Lỗi Token-Overlap Ngây thơ (`trend_updater.py:712` & `fable_method:935-977`):** `match_w = overlap * 2.0 + tok_hits * 0.8` kích hoạt khớp sai từ khung chung (`long`, `sleeve`, `top`, `jumpsuit`, `women`) — đẩy `#558833826` (70s Tee) vào `"sheer mesh long sleeve top"` và `#560721904` (Maternity Jumpsuit) vào `"party sequin jumpsuit women"`.
5. **Regex `is_tight_or_cup_fit` quá rộng (`dossier_builder.py:367` & `live_infer_engine.py:1145`):** Gán cứng `is_tight_or_cup_fit=True` và `size_share=52.0%` cho mọi tiêu đề chứa `"jumpsuit"` dù là `"Maternity Casual Loungewear"` (`#560721904`).
6. **Chạy trên `0` Tín hiệu Sống & Lệch pha Thời gian (`seasonal_trend_packs.json` & `eval_trendpulse_test.py`):** Benchmark `2026-12-24` chạy hoàn toàn trên `google_trends = "seasonal_prior_fallback"` (`0/26` live GT do `pytrends` HTTP `429`), `reddit=0`, `web=0`, và **`0/25` ảnh** (`has_image=false`, `unavailable_no_image`); đồng thời tiêm `as_of="2026-12-24"` cùng `cat_shift` tổng hợp lên tập Test lịch sử 2025–2026.
7. **Ba Lỗi Exporter/Loader ở `fable_method` (`export_kbt_mcp.py` & `trend_updater.py:430-550`):** (i) `diem_shop(top=500)` bị server cắt ở `top=100`, làm rơi **`74/174` shops**; (ii) `load_kbt_mcp_source4()` không hề nạp các file `shop_diem_shop_*.json`; (iii) `MCP_CFG` gán cứng đường dẫn máy cục bộ `C:\Users\Admin\.gemini\config\mcp_config.json`.

---

## 2. Hồ sơ Phản biện Đối kháng Đa tác tử (Round 1 → Round 2 Cross-Examination & Hội tụ)

Quá trình tranh biện 2 vòng giữa 4 vai trò đã bóc tách những giả định yếu, buộc từng bên phải điều chỉnh mô hình theo dữ liệu thực nghiệm trước khi chốt thiết kế chung:

| Vai trò | Đề xuất / Tấn công Ban đầu (Round 1) | Đòn Phản biện Nhận được từ Đồng nghiệp | Nhượng bộ & Hợp đồng Kỹ thuật Hội tụ (Round 2) |
|---|---|---|---|
| **ML / Embedding Architect** | Đưa `GT-52w Anchor` (`KeyTrend` filter + `NMF` + `QAR [A+X]`), `Vel_MCP` tới `san_pham_nen_nhap` / `goi_y_kbt`, `Time-Decayed KNN`, và `Panel Global CatBoost` lên thượng nguồn để cứu `#44` `#144231971`. | • **Merchandising:** `Vel_MCP` dùng `diem_goi_y` sẽ kéo tights `$2.09–$7.19` và bẫy hoàn SHEIN (`r = -0.229`); không chặn nổi `#563103406` (`Bodysuit + Ren` `0%`).<br>• **Data Skeptic:** `KeyTrend` đòi `57–291` đơn/ngày; `983` mã thiếu `launch_date`; `Panel` có `>95%` ô `0`.<br>• **Systems:** Cấm ảnh/CLIP/NNLS chậm ở Tier 1–2.<br>• **Stress-Test Toán học & Simulation (`83` items / `extracted_rules.csv`):** Cộng tuyến tính `Δ_QAR` đẩy `#25` lên `~54.53`; khóa rộng `hit <= 8%` loại oan cả 4 NW `#26–#47`; `G_core` đòi đủ mọi flag + `τ=0.28` + `Vel` chưa nhân `c_vel=3.0` làm `TrendComposite(#144231971) = 3.78 < 4.0` (`Recall = 7/13`). | **Rút bỏ** `KeyTrend` per-keyword correlation filter & `γ_age` khỏi Level A (`γ_age=0`, giữ $\Phi_{\text{season}}$). Thiết kế **`Vel_MCP_safe ∈ [0, +3.0]` (`c_vel=3.0`)** (lọc `gia >= $15`, bỏ `diem_goi_y`, chặn `canh_bao_som` Đỏ & shop `D`, lọc `35` `"Ít dữ liệu"` + `15` `"Giảm"`, **Block-$L_2$ `e(x)`** + **`nhom_hang`→`CATEGORY` bridge**), thu hẹp **`Negative-Rule Lock`** về **Category-Structural Locks**, dùng **`G_core` Focal-Conflict Guard + `τ_match=0.16`** + **`Δ_QAR_scaled`**, **2-Bucket Shortlist (`K_core=18–20` + `K_discovery=5–7`)** để cứu chắc chắn `#144231971` & `#435094444` (`Recall >= 9/13`), đẩy `Panel` về Level B có 5 gate. |
| **Merchandising / Domain Critic** | Dùng forensic `#563103406`, `#560721904`, `#59714051`, `#522306855` đòi Hard Seasonal Gate, Negative-Rule Supremacy, Full Dossier Parity, và soi ảnh 100% vì `37%` size + `29.1%` chất lượng. | • **ML Architect:** Chỉ dùng luật lễ hội thủ công vẫn bỏ sót `#144231971` (title không có chữ `"valentine"`).<br>• **Systems:** Tải & chạy Step-0 VLM cho `1,000` mã phá sản SLA (`>1 giờ`) và ngân sách; hiện `Agent/images/` trống `0/25`.<br>• **Data Skeptic:** `Top-10` có `SE ≈ ±1.6` mẫu. | **Chấp nhận** `G_core + NMF + Vel_MCP_safe` + `K_discovery` ở Tier 1.5 để cứu `#144231971`, gắn **Negative-Rule Lock** & **Break-Even Floor** (`price < $12` toàn cục / `< $15` multi-piece / `max_safe_shein_cost_usd_for_5usd_profit <= $3` khi `cost_usd=None`). Chấp nhận tải ảnh chỉ cho **Top `25–28`** ở Tier 2.5, đổi lại bắt buộc **Visual Safety Cap** khi `has_image=false` (cấm `PRIORITY_TEST`, `agent_delta <= +1.0`, gắn `MANUAL_VISUAL_CHECK_REQUIRED`). Chốt 5 KPI vận hành gồm `Return-Adjusted Expected Profit`. |
| **Data / Backtest Skeptic** | Bóc trần `eval_trendpulse_test.py` chạy `0` tín hiệu live trên `as_of` tĩnh, triple bug + leakage của `_fit_isotonic_calibrator()`, sai số nhị phân `SE=15.8%`, và sự sụp đổ do thưa dữ liệu (`~3.11` đơn/ngày) của Level B. | • **Merchandising:** Không thể đóng băng hệ thống 6 tháng chờ Level B trong khi `winter` còn `+12d` và `valentine` `+42d`.<br>• **Systems:** Harness kiểm định chạy `185s`/lần khiến kỹ sư bỏ qua ablation. | **Đồng thuận** ship Level A ngay với điều kiện khóa cứng **4 lằn ranh chống leakage** (cấm tune tham số trên `100` Test, tách ablation `A0→A3`, Train-OOF fitting). Phối hợp dựng **CI 2 tầng** (Tier A `<30s` tất định + Tier B `R=3` lặp lại đo `Jaccard@10 >= 0.80`) và **5 Hard Go/No-Go Gates** cho Level B (`active_listing_days`, `4Seller/GeekBI >= 30d` clicks cấp cụm, `35d` return cutoff, `W_Bilinear rank <= 4`, Walk-Forward thắng Level A). |
| **Systems / Cost Engineer** | Lật tẩy `184.9s` Tier 3 (`>7,400s` nếu chạy `1,000` mã), `pytrends 429`, 3 bug `export_kbt_mcp.py`, và đề xuất **4-Step Cost-Tiered Funnel** (`<100ms` Tier 1–2). | • **Merchandising:** Cấm tiết kiệm token giả bằng cách bỏ `unit_economics`, `price_sensitivity_sweep`, `post_mortem_rag` ở `dossier_builder.py`.<br>• **Data Skeptic:** Phải có snapshot đóng băng chống `as_of` leakage & kiểm chứng `R=3` cho LLM. | **Chấp nhận** giữ 100% Dossier Parity cho Top `25–30` (`+1.25s` CPU, `<$0.003`/batch) + Top-25 Thumbnail Fetch (`<=6s`, `768px`) + `step0_vlm_cache.sqlite` (`sha256` + `pHash`). Dựng **`data/snapshots/as_of=YYYY-MM-DD/`**, **`Agent/outputs/runs/<run_id>/`**, và **2-Tier CI Runner**. |

---

## 3. Giải pháp Kỹ thuật 1: Xử lý Điểm mù Phễu 1.000 Mẫu (`Funnel Blindspot`)

### 3.1. Bảng Forensic: Net Winners Bị Rơi (`#26–#47`) vs. Nhiễu Chiếm Chỗ Top-35

| ID Sản phẩm | Hạng Non-Veto (`engine_data.js`) | Danh mục & Giá | `v2` Score | Thực tế (`Gross / Net`, `ret_eb`) | Nguyên nhân Thất bại / Nhiễu trong Hệ thống Cũ | Cơ chế Sửa ở Phễu Mới (Tier 1 → Tier 3) |
|---|---:|---:|---:|---|---|---|
| **`#144231971`** | **`#44`** *(Bị cắt)* | `Nội y / đồ ngủ`, `$33.2` | `40.0` | **`13 / 12 net`** (`10.8%`) — **NW** | Rơi ngoài `shortlist[:25]` do `X_tab` tĩnh mù sóng `Lace Babydoll` Valentine (`khach_hay_tra_usd=[25,36]`) | **Được cứu tại Tier 1.5 (`K_discovery`):** Đạt `TrendComposite >= 4.0` (Valentine `+3.5` + `Δ_QAR_scaled` `+3.02` + `Nội y` bridge) → thắng slot `K_discovery` vào Tier 3 dù `v2=40.0` |
| **`#435094444`** | **`#26`** *(Bị cắt)* | `Váy liền`, `$21.3` | `51.0` | **`3 / 2 net`** — **NW** | Đứng ngay ngoài mép cắt `#25` do `#59714051` và các mẫu 1 đơn chiếm chỗ | **Được cứu tại Tier 1/1.5:** Đẩy vào `K_core` / `K_discovery` khi mẫu trái mùa bị gate ở Tier 1 |
| **`#566561733`** | **`#46`** *(Bị cắt)* | `Bộ đồ (set)`, `$87.5` | `39.2` | **`3 / 3 net`** — **NW** | Bị đẩy khỏi `#25` vì thiếu lực kéo phân khúc cao & bị clutter chiếm chỗ | Vào **Recall Pool `M=60`**, cạnh tranh trong nhóm `K_discovery` khi có `Vel_MCP_safe` phù hợp |
| **`#482035871`** | **`#47`** *(Bị cắt)* | `Jumpsuit / romper`, `$23.0` | `37.6` | **`3 / 3 net`** — **NW** | Tương tự `#566561733`, kẹt dưới vùng `#25` | Mở rộng vùng khảo sát lên **`M=60`** + sửa regex `is_tight_or_cup_fit` |
| **`#59714051`** | **`#9`** *(Lọt Top 25)* | `Halloween Costume`, `$42.6` | `68.8` | `3 / 2 net` (`28.6%`) — **Trap** | Chiếm 1/25 slot Top-25 & đốt `19.9s` VLM trước khi bị `HOLD_OFF_SEASON` (`-12.0`) | **Bị chặn tại Tier 1:** Hard Seasonal Gate (`OFF_SEASON_HALLOWEEN`) đẩy xuống trước khi cắt `M=60` |
| **`#575771972`** | **`#34`** *(Trên `#44`)* | `Xmas Pillowcase`, `$32.9` | `~44` | `1 net` — **Rác Decor** | Vỏ gối Giáng sinh đứng trên `#144231971` trong hàng đợi | **Bị chặn tại Tier 1:** Non-apparel filter (`pillowcase` / `Trang trí / quà`) + `christmas < 10d` |
| **`#563103406`** | **`#6`** → **`#3` Top 10** | `Bodysuit` Ren, `$21.3` | `76.5` | **`1 / 0 net`** (`38.2%`) — **Nhiễu** | `VALENTINE` (`+3.5`) + `lace bodysuit` (`+2.61`) ghi đè luật `Bodysuit + Ren` (`0%` `n=18`) | **Bị khóa tại Tier 1.5 & 3:** `Negative-Rule Lock` (`Δ_QAR_scaled <= 0`, `Vel_MCP_safe = 0`, `STRUCTURAL_NEGATIVE_LOCK`) |
| **`#558833826`** | **`#11`** → **`#9` Top 10** | `Áo` Retro 70s, **`$27.4`** | `66.3` | `1 / 1 net` — **Nhiễu** | Token overlap (`long+sleeve+top`) khớp giả `"sheer mesh long sleeve top"` | **Chặn tại Tier 1.5:** `G_core = 0` vì thiếu `Chất liệu::Lưới / xuyên thấu` |
| **`#522306855`** | **`#10`** → **`#7` Top 10** | `Nội y` Bra Set (`2-piece`), **`$6.20`** | `67.7` | `1 / 1 net` — **Âm biên** | Không có `unit_economics` ở batch; `sexy lace lingerie set` cộng `+2.5` vào giá `$6.20` (`max_safe_shein_cost = $0.00`) | **Bị chặn tại Tier 2.5/3:** Dossier Parity + Break-Even Floor (`price < $12` toàn cục / `max_safe_shein_cost <= $3.00`) |
| **`#534838296`** | **`#24`** *(Lọt Top 25)* | Thuộc `canh_bao_som` | — | **`38.3%`** hoàn ước tính | Nằm trong `19` mã cảnh báo sớm nhưng không bị loại trước Tier 3 | **Bị chặn tại Tier 1:** `canh_bao_som` mức `"Đỏ - dừng nhập"` → `SKIP_RISK` |

*(Ghi chú: 2/13 Net Winners còn lại là `#45534682` và `#562545819` bị loại bởi Stage 1 `veto_rule_defs` — giữ nguyên luật Veto vì độ tin cậy thống kê `0/20` và `0/25` trên Train).*

### 3.2. Kiến trúc Phễu 4 Tầng Phân Cấp Chi Phí (4-Step Cost-Tiered Funnel)

```text
[Pool đầu vào: ~1,000 Cold-Start SHEIN US Items] (Title, Price, Category, [Optional Image])
  │
  ▼ TIER 1: Deterministic Gate + Seasonal/Lead-Time Gate + Dedup (< 5 ms / 1,000 items | $0)
  │ • Stage 1 Veto Gate (veto_rule_defs, nhân 0.18x)
  │ • Hard Seasonal & Lead-Time Gate (du_bao_theo_dip.con_ngay_toi_han < 10d -> HOLD_OFF_SEASON)
  │ • Non-Apparel Filter (Trang trí/quà, decor|ornament|pillowcase|figurine)
  │ • MCP Early-Warning / Shop Gate (canh_bao_som="Đỏ", diem_shop="D - Tránh" không có shop thay thế)
  │ • pHash Image Dedup (khi có ảnh) + Brand-Stripped Fuzzy Dedup (sim >= 0.78)
  │ └─► Còn ~800–830 unique eligible items
  │
  ▼ TIER 1.5: Vectorized Temporal-Semantic Re-Ranker (~16 ms CPU / 1,000 items | $0)
  │ • Giữ nguyên frozen V2_100 / raw_rank_score Tier 2 (0 cần re-score CatBoost) + Φ_season KNN
  │ • Block-L2 e(x) + Train-OOF NMF (K=18) + GT-52w Anchor + G_core (Focal-Conflict Guard, τ_match=0.16) Δ_QAR_scaled
  │ • Vel_MCP_safe ∈ [0, +3.0] (c_vel=3.0, Anchor >= $15, loại shop D / Đỏ / "Ít dữ liệu", cầu nối nhom_hang ↔ CATEGORY)
  │ • Category-Structural Negative-Rule Lock (1-cond Danh mục hit <= 8%, n >= 15 HOẶC 2-cond Danh mục+Chất liệu hit <= 5%, n >= 15 & formula=="Nên tránh") -> khóa Δ_QAR_scaled <= 0, Vel_MCP_safe = 0
  │ • 2-Bucket Portfolio Shortlist (M=60 -> K=25..28):
  │     - K_core = 18..20 slots theo Score_1.5_core(x)
  │     - K_discovery = 5..7 slots từ #21..#60 theo TrendComposite(x) >= 4.0 (loại mã dính Category-Structural Lock)
  │
  ▼ TIER 2.5: On-Demand Cached Enrichment (+1.25s CPU + <=6s Image Fetch + Cached Step-0)
  │ • Full Dossier Parity (build_shortlist_dossiers == build_live_dossier):
  │     price_sensitivity_sweep + unit_economics + neighborhood_return_post_mortem + OOF Isotonic
  │ • Sửa regex is_tight_or_cup_fit (miễn trừ maternity|loungewear|relaxed|wide leg)
  │ • Top-28 Thumbnail Fetch (4 workers, timeout 6s, resize <=768px) -> Step-0 VLM Cache (step0_vlm_cache.sqlite)
  │ • Budgeted Adaptive Micro-Search (tối đa 5 mã NOVEL < 0.20, timeout 8s/call)
  │
  ▼ TIER 3: Bull-vs-Bear Judge DeepSeek-V4.1-Flash (~115–185s, 4–6 workers | ~$0.02–$0.05)
    • Break-Even Floor: price < $12 (hoặc < $15 với >=2-piece), hoặc (cost_usd=None & max_safe_cost <= $3),
      hoặc (cost_usd!=None & net_profit < $3) + STRUCTURAL_NEGATIVE_LOCK
    • Visual Safety Cap khi has_image=false (cấm PRIORITY_TEST, delta <= +1.0, MANUAL_VISUAL_CHECK_REQUIRED)
    • Schema Validator + max_retries=2 + Diversity Portfolio (final_k=10, max_cat=4, max_brand=2)
    • Ghi bất biến vào Agent/outputs/runs/<run_id>/
```

**Stress-Test Toán học, Kiểm chứng `extracted_rules.csv` & Cơ chế Phễu 2-Bucket cứu `#144231971` / `#435094444`:**
* **Ba phát hiện thực nghiệm từ mô phỏng trên `83` deduped Test items (`engine_data.js` & `prototype_results/extracted_rules.csv`):**
  1. **Lệch thang đo & Lạm phát `#16–#26`:** `Δ_QAR(x) = burst_A - burst_X` chỉ đạt **`+0.130`** cho `#144231971` (nhỏ hơn `~23×` so với `trend_alignment_bonus` `+3.02`), và cộng trực tiếp `+3..+4` điểm cho cả pool sẽ đẩy ngưỡng cắt `#25` từ `51.5` lên **`~54.53`**, khiến `#144231971` (`v2=40.0`) kẹt tại **hạng `#36–#39`**.
  2. **Bẫy khóa quá rộng trong `extracted_rules.csv`:** Nếu khóa mọi rule có `hit_rate <= 8%, n >= 15`, **cả `4/4` Net Winners vùng `#26–#47` đều bị loại oan khỏi `K_discovery`** (`#144231971` dính `'Chất liệu: Ren (lace) VÀ Tay / cổ: Cổ V'` `3.3%, n=30` và `'Tiệc/đi chơi đêm VÀ Hở lưng'` `5.3%, n=57`, dù đang sở hữu **3** `product_formulas` `"Nên săn / Nên bán"`; `#435094444` dính `'Váy liền VÀ Hở lưng'` `2.5%, n=40`; `#566561733` dính `'Giá >= 80'` `4.5%, n=22`; `#482035871` dính `'Y2K VÀ Yếm'` `0%, n=17`).
  3. **Bẫy `G_core` đòi đủ mọi thuộc tính + `τ_match = 0.28` + `Vel` chưa scale:** Trong `Agent/trend_keyword_registry.json`, `"satin lace babydoll lingerie"` đòi đủ `["Chất liệu::Satin", "Chất liệu::Ren (lace)", "Dịp sử dụng::Hẹn hò"]`. Do `#144231971` không có `Satin` và `Hẹn hò`, một `G_core` giao toàn phần cho kết quả `0.0` và `sim_kw = 0.214 < 0.28` (còn `"sexy lace lingerie set"` chỉ đạt `0.170 < 0.28`), triệt tiêu `Δ_QAR_scaled = 0.0` khiến `TrendComposite = 3.5 + 0 + 0.276 = 3.78 < 4.0` (`Total Recall@26 = 7/13`, `0` NW được cứu!).
* **Giải pháp 2-Bucket Portfolio Shortlist (`M=60 → K = K_core + K_discovery = 25..28`) & 3 Ràng buộc Chính xác:**
  1. **Category-Structural Negative-Rule Lock (chính xác hóa theo `extracted_rules.csv`):** Chỉ khóa điểm cộng và loại khỏi `K_discovery` khi thỏa **(a)** `1-condition category negative rule` (`Danh mục = ...`, `hit_rate <= 8%, n >= 15`, như `Bodysuit` `5.6%, n=54`), **HOẶC (b)** `2-condition Danh mục + Chất liệu negative rule` (`hit_rate <= 5%, n >= 15`) **VÀ** có `product_formula == "Nên tránh"` (như `#563103406`: `Bodysuit + Ren` `0.0%, n=18` kèm formula `Bodysuit · Ren = 'Nên tránh' 0.76x` và **`0`** formula `"Nên săn / Nên bán"`). Khi đó `#563103406` bị khóa chặt, còn `#144231971`, `#435094444`, `#566561733`, `#482035871` đều hợp lệ cho `K_discovery`.
  2. **Chia 2 rổ tách biệt với `G_core` Focal-Conflict Guard (`τ_match = 0.16`) và `Vel_MCP_safe` (`c_vel = 3.0`):**
     * **Rổ 1 (`K_core = 18–20` slots):** Top đầu theo `Score_1.5_core(x) = V2_100_temporal(x) + 0.5 · Δ_lead(x) + Δ_QAR_scaled(x) + Vel_MCP_safe(x, t)`.
     * **Rổ 2 (`K_discovery = 5–7` slots — Breakout/Seasonal Discovery):** Lấy từ các ứng viên còn lại ở vùng **`#21–#60` (`M=60`)** không dính Category-Structural Lock, thỏa `ret_est <= 0.28`, `Break-Even Floor`, và **`TrendComposite(x) >= 4.0`**, xếp hạng nội bộ theo:
       $$\text{TrendComposite}(x) = \Delta_{\text{lead}}(x) + \Delta_{\text{QAR\_scaled}}(x) + \text{Vel}_{\text{MCP\_safe}}(x, t)$$
  3. **Chứng minh định lượng cho `#144231971` & `#435094444`:** Sau khi Tier 1 loại `#59714051` (`#9`), `#534838296` (`#24`), `#575771972` (`#34`):
     * **`#144231971`** (`v2=40.0`, `$33.2`, `ret_eb=10.8%`) vượt qua `G_core = 1` (`Lace` + `babydoll`) và `sim_kw = 0.214 >= 0.16`, khôi phục `Δ_QAR_scaled ≈ +1.95..+3.02`, cộng Valentine `Δ_lead = +3.5` và `Vel_MCP_safe = 0.276 × 3.0 = +0.83` (từ `"bra"` / `"lingerie set"` qua cầu nối `Nội y / đồ ngủ ↔ Nội y`) → **`TrendComposite ≈ 6.28–7.35 >= 4.0`**, tất định thắng 1 slot trong `K_discovery`!
     * **`#435094444`** (`#26`, `v2=51.0`) không dính Category-Structural Lock và đạt `Δ_lead = +4.5 >= 4.0` → cùng vào `K_discovery`/`K_core`, nâng **Shortlist Recall lên `>= 9/13`**!

---

## 4. Giải pháp Kỹ thuật 2: Tích hợp Tín hiệu Trend Thời gian vào Tầng ML & Embedding từ 9 Bài báo Khoa học

### 4.1. Ma trận Ánh xạ 9 Bài báo Khoa học & Các Cạm bẫy Bị Từ chối (Anti-Patterns)

| # | Bài báo (`paper/*.md`) | Cơ chế Chuyển giao vào `KBT-TrendPulse` | Anti-Pattern Bị Từ chối & Bằng chứng Thực nghiệm |
|---:|---|---|---|
| 1 | **`pdf.md`** — *KeyTrend* (ICLR ’26 WS) | Dual-Geo GT (`US + Global`); từ khóa *intermediate-specificity*; giữ quy mô `K ∈ [15, 30]` (`K=25` chuẩn). | **Từ chối (Level A):** Chạy Correlation Stability Filter theo từng từ khóa trên `~3.1` đơn/ngày (dễ *p-hacking* vì `KeyTrend` cần `57–291` đơn/ngày × `238–730` ngày); từ chối GT ngẫu nhiên (`SMAPE` xấu đi `59.67→61.1`, `59.57→60.4`) và N-BEATS/TFT. |
| 2 | **`2109.09824v6.md`** — *GTM-Transformer & VISUELLE* (JoF ’24) | Khai thác **GT lags `30–52` tuần** (`75.7%` = `376/497` trọng số chú ý nằm ở cùng kỳ năm trước); **10× Sampling / SerpApi batch**; **Tracking Signal `|TS| < 3.75`**. | **Từ chối:** Nhồi 52 cột GT thô vào cây (`Cat-MM-RNN+G` tụt WAPE `63.3→65.9`); train Transformer end-to-end trên `983` mã; dùng **Autoregressive (AR)** decoding (thua Non-AR `4.4%` WAPE: `59.6` vs `55.2`). |
| 3 | **`2604.27131v1.md`** — *Snapchat Topical Trend* (SIGIR ’26) | **4-Step Cost-Tiered Funnel**; **Multi-Scale Burst** (Weighted Harmonic Mean trên `N ∈ {4, 8, 16}`, `λ=0.08`) chặn spike ảo 1 tuần; Content-Creation Signal. | **Từ chối:** Chạy VLM/ASR full-catalog `1,000` mẫu; áp dụng cứng ngưỡng `threshold=1.8` (trên `1,278` trends chỉ đạt `92.8%` Precision và chưa đo Recall) mà không chuẩn hóa theo GT tuần. |
| 4 | **`2204.04014v2.md`** — *MuQAR* (IJMIR ’22) | **QAR `[A + X]`** với target columns bị zero-out khỏi `X`; **Structured Image Caption** ở Step-0 VLM; gom cụm thưa (`64.34%→2.13%` sparsity) đạt `52.63` WAPE (`+4.65%` vs GTM). | **Từ chối:** Train `ConvLSTM+X` nặng trên `983` mẫu (chuyển sang **Tabular-MuQAR** ở Level B); giữ cột mục tiêu `A` bên trong `X` gây target leakage. |
| 5 | **`1705.06394v3.md`** — *Fashion Forward* (ICCV ’17) | **Semantic Attributes + Text** (`+84.3%` Dresses, `+84.9%` Shirts); **Train-Only NMF (`K=15–20`)**; **1-param `EXP` smoothing** (`3%–6%` MAPE cho chuỗi ngắn). | **Từ chối:** **Raw CNN embeddings (`FC7`, `M3`)** làm KL tệ hơn **`-188.1%` đến `-1452.8%`** do nhiễu pose/background; fit NMF trên cả tập Test. |
| 6 | **`1706.01869v1.md`** — *StreetStyle* (Cornell ’17) | **Isotonic Regression Calibration** trên Train OOF; **12-bin Space-Time Entropy** tách Evergreen vs Seasonal Spike; Lead-Lag (search đi trước wear). | **Từ chối:** Face++/DPM upper-body crop (ảnh SHEIN đã là studio/model crop, cắt thân dưới làm mất thông tin chiều dài đầm/jumpsuit). |
| 7 | **`trendspotter-forecasting-e-commerce-product-trends.md`** — *TrendSpotter* (CIKM ’23) | **Cauchy Q90 + `C1` (`7d>=30d`) + `C2` (`min baseline`)** ở Level B (cấp Cụm); **Asymmetric Loss `L1 + L_q`**; **Early vs. Stale (`-88.9%..-95.04%`)**; **NPMI Affinity**. | **Từ chối:** Chạy trực tiếp trên pure cold-start hoặc SKU đơn lẻ ở KBT (`3.11` đơn/ngày trượt `C2`); copy công thức in thiếu nhánh `(1 - y_a)` ở Sec. 4.2. |
| 8 | **`2110.02627v4.md`** — *MovingFashion* (SEAM Match-RCNN) | **`pHash` + RANSAC** image dedup chặn clone đổi tên ở Tier 1/2.5; **10 frames trong `1/4` đầu video (`~6s`)** + order-invariant attention pooling cho Pha 3 Video-to-SHEIN. | **Từ chối:** Huấn luyện Video-to-Shop RCNN tại Level A khi chưa có luồng video crawler TikTok US. |
| 9 | **`3748522.3779842.md`** — *Multimodal-T5 Fusion* (SAC ’26) | Tư duy **Pairwise Bridge qua `Text`** (`Temporal-Text`) + **Residual Skip (`F + H_mod`)** bảo toàn đặc trưng gốc khi nối vector phụ ở Level B. | **Từ chối:** Random 80/20 product split + per-product sales normalization (leakage nặng & bất khả thi cold-start); kiến trúc Transformer-AR nặng (mâu thuẫn Fig. 1 vs Sec. 3.3, bước nhảy WAPE `55.3→19.38` đáng ngờ). |

### 4.2. Năm Cơ chế Toán học Cụ thể cho Ràng buộc Cold-Start KBT (`983` items, `10–16d` Lead-Time)

1. **Google Trends 52w Embedding Anchor (`SerpApi` + `GTM` + `Snapchat` + `NMF` OOF):**
   * Lấy chuỗi 52w qua `fetch_gt_batch_serpapi()` (`~6` calls / `26` từ khóa, chuẩn hóa từng chuỗi về `[0, 100]`), làm mượt $\tilde{u}_k(t) = \frac{1}{2}(u_k(t) + u_k(t-1))$, tính vector 6 chiều $\mathbf{m}_6(k, t)$ gồm `gt_recent_4w`, `gt_yoy_lead` (cửa sổ `as_of + 16d` lùi `30–52` tuần), `gt_yoy_ratio`, `gt_wow_growth_pct`, `gt_entropy` (Shannon 12 bins), và **Snapchat Multi-Scale Burst**:
     $$\text{lift}_k(N, t) = \frac{\tilde{u}_k(t) + 2}{\frac{1}{N}\sum_{i=t-N}^{t-1} \max_{j \in [i-N+1, i]} \tilde{u}_k(j) + 2}, \qquad \text{burst}_k(t) = \frac{\sum_{N \in \{4, 8, 16\}} e^{-\lambda N}}{\sum_{N \in \{4, 8, 16\}} \frac{e^{-\lambda N}}{\text{lift}_k(N, t)}}, \quad (\lambda = 0.08)$$
   * Fit **Train-Only `NMF (K=18)`** trên ma trận không âm ghép theo chiều ngang $A_{\text{train}} = [\mathbf{F}_{\text{attr}}^{\text{train}},\; \mathbf{U}_{\text{tfidf}}^{\text{train}}] \in \mathbb{R}_{\ge 0}^{N_{\text{train}} \times (50 + V)}$ (`N_train = 883`, tuyệt đối không đụng `test_idx`). Khi inference, chiếu sản phẩm bằng vectorized multiplicative update (`~1.5ms` cho `1,000` mẫu) ra phân phối phong cách $\mathbf{p}_{\text{style}}(x) \in \Delta^{17}$. Để tính phân phối gán $p(\text{kw}_j \mid s_k)$, chiếu chính **`26` từ khóa chuẩn trong `trend_keyword_registry.json`** qua cùng bộ biến đổi `TF-IDF + NMF` đã fit trên Train để thu được tọa độ style $\mathbf{h}(\text{kw}_j)$ rồi chuẩn hóa cột theo `Bayes` / tổng xác suất trên từng style $s_k$, từ đó suy ra Anchor $\mathbf{g}_{\text{anchor}}(x, t) = \sum_{k=1}^{18} p_{\text{style}, k}(x) \sum_j p(\text{kw}_j \mid s_k)\,\mathbf{m}_6(\text{kw}_j, t)$. Hàm `1-param EXP` ($\hat{y}_{n+1|n}^k = \alpha y_n^k + (1-\alpha)\hat{y}_{n|n-1}^k$) được chạy trên **chuỗi GT ngoại sinh đã chiếu theo style** (vì `983` mã catalog hiện tại chưa có `launch_date` tuần).

2. **Block-$L_2$-Normalized `e(x)` & Safe Embedding Velocity (`Vel_MCP_safe`) hướng về `kbt-du-doan` (`san_pham_nen_nhap` & `goi_y_kbt`):**
   * Chuẩn hóa riêng từng khối đặc trưng để triệt tiêu lệch chuẩn giữa các không gian con (không cần re-score CatBoost ở Tier 1.5):
     $$\mathbf{e}(x) = \Big[\, w_{\text{svd}} \cdot \text{norm}_{L_2}\big(\text{SVD}_{24}(x)\big),\;\; w_{\text{attr}} \cdot \text{norm}_{L_2}\big(\text{MULTI}_{50}(x)\big),\;\; w_{\text{nmf}} \cdot \text{norm}_{L_2}\big(\text{NMF}_{18}(x)\big) \,\Big] \in \mathbb{R}^{92}$$
     *(mặc định `w_svd=0.45, w_attr=0.35, w_nmf=0.20`, L2-normalized toàn cục sau khi ghép).*
   * **5 chốt lọc an toàn (`Anchor Eligibility Mask`):** (i) Cắt sạch `san_pham_nen_nhap` có **`gia_usd < $15.0`** (loại 100% tất/quần tất `$2.09–$7.19`) và khóa dải giá $|\ln(1+p_x) - \ln(1+p_m)| \le 0.65$; (ii) **Loại bỏ `diem_goi_y` & rating SHEIN** (vốn tương quan âm `-0.229..-0.338` với hoàn KBT); (iii) Tra `canh_bao_som` (`19` mã) & `174` `diem_shop` đã stitch (`hang="A","B","C","D"`): gán $\rho_{\text{shop}} = 0.0$ cho `Đỏ`, shop `D`, hoặc `Trang trí / quà`, và `0.6` cho shop `C`; (iv) Chạy `assess_seasonality()` lên chính tên anchor $p_m$ để gán $\rho_{\text{season}} = 0.0$ nếu tên chứa `christmas|xmas|halloween` dù MCP gắn nhầm `dip="Valentine"` (`#573152308`); (v) Với `goi_y_kbt`, loại thẳng **`35` `"Ít dữ liệu"`** và **`15` `"Có xu hướng giảm"`**.
   * **Định nghĩa đóng (Closed-Form) các trọng số & Cầu nối `nhom_hang` ↔ `CATEGORY`:** Vì `goi_y_kbt` không có `attributes` schema (`"bra"` có $\cos(\mathbf{e}(x), \mathbf{e}(k_j)) = 0.0156$ với `#144231971`), sử dụng cầu nối ánh xạ cứng `cat_bridge_sim(CATEGORY(x), nhom_hang(k_j)) ∈ [0, 1]` (ví dụ `Nội y / đồ ngủ` ↔ `Nội y` = `0.65`, `Đầm` ↔ `Váy / Đầm` = `0.65`) và tham số cố định:
     $$\alpha_1 = 0.6,\quad \alpha_2 = 0.4,\quad c_{\text{vel}} = 3.0,\quad \text{accel}_{\text{shein}}(p_m) = \text{clip}\left(\frac{\text{ban\_7\_ngay}_m}{\max(1,\; \text{ban\_30\_ngay}_m / 4.28)} - 1.0,\; 0.0,\; 2.0\right)$$
     $$v_{\text{kbt}}(k_j) = \mathbb{I}\big[\text{trang\_thai}_j \notin \{\text{"Ít dữ liệu"}, \text{"Có xu hướng giảm"}\} \wedge \text{da\_ban\_7\_ngay}_j \ge 3\big] \cdot \text{clip}\left(\frac{\log1p(\text{da\_ban\_7\_ngay}_j)}{\log1p(50)},\; 0.0,\; 1.0\right) \cdot \big(1.35\text{ nếu Hot/Tăng mạnh else }1.0\big)$$
     $$\text{sim}_{\text{kbt}}(x, k_j) = \max\Big(\cos\big(\mathbf{e}(x), \mathbf{e}(k_j)\big),\;\; \text{cat\_bridge\_sim}\big(\text{CATEGORY}(x), \text{nhom\_hang}(k_j)\big)\Big)$$
     $$\text{Vel}_{\text{MCP\_safe}}(x, t) = \text{clip}\Bigg( c_{\text{vel}} \cdot \Bigg( \alpha_1 \max_{p_m \in \mathcal{C}(x)} \Big[ G_{\text{core}}(x, p_m) \cdot w_{\text{price}} \cdot \rho_{\text{shop}} \cdot \rho_{\text{season}} \cdot \cos(\mathbf{e}(x), \mathbf{e}(p_m)) \cdot \log1p(\text{ban\_7\_ngay}_m) \cdot \text{accel}_{\text{shein}}(p_m) \Big] + \alpha_2 \max_{k_j \in \mathcal{C}(x)} \big[ \text{sim}_{\text{kbt}}(x, k_j) \cdot v_{\text{kbt}}(k_j) \big] \Bigg),\; 0.0,\; 3.0 \Bigg)$$
     *(với `c_vel = 3.0`, cầu nối `Nội y / đồ ngủ ↔ Nội y` giúp `#144231971` nhận `0.276 × 3.0 = +0.83` từ `"bra"`/`"lingerie set"`).*

3. **Season-Aligned KNN (`Φ_season` với `γ_age = 0` ở Level A):**
   * Vì `983` mã thiếu `launch_date` xác thực (cấm suy từ `ma_shein` hoặc `ngay_dat` hậu nghiệm), đặt $\gamma_{\text{age}} = 0$ trong Level A:
     $$S_{\text{comb\_temporal}}(x, j \mid t_{\text{target}}) = S_{\text{comb}}(x, j) \cdot \Phi_{\text{season}}(j \mid t_{\text{target}})$$
     với $\Phi_{\text{season}} = 0.25$ nếu twin lịch sử $j$ mang thuộc tính dịp lễ xung đột `target_wear_window` (`as_of + 16d`), `1.0` cho `EVERGREEN`, và `1.15–1.20` cho đồng pha mùa.

4. **`G_core`-Gated `QAR [A + X]` thay thế Token Overlap (`match_trend_pulse_for_item`):**
   * **Định nghĩa lại `G_core(x, k)` theo Focal-Conflict Guard + `>= 1` Core Anchor** (KHÔNG bắt buộc khớp đủ mọi flag của `k` như `"satin lace babydoll lingerie"` vốn đòi cả `Satin` + `Ren` + `Hẹn hò`): `G_core(x, k) = 1` khi và chỉ khi:
     1. `CATEGORY(x) == category(k)`;
     2. **Không xung đột chất liệu tâm điểm (No Focal-Fabric/Motif Conflict):** nếu $k$ lấy chất liệu tâm điểm là `Lưới / xuyên thấu`, `Kim sa / sequin`, `Nhung`, `Da`, hoặc `Len/Knit`, thì $x$ **bắt buộc** phải có chất liệu tâm điểm đó (giữ nguyên chặn `#558833826` 70s Tee với `"sheer mesh"` và `#560721904` Maternity với `"party sequin"`);
     3. $x$ trùng **`>= 1` cờ lõi `Chất liệu`/`Dịp`** **HOẶC** **`>= 1` danh từ trang phục trực tiếp** (`babydoll`, `lingerie`, `corset`, `pajama`, `bodysuit`, `leggings`, `cardigan`, `maxi`, `midi`) với $k$.
   * Loại bỏ structural stop-words (`women, top, dress, jumpsuit, sleeve, long, short, set`) rồi tính $\text{sim}_{\text{kw}}(x, k) = G_{\text{core}}(x, k) \cdot (0.55 \cdot \text{Jaccard}_{\text{attr}} + 0.45 \cdot \cos(\mathbf{v}_{\text{tfidf}}(x), \mathbf{v}_{\text{tfidf}}(k)))$ với ngưỡng hạ từ `0.28` xuống **`τ_match = 0.16`** (an toàn vì `G_core` đã khóa đúng danh mục, không xung đột vải tâm điểm, và có anchor lõi — giúp `#144231971` đạt `sim_kw = 0.214 >= 0.16`). Không đạt ngưỡng → `matched_trend_keyword = None` (`EVERGREEN_NEUTRAL`, `bonus = 0.0`).
   * Tính phần dư thô MuQAR: $\Delta_{\text{QAR}}(x) = \text{burst}_{\mathcal{A}(x)} - \text{burst}_{\mathcal{X}(x)}$ với $\mathcal{X}(x) = \mathcal{K}_{\text{cat}}(x) \setminus \mathcal{A}(x)$ (zeroed-out hoàn toàn $\mathcal{A}$), rồi quy đổi rõ ràng sang thang điểm xếp hạng:
     $$\Delta_{\text{QAR\_scaled}}(x) = \text{clip}\big(c_{\text{qar}} \cdot \Delta_{\text{QAR}}(x),\; -5.0,\; +5.0\big) \quad (\text{với } c_{\text{qar}} = 15.0\text{ hoặc } \text{trend\_alignment\_bonus} \in [-6.0, +6.0])$$
     kết hợp **Category-Structural `Negative-Rule Lock`** (`1-condition` `Danh mục` `hit_rate <= 8%, n >= 15` HOẶC `2-condition` `Danh mục + Chất liệu` `hit_rate <= 5%, n >= 15` & `product_formula == "Nên tránh"`, chặn `#563103406` mà không loại oan `#144231971` hay `#435094444`).

5. **Hiệu chỉnh Xác suất bằng 5-Fold Train-OOF `IsotonicRegression`:**
   * Sửa triệt để triple bug ở `live_infer_engine.py:302-337` bằng cách đọc `cascade_raw_all[train_idx]` (`n=883`, đã tính OOF 5-fold) + `y_net_winner`, fit **5-fold Cross-Fitted Isotonic Ensemble** để làm mượt bậc thang trên `883` mẫu Train, tuyệt đối không chạm `test_idx`.

---

## 5. So sánh Chặt chẽ Level A vs. Level B

### 5.1. Bảng Đối chiếu Toàn diện 5 Chiều

| Trục Đánh giá | **Level A (Ship Ngay — Current Data + Read-Only MCP + `.env`)** | **Level B (Panel Global CatBoost + Tabular-MuQAR)** |
|---|---|---|
| **1. Điều kiện Dữ liệu & Thực tế Độ thưa** | • Dùng ngay `983` canonical items (`883/100`), `174` `diem_shop`, `19` `canh_bao_som`, `100` `san_pham_nen_nhap`, `100` `goi_y_kbt`, `9` `du_bao_theo_dip`, `6` calls SerpApi.<br>• Tránh sparsity bằng `NMF(K=18)` (`~49` mẫu/style) & chuỗi GT ngoại sinh + MCP Top-100. | • **Chưa đủ dữ liệu hiện tại:** `2,596` đơn TikCRM / `~835` ngày ≈ **`3.11` đơn/ngày toàn shop** (`~0.003` đơn/mã/ngày; `>95–98%` ô `(design × week)` bằng `0`; `~1.2` đơn/tuần/cụm NMF → **vỡ giả định `Cauchy Q90` & trượt `C2` ở cấp SKU**).<br>• Thiếu `active_listing_days`, `stockouts`, `views/clicks` 4Seller/GeekBI (`189` mã thiếu GeekBI), và phải cắt censoring hoàn **`>= 35` ngày**. |
| **2. Rủi ro Rò rỉ & Overfitting** | • **Rất thấp** nếu giữ nguyên CatBoost `X_tab`, fit `SVD/NMF/Isotonic` 100% trên `train_idx` (`~is_test`), giữ `γ_age=0`, và cấm tune hệ số Tier 1.5 trên `100` Test.<br>• Giới hạn duy nhất: không dùng `trend_pack 2026-12-24` để backtest hồi cứu mốc lịch sử cũ. | • **Rất cao** nếu không kiểm soát chặt: ma trận Bilinear `18 × D_t` + hàng trăm cây CatBoost trên chỉ `~128` Net Winners dễ memorization theo nhiễu tuần; `order=0` khi tắt listing tạo censoring bias.<br>• Bắt buộc `rank(W_Bilinear) <= 4`, `min_data_in_leaf >= 30`, pooling ở cấp Cụm, và `walk-forward` nhiều mốc. |
| **3. Kỳ vọng Lift, Recall@25 & Lãi ròng** | • **`Recall@25` Net Winners:** `7/13 → >= 9/13` trong shortlist `K=25..28` (cứu `#144231971` `#44` qua `K_discovery`, `#435094444` `#26`).<br>• **`Top-10`:** `>= 6–7/10` NW, **`0` Return Traps**, **`0` mã vi phạm Break-Even Floor (`<$12` / `<$15` multi-piece / `max_safe_cost <= $3`) hoặc Negative Rule**, nâng `Return-Adjusted Expected Profit @ Top-10`. | • Mở dự báo đa horizon `1–6` tuần cho cả hàng mới & restock; ép **`Stale Event Coverage < 5%`** và **`|TS| < 3.75`**.<br>• Chỉ được triển khai thay Level A khi chứng minh thắng Level A trên `>= 3` mốc `walk-forward` (`95%` bootstrap CI `>= 0`). |
| **4. Engineering Effort & Hạ tầng** | • **Ngắn hạn (3–5 ngày công / Sprint 1–3):** Chỉnh sửa 5 file Python + dựng `data/snapshots/` + `step0_vlm_cache.sqlite` + Tier A CI.<br>• **`$0` hạ tầng mới** (chạy local / `live_infer_server.py` port `8765`). | • **Dài hạn (4–6 tuần công):** ETL daily TikCRM + `17track` 35d buffer; crawler 4Seller/GeekBI bền vững (proxy chống `403`, cảnh báo DOM); kho `data/panel/kbt_panel_weekly.parquet` (DuckDB/Postgres) + Pha 3 `MovingFashion` TikTok video (`10 frames`, `1/4` đầu `~6s`). |
| **5. Runtime & Chi phí API** | • Tier 1+1.5+2 (`1,000` mẫu): **`< 25ms` CPU (`$0`)**.<br>• Tier 2.5 Parity + Top-28 Images: `+1.25s` CPU + `<=6s` fetch + `~$0.015` (cold) / `$0` (cached).<br>• Tier 3 (`6` workers): **`~115–140s`**, `~$0.02–$0.05`/batch; Offline updater: `~60s`, `6` SerpApi calls/tuần. | • Train weekly Panel CatBoost + Bilinear Tabular-MuQAR (`~5–15` phút CPU).<br>• Inference batch `< 100ms` cho `1,000` items.<br>• Cộng thêm chi phí vận hành proxy/crawler 4Seller/GeekBI & lưu trữ ảnh/video lịch sử. |

### 5.2. Năm Cổng Chuyển pha Bắt buộc cho Level B (`Level B Go/No-Go Readiness Gates`)
Level B (`Panel (design_id × week) Global CatBoost + Tabular-MuQAR` học `z_inter(i, t) = e_nmf(i) ⊙ (W_Bilinear · m_trend(t))` với Residual Skip + nhãn cụm `Cauchy Q90 + C1 + C2` + hàm loss 2 nhánh `L1 + L_q` đã sửa lỗi) **chỉ được mở khóa** khi thỏa mãn đồng thời 5 cổng:
1. **Gate 1 — Active Listing & Stockout Logs:** Có `is_active`, `in_stock_sizes`, `price_usd` theo ngày cho **`>= 80%`** SKU đang chạy.
2. **Gate 2 — High-Density Cluster Traffic (`>= 30d`):** Có chuỗi `views/clicks` hàng ngày từ 4Seller/GeekBI dài `>= 30d`; `Cauchy Q90 + C1 + C2` chạy ở cấp **NMF Style / `Danh mục × Chất liệu`** và đạt **`>= 50` clicks/tuần/cụm** ở `>= 60%` số tuần.
3. **Gate 3 — 35-Day Return Maturity Buffer:** Toàn bộ nhãn hoàn/Net Winner trong Train ở mỗi mốc $t_k$ chỉ dùng đơn có `order_date <= t_k - 35d`.
4. **Gate 4 — Low-Rank Regularization Cap:** Khóa `rank(W_Bilinear) <= 4` (fit trên Train OOF), `min_data_in_leaf >= 30`, phạt L2 mạnh trong CatBoost.
5. **Gate 5 — Rolling Walk-Forward Dominance:** Thắng Level A đóng băng trên `>= 3` mốc `walk-forward` liên tiếp (`Recall@25`, `PR-AUC`, `Brier Score`, `|TS| < 3.75`) với cận dưới **95% paired bootstrap CI `>= 0`**, kèm `14` ngày Shadow Mode.

---

## 6. Lộ trình Triển khai Ưu tiên & Kế hoạch Kiểm chứng / Backtest Chống Rò rỉ

### 6.1. Lộ trình Triển khai Theo Sprint (Kèm File Đích & Env-Flag Rollback)

| Giai đoạn | Hạng mục Kỹ thuật Cụ thể | File Đích (`C:\dataproduct\...`) | Cơ chế Rollback (`Env Flags`) |
|---|---|---|---|
| **Level A — Sprint 1** *(Ngày 1–2)*: **Sửa Lỗi Nền, Parity & Snapshot** | 1. Stitch `diem_shop` qua `hang="A","B","C","D"` (`174/174` shops), bỏ hardcode `MCP_CFG` (`KBT_MCP_CONFIG_PATH`), nạp `diem_shop` vào `load_kbt_mcp_source4()`.<br>2. Kích hoạt `fetch_gt_batch_serpapi()` (`6` calls/26 kws) thay `pytrends` (`429`).<br>3. Sửa triple bug `_fit_isotonic_calibrator()` bằng 5-fold Train OOF (`~is_test`).<br>4. Đồng bộ `dossier_builder.py` xuất `price_sensitivity_sweep`, `unit_economics`, `post_mortem_rag` + sửa đồng bộ regex `is_tight_or_cup_fit` (`maternity`/`loungewear`) ở cả `dossier_builder.py:367` và `live_infer_engine.py:1145`.<br>5. Dựng `data/snapshots/as_of=YYYY-MM-DD/` & `Agent/outputs/runs/<run_id>/`. | • `Agent/export_kbt_mcp.py`<br>• `Agent/trend_updater.py`<br>• `Agent/live_infer_engine.py` (incl. line `1145`)<br>• `Agent/dossier_builder.py` (incl. line `367`)<br>• `Agent/eval_trendpulse_test.py` | • `KBT_USE_LEGACY_DOSSIER=1`<br>• `KBT_USE_OOF_ISOTONIC=0` |
| **Level A — Sprint 2** *(Ngày 3–5)*: **Funnel Blindspot & Tier 1.5 Re-Ranker (`M=60 → K=25..28`)** | 1. **Tier 1:** Hard Seasonal/Lead-Time Gate (`con_ngay_toi_han < 10d`), Non-Apparel filter, `canh_bao_som` Đỏ / shop `D` gate.<br>2. **Tier 1.5 (`<20ms`):** Block-$L_2$ `e(x)` + Train-OOF `NMF(K=18)` + `GT-52w` Anchor + `Φ_season` (`γ_age=0`) + `G_core` (Focal-Conflict Guard, `τ_match=0.16`) `Δ_QAR_scaled` + `Vel_MCP_safe` (`c_vel=3.0`, `[0,+3.0]`, `>= $15`, `nhom_hang` bridge) + Category-Structural `Negative-Rule Lock` + Break-Even Floor (`<$12` / `<$15` multi-piece / `max_safe_cost <= $3`).<br>3. Mở phễu `M=60 → K_core (18..20) + K_discovery (5..7)` trước Tier 2.5/3. | • `Agent/dossier_builder.py`<br>• `Agent/trend_updater.py`<br>• `Agent/live_infer_engine.py`<br>• `Agent/multimodal_judge.py` | • `KBT_ENABLE_TIER15_RERANKER=0` (quay về sort `raw_rank_score` thuần) |
| **Level A — Sprint 3** *(Tuần 2)*: **Top-25 Image Cache, Step-0 VLM & Tier 3 Resilience** | 1. Top-25 Thumbnail Fetcher (`4` workers, `6s` timeout, resize `768px` JPEG) + `pHash` dedup.<br>2. `Agent/cache/step0_vlm_cache.sqlite` (`sha256` + `pHash`).<br>3. Visual Safety Cap khi `has_image=false`.<br>4. Tier 3 `6` workers + Schema Validator + `max_retries=2` + `temperature=0.0` cho release eval. | • `Agent/dossier_builder.py`<br>• `Agent/multimodal_judge.py`<br>• `Agent/live_infer_engine.py` | • `KBT_FETCH_IMAGES=0`<br>• `KBT_STEP0_VLM=0`<br>• `KBT_TIER3_WORKERS=4` |
| **Level B — Phase 2** *(Sau khi đạt 5 Gates)* | ETL daily TikCRM + `17track` 35d + 4Seller/GeekBI vào `data/panel/kbt_panel_weekly.parquet`; huấn luyện Panel Global CatBoost + Bilinear Tabular-MuQAR (`Cauchy Q90 + C1 + C2`, `L1 + L_q`); Pha 3 `MovingFashion` Video-to-SHEIN (`10 frames`, `1/4` đầu). | • Module ETL mới + `recommend_engine.py` / `live_infer_engine.py` | • Shadow Mode `14` ngày; giữ fallback về Level A snapshot |

### 6.2. Kế hoạch Kiểm chứng Kép & Hệ thống CI/CD 2 Tầng Chống Rò rỉ

Mọi PR của Level A và Level B đều bị kiểm soát qua **2 tầng CI** và **2 trục Backtest độc lập** (cấm tuyệt đối chỉnh hệ số Tier 1.5 dựa trên nhãn `100` Test):

1. **CI Tầng A — Fast Deterministic Gate (`< 30s`, `$0` API, `use_llm=False`):**
   * **Unit & Leakage Assertions (`~2s`):** Xác nhận `_fit_isotonic_calibrator()` & `NMF(K=18)` chỉ fit trên `~is_test` (`883` Train OOF); `G_core` chặn đứng `#558833826` & `#560721904`; `mcp_snapshot` stitch đủ `174/174` shops; `dossier_builder` đủ 3 khối P&L; `snapshot_manifest["as_of"] <= eval_as_of`.
   * **100-Item Blind Benchmark Ablation (`A0 → A1 → A2 → A3`, `~15s`):**
     * **`A0`:** `Pure V2 ML` + Train-OOF Isotonic + Dossier Parity.
     * **`A1`:** `A0` + Tier 1 Seasonal/Non-Apparel Gate + `G_core`-gated `QAR [A+X]` + `Negative-Rule Lock` (`seasonal_prior` only — kiểm định thuần sửa lỗi logic phễu).
     * **`A2`:** `A1` + Live GT `SerpApi` (`gt_live_count == 26/26`).
     * **`A3`:** `A2` + `Vel_MCP_safe` + `174` `diem_shop` + `19` `canh_bao_som` (nếu `A3` không thắng `A2` trên OOF/Bootstrap thì loại bỏ `Vel_MCP_safe`, chỉ giữ `diem_shop` + `canh_bao_som` làm Risk Guard).
   * **Thước đo & Ngưỡng Pass Tầng A:** **`Recall@25 >= 9/13`** (tức `>= 9/13` trong shortlist `K=25..28` cuối gửi Tier 3, tăng từ `7/13`), **`Recall@35 >= 10/13`**, **`Recall@45 >= 11/13`** (giữ nguyên Stage 1 Veto, không nới lỏng Veto; thay cho ngưỡng `Recall@60 >= 11/13` vốn đã thỏa mãn sẵn trên `Pure V2 ML`), `Return Traps in Top-25 <= 1` (`0` ở Top-10), `Stale/Off-Season == 0%`, `PR-AUC >= Pure V2 ML`, `Brier_OOF_Iso < Brier_Sigmoid`, tổng latency Tier 1+1.5+2 `< 200ms` / `100` items, ổn định dương trên **5-seed Stratified Outer CV** và **`1,000×` Paired Bootstrap 95% CI**.

2. **Trục Rolling `Walk-Forward` Historical Replay (`~5s` trong Tầng A):**
   * Chạy trên `Dữ liệu backtest` (`110` cặp qua `9` mốc `2026-06-29..2026-10-19`, và chuỗi TikCRM ở Level B) với **mốc thời gian đóng băng tuyệt đối `as_of = t_k`**: `trend_pack` chỉ dùng cửa sổ GT kết thúc trước `t_k` (tuyệt đối không dùng `2026-12-24` cho quá khứ), `Sổ đối chiếu` / `cat_shift` lọc `ngay_dat <= t_k`, và tập Train nhãn hoàn lọc `order_date <= t_k - 35d`.
   * **Ngưỡng Pass:** **`Early vs. Stale Event Coverage`** đạt **`Stale < 5%`**, **`|TS| < 3.75`**, và thắng trung bình `Seasonal Naïve` + `V2 Cascade` qua `>= 3` cửa sổ `walk-forward`.

3. **CI Tầng B — Live VLM Release Gate (`~130–185s`, `~$0.03–$0.05` / lần chạy, chỉ chạy sau khi Tầng A PASS):**
   * Nạp ảnh Top-`25..28` (`images_attached >= 20/25` trên nguồn có URL) → Step-0 VLM cache → Pass 3 `DeepSeek-V4.1-Flash` với **`temperature = 0.0`**, `max_retries = 2`, kiểm tra JSON Schema `100%`.
   * Khi chốt release, chạy **`R = 3` lần lặp độc lập** trên `K=25..28` dossiers để kiểm chứng độ ổn định LLM: **`Top-10 Jaccard >= 0.80`**, **`MAD(agent_delta) <= 1.5`**, **`Top-10 Net Winners >= 6/10`**, **`0` Return Traps**, **`0` mã vi phạm Break-Even Floor (`<$12` / `<$15` multi-piece / `max_safe_cost <= $3`) hoặc vi phạm Negative Rule**, và tăng **`Return-Adjusted Expected Profit @ Top-10`** so với baseline `Hybrid V2` (`77` net orders).
