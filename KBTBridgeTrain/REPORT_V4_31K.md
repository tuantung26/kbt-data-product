# Báo Cáo Huấn Luyện & Đánh Giá KBTBridgeTrain v4.0 (31.027 SKUs + Marqo-FashionSigLIP)

- **Ngày thực hiện:** `2026-12-29`
- **Thư mục lưu độc lập:** `C:\dataproduct\KBTBridgeTrain\` (không ảnh hưởng bản v3.2 cũ)
- **Model Embedding:** `hf-hub:Marqo/marqo-fashionSigLIP` (`768-d`, chuẩn hóa L2, chạy local CPU)
- **Dữ liệu:** `31.027` SKUs KBT Bridge → gộp trùng tên chuẩn hóa còn **`28.367` mẫu thiết kế độc nhất**
  - **Tập Train:** **`26.867`** mẫu (`5.282` Net Winner · `1.654` Return Trap)
  - **Tập Holdout Test:** **`1.500`** mẫu (`295` Net Winner · `92` Return Trap · `0%` trùng tên với Train · `0%` Leakage)
- **Đặc trưng đầu vào (`X`):** 100% tiền bán hàng (`title`, `fulfill_price`, 50 cờ thuộc tính, Dual TF-IDF Ridge OOF, `Marqo-FashionSigLIP 768-d` → SVD-32 + Dense Cosine KNN-30 OOF + Centroid Margin + Ridge OOF). Tạm bỏ qua các cột SHEIN chưa cào đủ.
- **Nhãn huấn luyện (`Y`):** 3-Head CatBoost (`y_net_winner` + `log1p(net_profit_total_usd)` + `y_ret_eb`).

## 1. Kết quả đối chiếu trên Holdout Test (`1.500` mẫu chưa từng thấy)

| Mô hình | ROC-AUC (NW) | Spearman (Lãi ròng \$) | Top 50: NW (Lift) | Top 50: Lãi ròng thật (Lift) | Top 100: NW (Lift) | Top 100: Lãi ròng thật |
|---|---:|---:|---:|---:|---:|---:|
| Baseline (`Danh mục × Giá`) | 0.4937 | -0.0506 | 11 (1.12×) | \$2,777 (1.12×) | 27 (1.37×) | \$5,840 |
| `Marqo-FashionSigLIP` Ridge thuần | 0.6154 | +0.1345 | 19 (1.93×) | \$5,328 (2.15×) | 33 (1.68×) | \$8,110 |
| v4 CatBoost (`26.8k`, không Embedding) | 0.6559 | +0.1717 | 27 (2.75×) | \$5,411 (2.18×) | 38 (1.93×) | \$7,898 |
| **v4 Full (`26.8k` + `Marqo-FashionSigLIP` 3-Head)** | **0.6700** | **+0.2303** | **24 (2.44×)** | **\$5,594 (2.26×)** | **39 (1.98×)** | **\$9,464** |

- **Đóng góp của `Marqo-FashionSigLIP`:** Chiếm trọn **Top 3 feature quan trọng nhất** (`emb_knn_max_sim: 7.24`, `emb_knn_nw: 4.96`, `ridge_emb_nw: 4.34`), kéo **Spearman lợi nhuận tăng +34%** (`0.1717 → 0.2303`) và kéo **lãi ròng Top 100 tăng +19.8%** (`\$7,898 → \$9,464`).

## 2. Kết quả Infer Live trên `5.149` SKUs (`data_infer.csv`, chạy trong `15.0s`)
- **Hết lệch về Nội y (không cần ép quota thủ công):** Top 50 tự nhiên gồm **21 mẫu `Women Clothing` (`42%`)** + **29 mẫu `Bra/Lingerie`** trải đều **7 danh mục** (`Nội y / đồ ngủ: 30`, `Áo: 13`, `Khác: 3`, `Bodysuit: 1`, `Jumpsuit: 1`, `Đồ bơi: 1`, `Hóa trang: 1`).
- **Xác suất Net Winner TB Top 50:** `62.4%` · **Hoàn dự báo TB:** `13.2%` · **50/50 ảnh thật** đã tải & nhúng inline.

## 3. Danh sách file trong `C:\dataproduct\KBTBridgeTrain\`
- `embeddings_fashionsiglip.npz` — Cache vector `Marqo-FashionSigLIP (768-d)` cho 28.373 Bridge + 5.149 `data_infer` + 26 Trend KWs.
- `v4_bridge_bundle.pkl` — Bundle mô hình 3-Head CatBoost + KNN-30 + Calibration.
- `holdout_1500_evaluation.json` & `holdout_1500_predictions.csv` — Kết quả kiểm chứng 1.500 mẫu Holdout.
- `infer_all_5149_v4.csv`, `infer_top50_v4.csv`, `infer_top50_v4.json`, `infer_top50_v4_gallery.html` — Kết quả Infer & UI Gallery Top 50.
