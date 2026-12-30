# Hướng dẫn sử dụng SHEIN Camoucat Toolbox

Tài liệu này hướng dẫn sử dụng bộ Tool tập trung (Web UI + CLI). File [README.md](README.md) gốc của gói được giữ nguyên để không làm sai lệch kiểm tra toàn vẹn SHA-256 (`KIEM_TRA_GOI.cmd` / `KIEM_TRA_MOI_TRUONG.cmd`).

---

## 1. Khởi chạy nhanh (chọn 1 trong 2)

- **Giao diện Web Dashboard (khuyên dùng)**: Nhấp đúp **`MO_TOOL_WEB.cmd`** → tự mở `http://127.0.0.1:8787` trên trình duyệt.
- **Menu dòng lệnh / CLI**: Nhấp đúp **`SHEIN_TOOL.cmd`** để mở menu chọn số `1..6`.

---

## 2. 4 Tool chính trong hệ thống

| Tool | Chức năng | Lệnh CLI tương ứng |
| --- | --- | --- |
| **1. `listing`** | Cào nhanh trang danh mục / tìm kiếm (tên, giá, giá gốc, rating, số review, ảnh ngoài, link). | `.\.venv\Scripts\python.exe -I -X utf8 tool.py listing --url "..." --max-pages 20 --profile 2` |
| **2. `detail`** | Cào chi tiết 24 cột từ danh sách ID (`.txt`/`.csv`) hoặc enrich trực tiếp vào `data_crawl.csv` (hỗ trợ 1 hoặc nhiều worker song song, auto-resume, snapshot backup). | `.\.venv\Scripts\python.exe -I -X utf8 tool.py detail --mode enrich --workers 5 --start-profile 6` |
| **3. `stock`** | Cào tồn kho thực tế theo từng size, tổng tồn kho và trạng thái hết hàng. | `.\.venv\Scripts\python.exe -I -X utf8 tool.py stock --input kbt_bridge_top3000_ids.csv --profile 6` |
| **4. `visual`** | Tải ảnh sản phẩm và tạo vector DINOv3 local (`runs/visual_ai/dinov3_embeddings.npz`). | `.\.venv\Scripts\python.exe -I -X utf8 tool.py visual --csv data_crawl.csv` |

Xem nhanh trạng thái hệ thống, GPU, 20 profile và 10 file kết quả mới nhất:
```powershell
.\.venv\Scripts\python.exe -I -X utf8 tool.py status
```

> **Lưu ý về xác minh:** Các tool không tự động giải/vượt CAPTCHA. Nếu trình duyệt gặp trang xác minh (`/risk/`), Web Dashboard sẽ hiện cảnh báo màu vàng và tạm dừng chờ bạn xác minh thủ công trực tiếp trên cửa sổ Camoucat đang mở; sau khi xác minh xong cookie được lưu vào `profiles/profile_XX/` để chạy tiếp.

---

## 3. Cấu trúc file gọn gàng

- **Điểm vào chính**: `MO_TOOL_WEB.cmd`, `SHEIN_TOOL.cmd`, `tool.py`
- **Cấu hình**: `config/tools.json` (mặc định 4 tool), `config/crawl_config.json` (URL danh mục mặc định), `config/product_ids.txt` (ID mẫu)
- **Lõi & Web UI**: `app/tool_core.py`, `app/tool_web.py`, `app/web_ui/index.html`
- **Thư mục kết quả**: `runs/crawl_results/`, `runs/crawl_by_ids/`, `runs/crawl_stock/`, `runs/visual_ai/`, và file master `data_crawl.csv`
