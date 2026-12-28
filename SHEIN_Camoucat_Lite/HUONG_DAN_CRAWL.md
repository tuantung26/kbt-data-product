# Hướng dẫn cào dữ liệu SHEIN (Camoucat)

Tài liệu này bổ sung cho [README.md](README.md) (file gốc của gói được giữ nguyên để không làm sai lệch kiểm tra toàn vẹn SHA-256 trong `KIEM_TRA_GOI.cmd` / `KIEM_TRA_MOI_TRUONG.cmd`).

---

## 1. Cào danh sách sản phẩm theo danh mục (Nhanh — khuyên dùng)

Lấy trực tiếp từ trang danh mục SHEIN gồm các cột:
`goods_id`, `title`, `price`, `original_price`, `rating`, `review_count`, `image`, `url`, `page`, `category_name`, `source_url`, `collected_at`.

### Bước 1: Chỉnh cấu hình trong `config/crawl_config.json`
Mở file `config/crawl_config.json` bằng Notepad hoặc VS Code:

```json
{
  "profile": 1,
  "delay_seconds": 2.0,
  "timeout_seconds": 120,
  "scroll_steps": 8,
  "output_dir": "runs/crawl_results",
  "categories": [
    {
      "name": "women_sexy_lingerie",
      "enabled": true,
      "max_pages": 20,
      "url": "https://us.shein.com/Women-Sexy-Lingerie-Costumes-c-4292.html?..."
    }
  ]
}
```

- **`profile`**: Số thứ tự profile Camoucat dùng để chạy (mặc định `1`, dùng `profiles/profile_01/` và proxy slot 1 trong `private/proxies.json`).
- **`categories`**: Có thể thêm nhiều danh mục cùng lúc:
  - `name`: Tên tiền tố của file kết quả (viết không dấu, không khoảng trắng).
  - `enabled`: `true` để chạy, `false` để tạm bỏ qua.
  - `max_pages`: Số trang tối đa muốn lấy cho danh mục đó.
  - `url`: Link trang danh mục / tìm kiếm trên SHEIN.

### Bước 2: Chạy 1-click
Nhấp đúp mở **`CHAY_GOM_LINK.cmd`** (hoặc chạy bằng PowerShell):

```powershell
.\.venv\Scripts\python.exe -I -X utf8 app\tools\shein_category_links.py --config config\crawl_config.json
```

### Kết quả đầu ra
- **Mỗi lần chạy tự tạo 1 file CSV mới theo thời gian**, không ghi đè dữ liệu cũ:
  - `runs/crawl_results/<name>_YYYYMMDD_HHMMSS.csv` (UTF-8 BOM, mở thẳng bằng Excel không lỗi font)
  - `runs/crawl_results/<name>_YYYYMMDD_HHMMSS.jsonl` (bản JSON từng dòng)
- Dữ liệu chạy thử mẫu trước đó được lưu tại: `runs/crawl_results/demo.csv` (2,131 sản phẩm).

> **Lưu ý về xác minh:** Script không tự động giải/vượt CAPTCHA. Nếu trình duyệt gặp trang xác minh (`/risk/`), cửa sổ dòng lệnh sẽ báo `WAITING_FOR_HUMAN_VERIFICATION` và chờ bạn hoàn tất xác minh thủ công trên cửa sổ Camoucat đang mở (trong thời gian `timeout_seconds`). Sau khi xác minh 1 lần, cookie sẽ được lưu trong `profiles/profile_XX/` cho các lần chạy sau.

---

## 2. Cào chi tiết từng trang sản phẩm (khi cần thêm mô tả, màu, size, nhiều ảnh)

Nếu bạn cần vào sâu từng link sản phẩm để lấy thêm `sku`, `brand`, `category`, `colors`, `sizes`, `images` (gallery), `description`:

- **Cách nhanh**: Kéo-thả một file `.csv` bất kỳ từ `runs/crawl_results/` vào **`CHAY_CRAWL.cmd`**.
- **Hoặc chạy bằng PowerShell** (khuyên dùng `--profiles 1` để tận dụng profile đã có phiên):

```powershell
.\.venv\Scripts\python.exe -I -X utf8 app\tools\shein_product_crawler.py `
  --input "runs\crawl_results\demo.csv" `
  --profiles 1 `
  --delay 2 `
  --output "runs\crawl_output"
```

Kết quả chi tiết lưu tại `runs/crawl_output/products.csv` và `runs/crawl_output/products.jsonl` (tự động bỏ qua các `goods_id` đã cào `OK` nếu chạy lại).

---

## 3. Tóm tắt các file mới bổ sung trong thư mục

| File | Chức năng |
| --- | --- |
| `config/crawl_config.json` | File cấu hình tập trung (link danh mục, số trang, profile, thư mục xuất). |
| `CHAY_GOM_LINK.cmd` | Chạy nhanh cào danh mục theo `config/crawl_config.json`, tạo CSV mới theo thời gian. |
| `CHAY_CRAWL.cmd` | Chạy cào chi tiết từng link sản phẩm (kéo-thả file CSV vào hoặc chạy mặc định). |
| `app/tools/shein_category_links.py` | Script cào trang danh mục (lấy link, giá, giá gốc, rating, số review, ảnh). |
| `app/tools/shein_product_crawler.py` | Script cào chi tiết từng trang sản phẩm theo hàng đợi. |
| `app/shein_product_extractor.py` | Bộ đọc input CSV/JSON, trích xuất DOM/JSON-LD và xuất CSV/JSONL. |
| `runs/crawl_results/demo.csv` | File kết quả mẫu từ lần chạy 20 trang đầu tiên. |
