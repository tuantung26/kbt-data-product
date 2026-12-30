# Ghi chú Crawl Data SHEIN qua API (Crawlora)

## 1. Cấu hình biến môi trường (`.env`)

Hiện tại dự án dùng 2 biến: `SHEIN_API_KEY` và `SHEIN_URL`.

> **Lưu ý về file `.env` hiện tại:**
> 1. Xóa khoảng trắng thừa trước dấu `=` ở dòng `SHEIN_API_KEY =...` thành `SHEIN_API_KEY=...` để tránh lỗi khi load bằng các parser nghiêm ngặt.
> 2. Nên để `SHEIN_URL` chỉ là **base URL** (không dính cứng `?keyword=dress&country=AD`) để code dễ truyền động nhiều từ khóa và phân trang.

```env
SHEIN_API_KEY=<YOUR_CRAWLORA_API_KEY>
SHEIN_URL=https://api.crawlora.net/api/v1/shein/products/search
```

*(Nếu vẫn giữ `SHEIN_URL` có sẵn `?keyword=dress&country=AD`, trong code cần cắt bỏ phần query cũ bằng `SHEIN_URL.split("?")[0]` trước khi truyền `params` mới.)*

---

## 2. Cấu trúc Request API

- **Method:** `POST`
- **URL:** `https://api.crawlora.net/api/v1/shein/products/search`
- **Headers:**
  ```json
  {
    "x-api-key": "<SHEIN_API_KEY>",
    "Content-Type": "application/json"
  }
  ```
- **Query Parameters:**
  - `keyword` *(string)*: Từ khóa tìm kiếm sản phẩm (ví dụ: `dress`, `jeans`, `t-shirt`, ...).
  - `country` *(string)*: Mã quốc gia storefront (ví dụ: `US`, `VN`, `GB`, `AD`, ...).
  - `page` *(integer, tùy chọn)*: Số trang để phân trang (`1`, `2`, `3`, ...).
- **Body:** `{}`

---

## 3. Cách crawl đúng Domain Thời Trang (nhập trường thời trang vào API)

Endpoint `/api/v1/shein/products/search` **không có tham số riêng tên là `domain`**. Để crawl dữ liệu thuộc domain thời trang, kết hợp 3 cách sau:

### Cách 1: Nhập qua Query Param `keyword` (chính)
Thay `keyword=dress` bằng một **danh sách từ khóa (seed keywords)** thuộc domain thời trang và lặp qua từng từ khóa + từng trang (`page`):

- **Áo / Tops:** `t-shirt`, `blouse`, `shirt`, `hoodie`, `sweater`, `cardigan`, `jacket`, `coat`, `blazer`
- **Quần / Bottoms:** `jeans`, `pants`, `trousers`, `shorts`, `skirt`, `leggings`
- **Váy / Dresses:** `dress`, `maxi dress`, `mini dress`, `evening dress`, `casual dress`
- **Khác:** `activewear`, `swimwear`, `lingerie`, `shoes`, `sneakers`, `handbag`, `accessories`

### Cách 2: Mở rộng tự động bằng `data.suggest_words`
Mỗi response trả về mảng `data.suggest_words` chứa các từ khóa gợi ý liên quan đến từ khóa gốc (`origin_word`). Có thể lấy danh sách này để crawl sâu hơn theo từng ngách thời trang.

### Cách 3: Lọc hậu kỳ theo `category_name` / `category_id` và khử trùng lặp
Khi crawl nhiều từ khóa, dữ liệu có thể lẫn danh mục ngoài thời trang hoặc trùng sản phẩm:
- Dùng `category_name` (ví dụ `"Women Long Dresses"`) hoặc `category_id` (ví dụ `"12476"`) để lọc đúng nhóm thời trang mong muốn.
- Dùng `goods_id` (hoặc `spu` / `goods_sn`) làm khóa chính để **khử trùng lặp (deduplicate)** giữa các lần gọi API.

---

## 4. Schema dữ liệu trả về (`data.products[]`)

| Field | Type | Ví dụ | Ghi chú |
| :--- | :--- | :--- | :--- |
| `goods_id` | string | `"163003837"` | ID sản phẩm (dùng làm khóa chính / dedupe) |
| `spu` | string | `"z250520775866"` | Mã nhóm sản phẩm (SPU) |
| `goods_sn` | string | `"sz25081193234595996"` | Mã SKU/SN |
| `goods_name` | string | `"Sweetra Women's Oblique Shoulder..."` | Tên sản phẩm |
| `goods_url_name` | string | `"Sweetra-Women-s-Oblique..."` | Slug URL sản phẩm |
| `category_id` | string | `"12476"` | ID danh mục |
| `category_name` | string | `"Women Long Dresses"` | Tên danh mục (dùng để lọc domain thời trang) |
| `brand_code` | string | `"1qmfm"` | Mã thương hiệu |
| `store_code` | string | `"7945614031"` | Mã cửa hàng |
| `mall_code` | string | `"1"` | Mã mall |
| `sale_price` | string | `"HK$119.00"` | Giá bán theo tiền tệ của `country` |
| `retail_price` | string | `"HK$119.00"` | Giá gốc theo tiền tệ của `country` |
| `usd_price` | string | `"$15.16"` | Giá quy đổi USD |
| `comment_count` | integer | `1001` | Số lượt đánh giá |
| `comment_avg` | string | `"4.68"` | Điểm đánh giá trung bình |
| `on_sale` | boolean | `true` | Đang giảm giá hay không |
| `sold_out` | boolean | `false` | Hết hàng hay không |
| `goods_img` | string | URL ảnh | Ảnh đại diện |
| `color_img` | string | URL ảnh | Ảnh màu sắc |
| `detail_images` | array | `[...]` | Danh sách ảnh chi tiết |

**Metadata cấp `data`:**
- `data.keyword`: từ khóa tìm kiếm
- `data.origin_word`: từ khóa gốc
- `data.page`: trang hiện tại
- `data.total`: tổng số sản phẩm tìm thấy
- `data.suggest_words`: danh sách từ khóa gợi ý

---

## 5. Code mẫu crawl domain thời trang (Python)

Cài thư viện:
```bash
pip install requests python-dotenv
```

Ví dụ script `crawl_shein.py`:
```python
import json
import os
import time
import requests
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("SHEIN_API_KEY", "").strip()
RAW_URL = os.getenv("SHEIN_URL", "").strip()
# Tách base URL phòng trường hợp .env đang gắn sẵn ?keyword=...
BASE_URL = RAW_URL.split("?")[0]

FASHION_KEYWORDS = [
    "dress",
    "t-shirt",
    "jeans",
    "hoodie",
    "jacket",
    "skirt",
    "blouse",
]

COUNTRY = "US"  # Hoặc "AD", "VN", "GB"...
MAX_PAGES = 2


def search_shein(keyword: str, country: str = "US", page: int = 1) -> dict:
    resp = requests.post(
        BASE_URL,
        params={
            "keyword": keyword,
            "country": country,
            "page": page,
        },
        headers={
            "x-api-key": API_KEY,
            "Content-Type": "application/json",
        },
        json={},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()


def crawl_fashion():
    products_by_id = {}

    for kw in FASHION_KEYWORDS:
        for page in range(1, MAX_PAGES + 1):
            payload = search_shein(keyword=kw, country=COUNTRY, page=page)
            if payload.get("code") != 200:
                print(f"[WARN] keyword={kw} page={page} msg={payload.get('msg')}")
                break

            data = payload.get("data") or {}
            products = data.get("products") or []
            if not products:
                break

            for p in products:
                gid = p.get("goods_id")
                if gid and gid not in products_by_id:
                    p["_source_keyword"] = kw
                    products_by_id[gid] = p

            print(f"keyword={kw} page={page}: +{len(products)} (unique={len(products_by_id)})")
            time.sleep(0.5)  # Tránh gửi request quá dồn dập

    with open("shein_fashion_products.json", "w", encoding="utf-8") as f:
        json.dump(list(products_by_id.values()), f, ensure_ascii=False, indent=2)

    print(f"Done! Saved {len(products_by_id)} unique products.")


if __name__ == "__main__":
    crawl_fashion()
```

---

## 6. Checklist triển khai nhanh

- [ ] Sửa khoảng trắng `SHEIN_API_KEY =...` -> `SHEIN_API_KEY=...` trong `.env`.
- [ ] Tách `SHEIN_URL` về base URL `https://api.crawlora.net/api/v1/shein/products/search` (hoặc dùng `.split("?")[0]` trong code).
- [ ] Chuẩn bị danh sách `FASHION_KEYWORDS` đúng phân khúc thời trang cần crawl.
- [ ] Chọn `country` phù hợp (`US`, `VN`, `GB`, ...).
- [ ] Thêm `time.sleep(...)` + xử lý retry/rate-limit khi crawl nhiều trang.
- [ ] Lưu kết quả và khử trùng lặp bằng `goods_id`.
