# Camoucat: code và model, tự cài môi trường

Gói này không kèm Python, pip, thư viện CUDA/Torch hoặc browser. Giữ model/LoRA đã test, code và cấu hình proxy. WordNet là dữ liệu từ vựng của nhánh nhận diện ảnh có tên, không phải thư viện Python.

## Cài trên máy Windows x64

Cài Python 3.13 x64 trước. Mở PowerShell trong thư mục gói rồi chạy:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements.install.txt -c requirements.lock.txt
.\.venv\Scripts\python.exe -m camoucat fetch
```

Sau đó mở `CHAY_TEST_5_PROFILE.cmd`, hoặc chạy trực tiếp:

```powershell
.\.venv\Scripts\python.exe -X utf8 start.py run --profiles 5
```

`--profiles` nhận 1 đến 20; mặc định 5 profile đồng thời. Số này là giới hạn worker của một lượt, không phải số fingerprint có thể sinh. Mỗi worker dùng một proxy và một sản phẩm trong `config/selection.json`. Tăng số worker cần đủ link/proxy và tài nguyên máy. Dịch vụ model vẫn dùng chung một lượt GPU.

## Fingerprint tự sinh

- Gói không nạp sẵn 5 fingerprint cũ. `profiles/` bắt đầu trống.
- Khi tạo profile mới, Camoucat gọi bộ sinh fingerprint của thư viện rồi lưu `profiles/profile_XX/camoucat_fingerprint.json`.
- Lần mở sau dùng lại fingerprint và Firefox storage của profile đó để giữ phiên ổn định; không đổi theo từng click/CAPTCHA fail.
- Profile mới với thư mục mới luôn được sinh identity mới. Bộ sinh không dùng danh sách cố định 5 mẫu. Những fingerprint của đợt test trước vẫn nằm ở các gói lưu cũ.

## Kiểm tra và dữ liệu

`KIEM_TRA_GOI.cmd` kiểm tra SHA-256 bằng thư viện chuẩn Python. `KIEM_TRA_MOI_TRUONG.cmd` kiểm tra các thư viện sau khi cài. Kết quả chạy nằm trong `runs/`. `DUNG_TEST.cmd` đóng riêng browser của lượt thử.

Model giữ nguyên DINOv3 + LoRA, MobileCLIP2-S2, ViT Small và MobileCLIP2-S0 fallback. Không lưu ảnh CAPTCHA mới, không dùng 2Captcha/Kaggle. Proxy riêng nằm ở `private/proxies.json`.

Gói chuyển file khoảng 925 MB; khi người nhận cài thư viện/browser thì dung lượng máy sẽ tăng thêm. GPU cần driver phù hợp CUDA 12.6; runtime có thể dùng CPU khi không có CUDA. Giấy phép model nằm trong `models/`.

Nguồn cài đặt: [Python](https://www.python.org/downloads/), [PyTorch 2.7.1](https://pytorch.org/get-started/previous-versions/), [Camoucat](https://github.com/CamouBrowser/camoucore/blob/main/python/camoucat/docs/README.md).
