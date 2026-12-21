# Source code: ViViT video analyzer

Ứng dụng nhận video MP4, MOV, AVI, MKV hoặc WebM tối đa 100 MB, lấy mẫu các
khung hình và trả về các lớp hành động dự đoán cùng độ tin cậy.

## Cấu trúc

- `frontend/`: giao diện được phục vụ tại `/`.
- `backend/app/`: ứng dụng FastAPI, API và xử lý video/mô hình.
- `backend/app/training/`: package huấn luyện, tách CLI, dữ liệu, mô hình,
  augmentation và vòng lặp train.
- `backend/run-app.ps1`: khởi chạy backend từ thư mục gốc dự án.
- `ViViT/`: thư viện ViViT/Scenic được cài ở chế độ editable.
- `test/test_vivit.ipynb`: notebook kiểm tra manifest, video và inference.

Dữ liệu huấn luyện nằm trong `..\data\kinetics400_samples`; checkpoint mặc
định nằm trong `..\data\models\vivit_factorised_encoder`.

## Cài đặt và chạy

Chạy từ thư mục gốc dự án bằng PowerShell:

```powershell
src\.venv\Scripts\python.exe -m pip install -r requirements.txt
& ".\src\backend\run-app.ps1"
```

Nếu chưa tạo môi trường ảo, chạy `python -m venv src\.venv` trước khi cài
requirements. Ứng dụng mặc định tự huấn luyện khi chưa tìm thấy checkpoint.
Để tắt tự huấn luyện:

```powershell
$env:VIVIT_AUTO_TRAIN="0"
& ".\src\backend\run-app.ps1"
```

Muốn huấn luyện thủ công, chạy từ thư mục backend:

```powershell
Push-Location .\src\backend
& "..\.venv\Scripts\python.exe" -m app.training
Pop-Location
```

Có thể đổi thư mục checkpoint qua biến môi trường `VIVIT_MODEL_DIR`. Checkpoint
cần có `best.msgpack`, `training_config.json` và `labels.json`. Tập
`data\kinetics400_samples` là tập con nhỏ để minh họa/huấn luyện; dự đoán chỉ
bao gồm các lớp trong checkpoint.
