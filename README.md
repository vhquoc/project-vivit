# ViViT Video Analyzer

Ứng dụng phân tích hành động trong video bằng mô hình ViViT.

## Cấu trúc chính

```text
data/
  kinetics400_samples/    Video mẫu và manifest
  models/                 Checkpoint mô hình
src/
  frontend/               Giao diện web
  backend/
    app/                  FastAPI và xử lý mô hình
    run-app.ps1           Lệnh khởi chạy ứng dụng
  ViViT/                  Thư viện ViViT/Scenic
  test/                   Notebook kiểm thử
```

Môi trường Python cục bộ (nếu có) nằm trong `src\.venv`.

## Cài đặt và chạy (Windows PowerShell)

Từ thư mục gốc của dự án, tạo môi trường ảo nếu chưa có rồi cài các gói:

```powershell
python -m venv src\.venv
src\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Khởi chạy ứng dụng:

```powershell
& ".\src\backend\run-app.ps1"
```

Mở <http://127.0.0.1:8000>. Mặc định ứng dụng tự huấn luyện nếu chưa có
checkpoint tại `data\models\vivit_factorised_encoder`.

Chi tiết về backend và huấn luyện nằm trong [src/README.md](src/README.md).
