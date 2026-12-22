# ViViT Video Analyzer

Ứng dụng phân tích hành động trong video bằng mô hình ViViT.

## Cài đặt và chạy:

Từ thư mục gốc của dự án, tạo môi trường ảo:

```powershell
python -m venv src\.venv
src\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Khởi chạy ứng dụng:

```powershell
& ".\src\backend\run-app.ps1"
```

Ứng dụng mặc định tự huấn luyện khi không tìm thấy checkpoint.

Tắt tự huấn luyện:

```powershell
$env:VIVIT_AUTO_TRAIN="0"
& ".\src\backend\run-app.ps1"
```

Huấn luyện thủ công, chạy từ thư mục backend:

```powershell
Push-Location .\src\backend
& "..\.venv\Scripts\python.exe" -m app.training
Pop-Location
```

Có thể đổi thư mục checkpoint qua biến môi trường `VIVIT_MODEL_DIR`. 

Checkpoint cần có `best.msgpack`, `training_config.json` và `labels.json`. 

Tập `data\kinetics400_samples` là tập con nhỏ để huấn luyện và minh họa; dự đoán chỉ bao gồm các lớp trong checkpoint.

Mở <http://127.0.0.1:8000>. Mặc định ứng dụng tự huấn luyện nếu chưa có checkpoint tại `src\models\vivit_factorised_encoder`.

Chi tiết về backend và huấn luyện nằm trong [src/README.md](src/README.md).
