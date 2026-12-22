# Source code: ViViT video analyzer

Ứng dụng nhận video MP4, MOV, AVI, MKV hoặc WebM tối đa 100 MB, lấy mẫu các khung hình và trả về các lớp hành động dự đoán cùng độ tin cậy.

## Cấu trúc

- `frontend/`: giao diện được phục vụ tại `/`.
- `backend/app/`: ứng dụng FastAPI, API và mô hình xử lý video.
- `backend/app/training/`: package huấn luyện, tách CLI, dữ liệu, mô hình, augmentation và vòng lặp train.
- `backend/run-app.ps1`: khởi chạy backend từ thư mục gốc dự án.
- `ViViT/`: thư viện ViViT/Scenic được cài ở chế độ editable.
- `test/test_vivit.ipynb`: notebook kiểm tra manifest, video và inference.
- `models\vivit_factorised_encoder` chứa checkpoint và cấu hình mô hình đã huấn luyện. 

Dữ liệu huấn luyện nằm trong `..\data\kinetics400_samples`.

