# Hướng Dẫn Đóng Góp (Contributing Guide)

> **Tiếng Việt** | **[English](CONTRIBUTING.en.md)**

Cảm ơn bạn đã quan tâm và muốn đóng góp cho **AgriLabel**! Dưới đây là quy trình chuẩn để bạn thiết lập môi trường phát triển, chỉnh sửa mã nguồn và gửi Pull Request (PR).

---

## 1. Thiết lập môi trường phát triển

1. Fork repository này và clone về máy:
   ```powershell
   git clone https://github.com/<your-username>/auto-label.git
   cd auto-label
   ```
2. Tạo và kích hoạt `.venv`:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
3. Cài đặt PyTorch (CUDA hoặc CPU) và các thư viện phụ thuộc:
   ```powershell
   pip install -r requirements.txt
   ```

---

## 2. Cấu trúc mã nguồn

- `backend/config.py`: Hằng số, đường dẫn, cấu hình model (`OWLv2`, `SAM 2`) và tham số mặc định.
- `backend/hardware.py`: Quản lý thiết bị (`CUDA`/`CPU`), `bfloat16`/`float16` và theo dõi VRAM.
- `backend/pipeline.py`: Logic suy luận AI (OWLv2 Large + SAM 2, cache image embedding).
- `backend/image_utils.py`: Đọc `.heic`, NMS, xử lý polygon/contour, xuất YOLO & `focus_regions.json`.
- `backend/main.py`: FastAPI REST API và serve giao diện tĩnh.
- `backend/video_stub.py`: Khung mở rộng cho tính năng trích xuất frame video theo FPS.
- `frontend/`: Giao diện HTML/CSS/JS thuần (`index.html`, `styles.css`, `app.js`).

---

## 3. Quy trình gửi Pull Request

1. Tạo nhánh mới từ `main` với tên mô tả rõ ràng:
   ```bash
   git checkout -b feat/ten-tinh-nang
   # hoặc
   git checkout -b fix/mo-ta-loi
   ```
2. Giữ thay đổi gọn gàng, không commit các thư mục dữ liệu cá nhân hoặc môi trường (`.venv/`, `input_images/`, `output_labels/` đã nằm trong `.gitignore`).
3. Kiểm tra lại trước khi commit:
   - Server khởi chạy không lỗi: `python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000`
   - Kiểm tra nhanh CLI: `python -m backend.batch_run --help`
   - Nếu sửa UI (`frontend/`), kiểm tra cả **Light Mode** và **Dark Mode**, cũng như tooltip giải thích (`data-help`).
4. Commit theo chuẩn rõ ràng (ví dụ: `feat: add video FPS extraction`, `fix: handle empty polygon export`) và mở Pull Request mô tả chi tiết thay đổi của bạn.

---

## 4. Báo lỗi (Issues)

Khi mở Issue báo lỗi, vui lòng đính kèm:
- Hệ điều hành, phiên bản Python và thông tin GPU/CPU (hiển thị trong mục `RUNNING ON`).
- Các bước tái hiện lỗi và log lỗi từ terminal (nếu có).
