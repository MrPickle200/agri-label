# AgriLabel — Công cụ Auto-Labeling Cỏ Dại Nông Nghiệp (Local Web-App)

> **Tiếng Việt** | **[English](README.en.md)**

Ứng dụng web chạy cục bộ (lấy cảm hứng từ X-AnyLabeling) phục vụ gán nhãn **cỏ dại nông nghiệp & diệt cỏ bằng laser**, sử dụng **OWLv2 Large + SAM 2** và xuất trực tiếp ra định dạng **YOLO** (`YOLO Segment .txt` và `YOLO BBox .txt`).

## Demo

| Demo 1 | Demo 2 |
| :---: | :---: |
| ![Demo 1](frontend/assets/demo_1.gif) | ![Demo 2](frontend/assets/demo_2.gif) |

## Tính năng chính

- **AI Pipeline tối ưu cho GPU 6GB VRAM (RTX 4050):**
  - Tự động nhận diện GPU (`CUDA` / `CPU`), chạy ở `bfloat16`/`float16` với `torch.inference_mode()`.
  - Hỗ trợ sequential offloading khi VRAM cao và cache **SAM 2 image embedding** 1 lần/ảnh để tái sử dụng cho toàn bộ box cũng như các điểm prompt tương tác.
- **Hỗ trợ ảnh `.HEIC`:** Tự động giải mã qua `pillow-heif` và cache sang `.jpg` để hiển thị mượt trên trình duyệt.
- **Vùng Focus (`224 × 224` mặc định):**
  - Tự động tạo vùng Focus ở trung tâm ảnh (làm mờ vùng xung quanh), cho phép nhập `W × H` tùy chỉnh.
  - Chỉ chạy AI và xuất YOLO trong vùng Focus, đồng thời xuất kèm ảnh crop `<tên_ảnh>.jpg` và file metadata `output_labels/focus_regions.json` ghi rõ tọa độ crop trên ảnh gốc.
- **Chỉnh sửa trực quan & Khóa Box:**
  - Kéo/thêm/xóa đỉnh polygon, làm mượt (`Smooth`), rút gọn đỉnh (`Simplify RDP`), `SAM Point Prompt (+/-)`, đặt điểm tâm laser (`+`).
  - **Icon khóa** trên từng bounding box (khóa vị trí & kích thước box nhưng vẫn cho phép chỉnh sửa mask/polygon).
  - Hỗ trợ **Undo / Redo** (`Ctrl+Z` / `Ctrl+Y`), **Auto-Save**, giao diện **Light / Dark Mode**, thanh chức năng thu gọn (accordion) và **box giải thích tiếng Việt khi rê chuột**.

## Cấu trúc thư mục

```text
auto-label/
├── backend/
│   ├── config.py         # Cấu hình đường dẫn, model IDs và tham số inference
│   ├── hardware.py       # Nhận diện CUDA/CPU, theo dõi VRAM
│   ├── image_utils.py    # Đọc HEIC, NMS, contour/polygon, xuất YOLO & focus_regions.json
│   ├── pipeline.py       # Pipeline OWLv2 Large + SAM 2 (tối ưu 6GB VRAM + cache embedding)
│   ├── main.py           # FastAPI server & REST API
│   ├── batch_run.py      # Script chạy batch qua CLI
│   └── video_stub.py     # Module giữ chỗ cho trích xuất frame video theo FPS
├── frontend/
│   ├── index.html
│   ├── styles.css        # Light Mode (be ấm) & Dark Mode (xám than)
│   └── app.js            # Canvas tương tác, pan/zoom, khóa box, Ctrl+Z, focus, tooltip
├── input_images/         # Đặt ảnh gốc (.jpg, .jpeg, .png, .webp, .heic) tại đây
├── output_labels/        # Nơi xuất YOLO .txt, classes.txt, ảnh crop và focus_regions.json
├── requirements.txt
└── README.md
```

## Hướng dẫn cài đặt từ đầu

### 1. Clone mã nguồn

```powershell
git clone <URL_REPO_CUA_BAN>
cd auto-label
```

### 2. Tạo và kích hoạt môi trường ảo (`.venv`)

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Cài đặt PyTorch (CUDA) và các thư viện phụ thuộc

```powershell
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

*(Nếu máy không có GPU NVIDIA, có thể cài PyTorch bản CPU mặc định bằng `pip install -r requirements.txt`.)*

## Chạy Web App

Từ thư mục gốc `auto-label/`, chạy lệnh:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Sau đó mở trình duyệt tại địa chỉ: **http://127.0.0.1:8000**

- Đặt ảnh vào thư mục `input_images/` rồi bấm **Open Folder** trên giao diện, hoặc bấm **Import Images** để tải ảnh trực tiếp.

## Chạy Batch CLI (không cần mở trình duyệt)

Đặt ảnh vào `input_images/`, sau đó chạy:

```powershell
.\.venv\Scripts\python.exe -m backend.batch_run --prompt "weed, grass, wild vegetation" --format yolo_segment
```

Các tùy chọn hỗ trợ:
- `--prompt`: Từ khóa mô tả đối tượng cần tìm (mặc định: `"weed, grass, wild vegetation"`)
- `--box-threshold`: Ngưỡng bounding box (mặc định: `0.18`)
- `--text-threshold`: Ngưỡng khớp text prompt (mặc định: `0.15`)
- `--nms-iou`: Ngưỡng NMS loại bỏ box trùng (mặc định: `0.45`)
- `--min-area`: Diện tích tối thiểu theo pixel² (mặc định: `40`)
- `--format`: `yolo_segment` hoặc `yolo_bbox`

## Phím tắt trên giao diện Web

- `V`: Chọn / Chỉnh sửa Polygon & khóa/mở khóa Box
- `B`: Vẽ Bounding Box (SAM 2 tự động tách mask bên trong)
- `P`: Vẽ Polygon thủ công (`Enter` hoặc click lại điểm đầu để khép kín)
- `L`: Đặt / Di chuyển điểm tâm Laser (`+`)
- `Space + Kéo chuột` hoặc `Chuột giữa`: Di chuyển vùng nhìn ảnh (Pan)
- `Cuộn chuột`: Phóng to / thu nhỏ tại vị trí con trỏ
- `Ctrl + Z`: Hoàn tác (Undo)
- `Ctrl + Y` hoặc `Ctrl + Shift + Z`: Làm lại (Redo)
- `Del` / `Backspace`: Xóa đối tượng đang chọn (nếu box không bị khóa)
- `Ctrl + S`: Lưu nhãn & xuất file YOLO `.txt`
