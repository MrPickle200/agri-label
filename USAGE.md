# Hướng Dẫn Sử Dụng Chi Tiết — AgriLabel

> **Tiếng Việt** | **[English](USAGE.en.md)**

Tài liệu này hướng dẫn chi tiết cách vận hành giao diện Web UI và công cụ dòng lệnh (CLI) của **AgriLabel** để gán nhãn cỏ dại nông nghiệp, chỉnh sửa polygon/mask, đặt điểm laser và xuất dữ liệu chuẩn **YOLO**.

---

## 1. Khởi động ứng dụng

1. Mở terminal tại thư mục gốc `auto-label/` và kích hoạt môi trường ảo:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
2. Khởi chạy FastAPI server:
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
   ```
3. Mở trình duyệt tại **http://127.0.0.1:8000**.

---

## 2. Tổng quan giao diện

Giao diện gồm **3 khu vực chính** (có hộp giải thích tiếng Việt tự động hiện lên khi bạn rê chuột vào bất kỳ nút hoặc thanh trượt nào):

### A. Thanh tiêu đề trên cùng (Top Header)
- **Open Folder:** Quét lại thư mục `input_images/` để cập nhật danh sách ảnh mới bạn vừa chép vào.
- **Import Images:** Chọn và tải trực tiếp một hoặc nhiều ảnh (`.jpg`, `.jpeg`, `.png`, `.webp`, `.heic`) từ máy tính vào `input_images/`.
- **Dark Mode / Light Mode:** Chuyển đổi giao diện Sáng (nền be ấm) và Tối (nền xám than).

### B. Khung hiển thị ảnh chính (Image Canvas — bên trái)
- **Phóng to / Thu nhỏ:** Cuộn con lăn chuột để zoom tại vị trí con trỏ; bấm **`Zoom 100%`** để đưa ảnh về vừa khít khung nhìn.
- **Di chuyển vùng nhìn (Pan):** Bấm nút **`Pan`** trên thanh công cụ, hoặc giữ phím **`Space` + kéo chuột trái**, hoặc **giữ chuột giữa + kéo**.
- **Bật / tắt lớp hiển thị:**
  - `Toggle Boxes`: Hiện/ẩn khung Bounding Box, nhãn lớp và icon ổ khóa.
  - `Toggle Masks`: Hiện/ẩn lớp phủ Polygon Mask.
  - `Toggle Laser Targets`: Hiện/ẩn dấu cộng đỏ (`+`) đánh dấu tâm bắn laser.
  - `Opacity`: Kéo thanh trượt (`0% – 100%`) để chỉnh độ mờ đục của lớp phủ Mask.

### C. Thanh chức năng bên phải (Sidebar thu gọn)
Tất cả các mục bên phải đều là **thẻ thu gọn (Accordion)** — bấm trực tiếp vào tiêu đề (tag) của mục để mở rộng hoặc thu gọn lại:

1. **`RUNNING ON`** *(chỉ đọc)*:
   - Hiển thị thiết bị đang chạy (`CUDA:0 (NVIDIA GeForce RTX 4050 Laptop GPU)` hoặc `CPU`), trạng thái (`Ready (Idle)` / `Busy`), lượng VRAM đang dùng và độ trễ `OWLv2` + `SAM 2`.

2. **`FOCUS REGION (224×224)`**:
   - Mặc định khi mở ảnh, hệ thống tự động tạo khung **Focus `224 × 224`** ở chính giữa ảnh và làm mờ vùng xung quanh.
   - **Tùy chỉnh kích thước:** Nhập số vào ô **`W`** (chiều rộng) và **`H`** (chiều cao), hoặc bấm **`Center`** để căn lại vào giữa ảnh.
   - **Tác dụng:** Khi bật `Enable Focus Crop`, AI chỉ chạy nhận diện trên vùng Focus (giúp tăng tốc và tăng độ chi tiết cho cỏ nhỏ) và khi Save/Export chỉ xuất dữ liệu trong vùng này. Bỏ tick nếu bạn muốn chạy và xuất toàn bộ ảnh.

3. **`MODEL (OWLv2 + SAM 2)`**:
   - **Text Prompt:** Nhập từ khóa mô tả đối tượng cần tìm, cách nhau bằng dấu phẩy (mặc định: `weed, grass, wild vegetation`).
   - **Run Predict:** Chạy OWLv2 Large tìm bounding box, sau đó SAM 2 tách viền polygon và tính điểm tâm laser.
   - **Các thanh trượt tinh chỉnh:**
     - `Box Threshold` (mặc định `0.18`): Ngưỡng điểm tin cậy để giữ lại box. Giảm xuống để bắt được nhiều cỏ mờ/nhỏ hơn.
     - `Text Threshold` (mặc định `0.15`): Ngưỡng khớp từ khóa văn bản.
     - `NMS IoU` (mặc định `0.45`): Ngưỡng gộp/loại bỏ các box bị chồng lấn trùng nhau.
     - `Min Area Filter` (mặc định `40 px`): Loại bỏ các box nhiễu có diện tích quá nhỏ.
   - **Auto-Run on Image Load:** Nếu tick chọn, hệ thống tự động chạy `Run Predict` khi bạn chuyển sang một ảnh chưa có nhãn.

4. **`SHAPE & ANNOTATION TOOLS`** *(Thao tác chuột)*:
   - **`Select / Edit Polygon (V)`:**
     - Click vào hình để chọn.
     - Kéo điểm trắng (đỉnh polygon) để chỉnh viền; **click đúp lên cạnh** để thêm đỉnh mới; **chuột phải (hoặc `Alt + Click`) vào đỉnh** để xóa đỉnh.
     - **Khóa Box (Icon ổ khóa 🔒/🔓):** Bấm vào icon ổ khóa ngay cạnh nhãn box để khóa/mở khóa. Khi box bị khóa, bạn **không thể di chuyển hay xóa nhầm box**, nhưng **vẫn chỉnh sửa được mask/polygon và điểm laser** bình thường.
   - **`Bounding Box (B)`:** Kéo chuột trái để vẽ khung box mới; SAM 2 sẽ tự động tách mask bên trong khung vừa vẽ.
   - **`Manual Polygon (P)`:** Click từng điểm để vẽ đa giác thủ công; click vào điểm đầu tiên, click đúp hoặc bấm `Enter` / `Close Shape` để khép kín.
   - **`SAM Point Prompt (+/-)`:**
     - **Chuột trái:** Đặt điểm xanh (`+`) chọn vùng muốn lấy.
     - **Chuột phải (hoặc `Shift + Click`):** Đặt điểm đỏ (`-`) loại trừ vùng không muốn lấy.
     - Bấm **`Accept Mask (Enter)`** để lưu mask hoặc **`Clear (Esc)`** để hủy.
   - **`Laser Target Point (L)`:** Click vào trong hình đang chọn để đặt hoặc dời điểm tâm bắn laser (`+`).
   - **`Delete (Del)`:** Xóa hình đang chọn (bị chặn nếu box đang khóa).
   - **Active Class:** Chọn lớp (`0: Weed`, `1: Crop / Maize`, `2: Unknown`) cho hình mới vẽ hoặc đổi lớp cho hình đang chọn.
   - **Polygon Vertex Editing:** `Smooth Polygon` (làm mượt góc cạnh) và `Simplify (RDP)` (giảm bớt đỉnh thừa).

5. **`PROGRESS`**:
   - Hiển thị tiến độ gán nhãn của batch hiện tại, nút **`< Prev`** / **`Next >`** và danh sách ảnh kèm thumbnail để chuyển nhanh.

6. **`SAVE & EXPORT`**:
   - **Auto-Save** *(mặc định BẬT)*: Tự động lưu JSON và file YOLO `.txt` vào `output_labels/` mỗi khi bạn chỉnh sửa hoặc chuyển ảnh.
   - **Format:** Chọn `YOLO Segment (Polygon .txt)` hoặc `YOLO BBox (.txt)`.
   - **Save (`Ctrl+S`):** Lưu thủ công ảnh hiện tại.
   - **Export Dataset (YOLO):** Xuất toàn bộ các ảnh đã gán nhãn ra `output_labels/`, kèm theo:
     - `<tên_ảnh>.txt` (nhãn chuẩn hóa `0..1`)
     - `<tên_ảnh>.jpg` (ảnh đã crop theo vùng Focus nếu có bật Focus)
     - `classes.txt` (danh sách tên lớp)
     - `focus_regions.json` (tọa độ `[x1, y1, x2, y2]` của vùng Focus trên ảnh gốc để bên thứ ba biết vị trí đã crop).

---

## 3. Bảng phím tắt nhanh

| Phím tắt | Chức năng |
| :--- | :--- |
| `V` | Chế độ Chọn / Sửa Polygon & Khóa Box |
| `B` | Vẽ Bounding Box (tự động tách SAM 2) |
| `P` | Vẽ Manual Polygon |
| `L` | Đặt / Di chuyển Laser Target Point |
| `Space + Kéo chuột` | Di chuyển vùng nhìn ảnh (Pan) |
| `Ctrl + Z` | Hoàn tác (Undo, tối đa 50 bước) |
| `Ctrl + Y` / `Ctrl + Shift + Z` | Làm lại (Redo) |
| `Del` / `Backspace` | Xóa đối tượng đang chọn |
| `Enter` | Hoàn tất Polygon đang vẽ / Chấp nhận SAM mask |
| `Esc` | Hủy vẽ Polygon / Hủy SAM points |
| `Ctrl + S` | Lưu & xuất YOLO `.txt` ngay lập tức |

---

## 4. Chạy Batch qua dòng lệnh (CLI)

Nếu muốn tự động gán nhãn hàng loạt toàn bộ ảnh trong `input_images/` mà không cần mở giao diện web:

```powershell
.\.venv\Scripts\python.exe -m backend.batch_run `
  --prompt "weed, grass, wild vegetation" `
  --box-threshold 0.18 `
  --text-threshold 0.15 `
  --nms-iou 0.45 `
  --min-area 40 `
  --format yolo_segment
```

Kết quả `.txt`, `classes.txt` và cache JSON sẽ được ghi trực tiếp vào `output_labels/`.
