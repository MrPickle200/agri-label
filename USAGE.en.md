# Detailed User Guide — AgriLabel

> **[Tiếng Việt](USAGE.md)** | **English**

This guide explains how to use the **AgriLabel** web interface and CLI batch pipeline to auto-label agricultural weeds, refine segmentation polygons, place laser targets, and export datasets in **YOLO** format.

---

## 1. Starting the Application

1. Open a terminal in the project root (`auto-label/`) and activate the virtual environment:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
2. Start the FastAPI server:
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
   ```
3. Open **http://127.0.0.1:8000** in your browser.

---

## 2. Interface Overview

The workspace is divided into **3 main areas** (hovering over any button, toggle, or slider displays an explanation tooltip):

### A. Top Header Bar
- **Open Folder:** Rescans `input_images/` to pick up any newly added images.
- **Import Images:** Opens a file picker to upload `.jpg`, `.jpeg`, `.png`, `.webp`, or `.heic` images directly into `input_images/`.
- **Dark Mode / Light Mode:** Toggles between Light Mode (warm beige) and Dark Mode (deep charcoal).

### B. Main Image Canvas (Left)
- **Zoom:** Scroll the mouse wheel to zoom toward the cursor; click **`Zoom 100%`** to fit the image to the viewport.
- **Pan:** Click the **`Pan`** toolbar button, hold **`Space` + left-drag**, or **middle-mouse drag**.
- **Layer Toggles:**
  - `Toggle Boxes`: Show/hide bounding boxes, class badges, and lock icons.
  - `Toggle Masks`: Show/hide polygon segmentation masks.
  - `Toggle Laser Targets`: Show/hide red `+` laser target crosshairs.
  - `Opacity`: Slider (`0% – 100%`) to adjust mask fill transparency.

### C. Collapsible Right Sidebar
Every section in the right sidebar is a **collapsible accordion** — click any section header to expand or collapse its controls:

1. **`RUNNING ON`** *(read-only)*:
   - Displays compute device (`CUDA:0 (NVIDIA GeForce RTX 4050 Laptop GPU)` or `CPU`), status (`Ready (Idle)` / `Busy`), VRAM usage, and `OWLv2` + `SAM 2` inference latency.

2. **`FOCUS REGION (224×224)`**:
   - On image load, a centered **`224 × 224`** Focus Region is created automatically with the surrounding area dimmed.
   - **Customize Size:** Enter custom **`W`** (width) and **`H`** (height) values, or click **`Center`** to re-center the region.
   - **Behavior:** When `Enable Focus Crop` is checked, AI prediction and YOLO export operate **only inside the Focus Region** (faster and higher effective resolution for small weeds). Uncheck to run on the full image.

3. **`MODEL (OWLv2 + SAM 2)`**:
   - **Text Prompt:** Comma-separated target descriptions (default: `weed, grass, wild vegetation`).
   - **Run Predict:** Runs OWLv2 Large detection followed by SAM 2 segmentation and laser target estimation.
   - **Inference Sliders:**
     - `Box Threshold` (default `0.18`): Minimum confidence to keep a detected box. Lower values detect more small/faint weeds.
     - `Text Threshold` (default `0.15`): Minimum text-prompt matching confidence.
     - `NMS IoU` (default `0.45`): Non-Maximum Suppression threshold to remove overlapping duplicate boxes.
     - `Min Area Filter` (default `40 px`): Filters out tiny noise boxes below this pixel² area.
   - **Auto-Run on Image Load:** Automatically runs `Run Predict` when opening an unlabeled image.

4. **`SHAPE & ANNOTATION TOOLS`** *(Mouse-first workflow)*:
   - **`Select / Edit Polygon (V)`:**
     - Click a shape to select it.
     - Drag white vertices to reshape the mask; **double-click an edge** to add a vertex; **right-click (or `Alt + Click`) a vertex** to delete it.
     - **Box Lock Icon (🔒/🔓):** Click the padlock icon next to a box label to lock/unlock it. When locked, the **bounding box cannot be moved or deleted**, while **mask/polygon and laser target editing remain enabled**.
   - **`Bounding Box (B)`:** Click and drag to draw a box; SAM 2 automatically segments the object inside it.
   - **`Manual Polygon (P)`:** Click to place vertices; click the first vertex, double-click, or press `Enter` / `Close Shape` to finish.
   - **`SAM Point Prompt (+/-)`:**
     - **Left-click:** Add a positive point (`+`, green).
     - **Right-click (or `Shift + Click`):** Add a negative point (`-`, red).
     - Click **`Accept Mask (Enter)`** to commit or **`Clear (Esc)`** to discard.
   - **`Laser Target Point (L)`:** Click inside a shape to set or move its laser target (`+`).
   - **`Delete (Del)`:** Deletes the selected shape (blocked if the box is locked).
   - **Active Class:** Select `0: Weed`, `1: Crop / Maize`, or `2: Unknown` for new shapes or to reassign the selected shape.
   - **Polygon Vertex Editing:** `Smooth Polygon` (Chaikin smoothing) and `Simplify (RDP)` (reduce redundant vertices).

5. **`PROGRESS`**:
   - Shows batch progress, **`< Prev`** / **`Next >`** buttons, and a scrollable thumbnail list.

6. **`SAVE & EXPORT`**:
   - **Auto-Save** *(default ON)*: Automatically saves JSON cache and YOLO `.txt` to `output_labels/` on edits or image switches.
   - **Format:** Select `YOLO Segment (Polygon .txt)` or `YOLO BBox (.txt)`.
   - **Save (`Ctrl+S`):** Manually save the current image.
   - **Export Dataset (YOLO):** Exports all labeled images to `output_labels/`, generating:
     - `<image_stem>.txt` (normalized `0..1` YOLO labels)
     - `<image_stem>.jpg` (cropped image matching the Focus Region when enabled)
     - `classes.txt` (class names)
     - `focus_regions.json` (records `orig_width`, `orig_height`, `focus_box: [x1, y1, x2, y2]`, `crop_width`, and `crop_height` for downstream consumers).

---

## 3. Keyboard Shortcuts

| Shortcut | Action |
| :--- | :--- |
| `V` | Select / Edit Polygon & toggle Box Lock |
| `B` | Draw Bounding Box (auto-segmented by SAM 2) |
| `P` | Draw Manual Polygon |
| `L` | Place / Move Laser Target Point |
| `Space + Drag` | Pan canvas |
| `Ctrl + Z` | Undo (up to 50 steps per image) |
| `Ctrl + Y` / `Ctrl + Shift + Z` | Redo |
| `Del` / `Backspace` | Delete selected shape |
| `Enter` | Finish Manual Polygon / Accept SAM mask |
| `Esc` | Cancel Polygon / Clear SAM points |
| `Ctrl + S` | Save & export YOLO `.txt` |

---

## 4. Batch CLI Execution

To auto-label all images in `input_images/` headlessly without opening the UI:

```powershell
.\.venv\Scripts\python.exe -m backend.batch_run `
  --prompt "weed, grass, wild vegetation" `
  --box-threshold 0.18 `
  --text-threshold 0.15 `
  --nms-iou 0.45 `
  --min-area 40 `
  --format yolo_segment
```

Exported `.txt` files, `classes.txt`, and cached JSONs are written directly to `output_labels/`.
