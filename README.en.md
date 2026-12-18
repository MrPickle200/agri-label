# AgriLabel — Local Agricultural Weed Auto-Labeling Web-App

> **[Tiếng Việt](README.md)** | **English**

A local web-app prototype (inspired by X-AnyLabeling) streamlined for **agricultural weed detection & laser weeding**, powered by **OWLv2 Large + SAM 2** and exporting directly in **YOLO format** (`YOLO Segment .txt` and `YOLO BBox .txt`).

## Demo

| Demo 1 | Demo 2 |
| :---: | :---: |
| ![Demo 1](frontend/assets/demo_1.gif) | ![Demo 2](frontend/assets/demo_2.gif) |

## Key Features

- **AI Pipeline Optimized for 6GB VRAM GPUs (RTX 4050):**
  - Automatic device detection (`CUDA` vs `CPU`), running in `bfloat16`/`float16` with `torch.inference_mode()`.
  - Supports sequential offloading under high VRAM pressure and caches **SAM 2 image embeddings** once per image for reuse across all detected boxes and interactive point prompts.
- **`.HEIC` Image Support:** Automatically decodes `.heic` images via `pillow-heif` and caches `.jpg` previews for smooth browser rendering.
- **Focus Region (`224 × 224` default):**
  - Automatically creates a centered Focus Region on image load (dimming the surrounding area), with customizable `W × H` numeric inputs.
  - Runs AI inference and exports YOLO labels **only within the Focus Region**, saving the cropped `<image>.jpg` alongside `<image>.txt` and generating `output_labels/focus_regions.json` with exact crop coordinates on the original image.
- **Interactive Editing & Box Locking:**
  - Drag/add/delete polygon vertices, Smooth (Chaikin), Simplify (RDP), `SAM Point Prompt (+/-)`, and Laser Target Point (`+`).
  - **Lock icon** on each bounding box (locks box position/size and prevents accidental deletion while still allowing mask/polygon editing).
  - **Undo / Redo** (`Ctrl+Z` / `Ctrl+Y`), **Auto-Save**, **Light / Dark Mode**, collapsible sidebar accordions, and **hover explanation tooltips**.

## Directory Structure

```text
auto-label/
├── backend/
│   ├── config.py         # Paths, model IDs, and inference defaults
│   ├── hardware.py       # CUDA/CPU detection and VRAM monitoring
│   ├── image_utils.py    # HEIC conversion, NMS, polygon ops, YOLO & focus_regions.json export
│   ├── pipeline.py       # OWLv2 Large + SAM 2 singleton pipeline (6GB VRAM + embedding cache)
│   ├── main.py           # FastAPI server & REST API
│   ├── batch_run.py      # CLI batch inference script
│   └── video_stub.py     # Modular stub for future FPS video frame extraction
├── frontend/
│   ├── index.html
│   ├── styles.css        # Light Mode (warm beige) & Dark Mode (charcoal)
│   └── app.js            # Interactive canvas, pan/zoom, box lock, Ctrl+Z, focus, tooltips
├── input_images/         # Place raw .jpg, .jpeg, .png, .webp, .heic images here
├── output_labels/        # Exported YOLO .txt, classes.txt, cropped images, and focus_regions.json
├── requirements.txt
├── README.md             # Main README (Vietnamese)
└── README.en.md          # English README
```

## Installation

### 1. Clone the repository

```powershell
git clone <YOUR_REPO_URL>
cd auto-label
```

### 2. Create and activate the virtual environment (`.venv`)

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

### 3. Install PyTorch (CUDA) and dependencies

```powershell
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

*(For CPU-only machines, install the default CPU PyTorch build via `pip install -r requirements.txt`.)*

## Running the Web App

From the project root (`auto-label/`), run:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Then open **http://127.0.0.1:8000** in your browser.

- Place images in `input_images/` and click **Open Folder**, or click **Import Images** in the top bar.

## Running the Batch CLI Pipeline

Place images in `input_images/`, then run:

```powershell
.\.venv\Scripts\python.exe -m backend.batch_run --prompt "weed, grass, wild vegetation" --format yolo_segment
```

Supported CLI options:
- `--prompt`: Comma-separated OWLv2 text prompts (default: `"weed, grass, wild vegetation"`)
- `--box-threshold`: Detection box threshold (default: `0.18`)
- `--text-threshold`: Text confidence threshold (default: `0.15`)
- `--nms-iou`: NMS IoU threshold (default: `0.45`)
- `--min-area`: Minimum box area in pixels² (default: `40`)
- `--format`: `yolo_segment` or `yolo_bbox`

## Keyboard Shortcuts (Web UI)

- `V`: Select / Edit Polygon & toggle Box Lock
- `B`: Draw Bounding Box (SAM 2 auto-segments inside the box)
- `P`: Draw Manual Polygon (`Enter` or click first vertex to close)
- `L`: Place / Move Laser Target Point (`+`)
- `Space + Drag` or `Middle Mouse`: Pan canvas
- `Mouse Wheel`: Zoom toward cursor
- `Ctrl + Z`: Undo
- `Ctrl + Y` or `Ctrl + Shift + Z`: Redo
- `Del` / `Backspace`: Delete selected shape (blocked if box is locked)
- `Ctrl + S`: Save annotations & export YOLO `.txt`
