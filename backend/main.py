from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.config import (
    DEFAULT_CLASSES,
    FRONTEND_DIR,
    INPUT_IMAGES_DIR,
    OUTPUT_LABELS_DIR,
    SUPPORTED_IMAGE_EXTENSIONS,
    InferenceConfig,
    ensure_directories,
)
from backend.hardware import hardware_manager
from backend.image_utils import (
    export_yolo_txt,
    get_display_image_path,
    get_image_dimensions,
    list_input_images,
    load_cached_annotations,
    save_cached_annotations,
    simplify_polygon_rdp,
    smooth_polygon_chaikin,
    write_classes_txt,
    write_focus_regions_metadata,
)
from backend.pipeline import pipeline

ensure_directories()

app = FastAPI(title="AgriLabel API", version="0.1.2")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


def _resolve_image_path(filename: str) -> Path:
    safe_name = Path(filename).name
    path = INPUT_IMAGES_DIR / safe_name
    if not path.exists() or not path.is_file():
        raise HTTPException(status_code=404, detail=f"Image not found: {safe_name}")
    return path


class SaveAnnotationsRequest(BaseModel):
    annotations: List[Dict[str, Any]]
    export_yolo: bool = True
    export_format: str = "yolo_segment"
    focus_box: Optional[List[float]] = None


class SamPromptRequest(BaseModel):
    box: Optional[List[float]] = None
    points: Optional[List[List[float]]] = None
    labels: Optional[List[int]] = None


class PolygonProcessRequest(BaseModel):
    action: str  # "smooth" | "simplify"
    polygon: List[List[float]]
    epsilon: float = 2.5


class ExportRequest(BaseModel):
    export_format: str = "yolo_segment"
    focus_box: Optional[List[float]] = None


@app.get("/")
def serve_index() -> FileResponse:
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found")
    return FileResponse(index_path)


@app.get("/api/status")
def get_status() -> Dict[str, Any]:
    status = hardware_manager.get_status_dict()
    status["classes"] = DEFAULT_CLASSES
    return status


@app.get("/api/images")
def get_images() -> Dict[str, Any]:
    ensure_directories()
    files = list_input_images()
    items = []
    for p in files:
        cached = load_cached_annotations(p.name)
        anns = cached.get("annotations", []) if cached else []
        items.append(
            {
                "filename": p.name,
                "image_url": f"/api/images/{p.name}",
                "has_annotations": cached is not None and len(anns) > 0,
                "annotation_count": len(anns),
            }
        )
    return {"images": items, "total": len(items)}


@app.get("/api/images/{filename}")
def get_image_file(filename: str) -> FileResponse:
    raw_path = _resolve_image_path(filename)
    display_path = get_display_image_path(raw_path)
    return FileResponse(display_path)


@app.post("/api/upload")
async def upload_images(files: List[UploadFile] = File(...)) -> Dict[str, Any]:
    ensure_directories()
    uploaded: List[str] = []
    for f in files:
        if not f.filename:
            continue
        safe_name = Path(f.filename).name
        if Path(safe_name).suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            continue
        dest = INPUT_IMAGES_DIR / safe_name
        content = await f.read()
        dest.write_bytes(content)
        uploaded.append(safe_name)
    return {"uploaded": uploaded}


@app.get("/api/annotations/{filename}")
def get_annotations(filename: str) -> Dict[str, Any]:
    raw_path = _resolve_image_path(filename)
    cached = load_cached_annotations(raw_path.name)
    if cached is not None:
        return cached
    w, h = get_image_dimensions(raw_path)
    return {"filename": raw_path.name, "width": w, "height": h, "annotations": []}


@app.put("/api/annotations/{filename}")
def put_annotations(filename: str, req: SaveAnnotationsRequest) -> Dict[str, Any]:
    raw_path = _resolve_image_path(filename)
    w, h = get_image_dimensions(raw_path)
    payload = {
        "filename": raw_path.name,
        "width": w,
        "height": h,
        "annotations": req.annotations,
        "focus_box": req.focus_box,
    }
    save_cached_annotations(raw_path.name, payload)

    yolo_path = None
    if req.export_yolo:
        write_classes_txt()
        yolo_path = str(
            export_yolo_txt(
                raw_path.name,
                req.annotations,
                w,
                h,
                req.export_format,
                focus_box=req.focus_box,
                source_image_path=raw_path,
            )
        )

    return {"saved": True, "yolo_path": yolo_path}


@app.post("/api/predict/{filename}")
def predict_image(filename: str, cfg: InferenceConfig) -> Dict[str, Any]:
    raw_path = _resolve_image_path(filename)
    result = pipeline.predict_image(
        image_path=raw_path,
        text_prompt=cfg.text_prompt,
        box_threshold=cfg.box_threshold,
        text_threshold=cfg.text_threshold,
        nms_iou=cfg.nms_iou,
        min_area_px=cfg.min_area_px,
        focus_box=cfg.focus_box,
    )
    save_cached_annotations(
        raw_path.name,
        {
            "filename": result["filename"],
            "width": result["width"],
            "height": result["height"],
            "annotations": result["annotations"],
            "focus_box": cfg.focus_box,
        },
    )
    return result


@app.post("/api/sam/prompt/{filename}")
def sam_prompt(filename: str, req: SamPromptRequest) -> Dict[str, Any]:
    raw_path = _resolve_image_path(filename)
    if req.box is None and (not req.points or not req.labels):
        raise HTTPException(
            status_code=400, detail="Either box or points+labels must be provided."
        )
    return pipeline.predict_sam_prompt(
        image_path=raw_path,
        box=req.box,
        points=req.points,
        labels=req.labels,
    )


@app.post("/api/polygon/process")
def process_polygon(req: PolygonProcessRequest) -> Dict[str, Any]:
    if req.action == "smooth":
        poly = smooth_polygon_chaikin(req.polygon, iterations=1)
    elif req.action == "simplify":
        poly = simplify_polygon_rdp(req.polygon, epsilon=req.epsilon)
    else:
        raise HTTPException(status_code=400, detail=f"Unknown action: {req.action}")
    return {"polygon": poly}


@app.post("/api/export")
def export_dataset(req: ExportRequest) -> Dict[str, Any]:
    ensure_directories()
    write_classes_txt()
    files = list_input_images()
    exported_files = 0
    focus_metadata: Dict[str, Any] = {}
    for img_path in files:
        cached = load_cached_annotations(img_path.name)
        if not cached:
            continue
        w = cached.get("width")
        h = cached.get("height")
        if not w or not h:
            w, h = get_image_dimensions(img_path)
        fb = cached.get("focus_box") or req.focus_box
        export_yolo_txt(
            img_path.name,
            cached.get("annotations", []),
            w,
            h,
            req.export_format,
            focus_box=fb,
            source_image_path=img_path,
        )
        focus_metadata[img_path.name] = {
            "orig_width": w,
            "orig_height": h,
            "focus_box": fb,
            "crop_width": int(round(fb[2] - fb[0])) if fb and len(fb) == 4 else w,
            "crop_height": int(round(fb[3] - fb[1])) if fb and len(fb) == 4 else h,
            "exported_label": f"{img_path.stem}.txt",
            "exported_image": f"{img_path.stem}.jpg" if fb and len(fb) == 4 else img_path.name,
        }
        exported_files += 1
    meta_path = write_focus_regions_metadata(focus_metadata)
    return {
        "exported_files": exported_files,
        "output_dir": str(OUTPUT_LABELS_DIR),
        "metadata_file": str(meta_path),
        "format": req.export_format,
    }
