import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps
import pillow_heif

from backend.config import (
    ANNOTATIONS_CACHE_DIR,
    CACHE_DIR,
    DEFAULT_CLASSES,
    INPUT_IMAGES_DIR,
    OUTPUT_LABELS_DIR,
    SUPPORTED_IMAGE_EXTENSIONS,
)

# Register HEIF/HEIC support globally with Pillow
pillow_heif.register_heif_opener()


def list_input_images() -> List[Path]:
    """Return sorted list of supported image files in input_images/."""
    if not INPUT_IMAGES_DIR.exists():
        return []
    files = [
        p
        for p in INPUT_IMAGES_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    ]
    return sorted(files, key=lambda p: p.name.lower())


def get_display_image_path(image_path: Path) -> Path:
    """
    Return a browser-renderable image path.
    For .heic files, convert and cache as .jpg in output_labels/.cache/.
    """
    if image_path.suffix.lower() != ".heic":
        return image_path

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cached_jpg = CACHE_DIR / f"{image_path.stem}.jpg"
    if not cached_jpg.exists() or cached_jpg.stat().st_mtime < image_path.stat().st_mtime:
        img = load_rgb_image(image_path)
        img.save(cached_jpg, format="JPEG", quality=92)
    return cached_jpg


def load_rgb_image(image_path: Path) -> Image.Image:
    """Load any supported image (including .heic) as an EXIF-oriented RGB PIL Image."""
    with Image.open(image_path) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode != "RGB":
            img = img.convert("RGB")
        return img.copy()


def get_image_dimensions(image_path: Path) -> Tuple[int, int]:
    """Return (width, height) without keeping full image in memory."""
    display_path = get_display_image_path(image_path)
    with Image.open(display_path) as img:
        img = ImageOps.exif_transpose(img)
        return img.size


def compute_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float,
) -> List[int]:
    """
    Standard Greedy Non-Maximum Suppression on [x1, y1, x2, y2] boxes.
    Returns kept indices sorted by descending score.
    """
    if len(boxes) == 0:
        return []

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]

    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        union = areas[i] + areas[order[1:]] - inter
        iou = np.where(union > 0, inter / union, 0.0)
        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]

    return keep


def mask_to_polygon(
    mask: np.ndarray,
    simplify_epsilon_ratio: float = 0.005,
    min_points: int = 3,
) -> List[List[float]]:
    """
    Extract the largest external contour from a binary mask and simplify via RDP.
    Returns a list of [x, y] float coordinates.
    """
    binary = (mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 4.0:
        return []

    peri = cv2.arcLength(largest, True)
    epsilon = max(1.0, simplify_epsilon_ratio * peri)
    approx = cv2.approxPolyDP(largest, epsilon, True)
    if len(approx) < min_points:
        approx = largest

    points = [[float(pt[0][0]), float(pt[0][1])] for pt in approx]
    return points


def compute_laser_target(
    mask: Optional[np.ndarray],
    bbox: List[float],
) -> List[float]:
    """
    Compute the optimal laser target [x, y] (stem/center) from a mask's distance transform
    or fall back to the bounding box center.
    """
    if mask is not None and mask.any():
        binary = (mask > 0).astype(np.uint8)
        dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
        _, max_val, _, max_loc = cv2.minMaxLoc(dist)
        if max_val > 0:
            return [float(max_loc[0]), float(max_loc[1])]

    x1, y1, x2, y2 = bbox
    return [float((x1 + x2) / 2.0), float((y1 + y2) / 2.0)]


def simplify_polygon_rdp(
    points: List[List[float]], epsilon: float = 2.5
) -> List[List[float]]:
    """Simplify a polygon using Ramer-Douglas-Peucker."""
    if len(points) <= 3:
        return points
    arr = np.array(points, dtype=np.float32).reshape((-1, 1, 2))
    approx = cv2.approxPolyDP(arr, epsilon, True)
    if len(approx) < 3:
        return points
    return [[round(float(p[0][0]), 2), round(float(p[0][1]), 2)] for p in approx]


def smooth_polygon_chaikin(
    points: List[List[float]], iterations: int = 1
) -> List[List[float]]:
    """Smooth a closed polygon using Chaikin's corner-cutting algorithm."""
    if len(points) < 3:
        return points
    pts = list(points)
    for _ in range(iterations):
        new_pts: List[List[float]] = []
        n = len(pts)
        for i in range(n):
            p0 = pts[i]
            p1 = pts[(i + 1) % n]
            q = [0.75 * p0[0] + 0.25 * p1[0], 0.75 * p0[1] + 0.25 * p1[1]]
            r = [0.25 * p0[0] + 0.75 * p1[0], 0.25 * p0[1] + 0.75 * p1[1]]
            new_pts.append([round(q[0], 2), round(q[1], 2)])
            new_pts.append([round(r[0], 2), round(r[1], 2)])
        pts = new_pts
    return pts


def get_annotation_cache_path(filename: str) -> Path:
    stem = Path(filename).stem
    return ANNOTATIONS_CACHE_DIR / f"{stem}.json"


def load_cached_annotations(filename: str) -> Optional[Dict[str, Any]]:
    path = get_annotation_cache_path(filename)
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_cached_annotations(filename: str, data: Dict[str, Any]) -> Path:
    ANNOTATIONS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = get_annotation_cache_path(filename)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return path


def export_yolo_txt(
    filename: str,
    annotations: List[Dict[str, Any]],
    img_width: int,
    img_height: int,
    export_format: str = "yolo_segment",
    focus_box: Optional[List[float]] = None,
    source_image_path: Optional[Path] = None,
) -> Path:
    """
    Export annotations for an image to output_labels/<stem>.txt in YOLO format.
    If focus_box [fx1, fy1, fx2, fy2] is provided, only annotations inside/overlapping
    the focus region are exported, normalized to the focus region dimensions, and
    the cropped focus image is saved as output_labels/<stem>.jpg.
    """
    OUTPUT_LABELS_DIR.mkdir(parents=True, exist_ok=True)
    stem = Path(filename).stem
    out_path = OUTPUT_LABELS_DIR / f"{stem}.txt"

    lines: List[str] = []
    ox, oy = 0.0, 0.0
    w = float(max(1, img_width))
    h = float(max(1, img_height))

    if focus_box and len(focus_box) == 4:
        fx1 = max(0.0, min(w - 1.0, float(focus_box[0])))
        fy1 = max(0.0, min(h - 1.0, float(focus_box[1])))
        fx2 = max(fx1 + 1.0, min(w, float(focus_box[2])))
        fy2 = max(fy1 + 1.0, min(h, float(focus_box[3])))
        ox, oy = fx1, fy1
        w = max(1.0, fx2 - fx1)
        h = max(1.0, fy2 - fy1)

        if source_image_path is not None and source_image_path.exists():
            crop_img = load_rgb_image(source_image_path).crop(
                (int(round(fx1)), int(round(fy1)), int(round(fx2)), int(round(fy2)))
            )
            crop_img.save(OUTPUT_LABELS_DIR / f"{stem}.jpg", format="JPEG", quality=95)

    for ann in annotations:
        class_id = int(ann.get("class_id", 0))
        polygon = ann.get("polygon") or []
        bbox = ann.get("bbox") or []

        # If focus_box is active, skip annotations completely outside focus region
        if focus_box and len(focus_box) == 4 and len(bbox) == 4:
            bx1, by1, bx2, by2 = [float(v) for v in bbox]
            if bx2 <= ox or bx1 >= ox + w or by2 <= oy or by1 >= oy + h:
                continue

        if export_format == "yolo_segment" and len(polygon) >= 3:
            coords = []
            for pt in polygon:
                nx = min(1.0, max(0.0, (float(pt[0]) - ox) / w))
                ny = min(1.0, max(0.0, (float(pt[1]) - oy) / h))
                coords.append(f"{nx:.6f} {ny:.6f}")
            lines.append(f"{class_id} " + " ".join(coords))
        elif len(bbox) == 4:
            x1 = min(w, max(0.0, float(bbox[0]) - ox))
            y1 = min(h, max(0.0, float(bbox[1]) - oy))
            x2 = min(w, max(0.0, float(bbox[2]) - ox))
            y2 = min(h, max(0.0, float(bbox[3]) - oy))
            bw = max(0.0, x2 - x1)
            bh = max(0.0, y2 - y1)
            if bw <= 0 or bh <= 0:
                continue
            cx = min(1.0, max(0.0, (x1 + bw / 2.0) / w))
            cy = min(1.0, max(0.0, (y1 + bh / 2.0) / h))
            nw = min(1.0, max(0.0, bw / w))
            nh = min(1.0, max(0.0, bh / h))
            if export_format == "yolo_segment":
                nx1 = min(1.0, max(0.0, x1 / w))
                ny1 = min(1.0, max(0.0, y1 / h))
                nx2 = min(1.0, max(0.0, x2 / w))
                ny2 = min(1.0, max(0.0, y2 / h))
                lines.append(
                    f"{class_id} {nx1:.6f} {ny1:.6f} {nx2:.6f} {ny1:.6f} "
                    f"{nx2:.6f} {ny2:.6f} {nx1:.6f} {ny2:.6f}"
                )
            else:
                lines.append(f"{class_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def write_classes_txt() -> Path:
    OUTPUT_LABELS_DIR.mkdir(parents=True, exist_ok=True)
    classes_path = OUTPUT_LABELS_DIR / "classes.txt"
    classes_path.write_text(
        "\n".join(c["name"] for c in DEFAULT_CLASSES), encoding="utf-8"
    )
    return classes_path


def write_focus_regions_metadata(records: Dict[str, Any]) -> Path:
    OUTPUT_LABELS_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = OUTPUT_LABELS_DIR / "focus_regions.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)
    return meta_path
