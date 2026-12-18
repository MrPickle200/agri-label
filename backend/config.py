from pathlib import Path
from typing import List, Optional
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_IMAGES_DIR = BASE_DIR / "input_images"
OUTPUT_LABELS_DIR = BASE_DIR / "output_labels"
CACHE_DIR = OUTPUT_LABELS_DIR / ".cache"
ANNOTATIONS_CACHE_DIR = OUTPUT_LABELS_DIR / ".annotations"
FRONTEND_DIR = BASE_DIR / "frontend"

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".heic"}

# Model IDs
OWLV2_MODEL_ID = "google/owlv2-large-patch14-ensemble"
SAM2_MODEL_ID = "facebook/sam2.1-hiera-small"

# Default Classes for Agricultural Weed Detection
DEFAULT_CLASSES = [
    {"id": 0, "name": "Weed", "color": "#3b82f6"},
    {"id": 1, "name": "Crop / Maize", "color": "#22c55e"},
    {"id": 2, "name": "Unknown", "color": "#f59e0b"},
]


class InferenceConfig(BaseModel):
    text_prompt: str = Field(default="weed, grass, wild vegetation")
    box_threshold: float = Field(default=0.18, ge=0.01, le=0.99)
    text_threshold: float = Field(default=0.15, ge=0.01, le=0.99)
    nms_iou: float = Field(default=0.45, ge=0.05, le=0.95)
    min_area_px: int = Field(default=40, ge=0, le=50000)
    auto_run_on_load: bool = Field(default=False)
    focus_box: Optional[List[float]] = Field(default=None)


def ensure_directories() -> None:
    INPUT_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_LABELS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ANNOTATIONS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
