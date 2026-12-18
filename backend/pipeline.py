import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

from backend.config import OWLV2_MODEL_ID, SAM2_MODEL_ID
from backend.hardware import hardware_manager
from backend.image_utils import (
    compute_laser_target,
    compute_nms,
    load_rgb_image,
    mask_to_polygon,
)


class WeedAutoLabelPipeline:
    """
    Singleton inference pipeline combining OWLv2 Large (open-vocabulary detection)
    and SAM 2 (instance segmentation + interactive point/box refinement),
    optimized for 6GB VRAM GPUs (RTX 4050).
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._owl_processor = None
        self._owl_model = None
        self._sam_processor = None
        self._sam_model = None

        # Cached SAM 2 image embedding for the currently active image
        self._cached_image_key: Optional[str] = None
        self._cached_image_size: Optional[Tuple[int, int]] = None  # (w, h)
        self._cached_image_embeddings = None
        self._cached_original_sizes = None
        self._cached_reshaped_sizes = None

    def _ensure_owl_loaded(self) -> None:
        if self._owl_model is not None:
            return
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        hardware_manager.status = "Loading OWLv2 Large..."
        self._owl_processor = Owlv2Processor.from_pretrained(OWLV2_MODEL_ID)
        self._owl_model = Owlv2ForObjectDetection.from_pretrained(
            OWLV2_MODEL_ID,
            torch_dtype=hardware_manager.dtype,
        )
        self._owl_model.to(hardware_manager.device)
        self._owl_model.eval()
        hardware_manager.status = "Ready (Idle)"

    def _ensure_sam_loaded(self) -> None:
        if self._sam_model is not None:
            return
        from transformers import Sam2Model, Sam2Processor

        hardware_manager.status = "Loading SAM 2..."
        self._sam_processor = Sam2Processor.from_pretrained(SAM2_MODEL_ID)
        self._sam_model = Sam2Model.from_pretrained(
            SAM2_MODEL_ID,
            torch_dtype=hardware_manager.dtype,
        )
        self._sam_model.to(hardware_manager.device)
        self._sam_model.eval()
        hardware_manager.status = "Ready (Idle)"

    def _offload_model(self, which: str) -> None:
        """Move a model to CPU when VRAM pressure is high on 6GB GPUs."""
        if not hardware_manager.has_cuda:
            return
        if which == "owl" and self._owl_model is not None:
            self._owl_model.to("cpu")
            hardware_manager.empty_cache()
        elif which == "sam" and self._sam_model is not None:
            self._sam_model.to("cpu")
            hardware_manager.empty_cache()

    def _move_to_device(self, which: str) -> None:
        if not hardware_manager.has_cuda:
            return
        if which == "owl" and self._owl_model is not None:
            self._owl_model.to(hardware_manager.device)
        elif which == "sam" and self._sam_model is not None:
            self._sam_model.to(hardware_manager.device)

    def _get_or_compute_sam_embeddings(
        self, image_key: str, image: Image.Image
    ) -> Any:
        """Compute SAM 2 image embeddings once per image and reuse across all prompts."""
        if (
            self._cached_image_key == image_key
            and self._cached_image_embeddings is not None
        ):
            return self._cached_image_embeddings

        self._ensure_sam_loaded()
        self._move_to_device("sam")

        inputs = self._sam_processor(images=image, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(
            device=hardware_manager.device, dtype=hardware_manager.dtype
        )

        with torch.inference_mode():
            embeddings = self._sam_model.get_image_embeddings(pixel_values)

        self._cached_image_key = image_key
        self._cached_image_size = image.size  # (width, height)
        self._cached_image_embeddings = embeddings
        self._cached_original_sizes = inputs.get("original_sizes")
        self._cached_reshaped_sizes = inputs.get("reshaped_input_sizes")
        return embeddings

    def _segment_with_sam_prompts(
        self,
        image_key: str,
        image: Image.Image,
        input_boxes: Optional[List[List[float]]] = None,
        input_points: Optional[List[List[List[float]]]] = None,
        input_labels: Optional[List[List[int]]] = None,
    ) -> Tuple[List[np.ndarray], List[float]]:
        """
        Run SAM 2 decoder using cached image embeddings.
        Returns (list of binary masks [H, W], list of IoU scores).
        """
        embeddings = self._get_or_compute_sam_embeddings(image_key, image)

        prompt_kwargs: Dict[str, Any] = {"images": image, "return_tensors": "pt"}
        if input_boxes is not None:
            # transformers Sam2Processor expects [batch, num_boxes, 4]
            prompt_kwargs["input_boxes"] = [input_boxes]
        if input_points is not None:
            prompt_kwargs["input_points"] = input_points
        if input_labels is not None:
            prompt_kwargs["input_labels"] = input_labels

        inputs = self._sam_processor(**prompt_kwargs)
        model_inputs: Dict[str, Any] = {
            "image_embeddings": embeddings,
            "multimask_output": False,
        }
        if "input_boxes" in inputs:
            model_inputs["input_boxes"] = inputs["input_boxes"].to(
                device=hardware_manager.device, dtype=hardware_manager.dtype
            )
        if "input_points" in inputs:
            model_inputs["input_points"] = inputs["input_points"].to(
                device=hardware_manager.device, dtype=hardware_manager.dtype
            )
        if "input_labels" in inputs:
            model_inputs["input_labels"] = inputs["input_labels"].to(
                device=hardware_manager.device
            )

        with torch.inference_mode():
            outputs = self._sam_model(**model_inputs)

        orig_sizes = inputs.get("original_sizes", self._cached_original_sizes)
        masks_tensor = self._sam_processor.post_process_masks(
            outputs.pred_masks.float().cpu(),
            orig_sizes,
        )[0]  # shape: [num_prompts, 1, H, W]

        scores_tensor = outputs.iou_scores.float().cpu().squeeze(0)  # [num_prompts, 1]
        masks: List[np.ndarray] = []
        scores: List[float] = []
        for idx in range(masks_tensor.shape[0]):
            m = masks_tensor[idx, 0].numpy().astype(np.uint8)
            masks.append(m)
            s = float(scores_tensor[idx, 0].item()) if scores_tensor.ndim == 2 else float(scores_tensor[idx].item())
            scores.append(s)
        return masks, scores

    def predict_image(
        self,
        image_path: Path,
        text_prompt: str = "weed, grass, wild vegetation",
        box_threshold: float = 0.18,
        text_threshold: float = 0.15,
        nms_iou: float = 0.45,
        min_area_px: int = 40,
        focus_box: Optional[List[float]] = None,
    ) -> Dict[str, Any]:
        """Run OWLv2 Large detection followed by SAM 2 segmentation on an image (or focus crop)."""
        with self._lock:
            try:
                full_image = load_rgb_image(image_path)
                full_w, full_h = full_image.size

                offset_x, offset_y = 0, 0
                image = full_image
                image_key = f"{image_path.name}:{image_path.stat().st_mtime}"

                if focus_box and len(focus_box) == 4:
                    fx1 = max(0, min(full_w - 1, int(round(focus_box[0]))))
                    fy1 = max(0, min(full_h - 1, int(round(focus_box[1]))))
                    fx2 = max(fx1 + 1, min(full_w, int(round(focus_box[2]))))
                    fy2 = max(fy1 + 1, min(full_h, int(round(focus_box[3]))))
                    offset_x, offset_y = fx1, fy1
                    image = full_image.crop((fx1, fy1, fx2, fy2))
                    image_key = f"{image_key}:focus_{fx1}_{fy1}_{fx2}_{fy2}"

                w, h = image.size

                prompts = [p.strip() for p in text_prompt.split(",") if p.strip()]
                if not prompts:
                    prompts = ["weed"]

                # --- Stage 1: OWLv2 Large ---
                self._ensure_owl_loaded()
                if hardware_manager.is_vram_pressured(0.80):
                    self._offload_model("sam")
                self._move_to_device("owl")

                hardware_manager.status = "Busy (OWLv2 Large)"
                t0 = time.perf_counter()

                owl_inputs = self._owl_processor(
                    text=[prompts], images=image, return_tensors="pt"
                )
                owl_inputs_gpu = {
                    k: v.to(
                        device=hardware_manager.device,
                        dtype=hardware_manager.dtype if v.is_floating_point() else v.dtype,
                    )
                    for k, v in owl_inputs.items()
                }

                with torch.inference_mode():
                    owl_outputs = self._owl_model(**owl_inputs_gpu)

                target_sizes = torch.tensor([(h, w)], device="cpu")
                results = self._owl_processor.post_process_grounded_object_detection(
                    outputs=owl_outputs,
                    target_sizes=target_sizes,
                    threshold=box_threshold,
                    text_labels=[prompts],
                )[0]

                owl_ms = int((time.perf_counter() - t0) * 1000)
                hardware_manager.last_owl_ms = owl_ms

                boxes_np = results["boxes"].float().cpu().numpy()
                scores_np = results["scores"].float().cpu().numpy()
                labels_list = results.get("text_labels", results.get("labels", []))

                # Filter by min_area_px and text_threshold (score)
                valid_indices: List[int] = []
                for idx, (box, score) in enumerate(zip(boxes_np, scores_np)):
                    bw = max(0.0, float(box[2] - box[0]))
                    bh = max(0.0, float(box[3] - box[1]))
                    if bw * bh >= min_area_px and float(score) >= max(box_threshold, text_threshold):
                        valid_indices.append(idx)

                if valid_indices:
                    filt_boxes = boxes_np[valid_indices]
                    filt_scores = scores_np[valid_indices]
                    filt_labels = [labels_list[i] for i in valid_indices]
                    keep = compute_nms(filt_boxes, filt_scores, nms_iou)
                    kept_boxes = [filt_boxes[i].tolist() for i in keep]
                    kept_scores = [float(filt_scores[i]) for i in keep]
                    kept_labels = [str(filt_labels[i]) for i in keep]
                else:
                    kept_boxes, kept_scores, kept_labels = [], [], []

                # Offload OWLv2 if 6GB VRAM pressure is high before loading SAM 2
                if hardware_manager.is_low_vram_gpu and hardware_manager.is_vram_pressured(0.75):
                    self._offload_model("owl")

                # --- Stage 2: SAM 2 (Compute image embedding once, reuse for all boxes) ---
                annotations: List[Dict[str, Any]] = []
                sam_ms = 0
                if kept_boxes:
                    hardware_manager.status = "Busy (SAM 2)"
                    t1 = time.perf_counter()

                    # Process in chunks of 16 boxes to keep 6GB VRAM comfortable
                    all_masks: List[np.ndarray] = []
                    chunk_size = 16
                    for start in range(0, len(kept_boxes), chunk_size):
                        chunk = kept_boxes[start : start + chunk_size]
                        chunk_masks, _ = self._segment_with_sam_prompts(
                            image_key=image_key,
                            image=image,
                            input_boxes=chunk,
                        )
                        all_masks.extend(chunk_masks)

                    sam_ms = int((time.perf_counter() - t1) * 1000)
                    hardware_manager.last_sam_ms = sam_ms

                    for idx, (box, score, label, mask) in enumerate(
                        zip(kept_boxes, kept_scores, kept_labels, all_masks)
                    ):
                        polygon = mask_to_polygon(mask)
                        laser = compute_laser_target(mask, box)
                        shifted_box = [
                            round(float(box[0]) + offset_x, 2),
                            round(float(box[1]) + offset_y, 2),
                            round(float(box[2]) + offset_x, 2),
                            round(float(box[3]) + offset_y, 2),
                        ]
                        shifted_poly = [
                            [round(float(px) + offset_x, 2), round(float(py) + offset_y, 2)]
                            for px, py in polygon
                        ]
                        shifted_laser = [
                            round(float(laser[0]) + offset_x, 2),
                            round(float(laser[1]) + offset_y, 2),
                        ]
                        annotations.append(
                            {
                                "id": f"auto_{int(time.time() * 1000)}_{idx}",
                                "class_id": 0,
                                "label": label.title() if isinstance(label, str) else "Weed",
                                "confidence": round(score, 4),
                                "bbox": shifted_box,
                                "polygon": shifted_poly,
                                "laser_target": shifted_laser,
                                "locked": False,
                            }
                        )
                else:
                    hardware_manager.last_sam_ms = 0

                if hardware_manager.is_vram_pressured(0.85):
                    hardware_manager.empty_cache()

                return {
                    "filename": image_path.name,
                    "width": full_w,
                    "height": full_h,
                    "owl_ms": owl_ms,
                    "sam_ms": sam_ms,
                    "annotations": annotations,
                }
            finally:
                hardware_manager.status = "Ready (Idle)"

    def predict_sam_prompt(
        self,
        image_path: Path,
        box: Optional[List[float]] = None,
        points: Optional[List[List[float]]] = None,
        labels: Optional[List[int]] = None,
    ) -> Dict[str, Any]:
        """Interactive SAM 2 prompt (box or +/- points) reusing cached image embedding."""
        with self._lock:
            try:
                image = load_rgb_image(image_path)
                image_key = f"{image_path.name}:{image_path.stat().st_mtime}"

                if hardware_manager.is_low_vram_gpu and hardware_manager.is_vram_pressured(0.75):
                    self._offload_model("owl")

                hardware_manager.status = "Busy (SAM 2 Prompt)"
                t0 = time.perf_counter()

                input_boxes = [box] if box is not None else None
                input_points = [[points]] if points is not None else None
                input_labels = [[labels]] if labels is not None else None

                masks, scores = self._segment_with_sam_prompts(
                    image_key=image_key,
                    image=image,
                    input_boxes=input_boxes,
                    input_points=input_points,
                    input_labels=input_labels,
                )

                sam_ms = int((time.perf_counter() - t0) * 1000)
                hardware_manager.last_sam_ms = sam_ms

                mask = masks[0]
                score = scores[0]
                polygon = mask_to_polygon(mask)
                if box is None:
                    ys, xs = np.where(mask > 0)
                    if len(xs) > 0 and len(ys) > 0:
                        box = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
                    else:
                        box = [0.0, 0.0, 0.0, 0.0]

                laser = compute_laser_target(mask, box)
                return {
                    "score": round(score, 4),
                    "bbox": [round(float(v), 2) for v in box],
                    "polygon": polygon,
                    "laser_target": [round(float(v), 2) for v in laser],
                    "sam_ms": sam_ms,
                }
            finally:
                hardware_manager.status = "Ready (Idle)"


pipeline = WeedAutoLabelPipeline()
