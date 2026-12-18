"""
Batch CLI pipeline: reads images from input_images/, runs OWLv2 Large + SAM 2,
and writes YOLO .txt labels + cached JSON annotations to output_labels/.
"""

import argparse
from backend.config import INPUT_IMAGES_DIR, OUTPUT_LABELS_DIR, ensure_directories
from backend.hardware import hardware_manager
from backend.image_utils import (
    export_yolo_txt,
    list_input_images,
    save_cached_annotations,
    write_classes_txt,
)
from backend.pipeline import pipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Batch auto-label images in input_images/ using OWLv2 Large + SAM 2."
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="weed, grass, wild vegetation",
        help="Comma-separated text prompts for OWLv2.",
    )
    parser.add_argument("--box-threshold", type=float, default=0.18)
    parser.add_argument("--text-threshold", type=float, default=0.15)
    parser.add_argument("--nms-iou", type=float, default=0.45)
    parser.add_argument("--min-area", type=int, default=40)
    parser.add_argument(
        "--format",
        type=str,
        default="yolo_segment",
        choices=["yolo_segment", "yolo_bbox"],
    )
    args = parser.parse_args()

    ensure_directories()
    images = list_input_images()
    print(f"Device: {hardware_manager.device_str} ({hardware_manager.gpu_name})")
    print(f"Found {len(images)} image(s) in {INPUT_IMAGES_DIR}")

    if not images:
        print("No images found. Place .jpg/.png/.webp/.heic files in input_images/ and re-run.")
        return

    write_classes_txt()
    for idx, img_path in enumerate(images, start=1):
        print(f"[{idx}/{len(images)}] Processing {img_path.name}...")
        res = pipeline.predict_image(
            image_path=img_path,
            text_prompt=args.prompt,
            box_threshold=args.box_threshold,
            text_threshold=args.text_threshold,
            nms_iou=args.nms_iou,
            min_area_px=args.min_area,
        )
        save_cached_annotations(
            img_path.name,
            {
                "filename": res["filename"],
                "width": res["width"],
                "height": res["height"],
                "annotations": res["annotations"],
            },
        )
        out_txt = export_yolo_txt(
            img_path.name,
            res["annotations"],
            res["width"],
            res["height"],
            args.format,
        )
        print(
            f"  -> {len(res['annotations'])} detections "
            f"(OWLv2: {res['owl_ms']}ms, SAM2: {res['sam_ms']}ms) -> {out_txt.name}"
        )

    print(f"Done! Labels exported to {OUTPUT_LABELS_DIR}")


if __name__ == "__main__":
    main()
