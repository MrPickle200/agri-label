"""Modular stub for future video frame extraction with configurable FPS sampling."""

from pathlib import Path
from typing import List


def extract_frames_from_video(
    video_path: Path,
    output_dir: Path,
    target_fps: float = 1.0,
) -> List[Path]:
    """
    Placeholder for future video frame extraction.
    Phase 1 supports images only (.jpg, .jpeg, .png, .webp, .heic).
    """
    raise NotImplementedError(
        "Video frame extraction is planned for a future phase. "
        "Currently only image files are supported."
    )
