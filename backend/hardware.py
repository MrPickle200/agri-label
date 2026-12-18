import gc
from typing import Optional
import torch


class HardwareManager:
    """Tracks compute device, VRAM usage, and model status for 6GB VRAM optimization."""

    def __init__(self) -> None:
        self.has_cuda = torch.cuda.is_available()
        self.device_str = "cuda:0" if self.has_cuda else "cpu"
        self.device = torch.device(self.device_str)
        self.gpu_name = (
            torch.cuda.get_device_name(0) if self.has_cuda else "CPU Only"
        )
        self.total_vram_gb = (
            round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
            if self.has_cuda
            else 0.0
        )
        # Choose bfloat16 on Ampere/Ada (RTX 4050) if supported, else float16 on CUDA, float32 on CPU
        if self.has_cuda:
            self.dtype = (
                torch.bfloat16
                if torch.cuda.is_bf16_supported()
                else torch.float16
            )
        else:
            self.dtype = torch.float32

        self.status: str = "Ready (Idle)"
        self.last_owl_ms: Optional[int] = None
        self.last_sam_ms: Optional[int] = None

    @property
    def is_low_vram_gpu(self) -> bool:
        return self.has_cuda and self.total_vram_gb <= 6.5

    def get_vram_usage_gb(self) -> tuple[float, float]:
        if not self.has_cuda:
            return 0.0, 0.0
        allocated = torch.cuda.memory_allocated(0) / (1024**3)
        reserved = torch.cuda.memory_reserved(0) / (1024**3)
        used = max(allocated, reserved)
        return round(used, 2), self.total_vram_gb

    def is_vram_pressured(self, threshold_ratio: float = 0.80) -> bool:
        if not self.has_cuda or self.total_vram_gb <= 0:
            return False
        used, total = self.get_vram_usage_gb()
        return (used / total) >= threshold_ratio

    def empty_cache(self) -> None:
        gc.collect()
        if self.has_cuda:
            torch.cuda.empty_cache()

    def get_status_dict(self) -> dict:
        vram_used, vram_total = self.get_vram_usage_gb()
        device_label = (
            f"CUDA:0 ({self.gpu_name})" if self.has_cuda else "CPU"
        )
        return {
            "device": device_label,
            "has_cuda": self.has_cuda,
            "dtype": str(self.dtype).replace("torch.", ""),
            "status": self.status,
            "vram_used_gb": vram_used,
            "vram_total_gb": vram_total,
            "last_owl_ms": self.last_owl_ms,
            "last_sam_ms": self.last_sam_ms,
        }


hardware_manager = HardwareManager()
