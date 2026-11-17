"""VRAM policy for an 8 GB RTX 4060 Laptop. The only place that decides offload/slicing/tiling."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, cast

from imagegen.config import MemorySettings
from imagegen.domain import ModelFamily

if TYPE_CHECKING:
    import torch
    from diffusers import DiffusionPipeline


def torch_dtype(name: str) -> torch.dtype:
    """
    Chức năng:
        Đổi chuỗi dtype trong config ("float16") thành `torch.dtype`. PipelineManager dùng
        kết quả này khi gọi `from_single_file(..., torch_dtype=...)`.

    Hướng dẫn cài đặt:
        1. Import torch bên trong hàm (lazy), để import module này không kéo torch theo.
        2. Map {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}.
        3. Tên không hợp lệ thì raise `ValueError`.

    Lưu ý kỹ thuật:
        - Mặc định của dự án là float16 (CLAUDE.md). bfloat16 trên RTX 40 cũng chạy, nhưng tốn VRAM như fp16.
    """
    return cast("torch.dtype", None)  # placeholder until torch is wired in


def apply_memory_policy(pipe: DiffusionPipeline, family: ModelFamily,
                        memory: MemorySettings, device: str) -> None:
    """
    Chức năng:
        Áp chính sách VRAM ngay sau khi nạp một pipeline, trước lần inference đầu tiên.
        Được `PipelineManager._load` gọi đúng một lần cho mỗi pipeline.

    Hướng dẫn cài đặt:
        1. Nếu `memory.vae_slicing`: `pipe.enable_vae_slicing()`.
        2. Chọn chế độ offload:
           - `memory.sequential_offload` -> `pipe.enable_sequential_cpu_offload()` (chỉ là fallback, rất chậm).
           - SDXL và `memory.sdxl_cpu_offload` -> `pipe.enable_model_cpu_offload()`.
           - SD15 và `memory.sd15_cpu_offload` -> `pipe.enable_model_cpu_offload()`.
           - Còn lại -> `pipe.to(device)`.
        3. Bỏ qua xformers. Mặc định dùng PyTorch SDPA (CLAUDE.md).
        4. Log chế độ đã chọn kèm `vram_report()`.

    Lưu ý kỹ thuật:
        - KHÔNG gọi `.to("cuda")` sau khi đã bật cpu offload: accelerate hooks sẽ hỏng hoặc tốn gấp đôi VRAM.
        - Pipeline img2img tạo bằng `from_pipe` dùng chung module với pipeline txt2img,
          nên không cần (và không được) áp lại offload.
    """
    return None


def configure_vae_tiling(pipe: DiffusionPipeline, width: int, height: int,
                         threshold_px: int) -> None:
    """
    Chức năng:
        Bật/tắt VAE tiling theo kích thước của từng job, ngay trước khi gọi pipeline.
        Ảnh lớn (> 1024px) decode theo tile để không OOM ở bước VAE decode.

    Hướng dẫn cài đặt:
        1. Nếu `max(width, height) > threshold_px`: `pipe.enable_vae_tiling()`.
        2. Ngược lại: `pipe.disable_vae_tiling()`. Tiling làm chậm và có thể để lại vệt nối ở ảnh nhỏ.

    Lưu ý kỹ thuật:
        - Gọi mỗi job, vì kích thước thay đổi theo từng job.
    """
    return None


def needs_vae_upcast(family: ModelFamily, vae_path: Path | None) -> bool:
    """
    Chức năng:
        Quyết định có phải chạy VAE ở fp32 hay không. VAE gốc của SDXL bị tràn số ở fp16,
        sinh ảnh đen/NaN.

    Hướng dẫn cài đặt:
        1. SD15 -> False.
        2. SDXL có `vae_path` (fp16-fix) -> False.
        3. SDXL không có VAE fix -> True. Khi đó PipelineManager đặt `pipe.vae.config.force_upcast = True`
           (hoặc `pipe.upcast_vae()`).

    Lưu ý kỹ thuật:
        - Upcast tốn thêm khoảng 160 MB VRAM lúc decode. Nên khuyến nghị người dùng đặt fp16-fix vào models/vae/.
    """
    return False


def free_vram() -> None:
    """
    Chức năng:
        Giải phóng VRAM sau khi gỡ pipeline hoặc sau OOM. Worker và PipelineManager gọi hàm này.

    Hướng dẫn cài đặt:
        1. `gc.collect()`.
        2. Nếu `torch.cuda.is_available()`: `torch.cuda.empty_cache()` rồi `torch.cuda.ipc_collect()`.

    Lưu ý kỹ thuật:
        - Hàm này chỉ có tác dụng khi phía gọi đã bỏ hết tham chiếu tới pipeline và tensor.
          Nếu còn tham chiếu (vd trong traceback của exception) thì bộ nhớ không được trả lại.
    """
    return None


def vram_report() -> dict[str, int]:
    """
    Chức năng:
        Chụp nhanh tình trạng VRAM (MB) để log và hiển thị trong endpoint healthcheck.

    Hướng dẫn cài đặt:
        1. Không có CUDA thì trả {}.
        2. `free, total = torch.cuda.mem_get_info()`; `allocated = torch.cuda.memory_allocated()`;
           `reserved = torch.cuda.memory_reserved()`.
        3. Đổi sang MB (`// 2**20`), trả về {"free_mb", "total_mb", "allocated_mb", "reserved_mb"}.

    Lưu ý kỹ thuật:
        - Không gọi hàm này trong vòng lặp từng step (có chi phí đồng bộ GPU).
    """
    return {}
