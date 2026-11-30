"""Inference speed: ms/image at batch 1 and 64, plus peak VRAM (CLAUDE.md, "Benchmark rules")."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from gen.common.base import BaseGenerativeModel


@dataclass(slots=True)
class SpeedResult:
    batch_size: int
    ms_per_image: float
    images_per_second: float
    peak_vram_mb: float  # 0.0 on CPU
    runs: int


def measure_speed(model: BaseGenerativeModel, batch_size: int, warmup: int = 3, runs: int = 10,
                  seed: int = 2026) -> SpeedResult:
    """
    Chức năng:
        Đo thời gian sinh ảnh của `model.sample()` ở một batch size, theo đúng quy tắc chung.

    Hướng dẫn cài đặt:
        1. `model.eval()`; `g = make_generator(seed)`; `cuda = model.device.type == "cuda"`.
        2. Warm-up `warmup` lần `model.sample(batch_size, generator=g)` (cuDNN autotune, cấp phát bộ nhớ lần đầu).
        3. Nếu cuda: `torch.cuda.synchronize()`; `torch.cuda.reset_peak_memory_stats()`.
        4. Lặp `runs` lần: `synchronize` → `t0 = perf_counter()` → `sample` → `synchronize` → cộng dồn thời gian.
        5. `ms_per_image = total_ms / (runs * batch_size)`; `peak = max_memory_allocated() / 2**20` (0 nếu CPU).

    Lưu ý kỹ thuật:
        - Thiếu `synchronize()` thì chỉ đo thời gian đẩy kernel vào hàng đợi, không phải thời gian chạy thật.
        - fp32, không autocast (benchmark công bằng). Cắm sạc và để cùng chế độ nguồn cho cả 3 model.
        - DDPM batch 64 × 1000 bước × 13 lần (3 warm-up + 10 đo) rất lâu; có thể giảm `runs` CHO CẢ 3 model qua
          configs/benchmark.toml, không giảm riêng cho DDPM.
    """
    return SpeedResult(batch_size=batch_size, ms_per_image=0.0, images_per_second=0.0, peak_vram_mb=0.0, runs=runs)


def cuda_device_name() -> str:
    """
    Chức năng:
        Tên GPU để ghi vào bảng kết quả (tốc độ chỉ so được trên cùng phần cứng).

    Hướng dẫn cài đặt:
        1. `torch.cuda.get_device_name(0)` nếu có CUDA, ngược lại `"cpu"`.

    Lưu ý kỹ thuật:
        - Không có thêm lưu ý.
    """
    return "cpu" if not torch.cuda.is_available() else ""
