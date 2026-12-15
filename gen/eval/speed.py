"""Inference speed: ms/image at batch 1 and 64, plus peak VRAM (CLAUDE.md, "Benchmark rules").

Tổng quan (đọc trước khi vấn đáp):
    - Đo thời gian của ĐÚNG hàm mà người dùng gọi để sinh ảnh, `model.sample(n)`, gồm cả sinh nhiễu và toàn bộ vòng lặp
      sampler (DDPM: T = 1000 bước). Không đo riêng decoder/UNet một bước, vì đó không phải chi phí sinh một ảnh.
    - Hai batch size trả lời hai câu hỏi khác nhau: batch 1 = độ trễ (latency) khi sinh một ảnh tương tác; batch 64 =
      thông lượng (throughput) khi sinh hàng loạt. Model nhỏ (VAE/DCGAN) ở batch 1 bị chi phối bởi overhead gọi kernel
      nên ms/ảnh ở batch 64 nhỏ hơn rất nhiều; DDPM bị chi phối bởi số bước T nên chậm hơn VAE/DCGAN hàng trăm lần.

Điểm yếu đã biết:
    - GPU laptop thay đổi xung nhịp theo nhiệt và chế độ nguồn → cùng model đo hai lần có thể lệch 5–15 %. Vì vậy ghi
      thêm độ lệch chuẩn giữa các lượt (`ms_per_image_std`) và đo cả 3 model trong cùng một phiên, cắm sạc.
    - `peak_vram_mb` là bộ nhớ PyTorch cấp phát (gồm cả trọng số model), không phải toàn bộ bộ nhớ CUDA context
      (~300–500 MB thêm) mà `nvidia-smi` hiển thị.
    - Đo fp32 (luật chung). Triển khai thực tế sẽ dùng fp16/bf16, `torch.compile`, hoặc DDIM cho DDPM — đó là hướng
      cải tiến, không phải số chính của bảng.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from time import perf_counter

import torch

from gen.common.base import BaseGenerativeModel
from gen.common.seed import make_generator

_MB = 2**20


@dataclass(slots=True)
class SpeedResult:
    batch_size: int
    ms_per_image: float
    images_per_second: float
    peak_vram_mb: float  # 0.0 on CPU
    runs: int
    ms_per_image_std: float = 0.0  # spread across the timed runs (thermals / clock boost)


def measure_speed(model: BaseGenerativeModel, batch_size: int, warmup: int = 3, runs: int = 10,
                  seed: int = 2026) -> SpeedResult:
    """
    Chức năng:
        Đo thời gian sinh ảnh của `model.sample()` ở một batch size, theo đúng quy tắc chung.

    Lưu ý kỹ thuật:
        - Thiếu `synchronize()` thì chỉ đo thời gian đẩy kernel vào hàng đợi, không phải thời gian chạy thật.
        - fp32, không autocast (benchmark công bằng). Cắm sạc và để cùng chế độ nguồn cho cả 3 model.
        - DDPM batch 64 × 1000 bước × 13 lần (3 warm-up + 10 đo) rất lâu; có thể giảm `runs` CHO CẢ 3 model qua
          configs/benchmark.toml, không giảm riêng cho DDPM.
        - Warm-up là bắt buộc: lượt đầu gồm chi phí cuDNN autotune (`cudnn.benchmark = True`), cấp phát bộ nhớ lần
          đầu của caching allocator và nạp kernel; tính vào sẽ làm model nhanh trông chậm một cách giả tạo.
        - Đo từng lượt riêng (không chỉ tổng) để có độ lệch chuẩn; `perf_counter` là đồng hồ đơn điệu, độ phân giải
          cao, không bị ảnh hưởng khi đồng hồ hệ thống thay đổi.
        - `reset_peak_memory_stats()` SAU warm-up: đỉnh VRAM chỉ phản ánh các lượt đo ở đúng batch size này, không
          lẫn lượt đo batch khác chạy trước đó.
    """
    if batch_size <= 0 or runs <= 0 or warmup < 0:
        raise ValueError(f"batch_size and runs must be positive and warmup >= 0, got {batch_size}, {runs}, {warmup}")
    if any(p.dtype != torch.float32 for p in model.parameters()):
        raise TypeError("speed is measured in fp32 (CLAUDE.md); model has non-float32 parameters")

    model.eval()
    g = make_generator(seed)
    cuda = model.device.type == "cuda"

    for _ in range(warmup):
        model.sample(batch_size, generator=g)
    if cuda:
        torch.cuda.synchronize(model.device)
        torch.cuda.reset_peak_memory_stats(model.device)

    times_ms: list[float] = []
    for _ in range(runs):
        if cuda:
            torch.cuda.synchronize(model.device)
        t0 = perf_counter()
        model.sample(batch_size, generator=g)
        if cuda:
            torch.cuda.synchronize(model.device)
        times_ms.append((perf_counter() - t0) * 1000.0)

    per_image = [t / batch_size for t in times_ms]
    ms_per_image = sum(times_ms) / (runs * batch_size)
    peak = torch.cuda.max_memory_allocated(model.device) / _MB if cuda else 0.0
    return SpeedResult(
        batch_size=batch_size,
        ms_per_image=ms_per_image,
        images_per_second=1000.0 / ms_per_image if ms_per_image > 0 else float("inf"),
        peak_vram_mb=peak,
        runs=runs,
        ms_per_image_std=statistics.stdev(per_image) if runs > 1 else 0.0,
    )


def cuda_device_name(device: str | torch.device | None = None) -> str:
    """
    Chức năng:
        Tên GPU để ghi vào bảng kết quả (tốc độ chỉ so được trên cùng phần cứng).

    Lưu ý kỹ thuật:
        - Nhận `device` để máy có GPU nhưng chạy benchmark trên CPU vẫn ghi đúng "cpu", không ghi nhầm tên GPU.
    """
    dev = torch.device(device) if device is not None else None
    if not torch.cuda.is_available() or (dev is not None and dev.type != "cuda"):
        return "cpu"
    index = dev.index if dev is not None and dev.index is not None else 0
    return torch.cuda.get_device_name(index)
