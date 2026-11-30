"""Image grids, interpolation strips and training curves."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor


def to_uint8(images: Tensor) -> Tensor:
    """
    Chức năng:
        Đổi ảnh `[-1, 1]` float sang `uint8` `[0, 255]` (cùng quy tắc với bộ trích đặc trưng FID).

    Hướng dẫn cài đặt:
        1. `((images.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)`.

    Lưu ý kỹ thuật:
        - `gen.eval.fid` dùng CHÍNH hàm này, để ảnh lưu ra và ảnh đưa vào FID giống nhau tuyệt đối.
    """
    return torch.zeros_like(images, dtype=torch.uint8)


def save_image_grid(images: Tensor, path: Path, nrow: int = 8) -> Path:
    """
    Chức năng:
        Lưu lưới ảnh mẫu `[N, 3, 64, 64]` (trong [-1, 1]) ra PNG, dùng khi train (`sample_every`) và trong báo cáo.

    Hướng dẫn cài đặt:
        1. `path.parent.mkdir(parents=True, exist_ok=True)`.
        2. `torchvision.utils.save_image((images + 1) / 2, path, nrow=nrow, padding=2)`.
        3. Trả `path`.

    Lưu ý kỹ thuật:
        - Chuyển ảnh về CPU trước khi lưu; không giữ tensor GPU lâu hơn cần thiết.
    """
    return path


def save_interpolation_strips(frames: Tensor, path: Path) -> Path:
    """
    Chức năng:
        Phần mở rộng: lưu nhiều dải nội suy, `frames` shape `[pairs, steps, 3, 64, 64]` → mỗi cặp một hàng.

    Hướng dẫn cài đặt:
        1. `pairs, steps = frames.shape[:2]`; `flat = frames.reshape(pairs * steps, 3, 64, 64)`.
        2. `save_image_grid(flat, path, nrow=steps)`.

    Lưu ý kỹ thuật:
        - Đặt tên file theo model (vd `outputs/interpolation/vae.png`) để ghép 3 model cạnh nhau trong báo cáo.
    """
    return path


def plot_metrics(csv_path: Path, out_path: Path, keys: list[str]) -> Path:
    """
    Chức năng:
        Vẽ đường cong huấn luyện (loss theo step) từ CSV của `MetricLogger`.

    Hướng dẫn cài đặt:
        1. Đọc CSV (module `csv`); cột `step` làm trục x.
        2. `matplotlib.use("Agg")`; mỗi key một đường; `savefig(out_path, dpi=150)`; `plt.close(fig)`.

    Lưu ý kỹ thuật:
        - Dùng backend "Agg" để chạy được không cần màn hình (và không mở cửa sổ khi train).
    """
    return out_path
