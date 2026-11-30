"""Image grids, interpolation strips and training curves."""

from __future__ import annotations

import csv
from pathlib import Path

import torch
import torchvision
from torch import Tensor


def to_uint8(images: Tensor) -> Tensor:
    """
    Chức năng:
        Đổi ảnh `[-1, 1]` float sang `uint8` `[0, 255]` (cùng quy tắc với bộ trích đặc trưng FID).

    Lưu ý kỹ thuật:
        - `gen.eval.fid` dùng CHÍNH hàm này, để ảnh lưu ra và ảnh đưa vào FID giống nhau tuyệt đối.
    """
    
    return ((images.clamp(-1, 1) +1) *127.5).round().to(torch.uint8)


def save_image_grid(images: Tensor, path: Path, nrow: int = 8) -> Path:
    """
    Chức năng:
        Lưu lưới ảnh mẫu `[N, 3, 64, 64]` (trong [-1, 1]) ra PNG, dùng khi train (`sample_every`) và trong báo cáo.

    Lưu ý kỹ thuật:
        - Chuyển ảnh về CPU trước khi lưu; không giữ tensor GPU lâu hơn cần thiết.
    """
    path.parent.mkdir(parents= True, exist_ok= True)
    torchvision.utils.save_image((images + 1) /2, path, nrow = nrow, padding = 2)
    return path


def save_interpolation_strips(frames: Tensor, path: Path) -> Path:
    """
    Chức năng:
        Phần mở rộng: lưu nhiều dải nội suy, `frames` shape `[pairs, steps, 3, 64, 64]` → mỗi cặp một hàng.

    Lưu ý kỹ thuật:
        - Đặt tên file theo model (vd `outputs/interpolation/vae.png`) để ghép 3 model cạnh nhau trong báo cáo.
    """
    pairs, steps = frames.shape[:2]
    flat = frames.reshape(pairs * steps, 3, 64, 64)
    path = save_image_grid(flat, path, nrow= steps)
    return path


def plot_metrics(csv_path: Path, out_path: Path, keys: list[str]) -> Path:
    """
    Chức năng:
        Vẽ đường cong huấn luyện (loss theo step) từ CSV của `MetricLogger`.

    Lưu ý kỹ thuật:
        - Dùng backend "Agg" để chạy được không cần màn hình (và không mở cửa sổ khi train).
    """
    steps: list[float] = []
    series: dict[str, list[float]] = {key: [] for key in keys}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if not row or "step" not in row or row["step"] == "":
                continue
            steps.append(float(row["step"]))
            for key in keys:
                val = row.get(key, "")
                series[key].append(float(val) if val != "" else float("nan"))

    import matplotlib
    matplotlib.use("Agg")  # headless: never opens a window during training
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    for key in keys:
        ax.plot(steps, series[key], label=key)

    ax.set_xlabel("step")
    ax.set_ylabel("value")
    if keys:
        ax.legend()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    return out_path

