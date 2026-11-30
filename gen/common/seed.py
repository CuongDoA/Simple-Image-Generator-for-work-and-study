"""Reproducibility: one place that seeds Python, NumPy and PyTorch."""

from __future__ import annotations

import random

import numpy as np
import torch


def seed_everything(seed: int, deterministic: bool = False) -> torch.Generator:
    """
    Chức năng:
        Cố định seed cho `random`, `numpy`, `torch` (CPU + CUDA). Gọi đầu tiên trong `gen.train` và
        `gen.eval.benchmark`.

    Lưu ý kỹ thuật:
        - `deterministic=True` chậm hơn; chỉ bật khi debug. Huấn luyện bình thường để `cudnn.benchmark = True`.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
    return make_generator(seed)


def make_generator(seed: int, device: str | torch.device = "cpu") -> torch.Generator:
    """
    Chức năng:
        Tạo `torch.Generator` riêng (không đụng tới RNG toàn cục) để sinh nhiễu tái lập được trong đánh giá.

    Lưu ý kỹ thuật:
        - Đánh giá dùng generator trên CPU để kết quả giống nhau trên mọi máy/GPU.
    """
    return torch.Generator(device=device).manual_seed(seed)


def worker_init_fn(worker_id: int) -> None:
    """
    Chức năng:
        Seed cho từng worker của DataLoader, để augmentation/subset tái lập được khi `num_workers > 0`.

    Lưu ý kỹ thuật:
        - Truyền vào `DataLoader(worker_init_fn=worker_init_fn, generator=...)` trong `gen.data.celeba.make_dataloader`.
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

