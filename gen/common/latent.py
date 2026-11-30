"""Latent interpolation helpers (extension: linear for VAE, slerp for DCGAN and DDPM x_T)."""

from __future__ import annotations

import torch
from torch import Tensor


def interpolation_weights(steps: int, device: torch.device | str = "cpu") -> Tensor:
    """
    Chức năng:
        Tạo `steps` hệ số t đều nhau từ 0 tới 1 (gồm cả hai đầu mút) cho `lerp`/`slerp`.

    Hướng dẫn cài đặt:
        1. `steps < 2` thì raise `ValueError` (cần ít nhất hai đầu mút).
        2. `return torch.linspace(0.0, 1.0, steps, device=device)`.

    Lưu ý kỹ thuật:
        - Trả shape `[steps]`, float32.
    """
    return torch.zeros(steps)


def lerp(z0: Tensor, z1: Tensor, t: Tensor) -> Tensor:
    """
    Chức năng:
        Nội suy tuyến tính `(1 - t) * z0 + t * z1` cho mọi t. Dùng cho VAE (latent Gaussian gần như "phẳng").

    Hướng dẫn cài đặt:
        1. Kiểm tra `z0.shape == z1.shape`, ngược lại raise `ValueError`.
        2. Reshape `t` thành `[steps, 1, ..., 1]` (số chiều = `z0.dim() + 1`) để broadcast.
        3. Trả `(1 - t) * z0 + t * z1`, shape `[steps, *z0.shape]`.

    Lưu ý kỹ thuật:
        - Với nhiễu Gaussian nhiều chiều, điểm giữa của lerp có chuẩn nhỏ hơn hẳn (≈ 0.71 lần) so với mẫu thật,
          nên DCGAN/DDPM dùng `slerp`.
    """
    return torch.zeros((t.shape[0], *z0.shape))


def slerp(z0: Tensor, z1: Tensor, t: Tensor, eps: float = 1e-7) -> Tensor:
    """
    Chức năng:
        Nội suy cầu (spherical linear interpolation), giữ chuẩn của vector gần như không đổi trên đường đi.
        Dùng cho DCGAN (z) và DDPM (x_T).

    Hướng dẫn cài đặt:
        1. Kiểm tra shape như `lerp`; làm việc trên bản phẳng `a = z0.flatten()`, `b = z1.flatten()`.
        2. `omega = arccos(clamp(dot(a/|a|, b/|b|), -1 + eps, 1 - eps))`; `so = sin(omega)`.
        3. Nếu `so < eps` (hai vector gần cùng hướng) thì quay về `lerp`.
        4. `out = sin((1 - t) * omega) / so * a + sin(t * omega) / so * b` (broadcast theo t), rồi reshape về `[steps,
           *z0.shape]`.

    Lưu ý kỹ thuật:
        - Tính bằng float32 (hoặc float64) kể cả khi model chạy AMP; `arccos` gần ±1 rất nhạy sai số.
        - Hai đầu mút phải trùng chính xác `z0` và `z1` (test kiểm tra).
    """
    return torch.zeros((t.shape[0], *z0.shape))
