"""Forward-process noise schedule for DDPM (Ho et al. 2020)."""

from __future__ import annotations

from typing import Literal

import torch
from torch import Tensor, nn

ScheduleKind = Literal["linear", "cosine"]


def make_beta_schedule(kind: ScheduleKind, timesteps: int, beta_start: float = 1e-4,
                       beta_end: float = 0.02) -> Tensor:
    """
    Chức năng:
        Tạo dãy β_t, shape `[T]`, float64.

    Hướng dẫn cài đặt:
        1. "linear": `torch.linspace(beta_start, beta_end, T, dtype=torch.float64)` (cấu hình gốc của DDPM, T=1000).
        2. "cosine": theo Nichol & Dhariwal 2021 với s=0.008; kẹp β trong [0, 0.999].
        3. Kind khác thì raise `ValueError`.

    Lưu ý kỹ thuật:
        - Tính bằng float64 rồi mới đổi float32 khi đăng ký buffer: tích lũy alpha_bar ở float32 bị sai số ở t lớn.
    """
    return torch.zeros(timesteps, dtype=torch.float64)


def extract(values: Tensor, t: Tensor, shape: torch.Size) -> Tensor:
    """
    Chức năng:
        Lấy `values[t]` cho từng phần tử của batch, rồi reshape `[B, 1, 1, 1]` để nhân với ảnh.

    Hướng dẫn cài đặt:
        1. `out = values.gather(0, t)`; trả `out.view(t.shape[0], *([1] * (len(shape) - 1)))`.

    Lưu ý kỹ thuật:
        - `t` là `LongTensor[B]` cùng device với `values`.
    """
    return torch.zeros(t.shape[0], *([1] * (len(shape) - 1)))


class DiffusionSchedule(nn.Module):
    """Precomputed schedule buffers (move with .to(device), saved in state_dict)."""

    timesteps: int

    def __init__(self, timesteps: int = 1000, kind: ScheduleKind = "linear") -> None:
        """
        Chức năng:
            Tính trước và đăng ký buffer: betas, alphas_cumprod, alphas_cumprod_prev, sqrt_alphas_cumprod,
            sqrt_one_minus_alphas_cumprod, sqrt_recip_alphas, posterior_variance.

        Hướng dẫn cài đặt:
            1. `super().__init__()`; `betas = make_beta_schedule(kind, timesteps)`.
            2. `alphas = 1 - betas`; `alphas_cumprod = cumprod(alphas)`; `prev = F.pad(alphas_cumprod[:-1], (1, 0),
               value=1.0)`.
            3. `posterior_variance = betas * (1 - prev) / (1 - alphas_cumprod)`.
            4. `self.register_buffer(name, tensor.float())` cho từng giá trị.

        Lưu ý kỹ thuật:
            - Dùng buffer (không phải Parameter): không train, nhưng tự đi theo `.to(device)` và vào state_dict.
        """
        super().__init__()
        return None

    def q_sample(self, x0: Tensor, t: Tensor, noise: Tensor) -> Tensor:
        """
        Chức năng:
            Forward process: `x_t = sqrt(ᾱ_t) · x0 + sqrt(1 − ᾱ_t) · ε`.

        Hướng dẫn cài đặt:
            1. `return extract(self.sqrt_alphas_cumprod, t, x0.shape) * x0 +
               extract(self.sqrt_one_minus_alphas_cumprod, t, x0.shape) * noise`.

        Lưu ý kỹ thuật:
            - `t` chạy từ 0 tới T−1 (không phải 1..T như trong bài báo).
        """
        return x0
