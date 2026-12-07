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

    Lưu ý kỹ thuật:
        - Tính bằng float64 rồi mới đổi float32 khi đăng ký buffer: tích lũy alpha_bar ở float32 bị sai số ở t lớn.
    """
    linear = torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float64)
    cosine = torch.linspace(0, timesteps, timesteps + 1, dtype=torch.float64)
    if kind == "linear":
        return linear
    elif kind == "cosine":
        s = 0.008
        alphas_cumprod = torch.cos(((cosine / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0, 0.999)
    else:
        raise ValueError(f"Unknown schedule kind: {kind}")
    


def extract(values: Tensor, t: Tensor, shape: torch.Size) -> Tensor:
    """
    Chức năng:
        Lấy `values[t]` cho từng phần tử của batch, rồi reshape `[B, 1, 1, 1]` để nhân với ảnh.

    Lưu ý kỹ thuật:
        - `t` là `LongTensor[B]` cùng device với `values`.
    """
    out = values.gather(0, t)
    return out.view(t.shape[0], *([1] * (len(shape) - 1)))



class DiffusionSchedule(nn.Module):
    """Precomputed schedule buffers (move with .to(device), saved in state_dict)."""

    timesteps: int

    def __init__(self, timesteps: int = 1000, kind: ScheduleKind = "linear") -> None:
        """
        Chức năng:
            Tính trước và đăng ký buffer: betas, alphas_cumprod, alphas_cumprod_prev, sqrt_alphas_cumprod,
            sqrt_one_minus_alphas_cumprod, sqrt_recip_alphas, posterior_variance.

        Lưu ý kỹ thuật:
            - Dùng buffer (không phải Parameter): không train, nhưng tự đi theo `.to(device)` và vào state_dict.
        """
        super().__init__()
        self.timesteps = timesteps
        betas = make_beta_schedule(kind, timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        prev = torch.nn.functional.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
        posterior_variance = betas * (1.0 - prev) / (1.0 - alphas_cumprod)
        self.register_buffer("betas", betas.float())
        self.register_buffer("alphas_cumprod", alphas_cumprod.float())
        self.register_buffer("alphas_cumprod_prev", prev.float())
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod).float())
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod).float())
        self.register_buffer("sqrt_recip_alphas", torch.sqrt(1.0 / alphas).float())
        self.register_buffer("posterior_variance", posterior_variance.float())

    def q_sample(self, x0: Tensor, t: Tensor, noise: Tensor) -> Tensor:
        """
        Chức năng:
            Forward process: `x_t = sqrt(ᾱ_t) · x0 + sqrt(1 − ᾱ_t) · ε`.

        Lưu ý kỹ thuật:
            - `t` chạy từ 0 tới T−1 (không phải 1..T như trong bài báo).
        """
        return extract(self.sqrt_alphas_cumprod, t, x0.shape) * x0 + \
                extract(self.sqrt_one_minus_alphas_cumprod, t, x0.shape) * noise
