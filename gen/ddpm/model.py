"""Small DDPM (member C): ε-prediction UNet + linear schedule, ancestral sampling from x_T ~ N(0, I)."""

from __future__ import annotations

from typing import ClassVar

import torch
from torch import Tensor

from gen.common.base import BaseGenerativeModel, InterpolationMode
from gen.ddpm.schedule import DiffusionSchedule, ScheduleKind
from gen.ddpm.unet import UNet


class DDPM(BaseGenerativeModel):
    """Denoising diffusion model. `latent_shape` is the image shape because x_T lives in pixel space."""

    name: ClassVar[str] = "ddpm"
    interpolation_mode: ClassVar[InterpolationMode] = "slerp"
    unet: UNet  # ε_θ, trained
    ema_unet: UNet  # EMA copy, used by sample() / sample_ddim()
    schedule: DiffusionSchedule

    def __init__(self, timesteps: int = 1000, schedule: ScheduleKind = "linear", base_channels: int = 64,
                 channel_mult: tuple[int, ...] = (1, 2, 2, 2), num_res_blocks: int = 2,
                 attn_resolutions: tuple[int, ...] = (16,), dropout: float = 0.1) -> None:
        """
        Chức năng:
            Gắn UNet (ε_θ), lịch nhiễu, và bản sao EMA của UNet dùng khi sinh ảnh.

        Hướng dẫn cài đặt:
            1. `super().__init__()`; `self.unet = UNet(3, base_channels, tuple(channel_mult), num_res_blocks,
               tuple(attn_resolutions), dropout)`.
            2. `self.schedule = DiffusionSchedule(timesteps, schedule)`.
            3. `self.ema_unet = copy.deepcopy(self.unet).requires_grad_(False)` (`import copy`).

        Lưu ý kỹ thuật:
            - EMA nằm trong state_dict của model, nên checkpoint tự có; `sample()` dùng `ema_unet`.
        """
        super().__init__()
        return None

    @property
    def latent_shape(self) -> tuple[int, ...]:
        """
        Chức năng:
            `(3, 64, 64)` — nhiễu ban đầu x_T có cùng shape với ảnh.

        Hướng dẫn cài đặt:
            1. `return self.image_shape`.

        Lưu ý kỹ thuật:
            - Không có thêm lưu ý.
        """
        return (1,)

    def loss(self, x0: Tensor) -> Tensor:
        """
        Chức năng:
            Loss "simple" của DDPM: `‖ε − ε_θ(x_t, t)‖²` với t ngẫu nhiên đều. `train_step` gọi hàm này.

        Hướng dẫn cài đặt:
            1. `t = torch.randint(0, T, (B,), device=x0.device)`; `noise = torch.randn_like(x0)`.
            2. `x_t = self.schedule.q_sample(x0, t, noise)`; `pred = self.unet(x_t, t)`.
            3. Trả `F.mse_loss(pred.float(), noise)`.

        Lưu ý kỹ thuật:
            - Train dùng `self.unet` (có gradient); `ema_unet` chỉ để sinh ảnh.
        """
        return torch.zeros(())

    def p_sample_step(self, x_t: Tensor, t: int, generator: torch.Generator | None = None) -> Tensor:
        """
        Chức năng:
            Một bước khử nhiễu ngược x_t → x_{t−1} (ancestral sampling, Thuật toán 2 trong bài DDPM).

        Hướng dẫn cài đặt:
            1. `tt = full((B,), t)`; `eps = self.ema_unet(x_t, tt)`.
            2. `mean = sqrt_recip_alphas[t] * (x_t − β_t / sqrt(1 − ᾱ_t) * eps)`.
            3. `t == 0` thì trả `mean`; ngược lại `mean + sqrt(posterior_variance[t]) * z` với
               `z = torch.randn(x_t.shape, generator=generator).to(device)`.

        Lưu ý kỹ thuật:
            - Nhiễu z lấy từ `generator` (CPU) để cùng seed ⇒ cùng ảnh (contract).
        """
        return x_t

    def sample_latent(self, n: int, generator: torch.Generator | None = None) -> Tensor:
        """
        Chức năng:
            x_T ~ N(0, I), shape `[n, 3, 64, 64]`.

        Hướng dẫn cài đặt:
            1. `torch.randn((n, *self.latent_shape), generator=generator).to(self.device)`.

        Lưu ý kỹ thuật:
            - Không có thêm lưu ý.
        """
        return torch.zeros(n, 3, 64, 64)

    def sample(self, n: int, z: Tensor | None = None, generator: torch.Generator | None = None) -> Tensor:
        """
        Chức năng:
            Sinh `n` ảnh bằng T bước ancestral sampling, bắt đầu từ `z = x_T`. Trả `[n, 3, 64, 64]` trong [-1, 1].

        Hướng dẫn cài đặt:
            1. `x = self.sample_latent(n, generator) if z is None else z.to(self.device)`.
            2. `self.eval()`; trong `torch.inference_mode()`: `for t in reversed(range(T)): x = self.p_sample_step(x,
               t, generator)`.
            3. Trả `x.float().clamp(-1, 1)`.

        Lưu ý kỹ thuật:
            - T=1000 bước ⇒ chậm hơn VAE/DCGAN hàng trăm lần: đây là điểm so sánh tốc độ chính của đề.
            - Benchmark đo đúng hàm này (đủ T bước). DDIM chỉ là dòng bổ sung.
        """
        return torch.zeros(n, 3, 64, 64)

    def sample_ddim(self, n: int, steps: int = 50, eta: float = 0.0, z: Tensor | None = None,
                    generator: torch.Generator | None = None) -> Tensor:
        """
        Chức năng:
            Sampler DDIM (Song et al. 2021): ít bước hơn, `eta=0` thì tất định. Dùng cho nội suy mượt và cho dòng
            tốc độ bổ sung trong benchmark.

        Hướng dẫn cài đặt:
            1. Chọn dãy t giảm dần cách đều `steps` phần tử trong [0, T).
            2. Mỗi bước: `eps = ema_unet(x, t)`; `x0_pred = (x − sqrt(1−ᾱ_t)·eps) / sqrt(ᾱ_t)` (kẹp [-1, 1]);
               `σ = eta · sqrt((1−ᾱ_prev)/(1−ᾱ_t) · (1 − ᾱ_t/ᾱ_prev))`;
               `x = sqrt(ᾱ_prev)·x0_pred + sqrt(1−ᾱ_prev−σ²)·eps + σ·noise`.
            3. Trả `x.clamp(-1, 1)`.

        Lưu ý kỹ thuật:
            - Không cần train lại: DDIM dùng chung UNet đã train cho DDPM.
        """
        return torch.zeros(n, 3, 64, 64)

    def interpolate(self, z0: Tensor, z1: Tensor, steps: int = 10) -> Tensor:
        """
        Chức năng:
            Phần mở rộng: nội suy slerp giữa hai x_T, sinh ảnh bằng DDIM tất định để dải ảnh mượt.

        Hướng dẫn cài đặt:
            1. `zs = slerp(z0, z1, interpolation_weights(steps, z0.device))`.
            2. `return self.sample_ddim(steps, steps=min(50, T), eta=0.0, z=zs)` (số bước DDIM không được vượt T).

        Lưu ý kỹ thuật:
            - Với sampler ancestral, nhiễu ở từng bước khác nhau giữa các frame nên dải ảnh bị nhảy; DDIM eta=0 tránh
              được.
            - Do đó frame đầu/cuối bằng `sample_ddim(z=z0/z1)`, không bằng `sample(z=z0)`. Test contract của DDPM so
              với DDIM.
        """
        return torch.zeros(steps, 3, 64, 64)
