"""Small DDPM (member C): ε-prediction UNet + linear schedule, ancestral sampling from x_T ~ N(0, I)."""

from __future__ import annotations

import copy
from typing import ClassVar

import torch
from torch import Tensor

from gen.common.base import BaseGenerativeModel, InterpolationMode
from gen.common.latent import interpolation_weights, slerp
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

        Lưu ý kỹ thuật:
            - EMA nằm trong state_dict của model, nên checkpoint tự có; `sample()` dùng `ema_unet`.
        """
        super().__init__()
        self.unet = UNet(3, base_channels, tuple(channel_mult), num_res_blocks, tuple(attn_resolutions), dropout)
        self.schedule = DiffusionSchedule(timesteps, schedule)
        self.ema_unet = copy.deepcopy(self.unet).requires_grad_(False)

    @property
    def latent_shape(self) -> tuple[int, ...]:
        """
        Chức năng:
            `(3, 64, 64)` — nhiễu ban đầu x_T có cùng shape với ảnh.

        Lưu ý kỹ thuật:
            - Không có thêm lưu ý.
        """
        return self.image_shape

    def loss(self, x0: Tensor) -> Tensor:
        """
        Chức năng:
            Loss "simple" của DDPM: `‖ε − ε_θ(x_t, t)‖²` với t ngẫu nhiên đều. `train_step` gọi hàm này.

        Lưu ý kỹ thuật:
            - Train dùng `self.unet` (có gradient); `ema_unet` chỉ để sinh ảnh.
        """
        t = torch.randint(0, self.schedule.timesteps, (x0.shape[0],), device=x0.device)
        noise = torch.randn_like(x0)
        x_t = self.schedule.q_sample(x0, t, noise)
        pred = self.unet(x_t, t)
        return torch.nn.functional.mse_loss(pred.float(), noise)

    def p_sample_step(self, x_t: Tensor, t: int, generator: torch.Generator | None = None) -> Tensor:
        """
        Chức năng:
            Một bước khử nhiễu ngược x_t → x_{t−1} (ancestral sampling, Thuật toán 2 trong bài DDPM).

        Lưu ý kỹ thuật:
            - Nhiễu z lấy từ `generator` (CPU) để cùng seed ⇒ cùng ảnh (contract).
        """
        s = self.schedule
        tt = torch.full((x_t.shape[0],), t, device=x_t.device, dtype=torch.long)
        eps = self.ema_unet(x_t, tt)
        mean = s.sqrt_recip_alphas[t] * (x_t - s.betas[t] / s.sqrt_one_minus_alphas_cumprod[t] * eps)
        if t == 0:
            return mean
        return mean + s.posterior_variance[t].sqrt() * self._noise(x_t.shape, generator)

    def sample_latent(self, n: int, generator: torch.Generator | None = None) -> Tensor:
        """
        Chức năng:
            x_T ~ N(0, I), shape `[n, 3, 64, 64]`.

        Lưu ý kỹ thuật:
            - Không có thêm lưu ý.
        """
        return self._noise((n, *self.latent_shape), generator)

    def sample(self, n: int, z: Tensor | None = None, generator: torch.Generator | None = None) -> Tensor:
        """
        Chức năng:
            Sinh `n` ảnh bằng T bước ancestral sampling, bắt đầu từ `z = x_T`. Trả `[n, 3, 64, 64]` trong [-1, 1].

        Lưu ý kỹ thuật:
            - T=1000 bước ⇒ chậm hơn VAE/DCGAN hàng trăm lần: đây là điểm so sánh tốc độ chính của đề.
            - Benchmark đo đúng hàm này (đủ T bước). DDIM chỉ là dòng bổ sung.
        """
        self.eval()  # dropout off: same z + same generator must give the same images (contract)
        x = self.sample_latent(n, generator) if z is None else z.to(self.device)
        with torch.inference_mode():
            for t in reversed(range(self.schedule.timesteps)):
                x = self.p_sample_step(x, t, generator)
        return x.float().clamp(-1, 1)

    def sample_ddim(self, n: int, steps: int = 50, eta: float = 0.0, z: Tensor | None = None,
                    generator: torch.Generator | None = None) -> Tensor:
        """
        Chức năng:
            Sampler DDIM (Song et al. 2021): ít bước hơn, `eta=0` thì tất định. Dùng cho nội suy mượt và cho dòng
            tốc độ bổ sung trong benchmark.

        Lưu ý kỹ thuật:
            - Không cần train lại: DDIM dùng chung UNet đã train cho DDPM.
        """
        T = self.schedule.timesteps
        if not 1 <= steps <= T:
            raise ValueError(f"DDIM steps must be in [1, {T}], got {steps}")
        self.eval()
        x = self.sample_latent(n, generator) if z is None else z.to(self.device)
        ts = torch.linspace(T - 1, 0, steps).round().long().tolist()  # strictly decreasing because steps <= T
        abar = self.schedule.alphas_cumprod
        with torch.inference_mode():
            for i, t in enumerate(ts):
                ab_t = abar[t]
                ab_prev = abar[ts[i + 1]] if i + 1 < len(ts) else abar.new_tensor(1.0)
                eps = self.ema_unet(x, torch.full((x.shape[0],), t, device=x.device, dtype=torch.long))
                x0_pred = ((x - (1 - ab_t).sqrt() * eps) / ab_t.sqrt()).clamp(-1, 1)
                sigma = eta * ((1 - ab_prev) / (1 - ab_t) * (1 - ab_t / ab_prev)).sqrt()
                x = ab_prev.sqrt() * x0_pred + (1 - ab_prev - sigma**2).clamp(min=0).sqrt() * eps
                if eta > 0:
                    x = x + sigma * self._noise(x.shape, generator)
        return x.float().clamp(-1, 1)

    def interpolate(self, z0: Tensor, z1: Tensor, steps: int = 10) -> Tensor:
        """
        Chức năng:
            Phần mở rộng: nội suy slerp giữa hai x_T, sinh ảnh bằng DDIM tất định để dải ảnh mượt.

        Lưu ý kỹ thuật:
            - Với sampler ancestral, nhiễu ở từng bước khác nhau giữa các frame nên dải ảnh bị nhảy; DDIM eta=0 tránh
              được.
            - Do đó frame đầu/cuối bằng `sample_ddim(z=z0/z1)`, không bằng `sample(z=z0)`. Test contract của DDPM so
              với DDIM.
        """
        ddim_steps = min(50, self.schedule.timesteps)
        zs = slerp(z0, z1, interpolation_weights(steps, device=z0.device))
        return self.sample_ddim(steps, steps=ddim_steps, eta=0.0, z=zs)

    def _noise(self, shape: tuple[int, ...] | torch.Size, generator: torch.Generator | None) -> Tensor:
        """N(0, I) noise on the model's device; drawn on the generator's own device so a CPU generator gives the
        same numbers on every machine (contract), and a CUDA generator avoids a CPU round-trip in long samplers."""
        if generator is None:
            return torch.randn(shape, device=self.device)
        return torch.randn(shape, generator=generator, device=generator.device).to(self.device)
