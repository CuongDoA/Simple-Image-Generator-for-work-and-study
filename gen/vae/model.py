"""VAE for 64x64 RGB (member A). Encoder → (mu, logvar) → reparameterize → Decoder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import torch
from torch import Tensor, nn

from gen.common.base import BaseGenerativeModel, InterpolationMode


@dataclass(slots=True)
class VAEOutput:
    x_hat: Tensor  # [B, 3, 64, 64] in [-1, 1]
    mu: Tensor  # [B, latent_dim]
    logvar: Tensor  # [B, latent_dim]


class Encoder(nn.Module):
    """Conv encoder: [B, 3, 64, 64] → (mu, logvar), each [B, latent_dim]."""

    def __init__(self, latent_dim: int = 128, base_channels: int = 32) -> None:
        """
        Chức năng:
            Dựng encoder tích chập 4 tầng hạ mẫu 64→32→16→8→4, rồi 2 đầu Linear ra mu và logvar.

        Hướng dẫn cài đặt:
            1. `super().__init__()`.
            2. 4 khối `Conv2d(k=4, s=2, p=1) → BatchNorm2d → LeakyReLU(0.2)`, kênh: 3→c→2c→4c→8c (c = base_channels).
            3. `self.fc_mu = nn.Linear(8c * 4 * 4, latent_dim)`, `self.fc_logvar` tương tự.

        Lưu ý kỹ thuật:
            - base_channels=32, latent_dim=128 ≈ 3–4 triệu tham số, train batch 128 thoải mái trong 8 GB.
        """
        super().__init__()
        return None

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """
        Chức năng:
            `x [B, 3, 64, 64]` → `(mu, logvar)`.

        Hướng dẫn cài đặt:
            1. `h = self.features(x).flatten(1)`; trả `(self.fc_mu(h), self.fc_logvar(h))`.

        Lưu ý kỹ thuật:
            - Có thể kẹp `logvar` trong [-30, 20] để `exp()` không tràn số khi train AMP.
        """
        return torch.zeros(x.shape[0], 1), torch.zeros(x.shape[0], 1)


class Decoder(nn.Module):
    """Transposed-conv decoder: z [B, latent_dim] → image [B, 3, 64, 64] in [-1, 1]."""

    def __init__(self, latent_dim: int = 128, base_channels: int = 32) -> None:
        """
        Chức năng:
            Dựng decoder đối xứng với encoder: Linear → reshape [8c, 4, 4] → 4 khối ConvTranspose2d → Tanh.

        Hướng dẫn cài đặt:
            1. `super().__init__()`; `self.fc = nn.Linear(latent_dim, 8c * 4 * 4)`.
            2. 3 khối `ConvTranspose2d(k=4, s=2, p=1) → BatchNorm2d → ReLU`: 8c→4c→2c→c.
            3. Khối cuối `ConvTranspose2d(c, 3, 4, 2, 1) → Tanh()` để ra [-1, 1].

        Lưu ý kỹ thuật:
            - Tanh ở cuối là bắt buộc: dữ liệu và contract đều ở [-1, 1].
        """
        super().__init__()
        return None

    def forward(self, z: Tensor) -> Tensor:
        """
        Chức năng:
            `z [B, latent_dim]` → ảnh `[B, 3, 64, 64]`.

        Hướng dẫn cài đặt:
            1. `h = self.fc(z).view(-1, 8c, 4, 4)`; trả `self.net(h)`.

        Lưu ý kỹ thuật:
            - Không có thêm lưu ý.
        """
        return torch.zeros(z.shape[0], 3, 64, 64)


class VAE(BaseGenerativeModel):
    """Variational auto-encoder. Generation: z ~ N(0, I) → decoder."""

    name: ClassVar[str] = "vae"
    interpolation_mode: ClassVar[InterpolationMode] = "linear"

    def __init__(self, latent_dim: int = 128, base_channels: int = 32) -> None:
        """
        Chức năng:
            Gắn encoder + decoder; lưu `latent_dim`.

        Hướng dẫn cài đặt:
            1. `super().__init__()`; `self.latent_dim = latent_dim`.
            2. `self.encoder = Encoder(latent_dim, base_channels)`; `self.decoder = Decoder(latent_dim, base_channels)`.

        Lưu ý kỹ thuật:
            - Tên tham số phải khớp khóa trong `[model]` của `configs/vae.toml` (build() truyền `**cfg.model`).
        """
        super().__init__()
        return None

    @property
    def latent_shape(self) -> tuple[int, ...]:
        """
        Chức năng:
            Shape latent: `(latent_dim,)`.

        Hướng dẫn cài đặt:
            1. `return (self.latent_dim,)`.

        Lưu ý kỹ thuật:
            - Không có thêm lưu ý.
        """
        return (1,)

    def encode(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """
        Chức năng:
            Ảnh → `(mu, logvar)`. Dùng khi train và khi nội suy giữa hai ảnh THẬT (tùy chọn cho báo cáo).

        Hướng dẫn cài đặt:
            1. `return self.encoder(x)`.

        Lưu ý kỹ thuật:
            - Không có thêm lưu ý.
        """
        return torch.zeros(x.shape[0], 1), torch.zeros(x.shape[0], 1)

    @staticmethod
    def reparameterize(mu: Tensor, logvar: Tensor) -> Tensor:
        """
        Chức năng:
            Reparameterization trick: `z = mu + exp(0.5 * logvar) * eps`, eps ~ N(0, I), để gradient đi qua phép lấy
            mẫu.

        Hướng dẫn cài đặt:
            1. `std = torch.exp(0.5 * logvar)`; `eps = torch.randn_like(std)`; trả `mu + std * eps`.

        Lưu ý kỹ thuật:
            - Chỉ dùng khi train; khi sinh ảnh thì lấy z thẳng từ N(0, I).
        """
        return mu

    def decode(self, z: Tensor) -> Tensor:
        """
        Chức năng:
            `z` → ảnh `[B, 3, 64, 64]` trong [-1, 1].

        Hướng dẫn cài đặt:
            1. `return self.decoder(z)`.

        Lưu ý kỹ thuật:
            - Không có thêm lưu ý.
        """
        return torch.zeros(z.shape[0], 3, 64, 64)

    def forward(self, x: Tensor) -> VAEOutput:
        """
        Chức năng:
            Lượt forward khi train: encode → reparameterize → decode.

        Hướng dẫn cài đặt:
            1. `mu, logvar = self.encode(x)`; `z = self.reparameterize(mu, logvar)`.
            2. Trả `VAEOutput(self.decode(z), mu, logvar)`.

        Lưu ý kỹ thuật:
            - Không có thêm lưu ý.
        """
        return VAEOutput(x_hat=x, mu=torch.zeros(x.shape[0], 1), logvar=torch.zeros(x.shape[0], 1))

    def sample_latent(self, n: int, generator: torch.Generator | None = None) -> Tensor:
        """
        Chức năng:
            z ~ N(0, I), shape `[n, latent_dim]`.

        Hướng dẫn cài đặt:
            1. `torch.randn((n, self.latent_dim), generator=generator).to(self.device)`.

        Lưu ý kỹ thuật:
            - Tạo trên CPU (theo generator) rồi chuyển device, xem contract trong `BaseGenerativeModel.sample_latent`.
        """
        return torch.zeros(n, 1)

    def sample(self, n: int, z: Tensor | None = None, generator: torch.Generator | None = None) -> Tensor:
        """
        Chức năng:
            Sinh `n` ảnh: z ~ N(0, I) → decoder. Trả `[n, 3, 64, 64]` trong [-1, 1].

        Hướng dẫn cài đặt:
            1. `z = self.sample_latent(n, generator) if z is None else z.to(self.device)`.
            2. `self.eval()`; trong `torch.inference_mode()`: `x = self.decode(z)`.
            3. Trả `x.float().clamp(-1, 1)`.

        Lưu ý kỹ thuật:
            - Ảnh VAE thường mờ: đó là đặc trưng của model (loss tái tạo L2), nên nêu trong báo cáo khi so FID.
        """
        return torch.zeros(n, 3, 64, 64)
