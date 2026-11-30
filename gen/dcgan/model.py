"""DCGAN for 64x64 RGB (member B), following Radford et al. 2016."""

from __future__ import annotations

from typing import ClassVar

import torch
from torch import Tensor, nn

from gen.common.base import BaseGenerativeModel, InterpolationMode


class Generator(nn.Module):
    """z [B, nz] → image [B, 3, 64, 64] in [-1, 1]."""

    def __init__(self, nz: int = 100, ngf: int = 64) -> None:
        """
        Chức năng:
            Generator DCGAN: ConvTranspose 1→4→8→16→32→64, BatchNorm + ReLU, Tanh ở cuối.

        Hướng dẫn cài đặt:
            1. `super().__init__()`; lưu `nz`.
            2. `ConvTranspose2d(nz, 8*ngf, 4, 1, 0)` (1×1 → 4×4) → BN → ReLU.
            3. 3 khối `ConvTranspose2d(k=4, s=2, p=1)`: 8ngf→4ngf→2ngf→ngf, mỗi khối BN → ReLU.
            4. `ConvTranspose2d(ngf, 3, 4, 2, 1) → Tanh()`.

        Lưu ý kỹ thuật:
            - Không dùng bias trong conv đứng trước BatchNorm (`bias=False`), đúng như bài báo.
        """
        super().__init__()
        return None

    def forward(self, z: Tensor) -> Tensor:
        """
        Chức năng:
            `z [B, nz]` → ảnh `[B, 3, 64, 64]`.

        Hướng dẫn cài đặt:
            1. `return self.net(z.view(z.shape[0], self.nz, 1, 1))`.

        Lưu ý kỹ thuật:
            - Không có thêm lưu ý.
        """
        return torch.zeros(z.shape[0], 3, 64, 64)


class Discriminator(nn.Module):
    """image [B, 3, 64, 64] → logit [B] (real vs fake)."""

    def __init__(self, ndf: int = 64) -> None:
        """
        Chức năng:
            Discriminator DCGAN: Conv 64→32→16→8→4→1, LeakyReLU(0.2), BatchNorm (trừ tầng đầu), ra một logit.

        Hướng dẫn cài đặt:
            1. `super().__init__()`.
            2. `Conv2d(3, ndf, 4, 2, 1) → LeakyReLU(0.2)` (không BN ở tầng đầu).
            3. 3 khối `Conv2d(k=4, s=2, p=1)`: ndf→2ndf→4ndf→8ndf, mỗi khối BN → LeakyReLU(0.2).
            4. `Conv2d(8ndf, 1, 4, 1, 0)` → logit (KHÔNG Sigmoid: dùng `BCEWithLogitsLoss`, ổn định hơn với AMP).

        Lưu ý kỹ thuật:
            - Bỏ Sigmoid khác với bài báo gốc nhưng tương đương về toán học; nhớ ghi rõ trong báo cáo.
        """
        super().__init__()
        return None

    def forward(self, x: Tensor) -> Tensor:
        """
        Chức năng:
            Ảnh → logit `[B]`.

        Hướng dẫn cài đặt:
            1. `return self.net(x).view(-1)`.

        Lưu ý kỹ thuật:
            - Không có thêm lưu ý.
        """
        return torch.zeros(x.shape[0])


def weights_init(module: nn.Module) -> None:
    """
    Chức năng:
        Khởi tạo trọng số theo bài báo DCGAN. Áp bằng `model.apply(weights_init)` trong `build()`.

    Hướng dẫn cài đặt:
        1. Conv/ConvTranspose: `nn.init.normal_(m.weight, 0.0, 0.02)`.
        2. BatchNorm: `nn.init.normal_(m.weight, 1.0, 0.02)`; `nn.init.zeros_(m.bias)`.

    Lưu ý kỹ thuật:
        - Nhận diện bằng `isinstance`, không dùng so khớp tên class bằng chuỗi.
    """
    return None


class DCGAN(BaseGenerativeModel):
    """Holds G and D; generation uses G only."""

    name: ClassVar[str] = "dcgan"
    interpolation_mode: ClassVar[InterpolationMode] = "slerp"

    def __init__(self, nz: int = 100, ngf: int = 64, ndf: int = 64) -> None:
        """
        Chức năng:
            Gắn `self.generator` và `self.discriminator`; lưu `nz`.

        Hướng dẫn cài đặt:
            1. `super().__init__()`; `self.nz = nz`.
            2. `self.generator = Generator(nz, ngf)`; `self.discriminator = Discriminator(ndf)`.

        Lưu ý kỹ thuật:
            - Lưu cả D trong checkpoint (để resume train), nhưng benchmark chỉ dùng G.
            - ngf=ndf=64: khoảng 3.6M (G) + 2.8M (D) tham số; batch 128 vừa 8 GB.
        """
        super().__init__()
        return None

    @property
    def latent_shape(self) -> tuple[int, ...]:
        """
        Chức năng:
            `(nz,)`.

        Hướng dẫn cài đặt:
            1. `return (self.nz,)`.

        Lưu ý kỹ thuật:
            - Không có thêm lưu ý.
        """
        return (1,)

    def sample_latent(self, n: int, generator: torch.Generator | None = None) -> Tensor:
        """
        Chức năng:
            z ~ N(0, I), shape `[n, nz]`.

        Hướng dẫn cài đặt:
            1. `torch.randn((n, self.nz), generator=generator).to(self.device)`.

        Lưu ý kỹ thuật:
            - Không có thêm lưu ý.
        """
        return torch.zeros(n, 1)

    def sample(self, n: int, z: Tensor | None = None, generator: torch.Generator | None = None) -> Tensor:
        """
        Chức năng:
            Sinh `n` ảnh từ G. Trả `[n, 3, 64, 64]` trong [-1, 1].

        Hướng dẫn cài đặt:
            1. `z = self.sample_latent(n, generator) if z is None else z.to(self.device)`.
            2. `self.generator.eval()`; trong `torch.inference_mode()`: `x = self.generator(z)`.
            3. Trả `x.float().clamp(-1, 1)`.

        Lưu ý kỹ thuật:
            - Phải `eval()` để BatchNorm dùng thống kê chạy, nếu không cùng z sẽ cho ảnh khác nhau theo batch (vỡ
              contract).
        """
        return torch.zeros(n, 3, 64, 64)
