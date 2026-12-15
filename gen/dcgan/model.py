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

        Lưu ý kỹ thuật:
            - Không dùng bias trong conv đứng trước BatchNorm (`bias=False`), đúng như bài báo.
        """
        super().__init__()
        self.nz = nz
        self.net = nn.Sequential(
            nn.ConvTranspose2d(nz, 8 * ngf, kernel_size=4, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(8 * ngf),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(8 * ngf, 4 * ngf, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(4 * ngf),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(4 * ngf, 2 * ngf, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(2 * ngf),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(2 * ngf, ngf, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(ngf, 3, kernel_size=4, stride=2, padding=1),
            nn.Tanh(),
        )

    def forward(self, z: Tensor) -> Tensor:
        """
        Chức năng:
            `z [B, nz]` → ảnh `[B, 3, 64, 64]`.

        Lưu ý kỹ thuật:
            - Không có thêm lưu ý.
        """
        if z.ndim != 2 or z.shape[1] != self.nz:
            raise ValueError(f"expected z with shape [B, {self.nz}], got {tuple(z.shape)}")
        return self.net(z.reshape(z.shape[0], self.nz, 1, 1))


class Discriminator(nn.Module):
    """image [B, 3, 64, 64] → logit [B] (real vs fake)."""

    def __init__(self, ndf: int = 64) -> None:
        """
        Chức năng:
            Discriminator DCGAN: Conv 64→32→16→8→4→1, LeakyReLU(0.2), BatchNorm (trừ tầng đầu), ra một logit.

        Lưu ý kỹ thuật:
            - Bỏ Sigmoid khác với bài báo gốc nhưng tương đương về toán học; nhớ ghi rõ trong báo cáo.
        """
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, ndf, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf, 2 * ndf, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(2 * ndf),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(2 * ndf, 4 * ndf, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(4 * ndf),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(4 * ndf, 8 * ndf, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(8 * ndf),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(8 * ndf, 1, kernel_size=4, stride=1, padding=0),
        )

    def forward(self, x: Tensor) -> Tensor:
        """
        Chức năng:
            Ảnh → logit `[B]`.

        Lưu ý kỹ thuật:
            - Không có thêm lưu ý.
        """
        if x.ndim != 4 or x.shape[1:] != (3, 64, 64):
            raise ValueError(f"expected images with shape [B, 3, 64, 64], got {tuple(x.shape)}")
        return self.net(x).reshape(-1)


def weights_init(module: nn.Module) -> None:
    """
    Chức năng:
        Khởi tạo trọng số theo bài báo DCGAN. Áp bằng `model.apply(weights_init)` trong `build()`.

    Lưu ý kỹ thuật:
        - Nhận diện bằng `isinstance`, không dùng so khớp tên class bằng chuỗi.
    """
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.normal_(module.weight, mean=1.0, std=0.02)
        nn.init.zeros_(module.bias)


class DCGAN(BaseGenerativeModel):
    """Holds G and D; generation uses G only."""

    name: ClassVar[str] = "dcgan"
    interpolation_mode: ClassVar[InterpolationMode] = "slerp"

    def __init__(self, nz: int = 100, ngf: int = 64, ndf: int = 64) -> None:
        """
        Chức năng:
            Gắn `self.generator` và `self.discriminator`; lưu `nz`.

        Lưu ý kỹ thuật:
            - Lưu cả D trong checkpoint (để resume train), nhưng benchmark chỉ dùng G.
            - ngf=ndf=64: khoảng 3.6M (G) + 2.8M (D) tham số; batch 128 vừa 8 GB.
        """
        super().__init__()
        self.nz = nz
        self.generator = Generator(nz, ngf)
        self.discriminator = Discriminator(ndf)

    @property
    def latent_shape(self) -> tuple[int, ...]:
        """
        Chức năng:
            `(nz,)`.
        Lưu ý kỹ thuật:
            - Không có thêm lưu ý.
        """
        return (self.nz,)

    def sample_latent(self, n: int, generator: torch.Generator | None = None) -> Tensor:
        """
        Chức năng:
            z ~ N(0, I), shape `[n, nz]`.

        Lưu ý kỹ thuật:
            - Không có thêm lưu ý.
        """
        noise_device = self.device if generator is None else generator.device
        z = torch.randn((n, self.nz), generator=generator, device=noise_device, dtype=torch.float32)
        return z.to(self.device)

    def sample(self, n: int, z: Tensor | None = None, generator: torch.Generator | None = None) -> Tensor:
        """
        Chức năng:
            Sinh `n` ảnh từ G. Trả `[n, 3, 64, 64]` trong [-1, 1].

        Lưu ý kỹ thuật:
            - Phải `eval()` để BatchNorm dùng thống kê chạy, nếu không cùng z sẽ cho ảnh khác nhau theo batch (vỡ
              contract).
        """
        z = self.sample_latent(n, generator) if z is None else z.to(device=self.device, dtype=torch.float32)
        if z.shape != (n, self.nz):
            raise ValueError(f"expected z with shape [{n}, {self.nz}], got {tuple(z.shape)}")

        was_training = self.generator.training
        self.generator.eval()
        try:
            with torch.inference_mode():
                images = self.generator(z)
        finally:
            self.generator.train(was_training)
        return images.float().clamp(-1.0, 1.0)
