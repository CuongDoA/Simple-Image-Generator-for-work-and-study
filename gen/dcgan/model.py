"""DCGAN for 64x64 RGB (member B), following Radford et al. 2016."""

from __future__ import annotations

from typing import ClassVar

import torch
from torch import Tensor, nn

from gen.common.base import BaseGenerativeModel, InterpolationMode


class Generator(nn.Module):
    """z [B, nz] → image [B, 3, 64, 64] in [-1, 1]."""

    def __init__(self, nz: int = 100, ngf: int = 64) -> None:
        """Create a DCGAN generator that upsamples a latent vector to a 64x64 image."""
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
        """Map latent vectors [B, nz] to RGB images [B, 3, 64, 64]."""
        if z.ndim != 2 or z.shape[1] != self.nz:
            raise ValueError(f"expected z with shape [B, {self.nz}], got {tuple(z.shape)}")
        return self.net(z.reshape(z.shape[0], self.nz, 1, 1))


class Discriminator(nn.Module):
    """image [B, 3, 64, 64] → logit [B] (real vs fake)."""

    def __init__(self, ndf: int = 64) -> None:
        """Create a discriminator that maps 64x64 RGB images to one logit each."""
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
        """Map RGB images [B, 3, 64, 64] to logits [B]."""
        if x.ndim != 4 or x.shape[1:] != (3, 64, 64):
            raise ValueError(f"expected images with shape [B, 3, 64, 64], got {tuple(x.shape)}")
        return self.net(x).reshape(-1)


def weights_init(module: nn.Module) -> None:
    """Initialize convolution and batch-normalization layers using DCGAN defaults."""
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
        """Construct generator and discriminator modules for training and sampling."""
        super().__init__()
        self.nz = nz
        self.generator = Generator(nz, ngf)
        self.discriminator = Discriminator(ndf)

    @property
    def latent_shape(self) -> tuple[int, ...]:
        """Shape of one latent vector, excluding its batch dimension."""
        return (self.nz,)

    def sample_latent(self, n: int, generator: torch.Generator | None = None) -> Tensor:
        """Draw standard-normal latent vectors [n, nz] on the model device."""
        noise_device = self.device if generator is None else generator.device
        z = torch.randn((n, self.nz), generator=generator, device=noise_device, dtype=torch.float32)
        return z.to(self.device)

    def sample(self, n: int, z: Tensor | None = None, generator: torch.Generator | None = None) -> Tensor:
        """Generate n RGB images [n, 3, 64, 64] in [-1, 1] from latent vectors."""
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
