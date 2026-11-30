"""DCGAN training: adversarial losses, build() and train_step() (member B)."""

from __future__ import annotations

import torch
from torch import Tensor

from gen.common.config import ExperimentConfig
from gen.dcgan.model import DCGAN


def discriminator_loss(real_logits: Tensor, fake_logits: Tensor, real_label: float = 1.0) -> Tensor:
    """
    Chức năng:
        Loss của D: phân biệt ảnh thật (nhãn `real_label`) với ảnh giả (nhãn 0).

    Hướng dẫn cài đặt:
        1. `F.binary_cross_entropy_with_logits(real_logits, full_like(real_logits, real_label))`
           `+ F.binary_cross_entropy_with_logits(fake_logits, zeros_like(fake_logits))`.

    Lưu ý kỹ thuật:
        - `real_label = 0.9` (one-sided label smoothing) giúp D bớt quá tự tin; cấu hình qua `[model].label_smoothing`.
    """
    return torch.zeros(())


def generator_loss(fake_logits: Tensor) -> Tensor:
    """
    Chức năng:
        Loss của G dạng non-saturating: G muốn D gán nhãn 1 cho ảnh giả.

    Hướng dẫn cài đặt:
        1. `F.binary_cross_entropy_with_logits(fake_logits, ones_like(fake_logits))`.

    Lưu ý kỹ thuật:
        - Không dùng dạng minimax gốc `log(1 - D(G(z)))`: gradient gần như bằng 0 lúc đầu train.
    """
    return torch.zeros(())


def build(cfg: ExperimentConfig) -> tuple[DCGAN, dict[str, torch.optim.Optimizer]]:
    """
    Chức năng:
        Dựng DCGAN + 2 optimizer (G, D).

    Hướng dẫn cài đặt:
        1. `model = DCGAN(nz=..., ngf=..., ndf=...)` lấy từ `cfg.model`; `model.apply(weights_init)`.
        2. `opt_g = Adam(model.generator.parameters(), lr=cfg.model["lr"], betas=(0.5, 0.999))`, `opt_d` tương tự cho D.
        3. Trả `(model, {"g": opt_g, "d": opt_d})`.

    Lưu ý kỹ thuật:
        - beta1 = 0.5 (không phải 0.9) theo bài báo; 0.9 hay làm GAN dao động mạnh.
    """
    return DCGAN(), {}


def train_step(model: DCGAN, batch: Tensor, optimizers: dict[str, torch.optim.Optimizer],
               scaler: torch.amp.GradScaler, step: int, cfg: ExperimentConfig) -> dict[str, float]:
    """
    Chức năng:
        Một bước GAN: cập nhật D một lần, rồi G một lần, trên batch ảnh thật `[B, 3, 64, 64]`.

    Hướng dẫn cài đặt:
        1. `model.train()`; `B = batch.shape[0]`; `z = torch.randn(B, model.nz, device=batch.device)`.
        2. Bước D: `fake = model.generator(z)`; `d_loss = discriminator_loss(D(batch), D(fake.detach()),
           real_label=1 - cfg.model.get("label_smoothing", 0))`; zero_grad/backward/step `optimizers["d"]`.
        3. Bước G: `g_loss = generator_loss(D(fake))`; zero_grad/backward/step `optimizers["g"]`.
        4. Dùng `scaler` cho cả hai (autocast khi `cfg.train.amp`).
        5. Trả `{"loss_d", "loss_g", "d_real" (sigmoid trung bình trên ảnh thật), "d_fake"}`.

    Lưu ý kỹ thuật:
        - `fake.detach()` ở bước D; nếu quên, gradient của D chảy vào G.
        - Theo dõi `d_fake`: nếu tiến về 0 và đứng yên lâu thì D đang thắng tuyệt đối; nếu ảnh mẫu giống hệt nhau
          thì là mode collapse. Cả hai đều cần nêu trong báo cáo (liên quan chỉ số đa dạng LPIPS).
        - Dùng chung một `GradScaler` cho G và D vẫn được, vì `scaler.update()` gọi một lần cuối bước.
    """
    return {}
