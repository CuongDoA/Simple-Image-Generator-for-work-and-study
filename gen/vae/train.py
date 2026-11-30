"""VAE training: loss, build() and train_step() (member A)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from gen.common.config import ExperimentConfig
from gen.vae.model import VAE


@dataclass(slots=True)
class VAELoss:
    total: Tensor  # scalar, what you call backward() on
    recon: Tensor  # scalar
    kl: Tensor  # scalar


def vae_loss(x: Tensor, x_hat: Tensor, mu: Tensor, logvar: Tensor, beta: float = 1.0) -> VAELoss:
    """
    Chức năng:
        Loss ELBO âm = tái tạo + β·KL. `train_step` gọi hàm này.

    Hướng dẫn cài đặt:
        1. `recon = F.mse_loss(x_hat, x, reduction="sum") / B` (tổng theo pixel, trung bình theo batch).
        2. `kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / B`.
        3. Trả `VAELoss(recon + beta * kl, recon, kl)`.

    Lưu ý kỹ thuật:
        - Dùng reduction "sum theo pixel": nếu lấy mean theo pixel thì KL áp đảo và ảnh mờ hẳn (posterior collapse).
        - Tính loss ở float32 kể cả khi forward chạy AMP (`x_hat.float()`).
    """
    zero = torch.zeros(())
    return VAELoss(total=zero, recon=zero, kl=zero)


def build(cfg: ExperimentConfig) -> tuple[VAE, dict[str, torch.optim.Optimizer]]:
    """
    Chức năng:
        Dựng model + optimizer từ config. `gen.train` và `registry.load_model` gọi qua registry.

    Hướng dẫn cài đặt:
        1. `model_kwargs = {k: v for k, v in cfg.model.items() if k in ("latent_dim", "base_channels")}`.
        2. `model = VAE(**model_kwargs)`.
        3. `opt = torch.optim.Adam(model.parameters(), lr=cfg.model["lr"], betas=tuple(cfg.model.get("betas", (0.9,
           0.999))))`.
        4. Trả `(model, {"main": opt})`.

    Lưu ý kỹ thuật:
        - Các khóa train-only (`lr`, `beta`, `kl_warmup_steps`) nằm chung `[model]` nhưng không truyền vào `VAE(...)`.
    """
    return VAE(), {}


def kl_weight(step: int, beta: float, warmup_steps: int) -> float:
    """
    Chức năng:
        KL annealing: tăng β tuyến tính từ 0 tới `beta` trong `warmup_steps` step đầu (giảm posterior collapse).

    Hướng dẫn cài đặt:
        1. `warmup_steps <= 0` thì trả `beta`.
        2. Trả `beta * min(1.0, step / warmup_steps)`.

    Lưu ý kỹ thuật:
        - Ghi giá trị này vào log để giải thích đường cong loss trong báo cáo.
    """
    return beta


def train_step(model: VAE, batch: Tensor, optimizers: dict[str, torch.optim.Optimizer],
               scaler: torch.amp.GradScaler, step: int, cfg: ExperimentConfig) -> dict[str, float]:
    """
    Chức năng:
        Một bước tối ưu VAE trên một batch ảnh `[B, 3, 64, 64]`. `gen.train` gọi lặp lại hàm này.

    Hướng dẫn cài đặt:
        1. `model.train()`; `opt = optimizers["main"]`; `opt.zero_grad(set_to_none=True)`.
        2. `with torch.autocast("cuda", dtype=torch.float16, enabled=cfg.train.amp)`: `out = model(batch)`.
        3. `loss = vae_loss(batch, out.x_hat.float(), out.mu.float(), out.logvar.float(),
           beta=kl_weight(step, cfg.model["beta"], cfg.model.get("kl_warmup_steps", 0)))`.
        4. `scaler.scale(loss.total).backward()`; nếu `cfg.train.grad_clip`: `scaler.unscale_(opt)` rồi clip.
        5. `scaler.step(opt)`; `scaler.update()`.
        6. Trả `{"loss": ..., "recon": ..., "kl": ..., "beta": ...}` (float Python, `.item()`).

    Lưu ý kỹ thuật:
        - `batch` đã nằm trên device (gen.train chuyển); không gọi `.to()` lần nữa.
        - Loss NaN thì raise `FloatingPointError` để gen.train dừng sớm, không ghi checkpoint hỏng.
    """
    return {}
