"""DCGAN training: adversarial losses, build() and train_step() (member B)."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from gen.common.config import ExperimentConfig
from gen.dcgan.model import DCGAN, weights_init


def discriminator_loss(real_logits: Tensor, fake_logits: Tensor, real_label: float = 1.0) -> Tensor:
    """Compute discriminator BCE loss for real and fake logits, with optional real-label smoothing."""
    real_targets = torch.full_like(real_logits, real_label)
    fake_targets = torch.zeros_like(fake_logits)
    return F.binary_cross_entropy_with_logits(real_logits, real_targets) + F.binary_cross_entropy_with_logits(
        fake_logits, fake_targets
    )


def generator_loss(fake_logits: Tensor) -> Tensor:
    """Compute the non-saturating generator BCE loss."""
    real_targets = torch.ones_like(fake_logits)
    return F.binary_cross_entropy_with_logits(fake_logits, real_targets)


def build(cfg: ExperimentConfig) -> tuple[DCGAN, dict[str, torch.optim.Optimizer]]:
    """Build and initialize the DCGAN and its separate generator/discriminator optimizers."""
    model_kwargs = {key: cfg.model[key] for key in ("nz", "ngf", "ndf") if key in cfg.model}
    model = DCGAN(**model_kwargs)
    model.apply(weights_init)

    learning_rate = float(cfg.model["lr"])
    opt_g = torch.optim.Adam(model.generator.parameters(), lr=learning_rate, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(model.discriminator.parameters(), lr=learning_rate, betas=(0.5, 0.999))
    return model, {"g": opt_g, "d": opt_d}


def train_step(model: DCGAN, batch: Tensor, optimizers: dict[str, torch.optim.Optimizer],
               scaler: torch.amp.GradScaler, step: int, cfg: ExperimentConfig) -> dict[str, float]:
    """Update D once and G once on a real image batch [B, 3, 64, 64]."""
    model.train()
    opt_d, opt_g = optimizers["d"], optimizers["g"]
    batch_size = batch.shape[0]
    z = torch.randn(batch_size, model.nz, device=batch.device, dtype=torch.float32)
    amp_enabled = cfg.train.amp and batch.device.type == "cuda"
    autocast_device = batch.device.type
    real_label = 1.0 - float(cfg.model.get("label_smoothing", 0.0))

    opt_d.zero_grad(set_to_none=True)
    with torch.autocast(device_type=autocast_device, dtype=torch.float16, enabled=amp_enabled):
        fake = model.generator(z)
        real_logits = model.discriminator(batch)
        fake_logits = model.discriminator(fake.detach())
        d_loss = discriminator_loss(real_logits, fake_logits, real_label=real_label)
    if not torch.isfinite(d_loss):
        raise FloatingPointError(f"non-finite discriminator loss at step {step}")

    scaler.scale(d_loss).backward()
    if cfg.train.grad_clip is not None:
        scaler.unscale_(opt_d)
        torch.nn.utils.clip_grad_norm_(model.discriminator.parameters(), cfg.train.grad_clip)
    scaler.step(opt_d)

    opt_g.zero_grad(set_to_none=True)
    with torch.autocast(device_type=autocast_device, dtype=torch.float16, enabled=amp_enabled):
        generator_logits = model.discriminator(fake)
        g_loss = generator_loss(generator_logits)
    if not torch.isfinite(g_loss):
        raise FloatingPointError(f"non-finite generator loss at step {step}")

    scaler.scale(g_loss).backward()
    if cfg.train.grad_clip is not None:
        scaler.unscale_(opt_g)
        torch.nn.utils.clip_grad_norm_(model.generator.parameters(), cfg.train.grad_clip)
    scaler.step(opt_g)
    scaler.update()

    return {
        "loss_d": float(d_loss.detach().item()),
        "loss_g": float(g_loss.detach().item()),
        "d_real": float(real_logits.detach().sigmoid().mean().item()),
        "d_fake": float(fake_logits.detach().sigmoid().mean().item()),
    }
