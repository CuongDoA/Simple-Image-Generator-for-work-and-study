"""DDPM training: build(), EMA update and train_step() (member C)."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from gen.common.config import ExperimentConfig
from gen.ddpm.model import DDPM


def build(cfg: ExperimentConfig) -> tuple[DDPM, dict[str, torch.optim.Optimizer]]:
    """
    Chức năng:
        Dựng DDPM + optimizer AdamW cho UNet (không gồm EMA).

    Lưu ý kỹ thuật:
        - Chỉ đưa `model.unet.parameters()` vào optimizer, không phải `model.parameters()` (sẽ gồm cả EMA).
    """
    timesteps = cfg.model["timesteps"]
    schedule = cfg.model["schedule"]
    base_channels = cfg.model["base_channels"]
    channel_mult = tuple(cfg.model["channel_mult"])
    num_res_blocks = cfg.model["num_res_blocks"]
    attn_resolutions = tuple(cfg.model["attn_resolutions"])
    dropout = cfg.model["dropout"]
    model = DDPM(timesteps=timesteps, schedule=schedule, base_channels=base_channels, channel_mult=channel_mult,
                 num_res_blocks=num_res_blocks, attn_resolutions=attn_resolutions, dropout=dropout)
    opt = torch.optim.AdamW(model.unet.parameters(), lr=cfg.model["lr"], weight_decay=0.0)
    return (model, {"main": opt})


def ema_update(target: nn.Module, source: nn.Module, decay: float) -> None:
    """
    Chức năng:
        Cập nhật trung bình động mũ: `θ_ema ← decay · θ_ema + (1 − decay) · θ`.

    Lưu ý kỹ thuật:
        - decay 0.9999 là chuẩn với hàng trăm nghìn step; train ngắn (vài chục nghìn step) nên dùng 0.999,
          nếu không EMA chưa kịp "đuổi" kịp model và ảnh sẽ tệ.
    """
    with torch.no_grad():
        for e, s in zip(target.parameters(), source.parameters(), strict=True):
            e.lerp_(s, 1 - decay)
        for eb, sb in zip(target.buffers(), source.buffers(), strict=True):
            eb.copy_(sb)
        


def lr_at(step: int, base_lr: float, warmup_steps: int) -> float:
    """
    Chức năng:
        Warmup tuyến tính learning rate trong `warmup_steps` step đầu (như bài DDPM: 5000 step).

    Lưu ý kỹ thuật:
        - `train_step` gán giá trị này vào `param_group["lr"]` mỗi step.
    """
    if warmup_steps <= 0:
        return base_lr
    return base_lr * min(1.0, (step + 1) / warmup_steps)


def train_step(model: DDPM, batch: Tensor, optimizers: dict[str, torch.optim.Optimizer],
               scaler: torch.amp.GradScaler, step: int, cfg: ExperimentConfig) -> dict[str, float]:
    """
    Chức năng:
        Một bước tối ưu DDPM trên batch ảnh `[B, 3, 64, 64]`, rồi cập nhật EMA.

    Lưu ý kỹ thuật:
        - Clip gradient 1.0 như bài gốc; DDPM không clip dễ bị loss nhảy vọt (spike) khi dùng AMP.
    """
    model.train()
    lr = lr_at(step, cfg.model["lr"], cfg.model.get("warmup_steps", 0))
    opt = optimizers["main"]
    for g in opt.param_groups:
        g["lr"] = lr
    opt.zero_grad(set_to_none=True)
    with torch.autocast(device_type=batch.device.type, dtype=torch.float16, enabled=cfg.train.amp and batch.is_cuda):
        loss = model.loss(batch)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    nn.utils.clip_grad_norm_(model.unet.parameters(), cfg.train.grad_clip or 1.0)
    scaler.step(opt)
    scaler.update()
    ema_update(model.ema_unet, model.unet, cfg.model["ema_decay"])
    return {"loss": loss.item(), "lr": lr}
