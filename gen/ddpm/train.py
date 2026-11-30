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

    Hướng dẫn cài đặt:
        1. Lấy các khóa kiến trúc từ `cfg.model` (`timesteps, schedule, base_channels, channel_mult, num_res_blocks,
           attn_resolutions, dropout`), đổi list → tuple; `model = DDPM(**kwargs)`.
        2. `opt = torch.optim.AdamW(model.unet.parameters(), lr=cfg.model["lr"], weight_decay=0.0)`.
        3. Trả `(model, {"main": opt})`.

    Lưu ý kỹ thuật:
        - Chỉ đưa `model.unet.parameters()` vào optimizer, không phải `model.parameters()` (sẽ gồm cả EMA).
    """
    return DDPM(), {}


def ema_update(target: nn.Module, source: nn.Module, decay: float) -> None:
    """
    Chức năng:
        Cập nhật trung bình động mũ: `θ_ema ← decay · θ_ema + (1 − decay) · θ`.

    Hướng dẫn cài đặt:
        1. Trong `torch.no_grad()`: `for e, s in zip(target.parameters(), source.parameters()): e.lerp_(s, 1 - decay)`.
        2. Copy thẳng buffers (nếu có) từ source sang target.

    Lưu ý kỹ thuật:
        - decay 0.9999 là chuẩn với hàng trăm nghìn step; train ngắn (vài chục nghìn step) nên dùng 0.999,
          nếu không EMA chưa kịp "đuổi" kịp model và ảnh sẽ tệ.
    """
    return None


def lr_at(step: int, base_lr: float, warmup_steps: int) -> float:
    """
    Chức năng:
        Warmup tuyến tính learning rate trong `warmup_steps` step đầu (như bài DDPM: 5000 step).

    Hướng dẫn cài đặt:
        1. `warmup_steps <= 0` thì trả `base_lr`; ngược lại `base_lr * min(1.0, (step + 1) / warmup_steps)`.

    Lưu ý kỹ thuật:
        - `train_step` gán giá trị này vào `param_group["lr"]` mỗi step.
    """
    return base_lr


def train_step(model: DDPM, batch: Tensor, optimizers: dict[str, torch.optim.Optimizer],
               scaler: torch.amp.GradScaler, step: int, cfg: ExperimentConfig) -> dict[str, float]:
    """
    Chức năng:
        Một bước tối ưu DDPM trên batch ảnh `[B, 3, 64, 64]`, rồi cập nhật EMA.

    Hướng dẫn cài đặt:
        1. `model.train()`; đặt lr = `lr_at(step, cfg.model["lr"], cfg.model.get("warmup_steps", 0))`.
        2. `opt.zero_grad(set_to_none=True)`; autocast (`cfg.train.amp`): `loss = model.loss(batch)`.
        3. `scaler.scale(loss).backward()`; `scaler.unscale_(opt)`; `clip_grad_norm_(model.unet.parameters(),
           cfg.train.grad_clip or 1.0)`; `scaler.step(opt)`; `scaler.update()`.
        4. `ema_update(model.ema_unet, model.unet, cfg.model["ema_decay"])`.
        5. Trả `{"loss": ..., "lr": ...}`.

    Lưu ý kỹ thuật:
        - Clip gradient 1.0 như bài gốc; DDPM không clip dễ bị loss nhảy vọt (spike) khi dùng AMP.
    """
    return {}
