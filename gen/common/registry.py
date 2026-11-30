"""Model registry: the only way `gen.train` and `gen.eval` reach a concrete model.

Entries are import strings ("module:attr"), resolved lazily, so `gen.common` never imports a model package.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from gen.common.base import BaseGenerativeModel
from gen.common.checkpoint import load_checkpoint
from gen.common.config import config_from_dict


@dataclass(frozen=True, slots=True)
class ModelSpec:
    name: str
    model_cls: str  # "gen.vae.model:VAE"
    build: str  # "gen.vae.train:build"       -> build(cfg) -> (model, optimizers)
    train_step: str  # "gen.vae.train:train_step" -> train_step(model, batch, optimizers, scaler, step, cfg) -> dict
    config: Path  # default training config


MODELS: dict[str, ModelSpec] = {
    "vae": ModelSpec("vae", "gen.vae.model:VAE", "gen.vae.train:build", "gen.vae.train:train_step",
                     Path("configs/vae.toml")),
    "dcgan": ModelSpec("dcgan", "gen.dcgan.model:DCGAN", "gen.dcgan.train:build", "gen.dcgan.train:train_step",
                       Path("configs/dcgan.toml")),
    "ddpm": ModelSpec("ddpm", "gen.ddpm.model:DDPM", "gen.ddpm.train:build", "gen.ddpm.train:train_step",
                      Path("configs/ddpm.toml")),
}


def resolve(target: str) -> Any:
    """
    Chức năng:
        Đổi chuỗi "module.path:attr" thành đối tượng Python (class hoặc hàm), import lười.

    Lưu ý kỹ thuật:
        - Import lười để `gen.eval` không phụ thuộc trực tiếp vào package model nào (quy tắc phụ thuộc trong CLAUDE.md).
    """
    if ":" not in target:
        raise ValueError(f"expected 'module.path:attr', got {target!r}")
    module_name, _, attr = target.partition(":") 
    return getattr(importlib.import_module(module_name), attr)


def get_spec(name: str) -> ModelSpec:
    """
    Chức năng:
        Lấy `ModelSpec` theo tên ("vae" | "dcgan" | "ddpm").

    Lưu ý kỹ thuật:
        - Không có thêm lưu ý.
    """
    if name not in MODELS:
        raise KeyError(f"unknown model {name!r}; valid: {sorted(MODELS)}")
    return MODELS[name]

def get_build(name: str) -> Callable[..., tuple[BaseGenerativeModel, dict[str, torch.optim.Optimizer]]]:
    """
    Chức năng:
        Trả hàm `build(cfg)` của model, dùng trong `gen.train`.

    Lưu ý kỹ thuật:
        - Không có thêm lưu ý.
    """
    return resolve(get_spec(name).build)


def get_train_step(name: str) -> Callable[..., dict[str, float]]:
    """
    Chức năng:
        Trả hàm `train_step` của model, dùng trong vòng lặp của `gen.train`.

    Lưu ý kỹ thuật:
        - Không có thêm lưu ý.
    """
    return resolve(get_spec(name).train_step)


def load_model(name: str, checkpoint_path: Path, device: str | torch.device = "cuda") -> BaseGenerativeModel:
    """
    Chức năng:
        Nạp một model đã train từ checkpoint để sinh ảnh/đánh giá. `gen.eval.benchmark` và `gen.interpolate` dùng hàm
        này.

    Lưu ý kỹ thuật:
        - `build` tạo cả optimizer; bỏ qua chúng ở đây (không nạp optimizer state, tiết kiệm RAM/VRAM).
        - `device="cuda"` mà không có CUDA thì raise lỗi rõ ràng, không lặng lẽ chạy CPU (benchmark tốc độ sẽ sai).
    """
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("device='cuda' requested but CUDA is not available")
    ckpt = load_checkpoint(checkpoint_path, map_location="cpu")
    cfg = config_from_dict(ckpt.config)
    if cfg.experiment.model != name:
        raise ValueError(
            f"Tên model không khớp: yêu cầu '{name}', nhưng checkpoint có '{cfg.experiment.model}'."
        )
    model, _ = get_build(name)(cfg)
    model.load_state_dict(ckpt.model_state)
    if ckpt.ema_state is not None:  # external EMA via save_checkpoint(ema=...)
        if not hasattr(model, "ema_unet"):
            raise KeyError(f"checkpoint has ema_state but {type(model).__name__} has no ema_unet")
        model.ema_unet.load_state_dict(ckpt.ema_state)
    model.to(device).eval()
    return model



def available_models() -> list[str]:
    """
    Chức năng:
        Danh sách tên model hợp lệ cho CLI (`--model`).

    Lưu ý kỹ thuật:
        - Không có thêm lưu ý.
    """
    return sorted(MODELS)
