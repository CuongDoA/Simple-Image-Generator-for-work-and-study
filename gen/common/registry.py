"""Model registry: the only way `gen.train` and `gen.eval` reach a concrete model.

Entries are import strings ("module:attr"), resolved lazily, so `gen.common` never imports a model package.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from gen.common.base import BaseGenerativeModel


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

    Hướng dẫn cài đặt:
        1. `module_name, _, attr = target.partition(":")`; thiếu ":" thì raise `ValueError`.
        2. `return getattr(importlib.import_module(module_name), attr)`.

    Lưu ý kỹ thuật:
        - Import lười để `gen.eval` không phụ thuộc trực tiếp vào package model nào (quy tắc phụ thuộc trong CLAUDE.md).
    """
    return None


def get_spec(name: str) -> ModelSpec:
    """
    Chức năng:
        Lấy `ModelSpec` theo tên ("vae" | "dcgan" | "ddpm").

    Hướng dẫn cài đặt:
        1. Tên không có trong `MODELS` thì raise `KeyError` kèm danh sách tên hợp lệ.

    Lưu ý kỹ thuật:
        - Không có thêm lưu ý.
    """
    return MODELS["vae"]


def get_build(name: str) -> Callable[..., tuple[BaseGenerativeModel, dict[str, torch.optim.Optimizer]]]:
    """
    Chức năng:
        Trả hàm `build(cfg)` của model, dùng trong `gen.train`.

    Hướng dẫn cài đặt:
        1. `return resolve(get_spec(name).build)`.

    Lưu ý kỹ thuật:
        - Không có thêm lưu ý.
    """
    return lambda cfg: (None, {})  # type: ignore[return-value]  # placeholder


def get_train_step(name: str) -> Callable[..., dict[str, float]]:
    """
    Chức năng:
        Trả hàm `train_step` của model, dùng trong vòng lặp của `gen.train`.

    Hướng dẫn cài đặt:
        1. `return resolve(get_spec(name).train_step)`.

    Lưu ý kỹ thuật:
        - Không có thêm lưu ý.
    """
    return lambda *args: {}


def load_model(name: str, checkpoint_path: Path, device: str | torch.device = "cuda") -> BaseGenerativeModel:
    """
    Chức năng:
        Nạp một model đã train từ checkpoint để sinh ảnh/đánh giá. `gen.eval.benchmark` và `gen.interpolate` dùng hàm
        này.

    Hướng dẫn cài đặt:
        1. `ckpt = load_checkpoint(checkpoint_path, map_location="cpu")`.
        2. `cfg = config_from_dict(ckpt.config)`; kiểm tra `cfg.experiment.model == name`.
        3. `model, _ = get_build(name)(cfg)`; `model.load_state_dict(ckpt.model_state)`.
        4. Nếu có `ckpt.ema_state` (DDPM) thì nạp trọng số EMA vào phần sinh ảnh (EMA cho FID tốt hơn rõ rệt).
        5. `model.to(device).eval()`; trả model.

    Lưu ý kỹ thuật:
        - `build` tạo cả optimizer; bỏ qua chúng ở đây (không nạp optimizer state, tiết kiệm RAM/VRAM).
        - `device="cuda"` mà không có CUDA thì raise lỗi rõ ràng, không lặng lẽ chạy CPU (benchmark tốc độ sẽ sai).
    """
    return None  # type: ignore[return-value]  # placeholder


def available_models() -> list[str]:
    """
    Chức năng:
        Danh sách tên model hợp lệ cho CLI (`--model`).

    Hướng dẫn cài đặt:
        1. `return sorted(MODELS)`.

    Lưu ý kỹ thuật:
        - Không có thêm lưu ý.
    """
    return []
