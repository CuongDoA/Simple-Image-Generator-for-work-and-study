"""Shared, dependency-free domain types.

Every layer (api, jobs, engine, registry, storage) may import this module.
It must import nothing from `imagegen` and nothing heavy (no torch/diffusers),
so `api` can build requests without touching `engine` (see CLAUDE.md dependency rules).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from PIL import Image


class ModelFamily(StrEnum):
    """Model architecture family. Decides pipeline class, default size and LoRA compatibility."""

    SD15 = "sd15"
    SDXL = "sdxl"


class GenerationMode(StrEnum):
    """Generation mode of a job."""

    TXT2IMG = "txt2img"
    IMG2IMG = "img2img"


@dataclass(frozen=True, slots=True)
class CheckpointSpec:
    """A checkpoint the engine should load, already resolved to files on disk by `registry`."""

    path: Path
    family: ModelFamily
    vae_path: Path | None = None  # e.g. models/vae/sdxl-vae-fp16-fix.safetensors


@dataclass(frozen=True, slots=True)
class LoraSpec:
    """A LoRA to apply for one job, resolved by `registry`."""

    path: Path
    name: str
    family: ModelFamily
    weight: float = 1.0


@dataclass(slots=True)
class GenerationRequest:
    """Everything the engine needs to produce one image. Plain data, no I/O handles."""

    mode: GenerationMode
    prompt: str
    checkpoint: CheckpointSpec
    negative_prompt: str = ""
    width: int = 512
    height: int = 512
    steps: int = 25
    cfg_scale: float = 7.0
    seed: int | None = None  # None -> engine picks a random seed and reports it back
    loras: list[LoraSpec] = field(default_factory=list)
    init_image_path: Path | None = None  # img2img only (file in data/uploads)
    strength: float = 0.6  # img2img only: 0 = keep input, 1 = ignore input


@dataclass(slots=True)
class StepInfo:
    """Progress of one denoising step, sent from engine to the worker callback."""

    step: int
    total_steps: int
    preview: Image.Image | None = None  # only every `queue.preview_every_n_steps`


@dataclass(slots=True)
class GenerationOutput:
    """Result of a finished generation, returned by the engine to the worker."""

    image: Image.Image
    seed: int
    metadata: dict[str, Any]  # all params needed to reproduce the image
    elapsed_seconds: float


# Called by the engine after every step. Return False to request cancellation.
ProgressCallback = Callable[[StepInfo], bool]
