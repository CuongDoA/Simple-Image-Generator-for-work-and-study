"""Pydantic request/response models: the HTTP/WS contract with the frontend."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator

from imagegen.domain import GenerationMode, ModelFamily


class LoraSelection(BaseModel):
    id: str = Field(min_length=1)  # registry id, e.g. "lora:style/foo.safetensors"
    weight: float = Field(default=1.0, ge=-2.0, le=2.0)


class Txt2ImgRequest(BaseModel):
    checkpoint_id: str = Field(min_length=1)
    prompt: str = Field(min_length=1, max_length=4000)
    negative_prompt: str = Field(default="", max_length=4000)
    width: int | None = Field(default=None, ge=256, le=2048)  # None -> family default
    height: int | None = Field(default=None, ge=256, le=2048)
    steps: int | None = Field(default=None, ge=1, le=150)
    cfg_scale: float | None = Field(default=None, ge=0.0, le=30.0)
    seed: int | None = Field(default=None, ge=-1, le=2**32 - 1)  # None or -1 -> random
    vae_id: str | None = None
    loras: list[LoraSelection] = Field(default_factory=list, max_length=8)

    @field_validator("width", "height")
    @classmethod
    def _multiple_of_8(cls, value: int | None) -> int | None:
        """
        Chức năng:
            Bảo đảm kích thước là bội của 8, vì VAE giảm độ phân giải ×8. Chạy khi pydantic parse request.

        Lưu ý kỹ thuật:
            - Giới hạn tổng số pixel (`memory.max_pixels`) phụ thuộc settings, nên kiểm tra ở route,
              không phải ở đây.
        """
        if value is not None and value % 8 != 0:
            raise ValueError("must be a multiple of 8")
        return value


class Img2ImgParams(Txt2ImgRequest):
    """Sent as the JSON `params` form field next to the uploaded `image` file."""

    strength: float = Field(default=0.6, gt=0.0, le=1.0)


class JobAccepted(BaseModel):
    job_id: str
    position: int  # 0 = will start as soon as the worker is free


class JobStatusResponse(BaseModel):
    job_id: str
    mode: GenerationMode
    status: str
    step: int
    total_steps: int
    created_at: float
    started_at: float | None = None
    finished_at: float | None = None
    error: str | None = None
    history_id: int | None = None
    image_url: str | None = None


class WeightInfo(BaseModel):
    id: str
    name: str
    kind: str
    family: ModelFamily | None
    size_mb: float


class RescanResult(BaseModel):
    checkpoints: int
    loras: int
    vaes: int


class HistoryItem(BaseModel):
    id: int
    created_at: datetime
    mode: GenerationMode
    prompt: str
    negative_prompt: str
    checkpoint: str
    family: ModelFamily
    width: int
    height: int
    steps: int
    cfg_scale: float
    seed: int
    strength: float | None
    loras: list[dict[str, Any]]
    image_url: str
    thumb_url: str
    elapsed_seconds: float


class HistoryPage(BaseModel):
    items: list[HistoryItem]
    total: int
    page: int
    page_size: int


class HealthResponse(BaseModel):
    status: str
    cuda_available: bool
    loaded_checkpoint: str | None
    queue_length: int
    vram: dict[str, int]


class ErrorResponse(BaseModel):
    detail: str
