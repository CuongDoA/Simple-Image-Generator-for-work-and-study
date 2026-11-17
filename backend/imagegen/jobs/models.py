"""Job state and events. Pure data, shared by queue, worker, event bus and the API."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from imagegen.domain import GenerationRequest


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"


class EventType(StrEnum):
    QUEUED = "queued"
    STARTED = "started"
    LOADING_MODEL = "loading_model"
    PROGRESS = "progress"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(slots=True)
class GenerationJob:
    id: str  # uuid4 hex
    request: GenerationRequest
    status: JobStatus = JobStatus.QUEUED
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    step: int = 0
    total_steps: int = 0
    error: str | None = None  # user-facing message for FAILED
    history_id: int | None = None  # set when DONE
    image_url: str | None = None  # set when DONE
    cancel_requested: bool = False


@dataclass(slots=True)
class JobEvent:
    """One message pushed to WebSocket clients. `data` must be JSON-serializable."""

    type: EventType
    job_id: str
    data: dict[str, Any] = field(default_factory=dict)
    # preview is sent as base64 WEBP inside data["preview"] to keep one message format
    at: float = field(default_factory=time.time)
