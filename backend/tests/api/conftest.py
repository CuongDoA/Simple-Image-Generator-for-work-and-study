"""Shared fixtures for API tests.

No torch, no diffusers, no real weights. The API layer only talks to `ModelRegistry`,
`JobManager` and `OutputStore`, so those are replaced with autospec'd doubles
(they keep the real method signatures, so a wrong call fails loudly).
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import create_autospec

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from imagegen.api import catalog, deps, generate, history, ws
from imagegen.config import Settings
from imagegen.domain import CheckpointSpec, GenerationMode, GenerationRequest, LoraSpec, ModelFamily
from imagegen.jobs.models import GenerationJob, JobEvent, JobStatus
from imagegen.jobs.queue import JobManager
from imagegen.main import register_exception_handlers
from imagegen.registry.catalog import ModelRegistry
from imagegen.storage.files import OutputStore
from imagegen.storage.history import HistoryRecord, HistoryRepository

SD15_CKPT = CheckpointSpec(path=Path("models/checkpoints/dreamshaper_8.safetensors"), family=ModelFamily.SD15)
SDXL_CKPT = CheckpointSpec(
    path=Path("models/checkpoints/juggernautXL.safetensors"),
    family=ModelFamily.SDXL,
    vae_path=Path("models/vae/sdxl-vae-fp16-fix.safetensors"),
)


def make_job(job_id: str = "job1", status: JobStatus = JobStatus.QUEUED,
             mode: GenerationMode = GenerationMode.TXT2IMG, **fields: object) -> GenerationJob:
    """A real GenerationJob with a real request (no mocks), for status/serialization tests."""
    request = GenerationRequest(mode=mode, prompt="a cat", checkpoint=SD15_CKPT)
    return GenerationJob(id=job_id, request=request, status=status, created_at=1700000000.0, **fields)


def make_record(record_id: int = 7, **fields: object) -> HistoryRecord:
    """A complete, real HistoryRecord (every field set, as the repository would return it)."""
    data: dict[str, object] = dict(
        id=record_id, created_at=datetime(2026, 11, 17, 10, 15, 0, tzinfo=UTC), mode=GenerationMode.TXT2IMG,
        prompt="a cat", negative_prompt="blurry", checkpoint="dreamshaper_8.safetensors", family=ModelFamily.SD15,
        width=512, height=768, steps=25, cfg_scale=7.0, seed=1234,
        image_path="2026-11-17/101500_abcd1234.png", thumb_path="101500_abcd1234.webp", elapsed_seconds=8.5,
        strength=None, loras=[{"name": "pixel", "weight": 0.8}], params={"seed": 1234},
    )
    data.update(fields)
    return HistoryRecord(**data)  # type: ignore[arg-type]


class FakeEventBus:
    """Test double with EventBus's public API (subscribe/unsubscribe) + a thread-safe `push` for tests.

    The real EventBus is still a stub; this one lets WebSocket tests deliver events into the
    server's event loop from the test thread, the same way the GPU worker will.
    """

    def __init__(self) -> None:
        self.subscribed: list[asyncio.Queue[JobEvent]] = []
        self.unsubscribed: list[asyncio.Queue[JobEvent]] = []
        self._loop: asyncio.AbstractEventLoop | None = None

    def subscribe(self) -> asyncio.Queue[JobEvent]:
        self._loop = asyncio.get_running_loop()
        q: asyncio.Queue[JobEvent] = asyncio.Queue()
        self.subscribed.append(q)
        return q

    def unsubscribe(self, queue: asyncio.Queue[JobEvent]) -> None:
        self.unsubscribed.append(queue)

    def push(self, event: JobEvent) -> None:
        assert self._loop is not None, "no subscriber yet"
        for q in self.subscribed:
            self._loop.call_soon_threadsafe(q.put_nowait, event)


@pytest.fixture
def settings() -> Settings:
    return Settings()


@pytest.fixture
def registry() -> ModelRegistry:
    reg = create_autospec(ModelRegistry, instance=True)
    reg.resolve_checkpoint.return_value = SD15_CKPT

    def _resolve_lora(lora_id: str, weight: float, family: ModelFamily) -> LoraSpec:
        return LoraSpec(path=Path(f"models/loras/{lora_id}.safetensors"), name=lora_id, family=family, weight=weight)

    reg.resolve_lora.side_effect = _resolve_lora
    return reg


@pytest.fixture
def jobs() -> JobManager:
    mgr = create_autospec(JobManager, instance=True)
    mgr.submit.side_effect = lambda request: (GenerationJob(id="abc123", request=request), 2)
    return mgr


@pytest.fixture
def outputs() -> OutputStore:
    store = create_autospec(OutputStore, instance=True)
    store.save_upload.return_value = Path("data/uploads/0f0f.png")
    return store


@pytest.fixture
def history_repo() -> HistoryRepository:
    return create_autospec(HistoryRepository, instance=True)


@pytest.fixture
def event_bus() -> FakeEventBus:
    return FakeEventBus()


@pytest.fixture
def app(settings: Settings, registry: ModelRegistry, jobs: JobManager, outputs: OutputStore,
        history_repo: HistoryRepository, event_bus: FakeEventBus) -> FastAPI:
    """App with the real routers and the project's exception handlers, singletons swapped for doubles."""
    application = FastAPI()
    application.include_router(generate.router)
    application.include_router(catalog.router)
    application.include_router(history.router)
    application.include_router(ws.router)
    register_exception_handlers(application)
    application.dependency_overrides[deps.get_settings] = lambda: settings
    application.dependency_overrides[deps.get_registry] = lambda: registry
    application.dependency_overrides[deps.get_jobs] = lambda: jobs
    application.dependency_overrides[deps.get_outputs] = lambda: outputs
    application.dependency_overrides[deps.get_history] = lambda: history_repo
    # ws.py reads singletons straight from app.state (WebSocket has no Request for deps)
    application.state.events = event_bus
    application.state.jobs = jobs
    return application


@pytest.fixture
def client(app: FastAPI) -> TestClient:
    # raise_server_exceptions=False: an unhandled bug shows up as HTTP 500 (what the browser would see)
    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture
def txt2img_body() -> Callable[..., dict[str, object]]:
    def _body(**overrides: object) -> dict[str, object]:
        body: dict[str, object] = {"checkpoint_id": "checkpoint:dreamshaper_8.safetensors", "prompt": "a cat"}
        body.update(overrides)
        return body

    return _body
