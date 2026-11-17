"""Shared fixtures for API tests.

No torch, no diffusers, no real weights. The API layer only talks to `ModelRegistry`,
`JobManager` and `OutputStore`, so those are replaced with autospec'd doubles
(they keep the real method signatures, so a wrong call fails loudly).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from unittest.mock import create_autospec

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from imagegen.api import catalog, deps, generate
from imagegen.config import Settings
from imagegen.domain import CheckpointSpec, GenerationMode, GenerationRequest, LoraSpec, ModelFamily
from imagegen.jobs.models import GenerationJob, JobStatus
from imagegen.jobs.queue import JobManager
from imagegen.main import register_exception_handlers
from imagegen.registry.catalog import ModelRegistry
from imagegen.storage.files import OutputStore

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
def app(settings: Settings, registry: ModelRegistry, jobs: JobManager, outputs: OutputStore) -> FastAPI:
    """App with the real routers and the project's exception handlers, singletons swapped for doubles."""
    application = FastAPI()
    application.include_router(generate.router)
    application.include_router(catalog.router)
    register_exception_handlers(application)
    application.dependency_overrides[deps.get_settings] = lambda: settings
    application.dependency_overrides[deps.get_registry] = lambda: registry
    application.dependency_overrides[deps.get_jobs] = lambda: jobs
    application.dependency_overrides[deps.get_outputs] = lambda: outputs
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
