"""catalog.py: /api/models, /api/loras, /api/models/rescan, /api/health, to_weight_info."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from imagegen.api.catalog import to_weight_info
from imagegen.domain import ModelFamily
from imagegen.jobs.models import JobStatus
from imagegen.registry.catalog import ModelRegistry, WeightEntry
from imagegen.registry.safetensors_header import WeightKind
from tests.api.conftest import make_job

XL = WeightEntry(id="checkpoint:juggernautXL.safetensors", name="juggernautXL", kind=WeightKind.CHECKPOINT,
                 family=ModelFamily.SDXL, path=Path("D:/secret/models/checkpoints/juggernautXL.safetensors"),
                 size_bytes=6_938_040_682, modified_at=1.0)
LORA = WeightEntry(id="lora:pixel.safetensors", name="pixel", kind=WeightKind.LORA, family=ModelFamily.SDXL,
                   path=Path("D:/secret/models/loras/pixel.safetensors"), size_bytes=228_456_448, modified_at=1.0)
VAE = WeightEntry(id="vae:sdxl-vae-fp16-fix.safetensors", name="sdxl-vae-fp16-fix", kind=WeightKind.VAE,
                  family=None, path=Path("D:/secret/models/vae/sdxl-vae-fp16-fix.safetensors"),
                  size_bytes=334_641_164, modified_at=1.0)
SD15 = WeightEntry(id="checkpoint:dreamshaper_8.safetensors", name="dreamshaper_8", kind=WeightKind.CHECKPOINT,
                   family=ModelFamily.SD15, path=Path("D:/secret/models/checkpoints/dreamshaper_8.safetensors"),
                   size_bytes=2_132_625_894, modified_at=1.0)


# ---------- to_weight_info ----------

def test_to_weight_info_converts_bytes_to_mb_rounded_to_one_decimal() -> None:
    # 6_938_040_682 / 2**20 = 6616.63... -> 6616.6 (hand-computed)
    info = to_weight_info(XL)
    assert info.size_mb == 6616.6


def test_to_weight_info_never_exposes_the_file_path() -> None:
    dumped = to_weight_info(XL).model_dump()
    assert dumped == {"id": "checkpoint:juggernautXL.safetensors", "name": "juggernautXL", "kind": "checkpoint",
                      "family": "sdxl", "size_mb": 6616.6}
    assert "secret" not in str(dumped)


# ---------- GET /api/models, /api/loras ----------

def test_list_models_returns_checkpoints_from_registry(client: TestClient, registry: ModelRegistry) -> None:
    registry.list_entries.return_value = [XL]

    resp = client.get("/api/models")

    assert resp.status_code == 200
    assert resp.json() == [{"id": "checkpoint:juggernautXL.safetensors", "name": "juggernautXL",
                            "kind": "checkpoint", "family": "sdxl", "size_mb": 6616.6}]
    registry.list_entries.assert_called_once_with(WeightKind.CHECKPOINT, None)


def test_list_models_forwards_family_filter(client: TestClient, registry: ModelRegistry) -> None:
    registry.list_entries.return_value = []

    resp = client.get("/api/models", params={"family": "sdxl"})

    assert resp.status_code == 200
    registry.list_entries.assert_called_once_with(WeightKind.CHECKPOINT, ModelFamily.SDXL)


def test_list_models_rejects_unknown_family(client: TestClient) -> None:
    # edge: SD3/Flux are out of scope (CLAUDE.md) -> validation error, not an empty list
    assert client.get("/api/models", params={"family": "flux"}).status_code == 422


def test_list_loras_queries_lora_kind(client: TestClient, registry: ModelRegistry) -> None:
    registry.list_entries.return_value = [LORA]

    resp = client.get("/api/loras", params={"family": "sdxl"})

    assert resp.status_code == 200
    assert [item["id"] for item in resp.json()] == ["lora:pixel.safetensors"]
    assert registry.list_entries.call_args.args[0] == WeightKind.LORA


# ---------- POST /api/models/rescan ----------

def test_rescan_counts_entries_per_kind(client: TestClient, registry: ModelRegistry) -> None:
    registry.scan.return_value = [XL, SD15, LORA, VAE]

    resp = client.post("/api/models/rescan")

    assert resp.status_code == 200
    assert resp.json() == {"checkpoints": 2, "loras": 1, "vaes": 1}
    registry.scan.assert_called_once_with()


def test_rescan_with_empty_models_folder(client: TestClient, registry: ModelRegistry) -> None:
    registry.scan.return_value = []

    resp = client.post("/api/models/rescan")

    assert resp.status_code == 200
    assert resp.json() == {"checkpoints": 0, "loras": 0, "vaes": 0}


# ---------- GET /api/health ----------

def _jobs_in_states(jobs: MagicMock) -> None:
    jobs.list_jobs.return_value = [
        make_job("q1", JobStatus.QUEUED),
        make_job("r1", JobStatus.RUNNING),
        make_job("d1", JobStatus.DONE),
        make_job("f1", JobStatus.FAILED),
    ]


def test_health_reports_worker_gpu_snapshot_and_queue_length(app: FastAPI, client: TestClient,
                                                             jobs: MagicMock) -> None:
    _jobs_in_states(jobs)
    app.state.gpu_status = {"cuda_available": True, "loaded_checkpoint": "juggernautXL.safetensors",
                            "vram": {"free_mb": 4100, "total_mb": 8188}}

    resp = client.get("/api/health")

    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "cuda_available": True, "loaded_checkpoint": "juggernautXL.safetensors",
                           "queue_length": 2, "vram": {"free_mb": 4100, "total_mb": 8188}}


def test_health_before_worker_reported_still_counts_queue(client: TestClient, jobs: MagicMock) -> None:
    # edge: right after startup the worker has not written app.state.gpu_status yet
    _jobs_in_states(jobs)

    resp = client.get("/api/health")

    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "cuda_available": False, "loaded_checkpoint": None,
                           "queue_length": 2, "vram": {}}


def test_health_never_touches_torch_even_after_an_oom(app: FastAPI, client: TestClient, jobs: MagicMock) -> None:
    # VRAM handling: after a CUDA OOM the worker publishes a snapshot; the API must report it from
    # app.state and never call torch.cuda itself (CLAUDE.md: api has no torch imports).
    jobs.list_jobs.return_value = [make_job("f1", JobStatus.FAILED, error="Hết VRAM")]
    app.state.gpu_status = {"cuda_available": True, "loaded_checkpoint": None, "vram": {"free_mb": 7900}}
    fake_torch = MagicMock(name="torch")
    fake_torch.cuda.OutOfMemoryError = type("OutOfMemoryError", (RuntimeError,), {})

    with patch.dict(sys.modules, {"torch": fake_torch}):
        resp = client.get("/api/health")

    assert resp.status_code == 200
    assert resp.json()["vram"] == {"free_mb": 7900}
    assert fake_torch.mock_calls == []
