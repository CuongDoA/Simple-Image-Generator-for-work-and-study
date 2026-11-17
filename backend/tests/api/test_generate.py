"""generate.py: validate_dimensions, build_request, to_status and the generate/job routes."""

from __future__ import annotations

import io
import json
import sys
from collections.abc import Callable
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from imagegen.api.generate import build_request, to_status, validate_dimensions
from imagegen.api.schemas import Img2ImgParams, Txt2ImgRequest
from imagegen.config import Settings
from imagegen.domain import GenerationMode, GenerationRequest, LoraSpec, ModelFamily
from imagegen.jobs.models import JobStatus
from imagegen.jobs.queue import JobNotFoundError, QueueFullError
from imagegen.registry.catalog import FamilyMismatchError, ModelRegistry, WeightNotFoundError
from tests.api.conftest import SD15_CKPT, SDXL_CKPT, make_job

MAX_PIXELS = 1536 * 1024  # config/settings.toml memory.max_pixels
HANDLER_STUB = "main.register_exception_handlers is still a stub (domain error -> HTTP status mapping)"


def _body(**overrides: object) -> Txt2ImgRequest:
    data: dict[str, object] = {"checkpoint_id": "checkpoint:dreamshaper_8.safetensors", "prompt": "a cat"}
    data.update(overrides)
    return Txt2ImgRequest.model_validate(data)


# =====================================================================
# validate_dimensions
# =====================================================================

class TestValidateDimensions:
    @pytest.mark.parametrize(("w", "h"), [(512, 512), (1024, 1024), (832, 1216), (1536, 1024)])
    def test_accepts_multiples_of_8_within_budget(self, w: int, h: int) -> None:
        assert validate_dimensions(w, h, MAX_PIXELS) is None

    def test_rejects_one_step_over_the_pixel_budget(self) -> None:
        with pytest.raises(ValueError):
            validate_dimensions(1544, 1024, MAX_PIXELS)  # 1_581_056 > 1_572_864

    @pytest.mark.parametrize(("w", "h"), [(513, 512), (512, 1020), (1023, 1023)])
    def test_rejects_sizes_not_multiple_of_8(self, w: int, h: int) -> None:
        with pytest.raises(ValueError):
            validate_dimensions(w, h, MAX_PIXELS)


# =====================================================================
# build_request
# =====================================================================

class TestBuildRequest:
    def test_happy_path_sd15_uses_resolved_checkpoint_and_body_values(self, settings: Settings,
                                                                      registry: ModelRegistry) -> None:
        body = _body(width=768, height=512, steps=20, cfg_scale=5.5, seed=1234, negative_prompt="blurry")

        req = build_request(body, GenerationMode.TXT2IMG, settings, registry)

        assert req == GenerationRequest(mode=GenerationMode.TXT2IMG, prompt="a cat", negative_prompt="blurry",
                                        checkpoint=SD15_CKPT, width=768, height=512, steps=20, cfg_scale=5.5,
                                        seed=1234, loras=[], init_image_path=None, strength=0.6)
        registry.resolve_checkpoint.assert_called_once_with("checkpoint:dreamshaper_8.safetensors", None)

    def test_missing_fields_use_sdxl_defaults_for_sdxl_checkpoint(self, settings: Settings,
                                                                  registry: ModelRegistry) -> None:
        registry.resolve_checkpoint.return_value = SDXL_CKPT

        req = build_request(_body(), GenerationMode.TXT2IMG, settings, registry)

        assert (req.width, req.height, req.steps, req.cfg_scale) == (1024, 1024, 30, 6.0)
        assert req.checkpoint == SDXL_CKPT

    def test_missing_fields_use_sd15_defaults_for_sd15_checkpoint(self, settings: Settings,
                                                                  registry: ModelRegistry) -> None:
        req = build_request(_body(), GenerationMode.TXT2IMG, settings, registry)

        assert (req.width, req.height, req.steps, req.cfg_scale) == (512, 512, 25, 7.0)

    def test_cfg_zero_is_kept_not_replaced_by_default(self, settings: Settings, registry: ModelRegistry) -> None:
        # edge: cfg_scale=0.0 is a valid choice (ge=0); "value or default" would silently turn it into 7.0
        req = build_request(_body(cfg_scale=0.0), GenerationMode.TXT2IMG, settings, registry)

        assert req.cfg_scale == 0.0

    @pytest.mark.parametrize(("seed", "expected"), [(None, None), (-1, None), (0, 0), (4294967295, 4294967295)])
    def test_seed_minus_one_or_none_means_random(self, settings: Settings, registry: ModelRegistry,
                                                 seed: int | None, expected: int | None) -> None:
        req = build_request(_body(seed=seed), GenerationMode.TXT2IMG, settings, registry)

        assert req.seed == expected

    def test_loras_are_resolved_with_the_checkpoint_family(self, settings: Settings,
                                                           registry: ModelRegistry) -> None:
        registry.resolve_checkpoint.return_value = SDXL_CKPT
        body = _body(loras=[{"id": "pixel", "weight": 0.8}, {"id": "detail", "weight": -0.5}])

        req = build_request(body, GenerationMode.TXT2IMG, settings, registry)

        assert req.loras == [
            LoraSpec(path=Path("models/loras/pixel.safetensors"), name="pixel", family=ModelFamily.SDXL, weight=0.8),
            LoraSpec(path=Path("models/loras/detail.safetensors"), name="detail", family=ModelFamily.SDXL,
                     weight=-0.5),
        ]

    def test_prompt_with_special_and_unicode_characters_is_passed_verbatim(self, settings: Settings,
                                                                           registry: ModelRegistry) -> None:
        prompt = 'Cô gái áo dài 🎨, (masterpiece:1.2) <lora:x> "quoted"; DROP TABLE generations;--'

        req = build_request(_body(prompt=prompt), GenerationMode.TXT2IMG, settings, registry)

        assert req.prompt == prompt

    def test_img2img_carries_init_image_and_strength(self, settings: Settings, registry: ModelRegistry) -> None:
        body = Img2ImgParams.model_validate({"checkpoint_id": "c", "prompt": "a cat", "strength": 0.35})

        req = build_request(body, GenerationMode.IMG2IMG, settings, registry,
                            init_image_path=Path("data/uploads/a.png"), strength=0.35)

        assert req.mode == GenerationMode.IMG2IMG
        assert req.init_image_path == Path("data/uploads/a.png")
        assert req.strength == 0.35

    # ---- edge / error cases ----

    def test_duplicate_lora_ids_are_rejected(self, settings: Settings, registry: ModelRegistry) -> None:
        body = _body(loras=[{"id": "pixel", "weight": 1.0}, {"id": "pixel", "weight": 0.5}])

        with pytest.raises(ValueError, match="(?i)duplicate"):
            build_request(body, GenerationMode.TXT2IMG, settings, registry)

    def test_size_over_vram_budget_is_rejected(self, settings: Settings, registry: ModelRegistry) -> None:
        with pytest.raises(ValueError):
            build_request(_body(width=2048, height=1024), GenerationMode.TXT2IMG, settings, registry)

    def test_missing_model_file_propagates_weight_not_found(self, settings: Settings,
                                                            registry: ModelRegistry) -> None:
        registry.resolve_checkpoint.side_effect = WeightNotFoundError("checkpoint:gone.safetensors")

        with pytest.raises(WeightNotFoundError):
            build_request(_body(checkpoint_id="checkpoint:gone.safetensors"), GenerationMode.TXT2IMG,
                          settings, registry)

    def test_lora_family_mismatch_propagates(self, settings: Settings, registry: ModelRegistry) -> None:
        registry.resolve_lora.side_effect = FamilyMismatchError("pixel is sdxl, checkpoint is sd15")

        with pytest.raises(FamilyMismatchError):
            build_request(_body(loras=[{"id": "pixel"}]), GenerationMode.TXT2IMG, settings, registry)


# =====================================================================
# to_status
# =====================================================================

def test_to_status_of_finished_job_includes_result_fields() -> None:
    job = make_job("j9", JobStatus.DONE, step=25, total_steps=25, started_at=1700000001.0,
                   finished_at=1700000009.5, history_id=42, image_url="/outputs/2026-11-17/101500_j9.png")

    out = to_status(job).model_dump()

    assert out == {"job_id": "j9", "mode": "txt2img", "status": "done", "step": 25, "total_steps": 25,
                   "created_at": 1700000000.0, "started_at": 1700000001.0, "finished_at": 1700000009.5,
                   "error": None, "history_id": 42, "image_url": "/outputs/2026-11-17/101500_j9.png"}


def test_to_status_of_failed_job_includes_error_message() -> None:
    job = make_job("j8", JobStatus.FAILED, error="Hết VRAM: giảm kích thước hoặc bật offload")

    assert to_status(job).error == "Hết VRAM: giảm kích thước hoặc bật offload"


def test_to_status_does_not_leak_checkpoint_path() -> None:
    assert "dreamshaper_8" not in json.dumps(to_status(make_job()).model_dump())


# =====================================================================
# POST /api/generate/txt2img
# =====================================================================

class TestTxt2ImgRoute:
    def test_happy_path_enqueues_and_returns_job_id(self, client: TestClient, jobs: MagicMock,
                                                    txt2img_body: Callable[..., dict[str, object]]) -> None:
        resp = client.post("/api/generate/txt2img", json=txt2img_body(width=512, height=768, steps=25, cfg_scale=7))

        assert resp.status_code == 202
        assert resp.json() == {"job_id": "abc123", "position": 2}
        jobs.submit.assert_called_once()
        submitted: GenerationRequest = jobs.submit.call_args.args[0]
        assert (submitted.mode, submitted.width, submitted.height) == (GenerationMode.TXT2IMG, 512, 768)

    @pytest.mark.parametrize(
        "overrides",
        [
            {"prompt": ""},
            {"prompt": "x" * 4001},
            {"steps": 0},
            {"steps": 151},
            {"cfg_scale": -0.1},
            {"cfg_scale": 30.5},
            {"width": 128},
            {"seed": 2**32},
            {"loras": [{"id": "a", "weight": 2.5}]},
        ],
        ids=["empty-prompt", "prompt-too-long", "steps-0", "steps-151", "cfg-negative", "cfg-over-30",
             "width-under-256", "seed-over-32bit", "lora-weight-over-2"],
    )
    def test_out_of_range_input_is_rejected_before_enqueue(self, client: TestClient, jobs: MagicMock,
                                                           txt2img_body: Callable[..., dict[str, object]],
                                                           overrides: dict[str, object]) -> None:
        resp = client.post("/api/generate/txt2img", json=txt2img_body(**overrides))

        assert resp.status_code == 422
        jobs.submit.assert_not_called()

    @pytest.mark.parametrize("overrides", [{"width": 513}, {"height": 1020}], ids=["width-513", "height-1020"])
    def test_size_not_multiple_of_8_is_rejected(self, client: TestClient, jobs: MagicMock,
                                                txt2img_body: Callable[..., dict[str, object]],
                                                overrides: dict[str, object]) -> None:
        resp = client.post("/api/generate/txt2img", json=txt2img_body(**overrides))

        assert resp.status_code == 422
        jobs.submit.assert_not_called()

    def test_request_handler_never_touches_torch(self, client: TestClient,
                                                 txt2img_body: Callable[..., dict[str, object]]) -> None:
        # VRAM handling at the API boundary: inference (and any torch.cuda call such as empty_cache)
        # belongs to the GPU worker. A handler that touches torch would block the event loop and
        # compete for VRAM with the running job.
        fake_torch = MagicMock(name="torch")
        with patch.dict(sys.modules, {"torch": fake_torch, "diffusers": MagicMock(name="diffusers")}):
            resp = client.post("/api/generate/txt2img", json=txt2img_body())

        assert resp.status_code == 202
        assert fake_torch.mock_calls == []

    @pytest.mark.xfail(strict=True, reason=HANDLER_STUB)
    def test_missing_model_file_returns_404(self, client: TestClient, registry: ModelRegistry, jobs: MagicMock,
                                            txt2img_body: Callable[..., dict[str, object]]) -> None:
        registry.resolve_checkpoint.side_effect = WeightNotFoundError("checkpoint:gone.safetensors")

        resp = client.post("/api/generate/txt2img", json=txt2img_body())

        assert resp.status_code == 404
        jobs.submit.assert_not_called()

    @pytest.mark.xfail(strict=True, reason=HANDLER_STUB)
    def test_full_queue_returns_429(self, client: TestClient, jobs: MagicMock,
                                    txt2img_body: Callable[..., dict[str, object]]) -> None:
        jobs.submit.side_effect = QueueFullError("20 jobs pending")

        assert client.post("/api/generate/txt2img", json=txt2img_body()).status_code == 429


# =====================================================================
# POST /api/generate/img2img
# =====================================================================

def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), "red").save(buf, "PNG")
    return buf.getvalue()


class TestImg2ImgRoute:
    def test_happy_path_saves_upload_then_enqueues(self, client: TestClient, jobs: MagicMock,
                                                   outputs: MagicMock) -> None:
        png = _png_bytes()
        params = json.dumps({"checkpoint_id": "c", "prompt": "a cat", "strength": 0.8})

        resp = client.post("/api/generate/img2img", files={"image": ("in.png", png, "image/png")},
                           data={"params": params})

        assert resp.status_code == 202
        assert resp.json() == {"job_id": "abc123", "position": 2}
        outputs.save_upload.assert_called_once_with(png, "in.png")
        submitted: GenerationRequest = jobs.submit.call_args.args[0]
        assert submitted.mode == GenerationMode.IMG2IMG
        assert submitted.init_image_path == Path("data/uploads/0f0f.png")
        assert submitted.strength == 0.8

    def test_malformed_params_json_is_422_and_nothing_saved(self, client: TestClient, jobs: MagicMock,
                                                            outputs: MagicMock) -> None:
        resp = client.post("/api/generate/img2img", files={"image": ("in.png", _png_bytes(), "image/png")},
                           data={"params": "{not json"})

        assert resp.status_code == 422
        outputs.save_upload.assert_not_called()
        jobs.submit.assert_not_called()


# =====================================================================
# GET /api/jobs, GET /api/jobs/{id}, POST /api/jobs/{id}/cancel
# =====================================================================

def test_list_jobs_returns_one_status_per_job(client: TestClient, jobs: MagicMock) -> None:
    jobs.list_jobs.return_value = [make_job("a", JobStatus.RUNNING, step=3, total_steps=25),
                                   make_job("b", JobStatus.QUEUED)]

    resp = client.get("/api/jobs")

    assert resp.status_code == 200
    assert [(j["job_id"], j["status"], j["step"]) for j in resp.json()] == [("a", "running", 3), ("b", "queued", 0)]


def test_list_jobs_empty_queue(client: TestClient, jobs: MagicMock) -> None:
    jobs.list_jobs.return_value = []

    resp = client.get("/api/jobs")

    assert resp.status_code == 200
    assert resp.json() == []


def test_get_job_found(client: TestClient, jobs: MagicMock) -> None:
    jobs.get.return_value = make_job("a", JobStatus.RUNNING, step=7, total_steps=30)

    resp = client.get("/api/jobs/a")

    assert resp.status_code == 200
    assert (resp.json()["status"], resp.json()["step"], resp.json()["total_steps"]) == ("running", 7, 30)
    jobs.get.assert_called_once_with("a")


def test_get_unknown_job_returns_404(client: TestClient, jobs: MagicMock) -> None:
    jobs.get.return_value = None

    assert client.get("/api/jobs/nope").status_code == 404


def test_cancel_running_job_returns_current_status(client: TestClient, jobs: MagicMock) -> None:
    job = make_job("a", JobStatus.RUNNING, cancel_requested=True)
    jobs.cancel.return_value = job

    resp = client.post("/api/jobs/a/cancel")

    assert resp.status_code == 200
    assert resp.json()["status"] == "running"  # worker publishes CANCELLED later
    jobs.cancel.assert_called_once_with("a")


@pytest.mark.xfail(strict=True, reason=HANDLER_STUB)
def test_cancel_unknown_job_returns_404(client: TestClient, jobs: MagicMock) -> None:
    # JobManager.cancel raises JobNotFoundError (it never returns None)
    jobs.cancel.side_effect = JobNotFoundError("nope")

    assert client.post("/api/jobs/nope/cancel").status_code == 404
