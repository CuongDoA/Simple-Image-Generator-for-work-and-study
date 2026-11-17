"""Generate + job endpoints. Validate, resolve weights, enqueue. Never run inference here."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from imagegen.api.deps import get_jobs, get_outputs, get_registry, get_settings
from imagegen.api.schemas import (
    Img2ImgParams,
    JobAccepted,
    JobStatusResponse,
    Txt2ImgRequest,
)
from imagegen.config import Settings
from imagegen.domain import GenerationMode, GenerationRequest, ModelFamily
from imagegen.jobs.models import GenerationJob
from imagegen.jobs.queue import JobManager
from imagegen.registry.catalog import ModelRegistry
from imagegen.storage.files import MAX_UPLOAD_BYTES, OutputStore

router = APIRouter(prefix="/api", tags=["generate"])


@router.post("/generate/txt2img", status_code=status.HTTP_202_ACCEPTED,
             response_model=JobAccepted)
async def txt2img(
    body: Txt2ImgRequest,
    settings: Annotated[Settings, Depends(get_settings)],
    registry: Annotated[ModelRegistry, Depends(get_registry)],
    jobs: Annotated[JobManager, Depends(get_jobs)],
) -> JobAccepted:
    """
    Chức năng:
        Bước đầu tiên ở server khi người dùng bấm Generate (txt2img). Validate request, đưa job vào
        hàng đợi, rồi trả job id ngay; tiến độ đi qua WebSocket.

    Lưu ý kỹ thuật:
        - Map lỗi sang HTTP: `WeightNotFoundError` -> 404, `FamilyMismatchError` /
          kích thước vượt `max_pixels` -> 422, `QueueFullError` -> 429.
          Nên đăng ký exception handler chung trong main.py thay vì try/except ở mỗi route.
        - Handler chỉ làm việc nhẹ. Không chạm GPU, không đọc file lớn.
    """
    request = build_request(body, GenerationMode.TXT2IMG, settings=settings, registry=registry)
    job, position = jobs.submit(request)
    return JobAccepted(job_id=job.id, position=position)


@router.post("/generate/img2img", status_code=status.HTTP_202_ACCEPTED,
             response_model=JobAccepted)
async def img2img(
    image: Annotated[UploadFile, File(description="PNG/JPEG/WEBP input image")],
    params: Annotated[str, Form(description="Img2ImgParams as a JSON string")],
    settings: Annotated[Settings, Depends(get_settings)],
    registry: Annotated[ModelRegistry, Depends(get_registry)],
    jobs: Annotated[JobManager, Depends(get_jobs)],
    outputs: Annotated[OutputStore, Depends(get_outputs)],
) -> JobAccepted:
    """
    Chức năng:
        Giống txt2img, nhưng nhận thêm ảnh đầu vào (multipart). Lưu ảnh vào data/uploads rồi enqueue.

    Lưu ý kỹ thuật:
        - `InvalidUploadError` -> 415/422. Nếu bước enqueue lỗi sau khi đã lưu upload
          thì xóa file upload đó.
        - Ảnh đầu vào được resize về (width, height) trong engine. Nếu request không gửi kích thước
          thì dùng kích thước ảnh, làm tròn xuống bội của 8 rồi kẹp theo `max_pixels`.
    """
    try:
        body = Img2ImgParams.model_validate_json(params)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors(include_url=False, include_context=False)) from None
    data = await image.read(MAX_UPLOAD_BYTES + 1)
    init_path = await run_in_threadpool(outputs.save_upload, data, image.filename or "")
    request = build_request(body, GenerationMode.IMG2IMG, settings, registry,
                            init_image_path=init_path, strength=body.strength)
    job, position = jobs.submit(request)
    return JobAccepted(job_id=job.id, position=position)


@router.get("/jobs", response_model=list[JobStatusResponse])
async def list_jobs(jobs: Annotated[JobManager, Depends(get_jobs)]) -> list[JobStatusResponse]:
    """
    Chức năng:
        Trả về các job đang chờ/chạy và vừa xong, để UI vẽ panel hàng đợi (và khôi phục sau khi reload trang).

    Lưu ý kỹ thuật:
        - Không có thêm lưu ý.
    """
    return [to_status(j) for j in jobs.list_jobs()]


@router.get("/jobs/{job_id}", response_model=JobStatusResponse)
async def get_job(job_id: str,
                  jobs: Annotated[JobManager, Depends(get_jobs)]) -> JobStatusResponse:
    """
    Chức năng:
        Trạng thái một job, dùng làm fallback khi WebSocket bị ngắt.

    Lưu ý kỹ thuật:
        - Không có thêm lưu ý.
    """
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    return to_status(job)
    


@router.post("/jobs/{job_id}/cancel", response_model=JobStatusResponse)
async def cancel_job(job_id: str,
                     jobs: Annotated[JobManager, Depends(get_jobs)]) -> JobStatusResponse:
    """
    Chức năng:
        Nút Hủy trên UI. Hủy được cả job đang chờ lẫn job đang chạy.

    Lưu ý kỹ thuật:
        - Idempotent: hủy job đã xong thì chỉ trả trạng thái hiện tại.
    """
    job = jobs.cancel(job_id)  # JobNotFoundError -> 404 via the app-wide handler (main.py)
    return to_status(job)
    


def build_request(body: Txt2ImgRequest, mode: GenerationMode, settings: Settings,
                  registry: ModelRegistry, init_image_path: Path | None = None,
                  strength: float = 0.6) -> GenerationRequest:
    """
    Chức năng:
        Đổi body HTTP thành `GenerationRequest` cho engine: resolve id -> đường dẫn,
        điền giá trị mặc định theo family, kiểm tra giới hạn VRAM. Đây là ranh giới validate cuối cùng
        trước khi job vào hàng đợi.

    Lưu ý kỹ thuật:
        - Hàm thuần (không I/O ngoài registry đã nạp sẵn trong RAM), nên unit test được không cần GPU.
    """
    checkpoint = registry.resolve_checkpoint(body.checkpoint_id, body.vae_id)
    defaults = settings.defaults_sdxl if checkpoint.family is ModelFamily.SDXL else settings.defaults_sd15
    width = body.width if body.width is not None else defaults.width
    height = body.height if body.height is not None else defaults.height
    steps = body.steps if body.steps is not None else defaults.steps
    cfg = body.cfg_scale if body.cfg_scale is not None else defaults.cfg
    validate_dimensions(width, height, settings.memory.max_pixels)
    if len({lora.id for lora in body.loras}) != len(body.loras):
        raise ValueError("Duplicate LoRA id in request")
    loras = [registry.resolve_lora(lora.id, lora.weight, checkpoint.family) for lora in body.loras]
    seed = None if body.seed in (None, -1) else body.seed
    return GenerationRequest(mode=mode, prompt=body.prompt, negative_prompt=body.negative_prompt,
                             checkpoint=checkpoint, width=width, height=height, steps=steps,
                             cfg_scale=cfg, seed=seed, loras=loras,
                             init_image_path=init_image_path, strength=strength)


def validate_dimensions(width: int, height: int, max_pixels: int) -> None:
    """
    Chức năng:
        Chặn ảnh quá lớn cho 8 GB VRAM (`memory.max_pixels`, mặc định 1536×1024).

    Lưu ý kỹ thuật:
        - Route map `ValueError` -> HTTP 422.
    """
    if width * height > max_pixels:
        raise ValueError(f"Image too large: {width}x{height} > max {max_pixels} pixels")
    if width % 8 != 0 or height % 8 != 0:
        raise ValueError(f"Width and height must be multiples of 8, got {width}x{height}")
    return None


def to_status(job: GenerationJob) -> JobStatusResponse:
    """
    Chức năng:
        Đổi `GenerationJob` nội bộ sang schema trả cho UI.

    Lưu ý kỹ thuật:
        - Không trả đường dẫn tuyệt đối (checkpoint path) ra ngoài.
    """
    mode = (
        job.request.mode.value
        if hasattr(job.request.mode, "value")
        else job.request.mode
    )

    return JobStatusResponse(
        job_id=job.id,
        mode=mode,
        status=job.status.value,
        step=job.step,
        total_steps=job.total_steps,
        created_at=job.created_at,
        started_at=job.started_at,
        finished_at=job.finished_at,
        error=job.error,
        history_id=job.history_id,
        image_url=job.image_url,
    )