"""Catalog + system endpoints: models, LoRAs, rescan, health."""
from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request
from starlette.concurrency import run_in_threadpool

from imagegen.api.deps import get_jobs, get_registry
from imagegen.api.schemas import HealthResponse, RescanResult, WeightInfo
from imagegen.domain import ModelFamily
from imagegen.jobs.models import JobStatus
from imagegen.jobs.queue import JobManager
from imagegen.registry.catalog import ModelRegistry, WeightEntry
from imagegen.registry.safetensors_header import WeightKind

router = APIRouter(prefix="/api", tags=["catalog"])


@router.get("/models", response_model=list[WeightInfo])
async def list_models(
    registry: Annotated[ModelRegistry, Depends(get_registry)],
    family: Annotated[ModelFamily | None, Query()] = None,
) -> list[WeightInfo]:
    """
    Chức năng:
        Danh sách checkpoint cho dropdown model trên UI.

    Lưu ý kỹ thuật:
        - Không trả `path` ra ngoài, chỉ trả id + tên.
    """
    entries = registry.list_entries(WeightKind.CHECKPOINT, family)
    return [to_weight_info(e) for e in entries]


@router.get("/loras", response_model=list[WeightInfo])
async def list_loras(
    registry: Annotated[ModelRegistry, Depends(get_registry)],
    family: Annotated[ModelFamily | None, Query()] = None,
) -> list[WeightInfo]:
    """
    Chức năng:
        Danh sách LoRA cho màn hình quản lý LoRA. UI truyền `family` của checkpoint đang chọn để
        chỉ hiện LoRA tương thích.

    Lưu ý kỹ thuật:
        - Không có thêm lưu ý.
    """
    return [to_weight_info(e) for e in registry.list_entries(WeightKind.LORA, family)]


@router.post("/models/rescan", response_model=RescanResult)
async def rescan(registry: Annotated[ModelRegistry, Depends(get_registry)]) -> RescanResult:
    """
    Chức năng:
        Quét lại models/ sau khi người dùng thả file mới vào, không cần khởi động lại app.

    Lưu ý kỹ thuật:
        - Quét chạy trong threadpool, vì đọc header nhiều file sẽ chặn event loop.
        - Không ảnh hưởng tới job đang chạy (job giữ path đã resolve từ trước).
    """
    entries = await run_in_threadpool(registry.scan)
    counts = {kind : sum(1 for e in entries if e.kind == kind) for kind in WeightKind}
    return RescanResult(checkpoints=counts[WeightKind.CHECKPOINT], loras=counts[WeightKind.LORA],
                        vaes=counts[WeightKind.VAE])


@router.get("/health", response_model=HealthResponse)
async def health(request: Request, jobs: Annotated[JobManager, Depends(get_jobs)]) -> HealthResponse:
    """
    Chức năng:
        Tình trạng hệ thống cho thanh trạng thái trên UI: CUDA, model đang nạp, độ dài hàng đợi, VRAM.

    Lưu ý kỹ thuật:
        - Worker cập nhật snapshot sau mỗi lần nạp model / mỗi job, để API không bao giờ import torch.
    """
    queue_length = sum(1 for j in jobs.list_jobs() if j.status in (JobStatus.QUEUED, JobStatus.RUNNING))
    gpu_status = getattr(request.app.state, "gpu_status", None)
    if gpu_status is not None:
        return HealthResponse(status="ok", cuda_available=gpu_status["cuda_available"],
                              loaded_checkpoint=gpu_status["loaded_checkpoint"],
                              queue_length=queue_length, vram=gpu_status["vram"])
    else:
        return HealthResponse(status="ok", cuda_available=False, loaded_checkpoint=None,
                          queue_length= queue_length, vram={})


def to_weight_info(entry: WeightEntry) -> WeightInfo:
    """
    Chức năng:
        Đổi `WeightEntry` của registry sang schema public.

    Lưu ý kỹ thuật:
        - Không trả `path` ra ngoài.
    """
    size_mb = round(entry.size_bytes / 2**20, 1)
    return WeightInfo(id=entry.id, name=entry.name, kind=entry.kind.value, family=entry.family,
                      size_mb= size_mb)
