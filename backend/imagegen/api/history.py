"""History endpoints: search, detail, delete."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Response, status

from imagegen.api.deps import get_history, get_outputs
from imagegen.api.schemas import HistoryItem, HistoryPage
from imagegen.domain import GenerationMode, ModelFamily
from imagegen.storage.files import OutputStore
from imagegen.storage.history import HistoryRecord, HistoryRepository

router = APIRouter(prefix="/api/history", tags=["history"])


@router.get("", response_model=HistoryPage)
async def search_history(
    history: Annotated[HistoryRepository, Depends(get_history)],
    q: Annotated[str | None, Query(max_length=200)] = None,
    checkpoint: Annotated[str | None, Query()] = None,
    family: Annotated[ModelFamily | None, Query()] = None,
    mode: Annotated[GenerationMode | None, Query()] = None,
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 40,
) -> HistoryPage:
    """
    Chức năng:
        Lưới lịch sử có tìm kiếm và phân trang.

    Hướng dẫn cài đặt:
        1. Tạo `HistoryQuery(...)` từ các tham số query.
        2. `records, total = await run_in_threadpool(history.search, query)`.
        3. Trả `HistoryPage(items=[to_item(r) for r in records], total, page, page_size)`.

    Lưu ý kỹ thuật:
        - SQLite là I/O chặn, nên luôn chạy qua threadpool.
    """
    return HistoryPage(items=[], total=0, page=page, page_size=page_size)


@router.get("/{record_id}", response_model=HistoryItem)
async def get_history_item(record_id: int,
                           history: Annotated[HistoryRepository, Depends(get_history)]
                           ) -> HistoryItem:
    """
    Chức năng:
        Chi tiết một ảnh. UI dùng dữ liệu này để điền lại form ("Tạo lại với thông số này").

    Hướng dẫn cài đặt:
        1. `record = await run_in_threadpool(history.get, record_id)`. None thì 404.
        2. Trả `to_item(record)`.

    Lưu ý kỹ thuật:
        - Tạo lại ảnh là việc của UI: lấy item này, đổi thành `Txt2ImgRequest`, rồi POST lại.
          Server không cần endpoint riêng.
    """
    return to_item(HistoryRecord(id=record_id, created_at=datetime.now(UTC),
                                 mode=GenerationMode.TXT2IMG, prompt="", negative_prompt="",
                                 checkpoint="", family=ModelFamily.SD15, width=0, height=0,
                                 steps=0, cfg_scale=0.0, seed=0, image_path="", thumb_path="",
                                 elapsed_seconds=0.0))


@router.delete("/{record_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_history_item(record_id: int,
                              history: Annotated[HistoryRepository, Depends(get_history)],
                              outputs: Annotated[OutputStore, Depends(get_outputs)]) -> Response:
    """
    Chức năng:
        Xóa một ảnh khỏi lịch sử, cả bản ghi DB lẫn file ảnh/thumbnail.

    Hướng dẫn cài đặt:
        1. `record = await run_in_threadpool(history.delete, record_id)`. None thì 404.
        2. `await run_in_threadpool(outputs.delete_image, record.image_path, record.thumb_path)`.
        3. Trả `Response(status_code=204)`.

    Lưu ý kỹ thuật:
        - Xóa DB trước, file sau (xem `HistoryRepository.delete`).
    """
    return Response(status_code=status.HTTP_204_NO_CONTENT)


def to_item(record: HistoryRecord) -> HistoryItem:
    """
    Chức năng:
        Đổi `HistoryRecord` sang schema public, kèm URL ảnh/thumbnail.

    Hướng dẫn cài đặt:
        1. `image_url = "/outputs/" + record.image_path`; `thumb_url = "/thumbs/" + record.thumb_path`.
        2. Copy các trường còn lại.

    Lưu ý kỹ thuật:
        - Hai prefix URL phải khớp với các static mount trong main.py.
    """
    return HistoryItem(id=record.id or 0, created_at=record.created_at, mode=record.mode,
                       prompt=record.prompt, negative_prompt=record.negative_prompt,
                       checkpoint=record.checkpoint, family=record.family, width=record.width,
                       height=record.height, steps=record.steps, cfg_scale=record.cfg_scale,
                       seed=record.seed, strength=record.strength, loras=record.loras,
                       image_url="", thumb_url="", elapsed_seconds=record.elapsed_seconds)
