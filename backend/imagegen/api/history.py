"""History endpoints: search, detail, delete."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from starlette.concurrency import run_in_threadpool

from imagegen.api.deps import get_history, get_outputs
from imagegen.api.schemas import HistoryItem, HistoryPage
from imagegen.domain import GenerationMode, ModelFamily
from imagegen.storage.files import OutputStore
from imagegen.storage.history import HistoryQuery, HistoryRecord, HistoryRepository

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

    Lưu ý kỹ thuật:
        - SQLite là I/O chặn, nên luôn chạy qua threadpool.
    """
    query = HistoryQuery(text=q, checkpoint=checkpoint, family=family, mode=mode,
                         page=page, page_size=page_size)
    records, total = await run_in_threadpool(history.search, query)
    return HistoryPage(items=[to_item(r) for r in records], total= total, page=page, page_size=page_size)


@router.get("/{record_id}", response_model=HistoryItem)
async def get_history_item(record_id: int,
                           history: Annotated[HistoryRepository, Depends(get_history)]
                           ) -> HistoryItem:
    """
    Chức năng:
        Chi tiết một ảnh. UI dùng dữ liệu này để điền lại form ("Tạo lại với thông số này").

    Lưu ý kỹ thuật:
        - Tạo lại ảnh là việc của UI: lấy item này, đổi thành `Txt2ImgRequest`, rồi POST lại.
          Server không cần endpoint riêng.
    """
    record = await run_in_threadpool(history.get, record_id)
    if record is None:
        raise HTTPException(status_code= 404, detail= "Item is not found in history")
    return to_item(record)


@router.delete("/{record_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_history_item(record_id: int,
                              history: Annotated[HistoryRepository, Depends(get_history)],
                              outputs: Annotated[OutputStore, Depends(get_outputs)]) -> Response:
    """
    Chức năng:
        Xóa một ảnh khỏi lịch sử, cả bản ghi DB lẫn file ảnh/thumbnail.

    Lưu ý kỹ thuật:
        - Xóa DB trước, file sau (xem `HistoryRepository.delete`).
    """
    record = await run_in_threadpool(history.delete,record_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Image is not found in history")
    await run_in_threadpool(outputs.delete_image, record.image_path, record.thumb_path)
    return Response(status_code=204)


def to_item(record: HistoryRecord) -> HistoryItem:
    """
    Chức năng:
        Đổi `HistoryRecord` sang schema public, kèm URL ảnh/thumbnail.

    Lưu ý kỹ thuật:
        - Hai prefix URL phải khớp với các static mount trong main.py.
    """
    image_url = f"/outputs/{record.image_path}"
    thumb_url = f"/thumbs/{record.thumb_path}"

    return HistoryItem(id=record.id or 0, created_at=record.created_at, mode=record.mode,
                       prompt=record.prompt, negative_prompt=record.negative_prompt,
                       checkpoint=record.checkpoint, family=record.family, width=record.width,
                       height=record.height, steps=record.steps, cfg_scale=record.cfg_scale,
                       seed=record.seed, strength=record.strength, loras=record.loras,
                       image_url=image_url, thumb_url=thumb_url, elapsed_seconds=record.elapsed_seconds)
