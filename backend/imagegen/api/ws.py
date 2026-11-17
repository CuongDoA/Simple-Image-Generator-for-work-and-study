"""WebSocket: stream job events (queued/started/progress/done/failed/cancelled) to the browser."""

from __future__ import annotations

import asyncio
import contextlib
from typing import Any
from urllib.parse import urlparse

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from imagegen.api.generate import to_status
from imagegen.jobs.models import JobEvent

router = APIRouter(tags=["ws"])


@router.websocket("/ws/events")
async def events_socket(websocket: WebSocket) -> None:
    """
    Chức năng:
        Kênh realtime duy nhất từ server tới UI. UI mở một kết nối khi tải trang và nhận event
        của MỌI job (app chỉ có một người dùng), rồi tự lọc theo job_id.

    Lưu ý kỹ thuật:
        - Không xử lý lệnh nào nhận từ client (hủy job đi qua HTTP). Message client gửi lên bị bỏ qua.
        - Ngắt kết nối không ảnh hưởng tới job; UI kết nối lại sẽ nhận snapshot mới.
    """
    ALLOWED_HOSTS = {"localhost", "127.0.0.1"}
    origin = websocket.headers.get("origin")
    check_allowed_origin = urlparse(origin).scheme in {"http", "https"} and urlparse(origin).hostname in ALLOWED_HOSTS
    if not check_allowed_origin:
        await websocket.close(code= 1008)
        return
    await websocket.accept()
    events = websocket.app.state.events
    jobs = websocket.app.state.jobs
    q = events.subscribe()
    async def _sender() -> None:
        while True :
            event = await q.get()
            await websocket.send_json(event_to_message(event))
    async def _receiver() -> None:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                return
    try:
        snapshot = [to_status(j).model_dump(mode= "json") for j in jobs.list_jobs()]
        await websocket.send_json({"type": "snapshot", "jobs": snapshot})

        sender_task = asyncio.create_task(_sender())
        receiver_task = asyncio.create_task(_receiver())
        done, pending = await asyncio.wait(
            {sender_task, receiver_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in pending:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        for task in done:
            with contextlib.suppress(WebSocketDisconnect):
                await task
    except WebSocketDisconnect:
        pass
    finally:
        events.unsubscribe(q)
    


def event_to_message(event: JobEvent) -> dict[str, Any]:
    """
    Chức năng:
        Định dạng JSON của một event gửi qua WS. Đây là hợp đồng với frontend/js/api.

    Lưu ý kỹ thuật:
        - Không thêm trường nào chưa ghi trong ARCHITECTURE.md / tài liệu API. Frontend phụ thuộc vào định dạng này.
    """
    return {"type": event.type.value, "job_id": event.job_id, "at": event.at, **event.data}
