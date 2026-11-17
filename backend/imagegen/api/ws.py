"""WebSocket: stream job events (queued/started/progress/done/failed/cancelled) to the browser."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, WebSocket

from imagegen.jobs.models import JobEvent

router = APIRouter(tags=["ws"])


@router.websocket("/ws/events")
async def events_socket(websocket: WebSocket) -> None:
    """
    Chức năng:
        Kênh realtime duy nhất từ server tới UI. UI mở một kết nối khi tải trang và nhận event
        của MỌI job (app chỉ có một người dùng), rồi tự lọc theo job_id.

    Hướng dẫn cài đặt:
        1. Kiểm tra header `Origin` là localhost / 127.0.0.1; sai thì `close(code=1008)`.
           Việc này chặn trang web lạ trong trình duyệt kết nối tới app.
        2. `await websocket.accept()`.
        3. `events = websocket.app.state.events`; `q = events.subscribe()`.
        4. Gửi snapshot ban đầu: `{"type": "snapshot", "jobs": [...]}` lấy từ `app.state.jobs.list_jobs()`.
        5. Vòng lặp: `event = await q.get()`; `await websocket.send_json(event_to_message(event))`.
        6. Đồng thời phát hiện client ngắt kết nối: chạy song song một task `receive_text()`
           (hoặc bắt `WebSocketDisconnect`).
        7. `finally`: `events.unsubscribe(q)`.

    Lưu ý kỹ thuật:
        - Không xử lý lệnh nào nhận từ client (hủy job đi qua HTTP). Message client gửi lên bị bỏ qua.
        - Ngắt kết nối không ảnh hưởng tới job; UI kết nối lại sẽ nhận snapshot mới.
    """
    return None


def event_to_message(event: JobEvent) -> dict[str, Any]:
    """
    Chức năng:
        Định dạng JSON của một event gửi qua WS. Đây là hợp đồng với frontend/js/api.

    Hướng dẫn cài đặt:
        1. Trả `{"type": event.type.value, "job_id": event.job_id, "at": event.at, **event.data}`.

    Lưu ý kỹ thuật:
        - Không thêm trường nào chưa ghi trong ARCHITECTURE.md / tài liệu API. Frontend phụ thuộc vào định dạng này.
    """
    return {}
