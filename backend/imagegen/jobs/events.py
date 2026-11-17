"""Thread-safe bridge: GPU worker thread -> asyncio event loop -> WebSocket subscribers."""

from __future__ import annotations

import asyncio

from imagegen.jobs.models import JobEvent

SUBSCRIBER_QUEUE_SIZE = 256


class EventBus:
    """Fan-out of JobEvents to every connected WebSocket (single user, few subscribers)."""

    _loop: asyncio.AbstractEventLoop | None
    _subscribers: set[asyncio.Queue[JobEvent]]

    def __init__(self) -> None:
        """
        Chức năng:
            Tạo bus rỗng. Được tạo trong lifespan; `bind_loop` được gọi ngay sau đó.

        Hướng dẫn cài đặt:
            1. `_loop = None`; `_subscribers = set()`.

        Lưu ý kỹ thuật:
            - Không tạo asyncio.Queue ở đây (chưa chắc đã có event loop đang chạy).
        """
        return None

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """
        Chức năng:
            Gắn event loop của uvicorn, để thread worker có thể đẩy event sang loop.

        Hướng dẫn cài đặt:
            1. `self._loop = loop` (lifespan truyền `asyncio.get_running_loop()`).

        Lưu ý kỹ thuật:
            - Không có thêm lưu ý.
        """
        return None

    def publish(self, event: JobEvent) -> None:
        """
        Chức năng:
            Gửi event từ BẤT KỲ thread nào (chủ yếu GPU worker). Đây là cầu nối duy nhất
            giữa thread và asyncio.

        Hướng dẫn cài đặt:
            1. Nếu `_loop` là None hoặc đã đóng: bỏ event, log ở mức debug.
            2. `self._loop.call_soon_threadsafe(self._fan_out, event)`.

        Lưu ý kỹ thuật:
            - KHÔNG gọi `queue.put_nowait` trực tiếp từ worker thread: asyncio.Queue không thread-safe.
            - Hàm không bao giờ chặn GPU worker.
        """
        return None

    def _fan_out(self, event: JobEvent) -> None:
        """
        Chức năng:
            Chạy TRÊN event loop: đưa event vào queue của từng subscriber.

        Hướng dẫn cài đặt:
            1. Với mỗi queue trong `_subscribers`: `put_nowait(event)`.
            2. Queue đầy (client chậm): nếu event là PROGRESS thì bỏ event đó; nếu là event
               trạng thái (DONE/FAILED/...) thì `get_nowait()` bỏ một event cũ rồi put lại.

        Lưu ý kỹ thuật:
            - Event trạng thái không bao giờ được mất; event tiến độ thì mất vài cái cũng không sao.
        """
        return None

    def subscribe(self) -> asyncio.Queue[JobEvent]:
        """
        Chức năng:
            Đăng ký một WebSocket mới; trả queue riêng để WS handler `await queue.get()`.

        Hướng dẫn cài đặt:
            1. `q = asyncio.Queue(maxsize=SUBSCRIBER_QUEUE_SIZE)`; thêm vào `_subscribers`; trả `q`.

        Lưu ý kỹ thuật:
            - Chỉ gọi trên event loop (từ trong WS handler).
        """
        return asyncio.Queue()

    def unsubscribe(self, queue: asyncio.Queue[JobEvent]) -> None:
        """
        Chức năng:
            Hủy đăng ký khi WebSocket đóng.

        Hướng dẫn cài đặt:
            1. `self._subscribers.discard(queue)`.

        Lưu ý kỹ thuật:
            - Luôn gọi trong khối `finally` của WS handler, để không rò rỉ queue.
        """
        return None
