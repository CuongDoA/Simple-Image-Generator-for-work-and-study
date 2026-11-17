"""FastAPI dependencies: hand out the singletons created in the lifespan (app.state)."""

from __future__ import annotations

from fastapi import Request

from imagegen.config import Settings
from imagegen.jobs.events import EventBus
from imagegen.jobs.queue import JobManager
from imagegen.registry.catalog import ModelRegistry
from imagegen.storage.files import OutputStore
from imagegen.storage.history import HistoryRepository


def get_settings(request: Request) -> Settings:
    """
    Chức năng:
        Dependency trả `Settings` đã nạp lúc startup.

    Lưu ý kỹ thuật:
        - Test có thể ghi đè bằng `app.dependency_overrides[get_settings]`.
    """
    return request.app.state.settings


def get_jobs(request: Request) -> JobManager:
    """
    Chức năng:
        Dependency trả `JobManager` dùng chung.

    Lưu ý kỹ thuật:
        - Không có thêm lưu ý.
    """
    return request.app.state.jobs


def get_registry(request: Request) -> ModelRegistry:
    """
    Chức năng:
        Dependency trả `ModelRegistry` dùng chung.

    Lưu ý kỹ thuật:
        - Không có thêm lưu ý.
    """
    return request.app.state.registry


def get_history(request: Request) -> HistoryRepository:
    """
    Chức năng:
        Dependency trả `HistoryRepository` dùng chung.

    Lưu ý kỹ thuật:
        - Repository không giữ kết nối, nên dùng chung giữa nhiều request là an toàn.
    """
    return request.app.state.history


def get_outputs(request: Request) -> OutputStore:
    """
    Chức năng:
        Dependency trả `OutputStore` dùng chung.

    Lưu ý kỹ thuật:
        - Không có thêm lưu ý.
    """
    return request.app.state.outputs


def get_events(request: Request) -> EventBus:
    """
    Chức năng:
        Dependency trả `EventBus` dùng chung (cho WebSocket).

    Lưu ý kỹ thuật:
        - Với WebSocket, FastAPI truyền `WebSocket` thay vì `Request`. Hãy khai báo tham số
          kiểu `HTTPConnection` (lớp cha chung của cả hai) khi cài đặt.
    """
    return request.app.state.events
