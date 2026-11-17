"""App factory, lifespan wiring, static mounts, and the `python -m imagegen.main` entry point."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from imagegen.config import Settings


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """
    Chức năng:
        Khởi tạo và dọn dẹp mọi singleton theo đúng thứ tự phụ thuộc. Đây là nơi duy nhất
        "nối dây" các module với nhau.

    Hướng dẫn cài đặt:
        Startup:
        1. `settings = app.state.settings`; `ensure_runtime_dirs(settings)`.
        2. `init_db(settings.paths.database)`.
        3. `registry = ModelRegistry(settings.paths)`; `await run_in_threadpool(registry.scan)`.
        4. `events = EventBus()`; `events.bind_loop(asyncio.get_running_loop())`.
        5. `jobs = JobManager(events, settings.queue.max_pending)`.
        6. `history = HistoryRepository(...)`; `outputs = OutputStore(...)`.
        7. Engine: `PipelineManager(settings.paths.configs, settings.memory, settings.runtime.dtype,
           settings.runtime.device)`, `LoraController()`, `Generator(...)`.
           Import engine lazily ngay tại đây, để `api` không bao giờ import engine.
        8. `worker = GpuWorker(jobs, generator, events, outputs, history)`; `worker.start()`.
        9. Gán tất cả vào `app.state.*`; `app.state.gpu_status = {}`.
        10. `yield`.
        Shutdown:
        11. `worker.stop()` (worker tự unload pipeline và trả VRAM).

    Lưu ý kỹ thuật:
        - Không nạp model lúc startup. Nạp lười ở job đầu tiên, để app khởi động nhanh và UI
          dùng được ngay cả khi chưa có checkpoint nào.
        - Startup lỗi (vd DB) thì để exception nổi lên: uvicorn sẽ dừng và báo lỗi rõ ràng.
    """
    yield


def create_app(settings: Settings | None = None) -> FastAPI:
    """
    Chức năng:
        Tạo ứng dụng FastAPI. Dùng cho uvicorn (factory) và cho test (truyền Settings tùy chỉnh).

    Hướng dẫn cài đặt:
        1. `settings = settings or load_settings()`; `apply_offline_env(settings)` TRƯỚC mọi import engine.
        2. `app = FastAPI(title="ImageGen", lifespan=lifespan)`; `app.state.settings = settings`.
        3. `app.include_router(...)` cho generate, catalog, history, ws.
        4. `register_exception_handlers(app)`.
        5. Mount static: `/outputs` -> settings.paths.outputs, `/thumbs` -> settings.paths.thumbs,
           cuối cùng `/` -> `frontend/` với `StaticFiles(directory=..., html=True)`.
           Mount `/` PHẢI đặt sau cùng, nếu không nó sẽ nuốt các route /api.
        6. Trả `app`.

    Lưu ý kỹ thuật:
        - Không bật CORS (UI và API cùng origin). Không mount `data/` hay `models/`.
    """
    return FastAPI(title="ImageGen")


def register_exception_handlers(app: FastAPI) -> None:
    """
    Chức năng:
        Map exception của domain sang HTTP status một lần cho toàn app, để route không phải try/except.

    Hướng dẫn cài đặt:
        1. `@app.exception_handler(...)` cho mỗi exception, trả `JSONResponse({"detail": str(exc)}, status)`:
           `WeightNotFoundError` / `JobNotFoundError` -> 404; `FamilyMismatchError` / `ValueError` /
           `InvalidUploadError` -> 422; `QueueFullError` -> 429.

    Lưu ý kỹ thuật:
        - Không trả traceback ra ngoài. Lỗi 500 chỉ log ở server.
    """
    return None


def run() -> None:
    """
    Chức năng:
        Entry point dòng lệnh: `python -m imagegen.main` (scripts/run.ps1 gọi lệnh này).

    Hướng dẫn cài đặt:
        1. `settings = load_settings()`; `apply_offline_env(settings)`.
        2. `uvicorn.run("imagegen.main:create_app", factory=True, host=settings.server.host,
           port=settings.server.port, workers=1, reload=False, log_level="info")`.

    Lưu ý kỹ thuật:
        - BẮT BUỘC `workers=1`: trạng thái GPU nằm trong process. Không dùng `reload=True`,
          vì mỗi lần reload sẽ nạp lại model và có thể giữ VRAM của process cũ.
    """
    return None


if __name__ == "__main__":
    run()
