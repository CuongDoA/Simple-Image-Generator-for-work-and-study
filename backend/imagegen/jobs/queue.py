"""In-memory job queue + job table. Shared by API handlers (event loop) and the GPU worker thread."""

from __future__ import annotations

import queue
import threading
from pathlib import Path

from imagegen.domain import (
    CheckpointSpec,
    GenerationMode,
    GenerationRequest,
    ModelFamily,
)
from imagegen.jobs.events import EventBus
from imagegen.jobs.models import GenerationJob

FINISHED_JOBS_KEPT = 100  # finished jobs kept in memory for GET /api/jobs/{id}


class QueueFullError(RuntimeError):
    """More than `queue.max_pending` jobs waiting. API maps this to HTTP 429."""


class JobNotFoundError(LookupError):
    """Unknown job id. API maps this to HTTP 404."""


class JobManager:
    """Owns the FIFO of pending jobs and the table of all known jobs."""

    _max_pending: int
    _events: EventBus
    _pending: queue.Queue[GenerationJob]
    _jobs: dict[str, GenerationJob]
    _lock: threading.Lock

    def __init__(self, events: EventBus, max_pending: int = 20) -> None:
        """
        Chức năng:
            Tạo job manager. Được tạo trong lifespan và gắn vào `app.state.jobs`.

        Hướng dẫn cài đặt:
            1. Lưu tham số; `_pending = queue.Queue()` (thread-safe, worker sẽ block-get trên nó).
            2. `_jobs = {}` (giữ thứ tự chèn); `_lock = threading.Lock()`.

        Lưu ý kỹ thuật:
            - Dùng `queue.Queue` (thread), KHÔNG dùng `asyncio.Queue`: bên đọc là thread, không phải coroutine.
        """
        return None

    def submit(self, request: GenerationRequest) -> tuple[GenerationJob, int]:
        """
        Chức năng:
            Tạo job từ request đã validate rồi đưa vào hàng đợi. Endpoint generate gọi hàm này,
            rồi trả job id ngay cho UI.

        Hướng dẫn cài đặt:
            1. Trong `_lock`: đếm các job QUEUED; nếu >= `_max_pending` thì raise `QueueFullError`.
            2. `job = GenerationJob(id=uuid4().hex, request=request)`; `_jobs[job.id] = job`.
            3. `position` = số job QUEUED đứng trước (0 nghĩa là chạy ngay khi worker rảnh).
            4. `_pending.put(job)`.
            5. `events.publish(JobEvent(EventType.QUEUED, job.id, {"position": position}))`.
            6. Gọi `self._prune_finished()`; trả `(job, position)`.

        Lưu ý kỹ thuật:
            - Hàm phải nhanh, không chặn event loop (không I/O).
        """
        return (GenerationJob(id="", request=request), 0)

    def next_job(self, timeout: float = 0.5) -> GenerationJob | None:
        """
        Chức năng:
            GPU worker gọi lặp lại để lấy job tiếp theo. Trả None khi hết timeout, để worker
            kiểm tra cờ dừng.

        Hướng dẫn cài đặt:
            1. `job = self._pending.get(timeout=timeout)`; bắt `queue.Empty` thì trả None.
            2. Nếu `job.cancel_requested` (bị hủy khi còn trong hàng): bỏ qua job, lấy job tiếp theo.
            3. Trả job.

        Lưu ý kỹ thuật:
            - Không đổi status ở đây; worker tự đặt RUNNING khi bắt đầu chạy.
        """
        return None

    def cancel(self, job_id: str) -> GenerationJob:
        """
        Chức năng:
            Yêu cầu hủy job, dù job đang chờ hay đang chạy. Endpoint cancel gọi hàm này.

        Hướng dẫn cài đặt:
            1. Không tìm thấy job thì raise `JobNotFoundError`.
            2. Job đã DONE/FAILED/CANCELLED: trả nguyên job (idempotent).
            3. QUEUED: đặt `status = CANCELLED`, `cancel_requested = True`, publish CANCELLED.
            4. RUNNING: chỉ đặt `cancel_requested = True`. Worker thấy cờ ở step kế tiếp
               (qua callback) và tự publish CANCELLED.
            5. Trả job.

        Lưu ý kỹ thuật:
            - Đọc/ghi trạng thái trong `_lock`, vì worker cũng ghi cùng job.
        """
        return GenerationJob(id=job_id, request=GenerationRequest(
            mode=GenerationMode.TXT2IMG, prompt="",
            checkpoint=CheckpointSpec(path=Path("."), family=ModelFamily.SD15)))

    def is_cancel_requested(self, job_id: str) -> bool:
        """
        Chức năng:
            Worker hỏi ở mỗi step xem có phải dừng job không.

        Hướng dẫn cài đặt:
            1. `job = self._jobs.get(job_id)`; trả `bool(job and job.cancel_requested)`.

        Lưu ý kỹ thuật:
            - Được gọi ở mỗi step, nên phải O(1) và không giữ lock lâu.
        """
        return False

    def get(self, job_id: str) -> GenerationJob | None:
        """
        Chức năng:
            Tra trạng thái job (cho `GET /api/jobs/{id}`, và khi WS kết nối lại).

        Hướng dẫn cài đặt:
            1. `return self._jobs.get(job_id)` trong `_lock`.

        Lưu ý kỹ thuật:
            - Không có thêm lưu ý.
        """
        return None

    def list_jobs(self) -> list[GenerationJob]:
        """
        Chức năng:
            Danh sách job đang chờ/chạy và vài job vừa xong, để UI vẽ panel hàng đợi.

        Hướng dẫn cài đặt:
            1. Trong `_lock`: trả `list(self._jobs.values())`, mới nhất trước.

        Lưu ý kỹ thuật:
            - Trả bản sao danh sách, không trả dict nội bộ.
        """
        return []

    def _prune_finished(self) -> None:
        """
        Chức năng:
            Giới hạn bộ nhớ: chỉ giữ `FINISHED_JOBS_KEPT` job đã xong gần nhất trong `_jobs`.

        Hướng dẫn cài đặt:
            1. Lọc các job có status DONE/FAILED/CANCELLED, theo thứ tự `finished_at`.
            2. Xóa các job cũ nhất vượt quá giới hạn.

        Lưu ý kỹ thuật:
            - Phía gọi phải đang giữ `_lock`.
            - Không xóa job QUEUED hay RUNNING.
        """
        return None
