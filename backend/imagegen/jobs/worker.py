"""The single GPU worker thread: the only code path that calls into the engine (CLAUDE.md)."""

from __future__ import annotations

import threading
from datetime import UTC, datetime

from imagegen.domain import (
    GenerationMode,
    GenerationOutput,
    ModelFamily,
    ProgressCallback,
    StepInfo,
)
from imagegen.engine.generator import Generator
from imagegen.jobs.events import EventBus
from imagegen.jobs.models import GenerationJob
from imagegen.jobs.queue import JobManager
from imagegen.storage.files import OutputStore, SavedImage
from imagegen.storage.history import HistoryRecord, HistoryRepository


class GpuWorker(threading.Thread):
    """Daemon thread: take a job, run the engine, save the result, publish events, repeat."""

    _jobs: JobManager
    _generator: Generator
    _events: EventBus
    _outputs: OutputStore
    _history: HistoryRepository
    _stop_event: threading.Event

    def __init__(self, jobs: JobManager, generator: Generator, events: EventBus,
                 outputs: OutputStore, history: HistoryRepository) -> None:
        """
        Chức năng:
            Tạo worker. Lifespan tạo worker rồi gọi `.start()` lúc khởi động, `.stop()` lúc tắt.

        Hướng dẫn cài đặt:
            1. `super().__init__(name="gpu-worker", daemon=True)`.
            2. Lưu các phụ thuộc; `_stop_event = threading.Event()`.

        Lưu ý kỹ thuật:
            - Đặt `daemon=True` để Ctrl+C không bị treo nếu job đang chạy. Dù vậy, `stop()` vẫn cố dừng sạch.
        """
        return None

    def run(self) -> None:
        """
        Chức năng:
            Vòng lặp chính của thread, chạy suốt vòng đời app.

        Hướng dẫn cài đặt:
            1. `while not self._stop_event.is_set()`:
               a. `job = self._jobs.next_job(timeout=0.5)`; None thì `continue`.
               b. `self._process(job)`.
            2. Khi thoát vòng lặp: `self._generator` -> gọi unload pipeline (qua manager) để trả VRAM.

        Lưu ý kỹ thuật:
            - Không bao giờ để exception thoát khỏi `run()`, vì thread chết đồng nghĩa app không tạo ảnh
              được nữa. `_process` phải tự bắt mọi lỗi.
        """
        return None

    def _process(self, job: GenerationJob) -> None:
        """
        Chức năng:
            Chạy trọn một job: engine -> lưu file -> ghi history -> publish DONE. Đồng thời
            ánh xạ mọi lỗi sang trạng thái job.

        Hướng dẫn cài đặt:
            1. Đặt `job.status = RUNNING`, `started_at`; publish STARTED.
               Nếu checkpoint khác model đang nạp, publish LOADING_MODEL.
            2. `output = self._generator.generate(job.request, self._progress_callback(job))`.
            3. `saved = self._outputs.save_image(output.image, output.metadata, now, job.id)`.
            4. `job.history_id = self._history.add(self._to_history_record(job, output, saved))`.
            5. `job.image_url = "/outputs/" + saved.image_path`; `status = DONE`; publish DONE
               với {history_id, image_url, seed, elapsed}.
            6. except `GenerationCancelled` -> status CANCELLED, publish CANCELLED.
            7. except `OutOfVramError` -> status FAILED, thông báo kiểu "Hết VRAM: giảm kích thước
               hoặc bật offload", publish FAILED. Worker vẫn sống.
            8. except `IncompatibleLoraError` / `ModelLoadError` -> FAILED kèm thông báo của lỗi.
            9. except `Exception` -> log traceback đầy đủ, FAILED với thông báo chung.
            10. finally: `job.finished_at = time.time()`.

        Lưu ý kỹ thuật:
            - Lỗi khi ghi history (sau khi file đã lưu) không được biến job thành FAILED: ảnh đã có.
              Chỉ log lỗi và vẫn trả DONE với `history_id = None`.
            - Không giữ tham chiếu tới `output.image` sau khi đã lưu xong.
        """
        return None

    def _progress_callback(self, job: GenerationJob) -> ProgressCallback:
        """
        Chức năng:
            Tạo callback mà engine gọi ở mỗi step. Callback cập nhật job, phát PROGRESS
            (kèm preview) và trả cờ hủy.

        Hướng dẫn cài đặt:
            1. Trả closure `cb(info: StepInfo) -> bool`:
               a. `job.step, job.total_steps = info.step, info.total_steps`.
               b. `data = {"step", "total"}`; nếu có `info.preview` thì encode WEBP (quality 60)
                  -> base64 -> `data["preview"]`.
               c. `self._events.publish(JobEvent(EventType.PROGRESS, job.id, data))`.
               d. `return not self._jobs.is_cancel_requested(job.id)`.

        Lưu ý kỹ thuật:
            - Callback chạy giữa các step GPU, nên phải rất nhẹ. Encode preview nhỏ (<= 256px).
        """
        def _placeholder(info: StepInfo) -> bool:
            return True

        return _placeholder

    @staticmethod
    def _to_history_record(job: GenerationJob, output: GenerationOutput,
                           saved: SavedImage) -> HistoryRecord:
        """
        Chức năng:
            Ghép request + output + thông tin file đã lưu thành `HistoryRecord` để ghi SQLite.

        Hướng dẫn cài đặt:
            1. Lấy prompt/size/steps/cfg/mode/strength từ `job.request`, seed và elapsed từ `output`,
               đường dẫn từ `saved` (`SavedImage`).
            2. `checkpoint = job.request.checkpoint.path.name`; `family = job.request.checkpoint.family`.
            3. `loras = [{"name": l.name, "weight": l.weight} for l in job.request.loras]`;
               `params = output.metadata`.

        Lưu ý kỹ thuật:
            - Chỉ lưu tên file, không lưu đường dẫn tuyệt đối (giống `Generator.build_metadata`).
        """
        return HistoryRecord(id=None, created_at=datetime.now(UTC), mode=GenerationMode.TXT2IMG,
                             prompt="", negative_prompt="", checkpoint="",
                             family=ModelFamily.SD15, width=0, height=0, steps=0, cfg_scale=0.0,
                             seed=0, image_path="", thumb_path="", elapsed_seconds=0.0)

    def stop(self, timeout: float = 10.0) -> None:
        """
        Chức năng:
            Dừng worker lúc app tắt (lifespan shutdown).

        Hướng dẫn cài đặt:
            1. `self._stop_event.set()`.
            2. Yêu cầu hủy job đang chạy (nếu có) qua `self._jobs.cancel(...)`.
            3. `self.join(timeout)`; nếu thread vẫn còn sống thì log cảnh báo.

        Lưu ý kỹ thuật:
            - Không gọi từ chính worker thread (join chính mình sẽ deadlock).
        """
        return None
