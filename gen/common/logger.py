"""Minimal CSV metric logger (one row per log step)."""

from __future__ import annotations

from pathlib import Path


class MetricLogger:
    """Append training metrics to `<run_dir>/metrics.csv`."""

    path: Path
    _fieldnames: list[str] | None

    def __init__(self, path: Path) -> None:
        """
        Chức năng:
            Mở (hoặc tạo) file CSV log của một run.

        Hướng dẫn cài đặt:
            1. Lưu `path`; `path.parent.mkdir(parents=True, exist_ok=True)`.
            2. Nếu file đã có (resume) thì đọc header hiện có vào `_fieldnames`, ngược lại `None`.

        Lưu ý kỹ thuật:
            - Không giữ file mở suốt quá trình train: mở-ghi-đóng ở mỗi `log` để không mất dữ liệu khi bị ngắt.
        """
        return None

    def log(self, step: int, metrics: dict[str, float]) -> None:
        """
        Chức năng:
            Ghi một dòng `step, <metrics...>`.

        Hướng dẫn cài đặt:
            1. Lần đầu: `_fieldnames = ["step", *sorted(metrics)]`, ghi header.
            2. Ghi dòng bằng `csv.DictWriter`; khóa mới xuất hiện sau header thì raise `ValueError`.

        Lưu ý kỹ thuật:
            - Giá trị phải là float Python (`.item()` ở phía gọi), không phải tensor GPU.
        """
        return None
