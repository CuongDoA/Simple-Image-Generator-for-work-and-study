"""Minimal CSV metric logger (one row per log step)."""

from __future__ import annotations

import csv
from pathlib import Path


class MetricLogger:
    """Append training metrics to `<run_dir>/metrics.csv`."""

    path: Path
    _fieldnames: list[str] | None

    def __init__(self, path: Path) -> None:
        """
        Chức năng:
            Mở (hoặc tạo) file CSV log của một run.

        Lưu ý kỹ thuật:
            - Không giữ file mở suốt quá trình train: mở-ghi-đóng ở mỗi `log` để không mất dữ liệu khi bị ngắt.
        """
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._fieldnames = None
        if path.is_file() and path.stat().st_size > 0:
            with path.open(newline="", encoding="utf-8") as f:
                self._fieldnames = next(csv.reader(f), None)

    def log(self, step: int, metrics: dict[str, float]) -> None:
        """
        Chức năng:
            Ghi một dòng `step, <metrics...>`.

        Lưu ý kỹ thuật:
            - Giá trị phải là float Python (`.item()` ở phía gọi), không phải tensor GPU.
        """
        new_file = self._fieldnames is None
        if new_file:
            self._fieldnames = ["step", *sorted(metrics)]
        unknown = set(metrics) - set(self._fieldnames)
        if unknown:
            raise ValueError(f"new metric keys after the header was written: {sorted(unknown)}")
        with self.path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self._fieldnames)
            if new_file:
                writer.writeheader()
            writer.writerow({"step": step, **metrics})


