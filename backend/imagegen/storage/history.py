"""History of successful generations (SQLite). Failed/cancelled jobs are not stored here."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from imagegen.domain import GenerationMode, ModelFamily


@dataclass(slots=True)
class HistoryRecord:
    id: int | None  # None before insert
    created_at: datetime
    mode: GenerationMode
    prompt: str
    negative_prompt: str
    checkpoint: str  # file name, not absolute path
    family: ModelFamily
    width: int
    height: int
    steps: int
    cfg_scale: float
    seed: int
    image_path: str  # relative to outputs/, "/" separators
    thumb_path: str  # relative to data/thumbs/
    elapsed_seconds: float
    strength: float | None = None
    loras: list[dict[str, Any]] = field(default_factory=list)  # [{"name", "weight"}]
    params: dict[str, Any] = field(default_factory=dict)  # full metadata from the engine


@dataclass(slots=True)
class HistoryQuery:
    text: str | None = None  # full-text search over prompt / negative prompt
    checkpoint: str | None = None
    family: ModelFamily | None = None
    mode: GenerationMode | None = None
    page: int = 1
    page_size: int = 40


class HistoryRepository:
    """CRUD over the `generations` table. Each call opens its own connection (thread-safe)."""

    _db_path: Path

    def __init__(self, db_path: Path) -> None:
        """
        Chức năng:
            Tạo repository. Được tạo trong lifespan, sau `init_db`.

        Hướng dẫn cài đặt:
            1. Lưu `db_path`.

        Lưu ý kỹ thuật:
            - Không mở kết nối ở đây. Mỗi method tự mở bằng `db.connect` để chạy an toàn trên mọi thread.
        """
        return None

    def add(self, record: HistoryRecord) -> int:
        """
        Chức năng:
            Lưu một ảnh đã tạo xong. Worker gọi hàm này sau `OutputStore.save_image`.

        Hướng dẫn cài đặt:
            1. INSERT vào `generations`. Serialize `loras` và `params` bằng `json.dumps(ensure_ascii=False)`;
               `created_at` lưu dạng ISO-8601 UTC.
            2. INSERT bản ghi tương ứng vào `generations_fts` (cùng rowid).
            3. Commit, trả `cursor.lastrowid`.

        Lưu ý kỹ thuật:
            - Dùng tham số `?`, không bao giờ format chuỗi SQL (tránh SQL injection từ prompt).
            - INSERT lỗi thì worker vẫn giữ file ảnh, chỉ log lỗi. Không xóa ảnh người dùng vì lỗi DB.
        """
        return 0

    def get(self, record_id: int) -> HistoryRecord | None:
        """
        Chức năng:
            Lấy một bản ghi (xem chi tiết, hoặc nạp lại params để tạo lại ảnh).

        Hướng dẫn cài đặt:
            1. `SELECT * FROM generations WHERE id = ?`.
            2. Không có thì trả None; có thì `self._row_to_record(row)`.

        Lưu ý kỹ thuật:
            - Không có thêm lưu ý.
        """
        return None

    def search(self, query: HistoryQuery) -> tuple[list[HistoryRecord], int]:
        """
        Chức năng:
            Tìm kiếm + phân trang cho màn hình history. Trả (các bản ghi của trang, tổng số kết quả).

        Hướng dẫn cài đặt:
            1. Dựng mệnh đề WHERE động từ các trường khác None, mọi giá trị đều truyền qua tham số `?`.
            2. `text`: JOIN `generations_fts` với `MATCH ?`. Escape chuỗi người dùng nhập thành
               phrase (bọc trong dấu nháy kép, nhân đôi dấu nháy kép bên trong) để cú pháp FTS không vỡ.
            3. `SELECT COUNT(*)` để lấy tổng, rồi `ORDER BY created_at DESC LIMIT ? OFFSET ?`.
            4. Kẹp giá trị: `page >= 1`, `1 <= page_size <= 200`.

        Lưu ý kỹ thuật:
            - Chuỗi tìm kiếm rỗng hoặc chỉ có khoảng trắng thì coi như không lọc theo text.
        """
        return ([], 0)

    def delete(self, record_id: int) -> HistoryRecord | None:
        """
        Chức năng:
            Xóa bản ghi khỏi DB và trả bản ghi đã xóa, để API xóa tiếp file ảnh/thumbnail qua `OutputStore`.

        Hướng dẫn cài đặt:
            1. `record = self.get(record_id)`. Nếu None thì trả None.
            2. DELETE ở cả `generations` và `generations_fts` trong cùng một transaction.
            3. Trả `record`.

        Lưu ý kỹ thuật:
            - Xóa DB trước, xóa file sau. Nếu xóa file lỗi thì chỉ còn file mồ côi, vô hại.
        """
        return None

    @staticmethod
    def _row_to_record(row: Any) -> HistoryRecord:
        """
        Chức năng:
            Đổi một `sqlite3.Row` thành `HistoryRecord`.

        Hướng dẫn cài đặt:
            1. `json.loads` cột loras_json và params_json; `datetime.fromisoformat(created_at)`.
            2. Đổi `mode`/`family` sang enum tương ứng.

        Lưu ý kỹ thuật:
            - Giá trị enum lạ (dữ liệu cũ) thì raise `ValueError` có kèm id bản ghi.
        """
        return HistoryRecord(id=None, created_at=datetime.now(UTC), mode=GenerationMode.TXT2IMG,
                             prompt="", negative_prompt="", checkpoint="",
                             family=ModelFamily.SD15, width=0, height=0, steps=0, cfg_scale=0.0,
                             seed=0, image_path="", thumb_path="", elapsed_seconds=0.0)
