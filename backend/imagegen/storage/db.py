"""SQLite connection + schema migrations (stdlib sqlite3)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

MIGRATIONS_DIR = Path(__file__).parent / "migrations"


def connect(db_path: Path) -> sqlite3.Connection:
    """
    Chức năng:
        Mở một kết nối SQLite đã cấu hình chuẩn. `HistoryRepository` gọi hàm này cho mỗi thao tác
        (hoặc mỗi thread).

    Hướng dẫn cài đặt:
        1. `conn = sqlite3.connect(db_path, timeout=10, detect_types=0, check_same_thread=False)`.
        2. `conn.row_factory = sqlite3.Row`.
        3. Chạy `PRAGMA journal_mode=WAL`, `PRAGMA foreign_keys=ON`, `PRAGMA synchronous=NORMAL`.
        4. Trả `conn`.

    Lưu ý kỹ thuật:
        - WAL cho phép API đọc history trong khi worker đang ghi.
        - Mỗi thread dùng kết nối riêng. Không chia sẻ một connection giữa worker thread và event loop.
    """
    return sqlite3.connect(":memory:")


def init_db(db_path: Path) -> int:
    """
    Chức năng:
        Tạo hoặc nâng cấp schema lúc startup (gọi trong lifespan). Trả số migration vừa áp dụng.

    Hướng dẫn cài đặt:
        1. `db_path.parent.mkdir(parents=True, exist_ok=True)`.
        2. `with connect(db_path) as conn: return apply_migrations(conn, MIGRATIONS_DIR)`.

    Lưu ý kỹ thuật:
        - Gọi lặp lại phải an toàn (migration đã chạy thì bỏ qua).
    """
    return 0


def apply_migrations(conn: sqlite3.Connection, migrations_dir: Path) -> int:
    """
    Chức năng:
        Chạy các file `NNN_name.sql` trong storage/migrations/ theo thứ tự, mỗi file đúng một lần.

    Hướng dẫn cài đặt:
        1. Đọc version hiện tại bằng `PRAGMA user_version`.
        2. Liệt kê file *.sql, sắp xếp theo số đầu tên file; chỉ giữ file có số > version hiện tại.
        3. Mỗi file chạy trong transaction: `conn.executescript(sql)`, rồi
           `PRAGMA user_version = N`, rồi commit.
        4. Trả số file đã áp dụng.

    Lưu ý kỹ thuật:
        - Migration đầu tiên (001_initial.sql, tạo khi cài đặt) cần bảng `generations` với các cột:
          id INTEGER PK, created_at TEXT (ISO-8601 UTC), mode, prompt, negative_prompt,
          checkpoint, family, width, height, steps, cfg_scale, seed, strength NULL,
          loras_json, params_json, image_path (tương đối so với outputs/), thumb_path,
          elapsed_seconds. Index trên created_at và checkpoint.
          Thêm bảng FTS5 `generations_fts(prompt, negative_prompt)` để tìm kiếm.
        - Migration lỗi thì rollback và raise. App không được chạy với schema dở dang.
    """
    return 0
