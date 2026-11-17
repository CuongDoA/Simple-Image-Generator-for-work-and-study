"""Application settings: config/settings.toml + config/settings.local.toml.

Default values below mirror config/settings.toml so `Settings()` is always a valid object.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class ServerSettings:
    host: str = "127.0.0.1"
    port: int = 7860


@dataclass(slots=True)
class PathSettings:
    """All paths are absolute after `load_settings` (resolved from the project root)."""

    checkpoints: Path = Path("models/checkpoints")
    loras: Path = Path("models/loras")
    vae: Path = Path("models/vae")
    configs: Path = Path("models/configs")
    database: Path = Path("data/imagegen.db")
    uploads: Path = Path("data/uploads")
    thumbs: Path = Path("data/thumbs")
    outputs: Path = Path("outputs")


@dataclass(slots=True)
class RuntimeSettings:
    offline: bool = True
    device: str = "cuda"
    dtype: str = "float16"


@dataclass(slots=True)
class MemorySettings:
    vae_slicing: bool = True
    vae_tiling_above_px: int = 1024
    sd15_cpu_offload: bool = False
    sdxl_cpu_offload: bool = True
    sequential_offload: bool = False
    max_pixels: int = 1536 * 1024


@dataclass(slots=True)
class FamilyDefaults:
    width: int = 512
    height: int = 512
    steps: int = 25
    cfg: float = 7.0


@dataclass(slots=True)
class QueueSettings:
    max_pending: int = 20
    preview_every_n_steps: int = 2


@dataclass(slots=True)
class Settings:
    root: Path = Path(".")
    server: ServerSettings = field(default_factory=ServerSettings)
    paths: PathSettings = field(default_factory=PathSettings)
    runtime: RuntimeSettings = field(default_factory=RuntimeSettings)
    memory: MemorySettings = field(default_factory=MemorySettings)
    defaults_sd15: FamilyDefaults = field(default_factory=FamilyDefaults)
    defaults_sdxl: FamilyDefaults = field(
        default_factory=lambda: FamilyDefaults(width=1024, height=1024, steps=30, cfg=6.0)
    )
    queue: QueueSettings = field(default_factory=QueueSettings)


def project_root() -> Path:
    """
    Chức năng:
        Trả về thư mục gốc của dự án (D:\\ImageGen). Mọi đường dẫn tương đối trong
        settings.toml được tính từ đây. Được `load_settings` gọi khi không truyền root.

    Hướng dẫn cài đặt:
        1. Lấy `Path(__file__).resolve()`.
        2. Đi lên các thư mục cha (backend/imagegen/config.py -> 3 cấp) tới thư mục chứa
           `config/settings.toml`.
        3. Nếu không tìm thấy, raise `FileNotFoundError` kèm đường dẫn đã thử.

    Lưu ý kỹ thuật:
        - Không dựa vào `os.getcwd()`, vì uvicorn/pytest có thể chạy từ thư mục khác.
        - Dùng pathlib, không nối chuỗi với "\\".
    """
    return Path(".")


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """
    Chức năng:
        Gộp đệ quy hai dict TOML: giá trị trong `override` (settings.local.toml) đè lên
        `base` (settings.toml). Bước phụ trợ của `load_settings`.

    Hướng dẫn cài đặt:
        1. Tạo bản sao nông của `base`.
        2. Với mỗi key trong `override`: nếu cả hai bên đều là dict thì gọi đệ quy,
           ngược lại thì gán thẳng giá trị của `override`.
        3. Trả về dict mới, không sửa hai dict đầu vào.

    Lưu ý kỹ thuật:
        - List được thay thế toàn bộ, không nối thêm.
    """
    return {}


def load_settings(root: Path | None = None) -> Settings:
    """
    Chức năng:
        Đọc config/settings.toml (+ settings.local.toml nếu có) và tạo `Settings`.
        Đây là bước đầu tiên của `create_app`; mọi module khác nhận `Settings` từ đây.

    Hướng dẫn cài đặt:
        1. `root = root or project_root()`.
        2. Đọc `config/settings.toml` bằng `tomllib.load` (mở file ở chế độ "rb").
        3. Nếu có `config/settings.local.toml`, đọc rồi `deep_merge` vào.
        4. Map từng bảng TOML sang dataclass tương ứng: [server], [paths], [runtime],
           [memory], [defaults.sd15], [defaults.sdxl], [queue].
        5. Chuyển mọi giá trị trong [paths] thành `(root / value).resolve()`.
        6. Validate: port trong khoảng 1-65535, max_pixels > 0, dtype thuộc
           {"float16", "bfloat16", "float32"}. Sai thì raise `ValueError` với thông báo rõ.

    Lưu ý kỹ thuật:
        - Không đổi host mặc định 127.0.0.1. Nếu người dùng tự đặt 0.0.0.0 trong file
          local thì chấp nhận, nhưng ghi log cảnh báo.
        - Key không biết thì log cảnh báo, không raise (dễ nâng cấp config).
    """
    return Settings()


def apply_offline_env(settings: Settings) -> None:
    """
    Chức năng:
        Bật chế độ offline cho HuggingFace TRƯỚC khi bất kỳ module nào import
        diffusers/transformers. Được gọi sớm nhất trong `create_app` / `run`.

    Hướng dẫn cài đặt:
        1. Nếu `settings.runtime.offline` là True: đặt `os.environ["HF_HUB_OFFLINE"] = "1"`,
           `TRANSFORMERS_OFFLINE = "1"`, `HF_HUB_DISABLE_TELEMETRY = "1"`,
           `DIFFUSERS_NO_ADVISORY_WARNINGS = "1"`.
        2. Dùng `os.environ.setdefault` để người dùng vẫn ghi đè được từ shell.

    Lưu ý kỹ thuật:
        - huggingface_hub đọc biến này lúc import, nên gọi sau khi đã import diffusers
          là quá muộn. Kiểm tra `"diffusers" in sys.modules`; nếu đã import rồi thì log cảnh báo.
    """
    return None


def ensure_runtime_dirs(settings: Settings) -> None:
    """
    Chức năng:
        Tạo mọi thư mục runtime (data/, uploads, thumbs, outputs, models/*). Cần làm vậy vì
        data/ và outputs/ bị gitignore hoàn toàn (CLAUDE.md). Gọi trong lifespan startup.

    Hướng dẫn cài đặt:
        1. Với mỗi path thư mục trong `settings.paths` (bỏ qua `database` vì đó là file):
           `path.mkdir(parents=True, exist_ok=True)`.
        2. Với `database`: `settings.paths.database.parent.mkdir(parents=True, exist_ok=True)`.

    Lưu ý kỹ thuật:
        - Nếu một path đã tồn tại nhưng là file chứ không phải thư mục, raise
          `NotADirectoryError` để báo cấu hình sai sớm.
    """
    return None
