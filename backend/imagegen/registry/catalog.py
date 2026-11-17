"""Catalog of weight files in models/: checkpoints, LoRAs, VAEs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from threading import Lock

from imagegen.config import PathSettings
from imagegen.domain import CheckpointSpec, LoraSpec, ModelFamily
from imagegen.registry.safetensors_header import WeightKind


class WeightNotFoundError(LookupError):
    """No catalog entry with the requested id (or the file disappeared from disk)."""


class FamilyMismatchError(ValueError):
    """A LoRA does not belong to the same family as the selected checkpoint."""


@dataclass(frozen=True, slots=True)
class WeightEntry:
    id: str  # stable id: relative path from its kind's folder, using "/" separators
    name: str  # display name (file stem)
    kind: WeightKind
    family: ModelFamily | None
    path: Path
    size_bytes: int
    modified_at: float  # st_mtime


class ModelRegistry:
    """In-memory catalog of models/ rebuilt by `scan()`. Thread-safe for reads during a rescan."""

    _paths: PathSettings
    _entries: dict[str, WeightEntry]
    _lock: Lock

    def __init__(self, paths: PathSettings) -> None:
        """
        Chức năng:
            Khởi tạo registry rỗng. Được tạo một lần trong lifespan và gắn vào `app.state.registry`.

        Hướng dẫn cài đặt:
            1. Lưu `paths`.
            2. Khởi tạo `_entries = {}` và `_lock = threading.Lock()`.
            3. Không quét ở đây; lifespan sẽ gọi `scan()` sau khi tạo thư mục runtime.

        Lưu ý kỹ thuật:
            - Hàm khởi tạo phải rẻ, không I/O (để test dễ).
        """
        return None

    def scan(self) -> list[WeightEntry]:
        """
        Chức năng:
            Quét lại checkpoints/, loras/, vae/ và thay toàn bộ catalog. Được gọi lúc startup
            và từ endpoint `POST /api/models/rescan`.

        Hướng dẫn cài đặt:
            1. Với mỗi thư mục, dùng `rglob("*.safetensors")`, sắp xếp theo đường dẫn.
            2. Với mỗi file: `read_header` -> `detect_kind` -> `detect_family`.
               Bỏ qua file có kind không khớp thư mục chứa nó (vd LoRA nằm trong checkpoints/), log cảnh báo.
            3. Tạo `WeightEntry` với `id = self._make_id(kind, path)`, size và mtime từ `path.stat()`.
            4. Dựng dict mới hoàn chỉnh, rồi mới thay `_entries` (giữ `_lock`), để người đọc
               không bao giờ thấy catalog dở dang.
            5. Trả về danh sách entry mới.

        Lưu ý kỹ thuật:
            - File lỗi (`InvalidWeightFileError`) chỉ log rồi bỏ qua, không làm hỏng cả lần quét.
            - File .ckpt/.pt: log "unsupported, convert to safetensors", không đọc.
            - Hàm chạy chặn (I/O). Khi gọi từ async route, chạy qua `run_in_threadpool`.
        """
        return []

    def list_entries(self, kind: WeightKind | None = None,
                     family: ModelFamily | None = None) -> list[WeightEntry]:
        """
        Chức năng:
            Trả về các entry đã lọc, cho endpoint `/api/models` và `/api/loras`.

        Hướng dẫn cài đặt:
            1. Chụp `list(self._entries.values())` trong `_lock`.
            2. Lọc theo `kind` và `family` nếu được truyền.
            3. Sắp xếp theo `name` (không phân biệt hoa thường).

        Lưu ý kỹ thuật:
            - Khi lọc theo family, chỉ giữ entry có family trùng khớp; entry family=None bị loại.
        """
        return []

    def get(self, entry_id: str) -> WeightEntry | None:
        """
        Chức năng:
            Tra một entry theo id. Trả None nếu không có.

        Hướng dẫn cài đặt:
            1. `return self._entries.get(entry_id)`, đọc trong `_lock`.

        Lưu ý kỹ thuật:
            - Không chuẩn hóa id ở đây; id luôn dùng "/" vì do `_make_id` tạo ra.
        """
        return None

    def resolve_checkpoint(self, checkpoint_id: str, vae_id: str | None = None) -> CheckpointSpec:
        """
        Chức năng:
            Đổi id checkpoint mà UI gửi lên thành `CheckpointSpec` (đường dẫn thật + family)
            để đưa vào job. Endpoint generate gọi hàm này TRƯỚC khi enqueue.

        Hướng dẫn cài đặt:
            1. `entry = self.get(checkpoint_id)`. Raise `WeightNotFoundError` nếu entry None,
               không phải CHECKPOINT, hoặc `entry.path` không còn tồn tại.
            2. Nếu `entry.family` là None, raise `ValueError("cannot detect model family")`.
            3. VAE: nếu có `vae_id` thì resolve rồi dùng. Nếu không, với SDXL thì dùng
               `self.find_default_vae(ModelFamily.SDXL)` (fp16-fix); với SD1.5 thì để None.
            4. Trả về `CheckpointSpec(path, family, vae_path)`.

        Lưu ý kỹ thuật:
            - Đây là nơi duy nhất id được dịch sang path. Engine không bao giờ import registry.
        """
        return CheckpointSpec(path=Path("."), family=ModelFamily.SD15)

    def resolve_lora(self, lora_id: str, weight: float, family: ModelFamily) -> LoraSpec:
        """
        Chức năng:
            Đổi id LoRA + trọng số thành `LoraSpec`, đồng thời chặn LoRA lệch dòng ngay ở
            bước validate request (lỗi 4xx thay vì để job hỏng trên GPU).

        Hướng dẫn cài đặt:
            1. Lấy entry; raise `WeightNotFoundError` nếu không tồn tại hoặc không phải LORA.
            2. Nếu `entry.family` khác None và khác `family`, raise `FamilyMismatchError`
               với cả hai tên family trong thông báo.
            3. Nếu `entry.family` là None: cho qua và log cảnh báo (engine sẽ báo lỗi nếu load thất bại).
            4. Trả về `LoraSpec(path, name=entry.name, family=family, weight=weight)`.

        Lưu ý kỹ thuật:
            - Giới hạn weight (vd -2..2) được validate ở schema API, không phải ở đây.
        """
        return LoraSpec(path=Path("."), name="", family=family, weight=weight)

    def find_default_vae(self, family: ModelFamily) -> Path | None:
        """
        Chức năng:
            Tìm VAE mặc định cho một family. Cần nhất cho SDXL fp16 (sdxl-vae-fp16-fix)
            để tránh ảnh đen/NaN.

        Hướng dẫn cài đặt:
            1. Lọc các entry kind VAE.
            2. Với SDXL: ưu tiên tên chứa "fp16-fix" (không phân biệt hoa thường).
            3. Không có thì trả None. Khi đó engine sẽ upcast VAE lên fp32 (xem `engine.memory`).

        Lưu ý kỹ thuật:
            - SD1.5 mặc định dùng VAE có sẵn trong checkpoint, nên trả None.
        """
        return None

    @staticmethod
    def _make_id(kind: WeightKind, relative_path: Path) -> str:
        """
        Chức năng:
            Tạo id ổn định, dễ đọc cho một file. Id này được lưu vào history, nên phải
            giữ nguyên giữa các lần quét.

        Hướng dẫn cài đặt:
            1. `return f"{kind.value}:{relative_path.as_posix()}"`, trong đó `relative_path`
               tính từ thư mục của kind (vd "lora:characters/foo.safetensors").

        Lưu ý kỹ thuật:
            - Dùng `as_posix()` để id giống nhau trên mọi hệ điều hành.
        """
        return ""
