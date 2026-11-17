"""LoRA adapters via diffusers + peft. Keeps loaded adapters cached across jobs."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from imagegen.domain import LoraSpec, ModelFamily

if TYPE_CHECKING:
    from diffusers import DiffusionPipeline


class LoraController:
    """Tracks which LoRA files are loaded as adapters on the current pipeline."""

    _loaded: dict[Path, str]  # file path -> adapter name

    def __init__(self) -> None:
        """
        Chức năng:
            Tạo controller rỗng. Mỗi lần đổi checkpoint, Generator gọi `reset()`.

        Hướng dẫn cài đặt:
            1. `_loaded = {}`.

        Lưu ý kỹ thuật:
            - Adapter gắn với pipeline cụ thể, nên đổi checkpoint thì cache mất hiệu lực.
        """
        return None

    def apply(self, pipe: DiffusionPipeline, loras: list[LoraSpec],
              family: ModelFamily) -> list[str]:
        """
        Chức năng:
            Kích hoạt đúng bộ LoRA của job hiện tại với trọng số của job. Chạy sau
            `ensure_loaded`, trước khi gọi pipeline.

        Hướng dẫn cài đặt:
            1. Nếu `loras` rỗng: `self.disable(pipe)` rồi trả [].
            2. Với mỗi LoRA: `self.check_compatible(lora, family)`.
            3. LoRA chưa có trong `_loaded`: `pipe.load_lora_weights(str(lora.path.parent),
               weight_name=lora.path.name, adapter_name=name)`, rồi lưu vào `_loaded`.
            4. `pipe.set_adapters([names...], adapter_weights=[weights...])`. Chỉ các adapter
               của job này được bật; adapter khác vẫn nạp nhưng bị tắt.
            5. Trả danh sách adapter name đang bật.

        Lưu ý kỹ thuật:
            - Nạp LoRA lỗi (key không khớp UNet) -> raise `IncompatibleLoraError(lora.name)`.
            - Cache có thể làm phình RAM/VRAM. Nếu số adapter đã nạp > 8 thì
              `pipe.delete_adapters(...)` các adapter ít dùng nhất.
            - Với cpu offload, LoRA đi theo UNet. Không gọi `.to()`.
        """
        return []

    def disable(self, pipe: DiffusionPipeline) -> None:
        """
        Chức năng:
            Tắt mọi LoRA cho job không dùng LoRA (vẫn giữ trong cache để dùng lại).

        Hướng dẫn cài đặt:
            1. Nếu `_loaded` không rỗng: `pipe.disable_lora()`.

        Lưu ý kỹ thuật:
            - Gọi `pipe.enable_lora()` trước lần `set_adapters` tiếp theo (đặt trong `apply`).
        """
        return None

    def reset(self) -> None:
        """
        Chức năng:
            Xóa cache adapter khi pipeline bị gỡ hoặc thay mới.

        Hướng dẫn cài đặt:
            1. `_loaded.clear()`.

        Lưu ý kỹ thuật:
            - Không cần gọi `unload_lora_weights` vì pipeline cũ đã bị hủy cả khối.
        """
        return None

    @staticmethod
    def check_compatible(lora: LoraSpec, family: ModelFamily) -> None:
        """
        Chức năng:
            Lớp kiểm tra cuối (registry đã kiểm tra một lần ở API) để không bao giờ nạp
            LoRA SD1.5 vào SDXL hay ngược lại.

        Hướng dẫn cài đặt:
            1. Nếu `lora.family != family`, raise `IncompatibleLoraError` kèm tên LoRA và hai family.

        Lưu ý kỹ thuật:
            - Hàm thuần, không I/O. Dễ unit test.
        """
        return None

    @staticmethod
    def adapter_name(lora: LoraSpec) -> str:
        """
        Chức năng:
            Tạo tên adapter hợp lệ cho peft từ tên file LoRA.

        Hướng dẫn cài đặt:
            1. Thay mọi ký tự không thuộc [A-Za-z0-9_] bằng "_".
            2. Thêm hậu tố là 8 ký tự hex đầu của `hashlib.sha1(str(lora.path).encode())`,
               để hai file trùng tên ở hai thư mục khác nhau không đụng nhau.

        Lưu ý kỹ thuật:
            - Tên adapter của peft không được chứa dấu "."; nếu chứa sẽ lỗi khi set_adapters.
        """
        return ""
