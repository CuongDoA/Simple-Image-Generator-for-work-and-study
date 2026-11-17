"""Output images (outputs/YYYY-MM-DD/), thumbnails (data/thumbs/) and img2img uploads (data/uploads/)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image
from PIL.PngImagePlugin import PngInfo

PNG_PARAMS_KEY = "imagegen"  # tEXt chunk holding the JSON params
ALLOWED_UPLOAD_FORMATS = {"PNG", "JPEG", "WEBP"}
MAX_UPLOAD_BYTES = 20 * 1024 * 1024


class InvalidUploadError(ValueError):
    """Uploaded file is not an allowed image, is too large, or cannot be decoded."""


@dataclass(frozen=True, slots=True)
class SavedImage:
    image_path: str  # relative to outputs/, "/" separators
    thumb_path: str  # relative to thumbs dir
    width: int
    height: int


class OutputStore:
    """All filesystem writes for generated images and uploads."""

    _outputs_dir: Path
    _thumbs_dir: Path
    _uploads_dir: Path

    def __init__(self, outputs_dir: Path, thumbs_dir: Path, uploads_dir: Path) -> None:
        """
        Chức năng:
            Tạo store trỏ vào các thư mục runtime (đã được `ensure_runtime_dirs` tạo sẵn).

        Hướng dẫn cài đặt:
            1. Lưu ba đường dẫn.

        Lưu ý kỹ thuật:
            - Không I/O ở đây.
        """
        return None

    def save_image(self, image: Image.Image, params: dict[str, Any], created_at: datetime,
                   job_id: str) -> SavedImage:
        """
        Chức năng:
            Lưu ảnh kết quả kèm params trong PNG, và tạo thumbnail. Worker gọi sau khi engine trả ảnh,
            trước khi ghi history.

        Hướng dẫn cài đặt:
            1. `day_dir = self._outputs_dir / created_at.strftime("%Y-%m-%d")`; mkdir(parents, exist_ok).
            2. Tên file: `f"{created_at:%H%M%S}_{job_id[:8]}.png"`.
            3. Ghi ra file tạm `.png.tmp`: `image.save(tmp, "PNG", pnginfo=self.build_png_info(params))`,
               rồi `tmp.replace(final)` (ghi kiểu atomic).
            4. `self.make_thumbnail(image, <thumbs>/<cùng tên>.webp)`.
            5. Trả `SavedImage` với các đường dẫn tương đối, dạng posix.

        Lưu ý kỹ thuật:
            - Không ghi đè file đã có. Nếu trùng tên thì thêm hậu tố "_1", "_2", ...
            - Đĩa đầy/lỗi I/O: raise `OSError` để worker đánh dấu job failed.
        """
        return SavedImage(image_path="", thumb_path="", width=0, height=0)

    def make_thumbnail(self, image: Image.Image, dest: Path, size: int = 256) -> Path:
        """
        Chức năng:
            Tạo ảnh thu nhỏ cho lưới history (tải nhanh hơn PNG gốc nhiều lần).

        Hướng dẫn cài đặt:
            1. `thumb = image.copy()`; `thumb.thumbnail((size, size), Image.Resampling.LANCZOS)`.
            2. `thumb.save(dest, "WEBP", quality=80)`; trả `dest`.

        Lưu ý kỹ thuật:
            - Dùng `copy()`, không sửa ảnh gốc.
        """
        return dest

    @staticmethod
    def build_png_info(params: dict[str, Any]) -> PngInfo:
        """
        Chức năng:
            Nhúng params vào PNG để ảnh tự mang thông số (kéo-thả lại vào app để tạo lại).

        Hướng dẫn cài đặt:
            1. `info = PngInfo()`; `info.add_text(PNG_PARAMS_KEY, json.dumps(params, ensure_ascii=False))`.
            2. Tùy chọn: thêm chunk "parameters" theo định dạng A1111, để tool khác đọc được.

        Lưu ý kỹ thuật:
            - `params` không được chứa đường dẫn tuyệt đối (engine đã lọc sẵn, kiểm tra lại cho chắc).
        """
        return PngInfo()

    @staticmethod
    def read_png_params(path: Path) -> dict[str, Any] | None:
        """
        Chức năng:
            Đọc params từ một PNG do app tạo ra (dùng cho tính năng "tạo lại từ ảnh" sau này).

        Hướng dẫn cài đặt:
            1. `with Image.open(path) as im: raw = im.text.get(PNG_PARAMS_KEY)`.
            2. Không có thì trả None; có thì `json.loads(raw)`. JSON lỗi thì cũng trả None.

        Lưu ý kỹ thuật:
            - Không tin dữ liệu đọc được. Phía gọi phải validate lại qua schema API trước khi dùng.
        """
        return None

    def save_upload(self, data: bytes, original_name: str) -> Path:
        """
        Chức năng:
            Lưu ảnh đầu vào img2img mà người dùng upload. API gọi hàm này trước khi tạo job.

        Hướng dẫn cài đặt:
            1. `len(data) > MAX_UPLOAD_BYTES` -> raise `InvalidUploadError`.
            2. `Image.open(io.BytesIO(data))`; `im.verify()`; rồi mở lại để kiểm tra
               `im.format in ALLOWED_UPLOAD_FORMATS`.
            3. Tên file lưu: `uuid4().hex + ".png"`. KHÔNG dùng `original_name`
               (tránh path traversal và ký tự lạ).
            4. Lưu lại thành PNG RGB (bỏ EXIF/metadata). Trả đường dẫn tuyệt đối.

        Lưu ý kỹ thuật:
            - Đặt `Image.MAX_IMAGE_PIXELS` hợp lý để chặn decompression bomb; bắt `Image.DecompressionBombError`.
            - `original_name` chỉ dùng để log.
        """
        return self._uploads_dir

    def delete_image(self, image_path: str, thumb_path: str) -> None:
        """
        Chức năng:
            Xóa file ảnh + thumbnail khi người dùng xóa một mục history.

        Hướng dẫn cài đặt:
            1. `p = self.resolve_output(image_path)`; `p.unlink(missing_ok=True)`.
            2. Làm tương tự với thumbnail trong `_thumbs_dir`.

        Lưu ý kỹ thuật:
            - Luôn đi qua `resolve_output` để không bao giờ xóa file nằm ngoài outputs/.
        """
        return None

    def resolve_output(self, relative_path: str) -> Path:
        """
        Chức năng:
            Đổi đường dẫn tương đối (từ DB) sang đường dẫn tuyệt đối an toàn trong outputs/.

        Hướng dẫn cài đặt:
            1. `p = (self._outputs_dir / relative_path).resolve()`.
            2. Nếu `p` không nằm trong `self._outputs_dir.resolve()` (`p.is_relative_to(...)` sai),
               raise `ValueError("path escapes outputs/")`.
            3. Trả `p`.

        Lưu ý kỹ thuật:
            - Chống path traversal ("../../.."), kể cả khi DB bị sửa tay.
        """
        return self._outputs_dir
