"""Cheap live preview: project latents to RGB with a fixed linear map (no extra model)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PIL import Image

from imagegen.domain import ModelFamily

if TYPE_CHECKING:
    import torch


def latent_rgb_factors(family: ModelFamily) -> list[list[float]]:
    """
    Chức năng:
        Trả ma trận 4x3 chiếu 4 kênh latent sang RGB cho từng family. `latents_to_preview` dùng nó.

    Hướng dẫn cài đặt:
        1. Trả hằng số đã biết của mỗi family (ComfyUI/A1111 dùng cùng bộ số; tìm "latent_rgb_factors").
           SD15 và SDXL dùng hai ma trận khác nhau.
        2. Kèm bias cho SDXL nếu dùng bộ số có bias (khi đó trả thêm, hoặc tách thành hàm riêng).

    Lưu ý kỹ thuật:
        - Đây chỉ là xấp xỉ màu để xem tiến độ, không phải ảnh thật. Nếu muốn preview đẹp hơn,
          dùng TAESD (tùy chọn, đặt trong models/vae/taesd*).
    """
    return []


def latents_to_preview(latents: torch.Tensor, family: ModelFamily,
                       max_size: int = 256) -> Image.Image:
    """
    Chức năng:
        Đổi latents của step hiện tại thành ảnh preview nhỏ. Generator gọi trong callback,
        mỗi `queue.preview_every_n_steps` step.

    Hướng dẫn cài đặt:
        1. Lấy mẫu đầu tiên `latents[0]` (shape [4, h, w]); `.detach()`.
        2. Tính `rgb = einsum("chw,cr->rhw", latents, factors)` (factors trên cùng device, dtype float32).
        3. Chuẩn hóa `((rgb + 1) / 2).clamp(0, 1) * 255` rồi đổi sang uint8, dạng [h, w, 3].
        4. `.cpu().numpy()` rồi `Image.fromarray(..., "RGB")`.
        5. Thu nhỏ bằng `thumbnail((max_size, max_size))` nếu cần (latent thường chỉ 64-128px,
           nên có thể phải phóng to bằng NEAREST cho dễ nhìn).

    Lưu ý kỹ thuật:
        - Chạy trong `torch.no_grad()`. Tuyệt đối không giữ tham chiếu tới `latents` sau khi xong
          (tránh giữ VRAM).
        - Có lỗi thì trả None ở phía gọi (Generator), không làm hỏng job vì preview.
    """
    return Image.new("RGB", (8, 8))
