"""Read safetensors headers (without loading tensors) to classify weight files."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Any

from imagegen.domain import ModelFamily


class WeightKind(StrEnum):
    CHECKPOINT = "checkpoint"
    LORA = "lora"
    VAE = "vae"
    UNKNOWN = "unknown"


class InvalidWeightFileError(ValueError):
    """The file is not a readable safetensors file."""


MAX_HEADER_BYTES = 100 * 1024 * 1024  # reject absurd header sizes (corrupt/malicious files)


def read_header(path: Path) -> dict[str, Any]:
    """
    Chức năng:
        Đọc phần JSON header của một file .safetensors mà không nạp tensor nào vào RAM.
        `ModelRegistry.scan` gọi hàm này cho mọi file trong models/ để phân loại.

    Hướng dẫn cài đặt:
        1. Mở file ở chế độ "rb" rồi đọc 8 byte đầu: `n = int.from_bytes(b, "little")`.
        2. Nếu `n <= 0` hoặc `n > MAX_HEADER_BYTES`, raise `InvalidWeightFileError`.
        3. Đọc tiếp `n` byte và `json.loads` (decode utf-8).
        4. Trả về dict: key là tên tensor -> {"dtype", "shape", "data_offsets"};
           riêng key "__metadata__" (nếu có) chứa metadata dạng chuỗi.

    Lưu ý kỹ thuật:
        - Không dùng `safetensors.safe_open` ở đây: hàm này phải nhanh, không cần torch.
        - Chỉ hỗ trợ .safetensors. Không bao giờ mở .ckpt/.pt (pickle có thể chạy code tùy ý).
        - Bắt `OSError`, `json.JSONDecodeError`, `UnicodeDecodeError` rồi bọc lại thành
          `InvalidWeightFileError(path)`.
    """
    return {}


def detect_kind(header: dict[str, Any]) -> WeightKind:
    """
    Chức năng:
        Xác định file là checkpoint đầy đủ, LoRA hay VAE, dựa vào tên các tensor.

    Hướng dẫn cài đặt:
        1. `keys = [k for k in header if k != "__metadata__"]`.
        2. LoRA: có key chứa "lora_up"/"lora_down" (kohya) hoặc "lora_A"/"lora_B" (peft),
           hoặc "__metadata__" có "ss_network_module".
        3. Checkpoint: có cả nhóm UNet ("model.diffusion_model.") lẫn VAE
           ("first_stage_model.") hoặc text encoder ("cond_stage_model." / "conditioner.").
        4. VAE riêng: chỉ có key encoder/decoder dạng "encoder."/"decoder."
           (hoặc "first_stage_model." mà không có UNet).
        5. Không khớp nhóm nào thì trả `WeightKind.UNKNOWN`.

    Lưu ý kỹ thuật:
        - Chỉ xét tiền tố của key, không đọc shape, để chạy nhanh với header hàng nghìn key.
    """
    return WeightKind.UNKNOWN


def detect_family(header: dict[str, Any], kind: WeightKind) -> ModelFamily | None:
    """
    Chức năng:
        Xác định dòng model SD1.5 hay SDXL cho checkpoint/LoRA. Kết quả dùng để chọn config
        offline, kích thước mặc định và để chặn LoRA lệch dòng.

    Hướng dẫn cài đặt:
        1. Checkpoint: có "conditioner.embedders.1." (OpenCLIP bigG) -> SDXL;
           có "cond_stage_model.transformer." -> SD15.
        2. LoRA kohya: key bắt đầu "lora_te2_" hoặc "lora_unet_input_blocks_" / "lora_unet_output_blocks_"
           kiểu SDXL -> SDXL; "lora_te_" + "lora_unet_down_blocks_" -> SD15.
           Nếu không chắc, xét shape của một tensor cross-attention: chiều context 2048 -> SDXL,
           768 -> SD15.
        3. Thử "__metadata__"["ss_base_model_version"] (vd "sdxl_base_v1-0") nếu có.
        4. VAE: trả None (VAE dùng chung theo family, do người dùng chọn).
        5. Không xác định được thì trả None. Registry sẽ đánh dấu file là "unknown family".

    Lưu ý kỹ thuật:
        - Pony/Illustrious là SDXL; không tạo family riêng.
    """
    return None
