"""Owns the single diffusers pipeline kept in VRAM. Used only from the GPU worker thread."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, cast

from imagegen.config import MemorySettings
from imagegen.domain import CheckpointSpec, ModelFamily

if TYPE_CHECKING:
    from diffusers import AutoencoderKL, DiffusionPipeline


@dataclass(frozen=True, slots=True)
class LoadedModel:
    """What is currently in VRAM. Exposed so the worker/API can report it."""

    checkpoint: CheckpointSpec
    loaded_at: float = field(default_factory=time.time)
    vae_upcast: bool = False


class PipelineManager:
    """Load/unload one checkpoint at a time and hand out txt2img / img2img pipelines.

    Not thread-safe by design: only `jobs.worker.GpuWorker` may call it (CLAUDE.md).
    """

    _configs_dir: Path
    _memory: MemorySettings
    _dtype: str
    _device: str
    _loaded: LoadedModel | None
    _txt2img: DiffusionPipeline | None
    _img2img: DiffusionPipeline | None

    def __init__(self, configs_dir: Path, memory: MemorySettings,
                 dtype: str = "float16", device: str = "cuda") -> None:
        """
        Chức năng:
            Tạo manager rỗng (chưa nạp model). Worker tạo nó một lần lúc khởi động.

        Hướng dẫn cài đặt:
            1. Lưu các tham số vào thuộc tính private.
            2. `_loaded = _txt2img = _img2img = None`.

        Lưu ý kỹ thuật:
            - Không import torch/diffusers ở đây. Import lazy trong `_load_single_file`,
              để app khởi động nhanh và test không cần GPU.
        """
        return None

    @property
    def loaded(self) -> LoadedModel | None:
        """
        Chức năng:
            Cho biết checkpoint nào đang nằm trong VRAM (None nếu chưa nạp).

        Hướng dẫn cài đặt:
            1. `return self._loaded`.

        Lưu ý kỹ thuật:
            - Chỉ đọc. Worker dùng giá trị này để quyết định có phải đổi model hay không.
        """
        return None

    def ensure_loaded(self, checkpoint: CheckpointSpec) -> LoadedModel:
        """
        Chức năng:
            Đảm bảo `checkpoint` đang nằm trong VRAM, đổi model nếu cần. Đây là bước đầu của
            mọi job trong `Generator.generate`.

        Hướng dẫn cài đặt:
            1. Nếu `_loaded` đã cùng `path` và `vae_path` -> trả `_loaded` ngay (không làm gì).
            2. Ngược lại: gọi `self.unload()` TRƯỚC (giữ tối đa 1 checkpoint trong VRAM).
            3. `pipe = self._load_single_file(checkpoint)`.
            4. `apply_memory_policy(pipe, checkpoint.family, self._memory, self._device)`.
            5. Nếu `needs_vae_upcast(...)` thì bật upcast cho VAE.
            6. Lưu `_txt2img = pipe`, `_img2img = None` (tạo lười khi cần),
               `_loaded = LoadedModel(checkpoint, vae_upcast=...)`.
            7. Log thời gian nạp và `vram_report()`.

        Lưu ý kỹ thuật:
            - Nạp thất bại (thiếu config local, file hỏng) thì `unload()` để dọn dở dang,
              rồi raise `ModelLoadError` với thông báo dễ hiểu.
            - `torch.cuda.OutOfMemoryError` lúc nạp: `unload()` + `free_vram()`, raise `OutOfVramError`.
        """
        return LoadedModel(checkpoint=checkpoint)

    def txt2img_pipeline(self) -> DiffusionPipeline:
        """
        Chức năng:
            Trả pipeline txt2img của checkpoint đang nạp.

        Hướng dẫn cài đặt:
            1. Nếu `_txt2img` là None, raise `EngineError("no model loaded")`.
            2. Trả `_txt2img`.

        Lưu ý kỹ thuật:
            - Phía gọi phải gọi `ensure_loaded` trước.
        """
        return cast("DiffusionPipeline", None)  # placeholder

    def img2img_pipeline(self) -> DiffusionPipeline:
        """
        Chức năng:
            Trả pipeline img2img dùng CHUNG weights với pipeline txt2img (không tốn thêm VRAM).

        Hướng dẫn cài đặt:
            1. Nếu `_img2img` là None: `from diffusers import AutoPipelineForImage2Image`,
               rồi `self._img2img = AutoPipelineForImage2Image.from_pipe(self.txt2img_pipeline())`.
            2. Trả `_img2img`.

        Lưu ý kỹ thuật:
            - `from_pipe` dùng lại module và accelerate hooks có sẵn. KHÔNG gọi lại
              `apply_memory_policy` hay `.to()` trên pipeline mới.
            - LoRA adapter nạp trên pipeline txt2img cũng có hiệu lực ở đây (chung UNet).
        """
        return cast("DiffusionPipeline", None)  # placeholder

    def unload(self) -> None:
        """
        Chức năng:
            Gỡ checkpoint khỏi VRAM. Gọi khi đổi model, khi tắt app, hoặc sau OOM nghiêm trọng.

        Hướng dẫn cài đặt:
            1. Nếu có pipeline: gọi `pipe.maybe_free_model_hooks()` (nếu có) để gỡ accelerate hooks.
            2. Gán `_txt2img = _img2img = None`, `_loaded = None` để bỏ mọi tham chiếu.
            3. Gọi `free_vram()`.

        Lưu ý kỹ thuật:
            - Hàm phải gọi lặp lại được an toàn (idempotent) và không raise.
              Bọc trong try/except, log lỗi.
        """
        return None

    def _load_single_file(self, checkpoint: CheckpointSpec) -> DiffusionPipeline:
        """
        Chức năng:
            Nạp một file .safetensors đơn lẻ thành pipeline diffusers, hoàn toàn offline.

        Hướng dẫn cài đặt:
            1. Chọn class: SD15 -> `StableDiffusionPipeline`, SDXL -> `StableDiffusionXLPipeline`.
            2. `config_dir = self._config_dir_for(checkpoint.family)`. Thư mục không tồn tại thì
               raise `ModelLoadError("run scripts/fetch_configs.py once")`.
            3. Nếu có `checkpoint.vae_path` thì `vae = self._load_vae(checkpoint.vae_path)`.
            4. `cls.from_single_file(str(checkpoint.path), config=str(config_dir),
               local_files_only=True, torch_dtype=torch_dtype(self._dtype),
               use_safetensors=True, **({"vae": vae} if vae else {}))`.
            5. Với SD15: truyền thêm `safety_checker=None, requires_safety_checker=False`
               (app chạy local, tránh nạp thêm model).
            6. Trả pipeline (CHƯA chuyển sang GPU; việc đó do `apply_memory_policy` làm).

        Lưu ý kỹ thuật:
            - Không bao giờ để diffusers tải config từ HF Hub: luôn truyền `config=` và `local_files_only=True`.
            - Ở bước này, weights vẫn nằm trong RAM, chưa lên VRAM.
        """
        return cast("DiffusionPipeline", None)  # placeholder

    def _load_vae(self, vae_path: Path) -> AutoencoderKL:
        """
        Chức năng:
            Nạp VAE rời (vd sdxl-vae-fp16-fix) để thay VAE có sẵn trong checkpoint.

        Hướng dẫn cài đặt:
            1. `AutoencoderKL.from_single_file(str(vae_path), torch_dtype=..., local_files_only=True,
               config=<thư mục vae trong config_dir của family>)`.
            2. Trả về đối tượng VAE.

        Lưu ý kỹ thuật:
            - VAE fp16-fix của SDXL chạy fp16 an toàn, không cần upcast.
        """
        return cast("AutoencoderKL", None)  # placeholder

    def _config_dir_for(self, family: ModelFamily) -> Path:
        """
        Chức năng:
            Trả thư mục config diffusers local cho một family (models/configs/sd15 hoặc sdxl).

        Hướng dẫn cài đặt:
            1. `return self._configs_dir / family.value`.

        Lưu ý kỹ thuật:
            - Thư mục do `scripts/fetch_configs.py` tạo một lần lúc cài đặt.
        """
        return Path(".")
