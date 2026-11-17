"""Engine facade: the single entry point the GPU worker calls."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast

from PIL import Image

from imagegen.domain import (
    GenerationMode,
    GenerationOutput,
    GenerationRequest,
    ProgressCallback,
)
from imagegen.engine.lora import LoraController
from imagegen.engine.pipeline_manager import PipelineManager

if TYPE_CHECKING:
    import torch
    from diffusers import DiffusionPipeline


class Generator:
    """txt2img / img2img on top of PipelineManager + LoraController."""

    _manager: PipelineManager
    _lora: LoraController
    _preview_every: int
    _vae_tiling_above_px: int

    def __init__(self, manager: PipelineManager, lora: LoraController,
                 preview_every: int = 2, vae_tiling_above_px: int = 1024) -> None:
        """
        Chức năng:
            Gắn kết các thành phần engine. Worker tạo một instance duy nhất.

        Hướng dẫn cài đặt:
            1. Lưu các tham số vào thuộc tính private.

        Lưu ý kỹ thuật:
            - Không chạm GPU ở đây.
        """
        return None

    def generate(self, request: GenerationRequest,
                 on_step: ProgressCallback) -> GenerationOutput:
        """
        Chức năng:
            Điểm vào duy nhất của engine: worker gọi hàm này cho mỗi job. Hàm điều phối việc
            nạp model, LoRA, rồi chuyển sang txt2img hoặc img2img.

        Hướng dẫn cài đặt:
            1. `before = self._manager.loaded`; `loaded = self._manager.ensure_loaded(request.checkpoint)`.
               Nếu checkpoint đổi (khác `before`) thì `self._lora.reset()`.
            2. Chọn pipeline: `txt2img_pipeline()` hoặc `img2img_pipeline()` theo `request.mode`.
            3. `self._lora.apply(pipe, request.loras, request.checkpoint.family)`.
            4. `configure_vae_tiling(pipe, request.width, request.height, self._vae_tiling_above_px)`.
            5. `seed = self._resolve_seed(request.seed)`; `t0 = time.perf_counter()`.
            6. Gọi `self._run_txt2img(...)` hoặc `self._run_img2img(...)`.
            7. Trả `GenerationOutput(image, seed, self.build_metadata(request, seed), elapsed)`.

        Lưu ý kỹ thuật:
            - Bắt `torch.cuda.OutOfMemoryError`: bỏ mọi tham chiếu tensor, `free_vram()`, rồi
              raise `OutOfVramError` (dùng `from None` để traceback không giữ tensor).
            - `GenerationCancelled` được để nguyên cho worker xử lý.
            - Toàn bộ chạy trong `torch.inference_mode()`.
        """
        return GenerationOutput(image=Image.new("RGB", (8, 8)), seed=0, metadata={},
                                elapsed_seconds=0.0)

    def _run_txt2img(self, pipe: DiffusionPipeline, request: GenerationRequest,
                     seed: int, on_step: ProgressCallback) -> Image.Image:
        """
        Chức năng:
            Gọi pipeline txt2img với tham số của job, trả ảnh PIL.

        Hướng dẫn cài đặt:
            1. `generator = self._torch_generator(seed)`.
            2. `pipe(prompt=..., negative_prompt=..., width=..., height=...,
               num_inference_steps=request.steps, guidance_scale=request.cfg_scale,
               generator=generator, callback_on_step_end=self._make_step_callback(on_step, request),
               callback_on_step_end_tensor_inputs=["latents"])`.
            3. Trả `result.images[0]`.

        Lưu ý kỹ thuật:
            - SDXL: diffusers tự xử lý `prompt_2` và `original_size`. Mặc định để giống `prompt`.
            - Prompt dài hơn 77 token bị cắt; hỗ trợ prompt dài là việc của plan sau.
        """
        return Image.new("RGB", (8, 8))

    def _run_img2img(self, pipe: DiffusionPipeline, request: GenerationRequest,
                     seed: int, on_step: ProgressCallback) -> Image.Image:
        """
        Chức năng:
            Gọi pipeline img2img với ảnh đầu vào từ data/uploads.

        Hướng dẫn cài đặt:
            1. Mở `request.init_image_path` bằng PIL, `.convert("RGB")`, resize về
               (request.width, request.height) bằng LANCZOS. Hai chiều phải là bội của 8.
            2. Gọi `pipe(prompt=..., image=init, strength=request.strength, ...)` với cùng
               callback/generator như txt2img.
            3. Trả `result.images[0]`.

        Lưu ý kỹ thuật:
            - Số step thật chạy = `int(steps * strength)`. Callback phải dùng tổng step thật này
              (xem `_make_step_callback`) để thanh tiến độ không dừng sớm.
            - Thiếu `init_image_path`, hoặc file không mở được, thì raise `EngineError`.
        """
        return Image.new("RGB", (8, 8))

    def _make_step_callback(self, on_step: ProgressCallback,
                            request: GenerationRequest) -> Callable[..., dict[str, Any]]:
        """
        Chức năng:
            Tạo hàm `callback_on_step_end` cho diffusers. Hàm này nối từng step của diffusers với
            `ProgressCallback` của worker (tiến độ, preview, hủy job).

        Hướng dẫn cài đặt:
            1. `total = request.steps` (img2img: `max(1, int(request.steps * request.strength))`).
            2. Trả closure `cb(pipe, step_index, timestep, callback_kwargs) -> dict`:
               a. `step = step_index + 1`.
               b. Nếu `step % self._preview_every == 0`: `preview = latents_to_preview(
                  callback_kwargs["latents"], family)` (bọc try/except; lỗi thì None).
               c. `keep_going = on_step(StepInfo(step, total, preview))`.
               d. Nếu `not keep_going`: đặt `pipe._interrupt = True`, rồi ghi nhận để
                  `generate` raise `GenerationCancelled` sau khi pipeline trả về.
               e. Trả `callback_kwargs` (diffusers bắt buộc).

        Lưu ý kỹ thuật:
            - Callback chạy trên GPU worker thread. Không làm I/O nặng ở đây, chỉ gọi `on_step`.
            - `pipe._interrupt` là cơ chế hủy chính thức của diffusers (pipeline thoát vòng lặp sạch).
        """
        def _placeholder(*args: Any, **kwargs: Any) -> dict[str, Any]:
            return {}

        return _placeholder

    @staticmethod
    def _resolve_seed(seed: int | None) -> int:
        """
        Chức năng:
            Chọn seed thật cho job. Seed luôn được ghi vào metadata để tạo lại được ảnh.

        Hướng dẫn cài đặt:
            1. `seed` khác None và >= 0 thì trả nguyên `seed`.
            2. Ngược lại trả `secrets.randbelow(2**32)`.

        Lưu ý kỹ thuật:
            - Giới hạn trong 32-bit để UI/JSON hiển thị an toàn.
        """
        return 0

    @staticmethod
    def _torch_generator(seed: int) -> torch.Generator:
        """
        Chức năng:
            Tạo `torch.Generator` có seed để kết quả lặp lại được.

        Hướng dẫn cài đặt:
            1. `return torch.Generator(device="cpu").manual_seed(seed)`.

        Lưu ý kỹ thuật:
            - Dùng generator trên CPU: kết quả giống nhau dù có hay không cpu offload,
              và đúng khuyến nghị của diffusers khi dùng offload.
        """
        return cast("torch.Generator", None)  # placeholder

    @staticmethod
    def build_metadata(request: GenerationRequest, seed: int) -> dict[str, Any]:
        """
        Chức năng:
            Gom mọi tham số cần để tạo lại ảnh. Kết quả được nhúng vào PNG và lưu vào SQLite
            (storage nhận dict này từ worker).

        Hướng dẫn cài đặt:
            1. Trả dict: mode, prompt, negative_prompt, width, height, steps, cfg_scale, seed,
               checkpoint (tên file + family), vae (tên file hoặc None),
               loras [{name, weight}], strength (chỉ img2img), app version.
            2. Đường dẫn chỉ lưu tên file (`path.name`), không lưu đường dẫn tuyệt đối.

        Lưu ý kỹ thuật:
            - Không lưu đường dẫn tuyệt đối: ảnh chia sẻ ra ngoài sẽ lộ cấu trúc thư mục máy bạn.
            - Mọi giá trị phải serialize được bằng JSON.
        """
        return {}

    @property
    def mode_supported(self) -> tuple[GenerationMode, ...]:
        """
        Chức năng:
            Liệt kê các mode engine hỗ trợ, để API kiểm tra request sớm.

        Hướng dẫn cài đặt:
            1. `return (GenerationMode.TXT2IMG, GenerationMode.IMG2IMG)`.

        Lưu ý kỹ thuật:
            - Sau này thêm inpainting thì chỉ cần thêm vào đây.
        """
        return (GenerationMode.TXT2IMG, GenerationMode.IMG2IMG)
