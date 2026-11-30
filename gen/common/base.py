"""The shared contract every generative model implements (see CLAUDE.md, "The shared contract")."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar, Literal

import torch
from torch import Tensor, nn

InterpolationMode = Literal["linear", "slerp"]
IMAGE_SHAPE: tuple[int, int, int] = (3, 64, 64)


class BaseGenerativeModel(nn.Module, ABC):
    """Base class for VAE, DCGAN and DDPM. Evaluation and training only talk to this interface."""

    name: ClassVar[str]
    interpolation_mode: ClassVar[InterpolationMode]
    image_shape: ClassVar[tuple[int, int, int]] = IMAGE_SHAPE

    @property
    @abstractmethod
    def latent_shape(self) -> tuple[int, ...]:
        """
        Chức năng:
            Shape của MỘT vector nhiễu đầu vào (không gồm batch). VAE: (latent_dim,), DCGAN: (nz,),
            DDPM: (3, 64, 64) vì nhiễu ban đầu x_T có cùng shape với ảnh.

        Hướng dẫn cài đặt (cho lớp con):
            1. Trả tuple từ siêu tham số đã lưu trong `__init__`.

        Lưu ý kỹ thuật:
            - `sample_latent`, `interpolate` và test contract đều dựa vào giá trị này.
        """

    @abstractmethod
    def sample_latent(self, n: int, generator: torch.Generator | None = None) -> Tensor:
        """
        Chức năng:
            Sinh `n` vector nhiễu ~ N(0, I), shape `[n, *latent_shape]`, trên device của model.
            Là điểm bắt đầu của `sample()` và đầu mút của `interpolate()`.

        Hướng dẫn cài đặt (cho lớp con):
            1. `torch.randn((n, *self.latent_shape), generator=generator, device=..., dtype=torch.float32)`.

        Lưu ý kỹ thuật:
            - `generator` là torch.Generator trên CPU thì tạo trên CPU rồi `.to(device)`, để cùng seed cho cùng nhiễu
              dù chạy CPU hay GPU (benchmark công bằng giữa các máy).
        """

    @abstractmethod
    def sample(self, n: int, z: Tensor | None = None, generator: torch.Generator | None = None) -> Tensor:
        """
        Chức năng:
            Sinh `n` ảnh từ nhiễu. Đây là hàm DUY NHẤT mà bộ đánh giá (FID/speed/LPIPS) gọi.
            Trả `Tensor[n, 3, 64, 64]`, float32, giá trị trong [-1, 1].

        Hướng dẫn cài đặt (cho lớp con):
            1. `z = self.sample_latent(n, generator) if z is None else z.to(device)`; kiểm tra `z.shape[0] == n`.
            2. Chạy decoder/generator/sampler trong `torch.inference_mode()` với `self.eval()`.
            3. `clamp(-1, 1)` trước khi trả.

        Lưu ý kỹ thuật:
            - Cùng `z` phải cho cùng ảnh. DDPM dùng thêm `generator` để cố định nhiễu ở từng step.
            - Không tự đổi về [0, 1]: chuẩn chung là [-1, 1], phần chuyển đổi nằm ở `gen.common.viz` / `gen.eval`.
        """

    def interpolate(self, z0: Tensor, z1: Tensor, steps: int = 10) -> Tensor:
        """
        Chức năng:
            Phần mở rộng: nội suy giữa hai vector nhiễu và sinh ảnh cho từng điểm. Trả `Tensor[steps, 3, 64, 64]`;
            frame đầu = `sample(z=z0)`, frame cuối = `sample(z=z1)`.

        Hướng dẫn cài đặt:
            1. `t = interpolation_weights(steps, device=z0.device)`.
            2. `zs = lerp(z0, z1, t)` nếu `self.interpolation_mode == "linear"`, ngược lại `slerp(z0, z1, t)`.
            3. `return self.sample(steps, z=zs)`.

        Lưu ý kỹ thuật:
            - `z0`, `z1` có shape `latent_shape` (không có batch).
            - DDPM nên ghi đè hàm này để dùng sampler tất định (DDIM, eta=0); nếu dùng sampler ngẫu nhiên thì nhiễu từng
              step khác nhau giữa các frame và dải ảnh sẽ không mượt.
        """
        return torch.zeros((steps, *self.image_shape))

    def num_parameters(self, trainable_only: bool = True) -> int:
        """
        Chức năng:
            Đếm số tham số, ghi vào bảng benchmark (so sánh độ lớn model).

        Hướng dẫn cài đặt:
            1. `sum(p.numel() for p in self.parameters() if p.requires_grad or not trainable_only)`.

        Lưu ý kỹ thuật:
            - DCGAN: chỉ đếm generator khi báo "tham số để sinh ảnh"; benchmark ghi cả hai (xem `gen.eval.benchmark`).
        """
        return 0

    @property
    def device(self) -> torch.device:
        """
        Chức năng:
            Device hiện tại của model (CPU/CUDA), để `sample_latent` tạo nhiễu đúng chỗ.

        Hướng dẫn cài đặt:
            1. `return next(self.parameters()).device`.

        Lưu ý kỹ thuật:
            - Model không có tham số (không xảy ra với 3 model của đề) thì trả `torch.device("cpu")`.
        """
        return torch.device("cpu")
