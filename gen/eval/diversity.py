"""Diversity: mean LPIPS distance over random pairs of generated images (higher = more diverse)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from gen.common.base import BaseGenerativeModel


@dataclass(slots=True)
class DiversityResult:
    mean: float
    std: float
    num_images: int
    num_pairs: int


def sample_pairs(num_images: int, num_pairs: int, seed: int) -> Tensor:
    """
    Chức năng:
        Chọn `num_pairs` cặp chỉ số (i, j) với i ≠ j, không trùng cặp, có seed. Trả `LongTensor[num_pairs, 2]`.

    Hướng dẫn cài đặt:
        1. Tổng số cặp có thể: `M = num_images * (num_images - 1) // 2`; `num_pairs > M` thì raise `ValueError`.
        2. `g = torch.Generator().manual_seed(seed)`; lấy `num_pairs` số khác nhau trong [0, M) bằng
           `torch.randperm(M, generator=g)`
           (M = 499.500 với 1000 ảnh, vẫn nhỏ).
        3. Đổi chỉ số tuyến tính k → (i, j) với i < j (công thức tam giác trên), trả tensor.

    Lưu ý kỹ thuật:
        - Cặp (i, j) và (j, i) tính là một; i = j cho LPIPS = 0 và làm giảm độ đa dạng giả tạo.
    """
    return torch.zeros((num_pairs, 2), dtype=torch.long)


def build_lpips(net: str = "alex", device: str | torch.device = "cuda") -> torch.nn.Module:
    """
    Chức năng:
        Tạo metric LPIPS (Zhang et al. 2018).

    Hướng dẫn cài đặt:
        1. `import lpips`; `return lpips.LPIPS(net=net, verbose=False).to(device).eval()`.

    Lưu ý kỹ thuật:
        - Lần đầu tải trọng số AlexNet (được phép dùng mạng). LPIPS nhận ảnh trong [-1, 1], đúng chuẩn của contract.
    """
    return torch.nn.Identity()


def lpips_diversity(model: BaseGenerativeModel, num_images: int = 1_000, num_pairs: int = 2_000, batch_size: int = 100,
                    seed: int = 2026, net: str = "alex") -> DiversityResult:
    """
    Chức năng:
        Sinh `num_images` ảnh có seed, tính LPIPS trung bình trên `num_pairs` cặp ngẫu nhiên.

    Hướng dẫn cài đặt:
        1. `g = make_generator(seed)`; sinh ảnh theo batch, gom về CPU: `images [num_images, 3, 64, 64]`.
        2. `pairs = sample_pairs(num_images, num_pairs, seed)`; `metric = build_lpips(net, model.device)`.
        3. Theo batch cặp: `d = metric(images[i].to(dev), images[j].to(dev)).flatten()`; gom lại.
        4. Trả `DiversityResult(d.mean(), d.std(), num_images, num_pairs)`.

    Lưu ý kỹ thuật:
        - Mode collapse của GAN thể hiện rõ ở đây (LPIPS thấp) dù FID có thể vẫn chấp nhận được; nêu cả hai trong báo
          cáo.
    """
    return DiversityResult(mean=0.0, std=0.0, num_images=num_images, num_pairs=num_pairs)
