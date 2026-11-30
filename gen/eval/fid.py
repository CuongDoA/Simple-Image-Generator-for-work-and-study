"""FID with FIXED reference statistics from the CelebA test split (CLAUDE.md, "Benchmark rules").

Features: InceptionV3 pool3 (2048-d) from torchmetrics' FID backbone (torch-fidelity weights).
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from gen.common.base import BaseGenerativeModel

FEATURE_DIM = 2048


@dataclass(slots=True)
class FIDStats:
    mu: np.ndarray  # [2048], float64
    sigma: np.ndarray  # [2048, 2048], float64
    num_images: int


def build_feature_extractor(device: str | torch.device) -> torch.nn.Module:
    """
    Chức năng:
        Tạo InceptionV3 trích đặc trưng pool3 2048 chiều, CÙNG MỘT bản cho ảnh thật và ảnh sinh.

    Hướng dẫn cài đặt:
        1. `from torchmetrics.image.fid import NoTrainInceptionV3`.
        2. `net = NoTrainInceptionV3(name="inception-v3-compat", features_list=[str(FEATURE_DIM)])`;
           `.to(device).eval()`.

    Lưu ý kỹ thuật:
        - Lần đầu sẽ tải trọng số (được phép dùng mạng, CLAUDE.md "Network policy"); các lần sau đọc cache.
        - Đầu vào là uint8 `[B, 3, H, W]`; mạng tự resize về 299 bên trong.
    """
    return torch.nn.Identity()


def extract_features(batches: Iterable[Tensor], extractor: torch.nn.Module, device: str | torch.device) -> np.ndarray:
    """
    Chức năng:
        Chạy extractor trên các batch ảnh trong [-1, 1], trả ma trận đặc trưng `[N, 2048]` float64.

    Hướng dẫn cài đặt:
        1. Với mỗi batch: `x = to_uint8(batch).to(device)`; trong `torch.inference_mode()`: `f = extractor(x)`.
        2. Gom `f.double().cpu()`; `torch.cat` rồi `.numpy()`.

    Lưu ý kỹ thuật:
        - Dùng `gen.common.viz.to_uint8` (cùng quy tắc làm tròn cho ảnh thật lẫn ảnh sinh).
    """
    return np.zeros((0, FEATURE_DIM))


def stats_from_features(features: np.ndarray) -> FIDStats:
    """
    Chức năng:
        Tính trung bình và hiệp phương sai của đặc trưng.

    Hướng dẫn cài đặt:
        1. `mu = features.mean(axis=0)`; `sigma = np.cov(features, rowvar=False)`.
        2. Ít hơn 2 mẫu thì raise `ValueError`.

    Lưu ý kỹ thuật:
        - FID với N nhỏ bị lệch lên; vì vậy mọi model dùng đúng `fid_num_samples` (10.000).
    """
    return FIDStats(mu=np.zeros(FEATURE_DIM), sigma=np.zeros((FEATURE_DIM, FEATURE_DIM)), num_images=0)


def frechet_distance(a: FIDStats, b: FIDStats, eps: float = 1e-6) -> float:
    """
    Chức năng:
        FID = ‖μ_a − μ_b‖² + Tr(Σ_a + Σ_b − 2 (Σ_a Σ_b)^{1/2}).

    Hướng dẫn cài đặt:
        1. `covmean, _ = scipy.linalg.sqrtm(a.sigma @ b.sigma, disp=False)`.
        2. Nếu không hữu hạn: cộng `eps * I` vào cả hai sigma rồi tính lại.
        3. Bỏ phần ảo nếu rất nhỏ (`np.allclose(covmean.imag, 0, atol=1e-3)`), ngược lại raise `ValueError`.
        4. Trả `float(diff @ diff + trace(a.sigma) + trace(b.sigma) - 2 * trace(covmean))`.

    Lưu ý kỹ thuật:
        - Hai bộ thống kê giống hệt nhau phải cho ≈ 0 (test kiểm tra).
    """
    return 0.0


def save_stats(stats: FIDStats, path: Path) -> Path:
    """
    Chức năng:
        Lưu thống kê tham chiếu ra `.npz` để cả nhóm dùng chung một file.

    Hướng dẫn cài đặt:
        1. `path.parent.mkdir(parents=True, exist_ok=True)`; `np.savez(path, mu=..., sigma=..., num_images=...)`.

    Lưu ý kỹ thuật:
        - File này nằm trong `data/` (gitignored); chia sẻ qua drive chung cùng checkpoint (xem TEAM_GUIDE.md).
    """
    return path


def load_stats(path: Path) -> FIDStats:
    """
    Chức năng:
        Nạp thống kê tham chiếu đã lưu.

    Hướng dẫn cài đặt:
        1. `np.load(path, allow_pickle=False)`; dựng `FIDStats`.

    Lưu ý kỹ thuật:
        - `allow_pickle=False` để file từ người khác không thể chạy code.
    """
    return FIDStats(mu=np.zeros(FEATURE_DIM), sigma=np.zeros((FEATURE_DIM, FEATURE_DIM)), num_images=0)


def compute_reference_stats(root: Path, out_path: Path, batch_size: int = 250,
                            device: str | torch.device = "cuda") -> FIDStats:
    """
    Chức năng:
        Tính thống kê tham chiếu MỘT LẦN từ toàn bộ split test của CelebA (19.962 ảnh) với transform chung.

    Hướng dẫn cài đặt:
        1. `ds = get_celeba("test", root)`; `loader = make_dataloader(ds, batch_size, shuffle=False, drop_last=False)`.
        2. `feats = extract_features(loader, build_feature_extractor(device), device)`.
        3. `stats = stats_from_features(feats)`; `save_stats(stats, out_path)`; trả `stats`.

    Lưu ý kỹ thuật:
        - Chỉ một người chạy hàm này, rồi chia sẻ file `.npz`; nếu mỗi người tự tính, FID có thể lệch nhau vì khác
          phiên bản thư viện.
    """
    return stats_from_features(np.zeros((2, FEATURE_DIM)))


def generated_batches(model: BaseGenerativeModel, num_images: int, batch_size: int, seed: int) -> Iterator[Tensor]:
    """
    Chức năng:
        Sinh `num_images` ảnh theo từng batch, có seed, để đưa vào FID.

    Hướng dẫn cài đặt:
        1. `g = make_generator(seed)`; `remaining = num_images`.
        2. Lặp: `n = min(batch_size, remaining)`; `yield model.sample(n, generator=g)`; `remaining -= n`.

    Lưu ý kỹ thuật:
        - Generator: không giữ cả 10.000 ảnh trên GPU cùng lúc.
    """
    yield from ()


def compute_fid(model: BaseGenerativeModel, reference: FIDStats, num_images: int = 10_000, batch_size: int = 250,
                seed: int = 2026, device: str | torch.device = "cuda") -> float:
    """
    Chức năng:
        FID của một model so với thống kê tham chiếu chung.

    Hướng dẫn cài đặt:
        1. `feats = extract_features(generated_batches(model, num_images, batch_size, seed),
           build_feature_extractor(device), device)`.
        2. Trả `frechet_distance(stats_from_features(feats), reference)`.

    Lưu ý kỹ thuật:
        - DDPM với 10.000 ảnh × 1000 bước rất lâu (có thể hàng giờ): chạy qua đêm, hoặc báo thêm FID bằng DDIM, ghi rõ.
    """
    return 0.0
