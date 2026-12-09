"""CelebA 64x64 RGB in [-1, 1] — the ONE dataset every model trains on (CLAUDE.md, "Data rules").

Expected layout (torchvision.datasets.CelebA):
    data/celeba/img_align_celeba/*.jpg
    data/celeba/list_eval_partition.txt, list_attr_celeba.txt, identity_CelebA.txt,
    list_bbox_celeba.txt, list_landmarks_align_celeba.txt
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Literal

import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

Split = Literal["train", "valid", "test"]
IMAGE_SIZE = 64
CENTER_CROP = 148  # CelebA aligned images are 178x218; a 148 center crop keeps the face, then resize to 64
SPLIT_SIZES: dict[str, int] = {"train": 162_770, "valid": 19_867, "test": 19_962}


class CelebAImages(Dataset[Tensor]):
    """Wraps torchvision's CelebA and returns ONLY the image tensor `[3, 64, 64]` in [-1, 1]."""

    _base: Dataset
    _indices: list[int] | None

    def __init__(self, base: Dataset, indices: list[int] | None = None) -> None:
        """
        Chức năng:
            Bọc dataset torchvision (trả `(img, target)`) thành dataset chỉ trả ảnh, có thể giới hạn bằng danh sách index.

        Hướng dẫn cài đặt:
            1. `super().__init__()`; lưu `_base`, `_indices`.

        Lưu ý kỹ thuật:
            - Không nạp ảnh vào RAM ở đây; đọc lười trong `__getitem__`.
        """
        super().__init__()
        self._base = base
        self._indices = indices

    def __len__(self) -> int:
        """
        Chức năng:
            Số ảnh của (tập con) split.

        Hướng dẫn cài đặt:
            1. `len(self._indices)` nếu có, ngược lại `len(self._base)`.

        Lưu ý kỹ thuật:
            - Không có thêm lưu ý.
        """
        return len(self._indices) if self._indices is not None else len(self._base)

    def __getitem__(self, index: int) -> Tensor:
        """
        Chức năng:
            Trả ảnh thứ `index`, đã qua transform chung.

        Hướng dẫn cài đặt:
            1. Đổi `index` qua `_indices` nếu có.
            2. `image, _ = self._base[real_index]`; trả `image`.

        Lưu ý kỹ thuật:
            - Bỏ nhãn/thuộc tính CelebA: đề yêu cầu sinh vô điều kiện (conditional là phần mở rộng khác).
        """
        index = self._indices[index] if self._indices is not None else index
        image, _ = self._base[index]  # type: ignore[assignment]  # torchvision returns (PIL.Image, int)
        return image


def build_transform(image_size: int = IMAGE_SIZE) -> Callable[[Image.Image], Tensor]:
    """
    Chức năng:
        Transform CHUNG cho mọi model và cho thống kê FID: CenterCrop(148) → Resize(64) → ToTensor → Normalize(0.5, 0.5).

    Hướng dẫn cài đặt:
        1. `transforms.Compose([CenterCrop(CENTER_CROP), Resize(image_size, antialias=True), ToTensor(),
           Normalize([0.5] * 3, [0.5] * 3)])`.

    Lưu ý kỹ thuật:
        - Không thêm augmentation ngẫu nhiên vào đây (flip, jitter…): transform này cũng dùng cho tập test của FID.
        - Đầu ra `[3, 64, 64]`, float32, trong [-1, 1].
    """
    transforms = transforms.Compose([
        transforms.CenterCrop(CENTER_CROP),
        transforms.Resize(image_size, antialias=True),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3),
    ])
    return transforms


def subset_indices(n_total: int, max_samples: int | None, seed: int) -> list[int] | None:
    """
    Chức năng:
        Chọn tập con ngẫu nhiên có seed cho `--max-samples` (chạy thử nhanh). Cùng seed ⇒ cùng tập con trên mọi máy.

    Hướng dẫn cài đặt:
        1. `max_samples is None` hoặc `>= n_total` thì trả None (dùng cả split).
        2. `max_samples <= 0` thì raise `ValueError`.
        3. `g = torch.Generator().manual_seed(seed)`; `perm = torch.randperm(n_total, generator=g)[:max_samples]`.
        4. Trả `sorted(perm.tolist())` (sắp xếp để đọc file tuần tự, nhanh hơn trên ổ HDD).

    Lưu ý kỹ thuật:
        - Dùng `torch.randperm` (không dùng `random`) để không phụ thuộc trạng thái RNG toàn cục.
    """
    if max_samples is None or max_samples >= n_total:
        return None
    if max_samples <= 0:
        raise ValueError(f"max_samples must be positive, got {max_samples}")
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n_total, generator=g)[:max_samples]
    return sorted(perm.tolist())


def get_celeba(split: Split, root: Path = Path("data"), max_samples: int | None = None, seed: int = 42,
               download: bool = False, image_size: int = IMAGE_SIZE) -> CelebAImages:
    """
    Chức năng:
        Nạp một split chính thức của CelebA (train/valid/test theo `list_eval_partition.txt`) với transform chung.

    Hướng dẫn cài đặt:
        1. `base = torchvision.datasets.CelebA(root=str(root), split=split, target_type=[], transform=build_transform(image_size),
           download=download)`.
        2. `indices = subset_indices(len(base), max_samples, seed)`.
        3. Trả `CelebAImages(base, indices)`.
        4. Nếu thiếu file: bắt `RuntimeError` của torchvision, raise lại với hướng dẫn tải tay (xem TEAM_GUIDE.md, mục Dataset).

    Lưu ý kỹ thuật:
        - Tải tự động qua Google Drive (`gdown`) hay bị lỗi quota; khi đó tải tay và giải nén vào `data/celeba/`.
        - Tập `test` chỉ dùng cho thống kê FID (`gen.eval.fid.compute_reference_stats`). Không train trên nó.
    """
    try:
        import torchvision
        base = torchvision.datasets.CelebA(
            root=str(root),
            split=split,
            target_type=[],
            transform=build_transform(image_size),
            download=download,
        )
    except RuntimeError as e:
        if "not found" in str(e):
            raise RuntimeError(
                f"CelebA dataset not found in {root / 'celeba'}. "
            ) from e
        indices = subset_indices(len(base), max_samples, seed)

    return CelebAImages(base, indices)  


def make_dataloader(dataset: Dataset[Tensor], batch_size: int, shuffle: bool = True, num_workers: int = 4,
                    seed: int = 42, drop_last: bool = True) -> DataLoader[Tensor]:
    """
    Chức năng:
        DataLoader chuẩn cho train và cho tính FID, tái lập được theo seed.

    Hướng dẫn cài đặt:
        1. `generator = torch.Generator().manual_seed(seed)`.
        2. `DataLoader(dataset, batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=torch.cuda.is_available(),
           drop_last=drop_last, generator=generator, worker_init_fn=worker_init_fn,
           persistent_workers=num_workers > 0)`.

    Lưu ý kỹ thuật:
        - Windows: entry point phải có `if __name__ == "__main__":`, nếu không worker sẽ import lại script và treo.
        - `drop_last=True` khi train (BatchNorm của DCGAN không thích batch lẻ 1 ảnh); `False` khi tính FID.
    """
    generator = torch.Generator().manual_seed(seed)
    dataLoader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=drop_last,
        generator=generator,
        worker_init_fn=lambda worker_id: torch.manual_seed(seed + worker_id),
        persistent_workers=num_workers > 0,
    )
    return dataLoader


def denormalize(images: Tensor) -> Tensor:
    """
    Chức năng:
        Đổi ảnh từ [-1, 1] về [0, 1] (để hiển thị/plot).

    Hướng dẫn cài đặt:
        1. `return ((images + 1) / 2).clamp(0, 1)`.

    Lưu ý kỹ thuật:
        - Để ra uint8 cho FID thì dùng `gen.common.viz.to_uint8`, không dùng hàm này.
    """
    return ((images + 1) / 2).clamp(0, 1)
