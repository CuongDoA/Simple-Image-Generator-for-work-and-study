"""CelebA 64x64 RGB in [-1, 1] — the ONE dataset every model trains on (CLAUDE.md, "Data rules").

Two layouts are recognised (first match wins, see `locate_celeba`):
    Kaggle CSV (the team's copy, in gen/data/):
        <dir>/list_eval_partition.csv                     image_id,partition   (0 train, 1 valid, 2 test)
        <dir>/img_align_celeba/img_align_celeba/*.jpg     (or <dir>/img_align_celeba/*.jpg)
    Official / torchvision download:
        <dir>/list_eval_partition.txt                     "000001.jpg 0" per line
        <dir>/img_align_celeba/*.jpg
Candidate folders, in order: `root`, `root/celeba`, then this package folder (gen/data/).
"""

from __future__ import annotations

import csv
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from gen.common.seed import worker_init_fn

Split = Literal["train", "valid", "test"]
IMAGE_SIZE = 64
CENTER_CROP = 148  # CelebA aligned images are 178x218; a 148 center crop keeps the face, then resize to 64
SPLIT_SIZES: dict[str, int] = {"train": 162_770, "valid": 19_867, "test": 19_962}
SPLIT_CODES: dict[str, int] = {"train": 0, "valid": 1, "test": 2}  # list_eval_partition codes
PACKAGE_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True, slots=True)
class CelebAFiles:
    """Where one CelebA copy lives on disk."""

    partition_file: Path  # list_eval_partition.csv or .txt
    images_dir: Path  # folder that directly contains 000001.jpg ...


class CelebAImages(Dataset[Tensor]):
    """One CelebA split: returns ONLY the image tensor `[3, 64, 64]` in [-1, 1] (unconditional generation)."""

    image_paths: list[Path]
    transform: Callable[[Image.Image], Tensor]

    def __init__(self, image_paths: list[Path], transform: Callable[[Image.Image], Tensor]) -> None:
        """
        Chức năng:
            Danh sách đường dẫn ảnh của một split (đã lọc tập con nếu có) + transform chung.

        Lưu ý kỹ thuật:
            - Không nạp ảnh vào RAM ở đây; đọc lười trong `__getitem__` (162.770 ảnh train ≈ 1,3 GB JPEG).
            - `image_paths` công khai để test/kiểm tra kiểm được rằng các split không trùng ảnh.
        """
        super().__init__()
        self.image_paths = image_paths
        self.transform = transform

    def __len__(self) -> int:
        """
        Chức năng:
            Số ảnh của (tập con) split.

        Lưu ý kỹ thuật:
            - Không có thêm lưu ý.
        """
        return len(self.image_paths)

    def __getitem__(self, index: int) -> Tensor:
        """
        Chức năng:
            Đọc ảnh thứ `index`, đổi sang RGB và qua transform chung. Trả `[3, 64, 64]` float32 trong [-1, 1].

        Lưu ý kỹ thuật:
            - Dùng `with Image.open(...)` để đóng file ngay: Windows giới hạn số file mở cùng lúc khi nhiều worker
              đọc song song.
            - Bỏ nhãn/thuộc tính CelebA: đề yêu cầu sinh vô điều kiện (conditional là phần mở rộng khác).
        """
        path = self.image_paths[index]
        with Image.open(path) as im:
            image = im.convert("RGB")
        return self.transform(image)


def build_transform(image_size: int = IMAGE_SIZE) -> Callable[[Image.Image], Tensor]:
    """
    Chức năng:
        Transform CHUNG cho mọi model và cho thống kê FID:
        CenterCrop(148) → Resize(64) → ToTensor → Normalize(0.5, 0.5).

    Lưu ý kỹ thuật:
        - Không thêm augmentation ngẫu nhiên vào đây (flip, jitter…): transform này cũng dùng cho tập test của FID.
        - Đầu ra `[3, 64, 64]`, float32, trong [-1, 1].
    """
    return transforms.Compose([
        transforms.CenterCrop(CENTER_CROP),
        transforms.Resize(image_size, antialias=True),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3),
    ])


def subset_indices(n_total: int, max_samples: int | None, seed: int) -> list[int] | None:
    """
    Chức năng:
        Chọn tập con ngẫu nhiên có seed cho `--max-samples` (chạy thử nhanh). Cùng seed ⇒ cùng tập con trên mọi máy.

    Lưu ý kỹ thuật:
        - Dùng `torch.randperm` (không dùng `random`) để không phụ thuộc trạng thái RNG toàn cục.
        - Trả chỉ số đã sắp xếp: đọc file theo thứ tự trên đĩa nhanh hơn.
    """
    if max_samples is None or max_samples >= n_total:
        return None
    if max_samples <= 0:
        raise ValueError(f"max_samples must be positive, got {max_samples}")
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n_total, generator=g)[:max_samples]
    return sorted(perm.tolist())


def _images_dir(folder: Path) -> Path | None:
    """The folder that holds the jpgs: Kaggle nests img_align_celeba/img_align_celeba/, the official zip does not."""
    for candidate in (folder / "img_align_celeba" / "img_align_celeba", folder / "img_align_celeba"):
        if candidate.is_dir() and any(candidate.glob("*.jpg")):
            return candidate
    return None


def locate_celeba(root: Path) -> CelebAFiles:
    """
    Chức năng:
        Tìm bản CelebA trên đĩa: thử `root`, `root/celeba`, rồi thư mục package `gen/data/` (nơi nhóm để bản Kaggle).

    Lưu ý kỹ thuật:
        - Nhận cả `list_eval_partition.csv` (Kaggle) lẫn `.txt` (chính thức); ưu tiên CSV khi có cả hai.
        - Không tìm thấy thì raise `FileNotFoundError` liệt kê mọi đường dẫn đã thử, để người dùng biết đặt dữ liệu
          ở đâu.
    """
    tried: list[str] = []
    for folder in dict.fromkeys((Path(root), Path(root) / "celeba", PACKAGE_DIR)):
        for name in ("list_eval_partition.csv", "list_eval_partition.txt"):
            partition = folder / name
            tried.append(str(partition))
            if partition.is_file():
                images = _images_dir(folder)
                if images is not None:
                    return CelebAFiles(partition_file=partition, images_dir=images)
                tried.append(f"{folder / 'img_align_celeba'} (no *.jpg found)")
    raise FileNotFoundError("CelebA not found. Tried:\n  " + "\n  ".join(tried) +
                            "\nSee TEAM_GUIDE.md, section Dataset.")


def read_partition(partition_file: Path) -> dict[str, int]:
    """
    Chức năng:
        Đọc bảng chia split chính thức: tên file ảnh → mã 0 (train) / 1 (valid) / 2 (test).

    Lưu ý kỹ thuật:
        - CSV có header `image_id,partition`; TXT không có header, mỗi dòng "000001.jpg 0".
        - Thứ tự giữ đúng như trong file (= thứ tự số thứ tự ảnh), để tập con theo seed giống nhau trên mọi máy.
    """
    if partition_file.suffix.lower() == ".csv":
        with partition_file.open(newline="", encoding="utf-8") as f:
            return {row["image_id"]: int(row["partition"]) for row in csv.DictReader(f)}
    table: dict[str, int] = {}
    for line in partition_file.read_text(encoding="utf-8").splitlines():
        if line.strip():
            name, code = line.split()
            table[name] = int(code)
    return table


def get_celeba(split: Split, root: Path = Path("data"), max_samples: int | None = None, seed: int = 42,
               download: bool = False, image_size: int = IMAGE_SIZE) -> CelebAImages:
    """
    Chức năng:
        Nạp một split chính thức của CelebA (train/valid/test theo `list_eval_partition`) với transform chung.

    Lưu ý kỹ thuật:
        - Tập `test` chỉ dùng cho thống kê FID (`gen.eval.fid.compute_reference_stats`). Không train trên nó.
        - `download=True` chỉ dùng khi chưa có bản nào: tải bản chính thức về `root/celeba` qua torchvision (Google
          Drive, hay lỗi quota; khi đó tải tay theo TEAM_GUIDE.md).
        - Với bộ dữ liệu thật (bảng chia đủ 202.599 dòng), số ảnh của split phải đúng `SPLIT_SIZES`, ngược lại raise
          `ValueError`: một bản CelebA lệch split sẽ làm FID không so được với nhóm. Bộ dữ liệu giả trong test bỏ qua
          kiểm tra này.
    """
    if split not in SPLIT_CODES:
        raise ValueError(f"split must be one of {list(SPLIT_CODES)}, got {split!r}")
    try:
        files = locate_celeba(root)
    except FileNotFoundError:
        if not download:
            raise
        import torchvision

        torchvision.datasets.CelebA(root=str(root), split="all", target_type=[], download=True)
        files = locate_celeba(root)

    table = read_partition(files.partition_file)
    names = [name for name, code in table.items() if code == SPLIT_CODES[split]]
    if len(table) == sum(SPLIT_SIZES.values()) and len(names) != SPLIT_SIZES[split]:
        raise ValueError(f"{files.partition_file}: split {split!r} has {len(names)} images, "
                         f"expected the official {SPLIT_SIZES[split]}")
    indices = subset_indices(len(names), max_samples, seed)
    if indices is not None:
        names = [names[i] for i in indices]
    return CelebAImages([files.images_dir / name for name in names], build_transform(image_size))


def make_dataloader(dataset: Dataset[Tensor], batch_size: int, shuffle: bool = True, num_workers: int = 4,
                    seed: int = 42, drop_last: bool = True) -> DataLoader[Tensor]:
    """
    Chức năng:
        DataLoader chuẩn cho train và cho tính FID, tái lập được theo seed.

    Lưu ý kỹ thuật:
        - Windows: entry point phải có `if __name__ == "__main__":`, nếu không worker sẽ import lại script và treo.
        - `worker_init_fn` phải là hàm cấp module (`gen.common.seed.worker_init_fn`): Windows khởi động worker bằng
          spawn và phải pickle nó; một `lambda` sẽ làm DataLoader lỗi ngay khi `num_workers > 0`.
        - `drop_last=True` khi train (BatchNorm của DCGAN không thích batch lẻ 1 ảnh); `False` khi tính FID.
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=drop_last,
        generator=torch.Generator().manual_seed(seed),
        worker_init_fn=worker_init_fn,
        persistent_workers=num_workers > 0,
    )


def denormalize(images: Tensor) -> Tensor:
    """
    Chức năng:
        Đổi ảnh từ [-1, 1] về [0, 1] (để hiển thị/plot).

    Lưu ý kỹ thuật:
        - Để ra uint8 cho FID thì dùng `gen.common.viz.to_uint8`, không dùng hàm này.
    """
    return ((images + 1) / 2).clamp(0, 1)
