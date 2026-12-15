"""Diversity: mean LPIPS distance over random pairs of generated images (higher = more diverse).

Tổng quan (đọc trước khi vấn đáp):
    - LPIPS (Zhang et al., 2018) là khoảng cách "cảm nhận": so đặc trưng AlexNet đã chuẩn hóa theo kênh ở 5 tầng, có
      trọng số tuyến tính học từ đánh giá của người. Gần với cảm nhận của người hơn L2 pixel.
    - Độ đa dạng = LPIPS trung bình giữa các cặp ảnh sinh NGẪU NHIÊN, KHÁC NHAU của cùng một model (cách đo trong
      BicycleGAN/MUNIT). Cao = các ảnh khác nhau nhiều; thấp bất thường = mode collapse (nhiều nhiễu cho gần cùng ảnh).
    - Cố định: 1.000 ảnh (seed 2026), 2.000 cặp (seed 2026), backbone AlexNet → cùng phép đo cho cả 3 model.

Điểm yếu đã biết (nên viết trong mục Analysis / Limitations của báo cáo):
    - LPIPS cao KHÔNG có nghĩa là tốt: ảnh nhiễu ngẫu nhiên có LPIPS rất cao. Phải đọc cùng FID (chất lượng).
    - Chỉ đo độ khác nhau GIỮA các ảnh sinh, không đo độ PHỦ phân phối thật: một model sinh đa dạng nhưng toàn khuôn
      mặt nghiêng trái vẫn có LPIPS cao. Precision/Recall (Kynkäänniemi et al., 2019) đo được điều đó.
    - VAE có ảnh mờ → LPIPS giữa các cặp thường thấp hơn vì chi tiết tần số cao bị mất, không hẳn do kém đa dạng về
      "danh tính". Giải thích cẩn thận khi so VAE với DCGAN/DDPM.
    - AlexNet được train trên ảnh ImageNet ~224 px; ảnh 64×64 cho các tầng sâu feature map rất nhỏ → giá trị tuyệt đối
      không so được với bài báo, chỉ so nội bộ.

Hướng cải tiến:
    - Báo thêm LPIPS của ảnh THẬT (split valid) làm mốc tham chiếu: `lpips_of_images` dùng được cho cả ảnh thật.
    - Thêm Precision/Recall hoặc "number of statistically-different bins" (Richardson & Weiss, 2018).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from gen.common.base import BaseGenerativeModel
from gen.common.seed import make_generator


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

    Lưu ý kỹ thuật:
        - Cặp (i, j) và (j, i) tính là một; i = j cho LPIPS = 0 và làm giảm độ đa dạng giả tạo.
        - Cách làm: đánh số mọi cặp i < j theo tam giác trên, từng hàng một (k = 0..M−1, M = n(n−1)/2), lấy
          `num_pairs` số k KHÁC NHAU bằng `randperm` rồi đổi k → (i, j). Nhờ vậy cặp không bao giờ trùng mà không cần
          vòng lặp "bốc lại nếu trùng". M = 499.500 với 1.000 ảnh → randperm vẫn nhỏ (~4 MB).
        - Đổi k → (i, j) bằng `searchsorted` trên vị trí bắt đầu mỗi hàng (số nguyên, chính xác tuyệt đối), thay vì
          công thức đóng dùng `sqrt` — công thức đó đúng về toán nhưng dễ lệch 1 do sai số dấu phẩy động khi n lớn.
        - Dùng `torch.Generator` riêng: không đụng RNG toàn cục, cùng seed ⇒ cùng cặp trên mọi máy.
    """
    if num_images < 2 or num_pairs <= 0:
        raise ValueError(f"need num_images >= 2 and num_pairs > 0, got {num_images}, {num_pairs}")
    total = num_images * (num_images - 1) // 2
    if num_pairs > total:
        raise ValueError(f"num_pairs={num_pairs} but only {total} distinct pairs exist among {num_images} images")

    g = torch.Generator().manual_seed(seed)
    k = torch.randperm(total, generator=g)[:num_pairs]

    rows = torch.arange(num_images - 1)
    row_start = rows * (2 * num_images - rows - 1) // 2  # first linear index of row i (pairs (i, i+1..n-1))
    i = torch.searchsorted(row_start, k, right=True) - 1
    j = k - row_start[i] + i + 1
    return torch.stack([i, j], dim=1).long()


def build_lpips(net: str = "alex", device: str | torch.device = "cuda") -> torch.nn.Module:
    """
    Chức năng:
        Tạo metric LPIPS (Zhang et al. 2018).

    Lưu ý kỹ thuật:
        - Lần đầu tải trọng số AlexNet (được phép dùng mạng). LPIPS nhận ảnh trong [-1, 1], đúng chuẩn của contract.
        - `net="alex"` theo khuyến nghị của tác giả LPIPS cho dùng làm metric ("forward metric"); VGG gần với
          perceptual loss hơn nhưng chậm hơn. Đổi net nghĩa là đổi phép đo cho cả 3 model (benchmark.toml).
        - `requires_grad_(False)`: chỉ đánh giá, không train; tránh giữ đồ thị gradient.
    """
    import lpips

    return lpips.LPIPS(net=net, verbose=False).to(device).eval().requires_grad_(False)


def lpips_of_images(images: Tensor, num_pairs: int, seed: int = 2026, net: str = "alex",
                    device: str | torch.device = "cuda", batch_size: int = 100,
                    metric: torch.nn.Module | None = None) -> DiversityResult:
    """
    Chức năng:
        LPIPS trung bình trên `num_pairs` cặp ngẫu nhiên của một tập ảnh CÓ SẴN `images [N, 3, 64, 64]` trong [-1, 1].
        Dùng cho ảnh sinh (qua `lpips_diversity`) và cho ảnh thật (mốc tham chiếu).

    Lưu ý kỹ thuật:
        - Ảnh giữ trên CPU, chỉ từng batch cặp được đưa lên GPU: 1.000 ảnh × 48 KB ≈ 49 MB, nhưng tránh chiếm VRAM khi
          đo trên GPU 8 GB.
        - `std` là độ lệch chuẩn của LPIPS GIỮA CÁC CẶP (độ trải của phân phối khoảng cách), không phải sai số của
          giá trị trung bình; sai số chuẩn của trung bình ≈ std / sqrt(num_pairs).
        - Truyền `metric` để tái dùng một LPIPS đã nạp (tránh nạp lại AlexNet), test cũng dùng để thay metric giả.
    """
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError(f"expected images [N, 3, H, W], got {tuple(images.shape)}")
    if not torch.isfinite(images).all():
        raise FloatingPointError("images contain NaN/Inf; LPIPS would be meaningless")
    pairs = sample_pairs(images.shape[0], num_pairs, seed)
    metric = metric if metric is not None else build_lpips(net, device)
    images = images.float().clamp(-1, 1)

    dists: list[Tensor] = []
    with torch.inference_mode():
        for start in range(0, num_pairs, batch_size):
            p = pairs[start:start + batch_size]
            a = images[p[:, 0]].to(device)
            b = images[p[:, 1]].to(device)
            dists.append(metric(a, b).flatten().double().cpu())
    d = torch.cat(dists)
    return DiversityResult(mean=float(d.mean()), std=float(d.std()) if d.numel() > 1 else 0.0,
                           num_images=int(images.shape[0]), num_pairs=num_pairs)


def lpips_diversity(model: BaseGenerativeModel, num_images: int = 1_000, num_pairs: int = 2_000, batch_size: int = 100,
                    seed: int = 2026, net: str = "alex", metric: torch.nn.Module | None = None) -> DiversityResult:
    """
    Chức năng:
        Sinh `num_images` ảnh có seed, tính LPIPS trung bình trên `num_pairs` cặp ngẫu nhiên.

    Lưu ý kỹ thuật:
        - Mode collapse của GAN thể hiện rõ ở đây (LPIPS thấp) dù FID có thể vẫn chấp nhận được; nêu cả hai trong báo
          cáo.
        - Sinh TRƯỚC toàn bộ ảnh rồi mới chọn cặp (thay vì sinh từng cặp): mỗi ảnh tham gia nhiều cặp, nên 1.000 ảnh
          đủ cho 2.000 cặp — rẻ hơn nhiều cho DDPM (mỗi ảnh tốn 1000 bước).
        - Một generator CPU cho cả dãy batch: cùng seed ⇒ cùng 1.000 ảnh trên mọi máy (tái lập được). Ảnh ở đây
          không nhất thiết trùng ảnh của FID (khác batch size nên khác cách chia dãy số ngẫu nhiên); điều đó không
          ảnh hưởng tính đúng của phép đo.
    """
    if num_images <= 0 or batch_size <= 0:
        raise ValueError(f"num_images and batch_size must be positive, got {num_images}, {batch_size}")
    g = make_generator(seed)
    chunks: list[Tensor] = []
    for _ in range(math.ceil(num_images / batch_size)):
        n = min(batch_size, num_images - sum(c.shape[0] for c in chunks))
        chunks.append(model.sample(n, generator=g).cpu())
    images = torch.cat(chunks)
    return lpips_of_images(images, num_pairs, seed=seed, net=net, device=model.device, batch_size=batch_size,
                           metric=metric)
