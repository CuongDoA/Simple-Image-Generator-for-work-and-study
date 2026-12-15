"""FID with FIXED reference statistics from the CelebA test split (CLAUDE.md, "Benchmark rules").

Features: InceptionV3 pool3 (2048-d) from torchmetrics' FID backbone (torch-fidelity weights).

Tổng quan (đọc trước khi vấn đáp):
    - FID (Heusel et al., 2017) xấp xỉ phân phối đặc trưng Inception của ảnh thật và ảnh sinh bằng hai Gaussian
      N(μ_r, Σ_r), N(μ_g, Σ_g), rồi đo khoảng cách Fréchet (Wasserstein-2) giữa chúng:
          FID = ‖μ_r − μ_g‖² + Tr(Σ_r + Σ_g − 2 (Σ_r Σ_g)^{1/2}).
      Số hạng đầu đo lệch "trung bình" (chất lượng/màu sắc chung), số hạng vết đo lệch "độ trải" (đa dạng). Thấp = tốt.
    - Thống kê ảnh thật tính MỘT LẦN từ toàn bộ split test (19.962 ảnh) và lưu ra `.npz`; mọi model so với cùng file
      đó, cùng extractor, cùng số ảnh sinh (10.000) → so sánh công bằng.
    - Ảnh vào extractor ở dạng uint8 (qua `gen.common.viz.to_uint8`, cùng quy tắc làm tròn cho ảnh thật và ảnh sinh);
      extractor tự resize 64 → 299 bằng nội suy bilinear của torch-fidelity.

Điểm yếu đã biết (nên viết trong mục Analysis / Limitations của báo cáo):
    - FID bị lệch dương theo N (Chong & Forsyth, 2020): N nhỏ → FID cao hơn thật. Chỉ so các FID cùng N = 10.000.
    - Ảnh 64×64 bị phóng lên 299 trước Inception: con số KHÔNG so được với FID trong bài báo (khác độ phân giải, khác
      tập tham chiếu, khác cách resize — Parmar et al., 2022 "clean-fid"). Chỉ so trong nội bộ nhóm.
    - Inception được train trên ImageNet, không phải khuôn mặt: FID nhạy với texture/nền hơn là chi tiết khuôn mặt, và
      giả định Gaussian chỉ là xấp xỉ. Một con số FID gộp cả chất lượng lẫn đa dạng, nên đọc cùng LPIPS.
    - Mốc "sàn": ngay cả ảnh THẬT (split valid) so với test cũng không cho FID = 0 do N hữu hạn. `real_baseline_fid`
      tính mốc này để báo cáo có điểm tham chiếu.

Hướng cải tiến (nếu còn thời gian):
    - Báo thêm KID (Bińkowski et al., 2018, không lệch theo N) hoặc FID∞ (ngoại suy theo 1/N).
    - Precision/Recall cho mô hình sinh (Kynkäänniemi et al., 2019) để tách "chất lượng" và "độ phủ".
    - Tính thống kê theo kiểu cộng dồn (Σx, Σxxᵀ) thay vì giữ cả ma trận đặc trưng trong RAM.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from gen.common.base import BaseGenerativeModel
from gen.common.seed import make_generator
from gen.common.viz import to_uint8

FEATURE_DIM = 2048
# Tên backbone của torchmetrics/torch-fidelity. Ghi vào file .npz để phát hiện việc trộn thống kê từ extractor khác.
EXTRACTOR_NAME = "inception-v3-compat"


@dataclass(slots=True)
class FIDStats:
    mu: np.ndarray  # [2048], float64
    sigma: np.ndarray  # [2048, 2048], float64
    num_images: int
    extractor: str = EXTRACTOR_NAME  # backbone + library versions; checked when comparing (see compute_fid)


def _extractor_tag() -> str:
    """Backbone name + versions of the libraries that change the features (CLAUDE.md: never mix FID settings)."""
    try:
        import torchmetrics
        tm = torchmetrics.__version__
    except ImportError:  # pragma: no cover - torchmetrics is a hard requirement of the benchmark
        tm = "?"
    return f"{EXTRACTOR_NAME}|torchmetrics={tm}|torch={torch.__version__.split('+')[0]}"


def build_feature_extractor(device: str | torch.device) -> torch.nn.Module:
    """
    Chức năng:
        Tạo InceptionV3 trích đặc trưng pool3 2048 chiều, CÙNG MỘT bản cho ảnh thật và ảnh sinh.

    Lưu ý kỹ thuật:
        - Dùng `NoTrainInceptionV3` của torchmetrics (bản "compat" = trọng số torch-fidelity, khớp FID gốc của
          TensorFlow) thay vì `torchvision.models.inception_v3`: trọng số torchvision khác bản gốc nên FID lệch vài
          điểm so với các cài đặt chuẩn.
        - Lần đầu sẽ tải trọng số (được phép dùng mạng, CLAUDE.md "Network policy"); các lần sau đọc cache.
        - Đầu vào là uint8 `[B, 3, H, W]`; mạng tự resize về 299 bên trong.
        - Luôn chạy fp32 (`.float()` mặc định), không autocast: FID nhạy với sai số số học của đặc trưng.
    """
    from torchmetrics.image.fid import NoTrainInceptionV3

    net = NoTrainInceptionV3(name=EXTRACTOR_NAME, features_list=[str(FEATURE_DIM)])
    return net.to(device).eval()


def extract_features(batches: Iterable[Tensor], extractor: torch.nn.Module, device: str | torch.device) -> np.ndarray:
    """
    Chức năng:
        Chạy extractor trên các batch ảnh trong [-1, 1], trả ma trận đặc trưng `[N, 2048]` float64.

    Lưu ý kỹ thuật:
        - Dùng `gen.common.viz.to_uint8` (cùng quy tắc làm tròn cho ảnh thật lẫn ảnh sinh). Lượng tử hóa về uint8 là
          có chủ ý: ảnh thật vốn là JPEG 8-bit, nên ảnh sinh cũng phải qua cùng bước đó, không thì model được "lợi"
          vì có giá trị pixel liên tục mà ảnh thật không có.
        - Ảnh có NaN/Inf thì raise: `clamp` sẽ âm thầm biến NaN thành giá trị hợp lệ và cho FID vô nghĩa.
        - Gom đặc trưng về CPU từng batch (float64 cho `np.cov` chính xác); 10.000 × 2048 × 8 B ≈ 164 MB RAM.
    """
    chunks: list[Tensor] = []
    with torch.inference_mode():
        for batch in batches:
            if not torch.isfinite(batch).all():
                raise FloatingPointError("images contain NaN/Inf; FID would be meaningless")
            x = to_uint8(batch).to(device)
            f = extractor(x)
            if isinstance(f, (tuple, list)):  # some torchmetrics versions return one tensor per requested layer
                f = f[0]
            chunks.append(f.reshape(x.shape[0], -1).double().cpu())
    if not chunks:
        return np.zeros((0, FEATURE_DIM))
    feats = torch.cat(chunks).numpy()
    if feats.shape[1] != FEATURE_DIM:
        raise ValueError(f"expected {FEATURE_DIM}-d features, got {feats.shape[1]}")
    return feats


def stats_from_features(features: np.ndarray) -> FIDStats:
    """
    Chức năng:
        Tính trung bình và hiệp phương sai của đặc trưng.

    Lưu ý kỹ thuật:
        - FID với N nhỏ bị lệch lên; vì vậy mọi model dùng đúng `fid_num_samples` (10.000).
        - `np.cov(rowvar=False)` chia cho N−1 (ước lượng không chệch), giống pytorch-fid / torch-fidelity.
        - Với 2048 chiều cần N > 2048 để Σ có hạng đủ; N = 10.000 thỏa mãn, test dùng số chiều nhỏ.
    """
    features = np.asarray(features, dtype=np.float64)
    if features.ndim != 2 or features.shape[0] < 2:
        raise ValueError(f"need a [N >= 2, D] feature matrix, got shape {features.shape}")
    mu = features.mean(axis=0)
    sigma = np.atleast_2d(np.cov(features, rowvar=False))
    return FIDStats(mu=mu, sigma=sigma, num_images=int(features.shape[0]), extractor=_extractor_tag())


def frechet_distance(a: FIDStats, b: FIDStats, eps: float = 1e-6) -> float:
    """
    Chức năng:
        FID = ‖μ_a − μ_b‖² + Tr(Σ_a + Σ_b − 2 (Σ_a Σ_b)^{1/2}).

    Lưu ý kỹ thuật:
        - Hai bộ thống kê giống hệt nhau phải cho ≈ 0 (test kiểm tra).
        - Chỉ cần VẾT của (Σ_a Σ_b)^{1/2}, không cần cả ma trận. Dùng đẳng thức
              Tr((Σ_a Σ_b)^{1/2}) = Tr((A Σ_b A)^{1/2}),  với A = Σ_a^{1/2}
          (hai ma trận đồng dạng nên cùng trị riêng). `A Σ_b A` đối xứng nửa xác định dương → dùng `np.linalg.eigh`
          (ổn định, trị riêng thực) rồi lấy tổng căn các trị riêng. Cách "cổ điển" `scipy.linalg.sqrtm(Σ_a Σ_b)` làm
          việc với ma trận KHÔNG đối xứng, hay sinh phần ảo/NaN khi Σ gần suy biến; kết quả hai cách bằng nhau về toán.
        - Trị riêng âm rất nhỏ (do sai số số học) bị cắt về 0. Nếu kết quả không hữu hạn, cộng `eps·I` vào hai Σ
          (giống pytorch-fid) rồi tính lại.
    """
    mu_a, mu_b = np.atleast_1d(a.mu), np.atleast_1d(b.mu)
    sig_a, sig_b = np.atleast_2d(a.sigma), np.atleast_2d(b.sigma)
    if mu_a.shape != mu_b.shape or sig_a.shape != sig_b.shape:
        raise ValueError(f"shape mismatch: mu {mu_a.shape} vs {mu_b.shape}, sigma {sig_a.shape} vs {sig_b.shape}")

    diff = mu_a - mu_b
    tr_covmean = _trace_sqrt_product(sig_a, sig_b)
    if not np.isfinite(tr_covmean):
        offset = eps * np.eye(sig_a.shape[0])
        tr_covmean = _trace_sqrt_product(sig_a + offset, sig_b + offset)
        if not np.isfinite(tr_covmean):
            raise ValueError("Fréchet distance is not finite even after adding eps to the covariances")

    fid = float(diff @ diff + np.trace(sig_a) + np.trace(sig_b) - 2.0 * tr_covmean)
    return max(fid, 0.0)  # tiny negative values are round-off; a distance is never negative


def _psd_sqrt(m: np.ndarray) -> np.ndarray:
    """Symmetric square root of a symmetric PSD matrix via eigendecomposition (negative round-off clipped to 0)."""
    w, v = np.linalg.eigh((m + m.T) / 2)
    return (v * np.sqrt(np.clip(w, 0.0, None))) @ v.T


def _trace_sqrt_product(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
    """Tr((Σ_a Σ_b)^{1/2}) computed as Σ sqrt(eig(A Σ_b A)), A = Σ_a^{1/2}."""
    root_a = _psd_sqrt(sig_a)
    m = root_a @ sig_b @ root_a
    w = np.linalg.eigvalsh((m + m.T) / 2)
    return float(np.sqrt(np.clip(w, 0.0, None)).sum())


def save_stats(stats: FIDStats, path: Path) -> Path:
    """
    Chức năng:
        Lưu thống kê tham chiếu ra `.npz` để cả nhóm dùng chung một file.

    Lưu ý kỹ thuật:
        - File này nằm trong `data/` (gitignored); chia sẻ qua drive chung cùng checkpoint (xem TEAM_GUIDE.md).
        - Lưu cả `extractor` (tên backbone + phiên bản thư viện) dưới dạng chuỗi numpy (không cần pickle), để khi
          so sánh biết hai thống kê có cùng thiết lập hay không.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, mu=stats.mu, sigma=stats.sigma, num_images=np.int64(stats.num_images),
             extractor=np.str_(stats.extractor))
    return path


def load_stats(path: Path) -> FIDStats:
    """
    Chức năng:
        Nạp thống kê tham chiếu đã lưu.

    Lưu ý kỹ thuật:
        - `allow_pickle=False` để file từ người khác không thể chạy code.
        - Thiếu file thì báo lỗi kèm lệnh tạo file, không tự tính âm thầm (mỗi người tự tính sẽ ra FID lệch nhau).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"FID reference statistics not found: {path}. Create them once with "
                                f"`python -m gen.eval.benchmark --reference-stats` (or get the shared file from the "
                                f"team drive).")
    with np.load(path, allow_pickle=False) as data:
        extractor = str(data["extractor"]) if "extractor" in data.files else "unknown"
        return FIDStats(mu=data["mu"].astype(np.float64), sigma=data["sigma"].astype(np.float64),
                        num_images=int(data["num_images"]), extractor=extractor)


def _real_batches(split: str, root: Path, batch_size: int, num_workers: int,
                  max_images: int | None = None, seed: int = 2026) -> Iterator[Tensor]:
    """Batches `[B, 3, 64, 64]` in [-1, 1] of one CelebA split, through the SHARED transform of gen.data.celeba."""
    # Import lười: gen.eval.fid vẫn import được (và test chạy được) khi chưa có dataset/torchvision.
    from gen.data.celeba import get_celeba, make_dataloader

    ds = get_celeba(split, root, max_samples=max_images, seed=seed)  # type: ignore[arg-type]
    loader = make_dataloader(ds, batch_size, shuffle=False, num_workers=num_workers, seed=seed, drop_last=False)
    yield from loader


def compute_reference_stats(root: Path, out_path: Path, batch_size: int = 250,
                            device: str | torch.device = "cuda", num_workers: int = 0) -> FIDStats:
    """
    Chức năng:
        Tính thống kê tham chiếu MỘT LẦN từ toàn bộ split test của CelebA (19.962 ảnh) với transform chung.

    Lưu ý kỹ thuật:
        - Chỉ một người chạy hàm này, rồi chia sẻ file `.npz`; nếu mỗi người tự tính, FID có thể lệch nhau vì khác
          phiên bản thư viện.
        - Dùng TOÀN BỘ split test (không lấy mẫu con): N lớn nhất có thể → ước lượng Σ_r ít nhiễu nhất. Dùng test
          (không phải train) để tham chiếu độc lập với dữ liệu model đã thấy (CLAUDE.md: test chỉ dùng cho FID).
        - `num_workers=0` mặc định: việc chạy một lần, nút thắt là Inception trên GPU chứ không phải đọc JPEG; và
          tránh rắc rối spawn worker trên Windows. Tăng lên nếu muốn nhanh hơn.
        - `drop_last=False`, `shuffle=False`: phải dùng ĐỦ mọi ảnh, thứ tự không ảnh hưởng thống kê.
    """
    feats = extract_features(_real_batches("test", Path(root), batch_size, num_workers),
                             build_feature_extractor(device), device)
    stats = stats_from_features(feats)
    save_stats(stats, Path(out_path))
    return stats


def real_baseline_fid(root: Path, reference: FIDStats, num_images: int = 10_000, batch_size: int = 250,
                      seed: int = 2026, device: str | torch.device = "cuda", num_workers: int = 0) -> float:
    """
    Chức năng:
        Mốc "sàn" cho bảng kết quả: FID của `num_images` ảnh THẬT (split valid, tập con có seed) so với thống kê test.
        Một model hoàn hảo cũng chỉ đạt khoảng giá trị này với cùng N.

    Lưu ý kỹ thuật:
        - Dùng split valid (không phải train) để mốc này không bị "lợi" bởi ảnh model đã học, và không chạm vào test
          ngoài vai trò tham chiếu.
        - Cùng N với ảnh sinh (`fid_num_samples`) vì FID lệch theo N; khác N thì mốc này vô nghĩa.
    """
    feats = extract_features(_real_batches("valid", Path(root), batch_size, num_workers, num_images, seed),
                             build_feature_extractor(device), device)
    return frechet_distance(stats_from_features(feats), reference)


def generated_batches(model: BaseGenerativeModel, num_images: int, batch_size: int, seed: int) -> Iterator[Tensor]:
    """
    Chức năng:
        Sinh `num_images` ảnh theo từng batch, có seed, để đưa vào FID.

    Lưu ý kỹ thuật:
        - Generator: không giữ cả 10.000 ảnh trên GPU cùng lúc.
        - Một `torch.Generator` CPU duy nhất cho cả dãy batch → cùng seed cho cùng 10.000 nhiễu trên mọi máy
          (contract: nhiễu tạo trên CPU rồi chuyển sang device).
        - Kiểm tra shape theo contract ngay tại đây: model trả sai shape thì báo lỗi rõ, thay vì lỗi khó hiểu trong
          Inception.
    """
    if num_images <= 0 or batch_size <= 0:
        raise ValueError(f"num_images and batch_size must be positive, got {num_images}, {batch_size}")
    g = make_generator(seed)
    remaining = num_images
    while remaining > 0:
        n = min(batch_size, remaining)
        images = model.sample(n, generator=g)
        if tuple(images.shape) != (n, *model.image_shape):
            raise ValueError(f"{type(model).__name__}.sample({n}) returned {tuple(images.shape)}, "
                             f"expected {(n, *model.image_shape)}")
        yield images
        remaining -= n


def compute_fid(model: BaseGenerativeModel, reference: FIDStats, num_images: int = 10_000, batch_size: int = 250,
                seed: int = 2026, device: str | torch.device = "cuda") -> float:
    """
    Chức năng:
        FID của một model so với thống kê tham chiếu chung.

    Lưu ý kỹ thuật:
        - DDPM với 10.000 ảnh × 1000 bước rất lâu (có thể hàng giờ): chạy qua đêm, hoặc báo thêm FID bằng DDIM, ghi rõ.
        - Cảnh báo (không chặn) khi thống kê tham chiếu được tạo bằng extractor/phiên bản thư viện khác máy đang chạy:
          con số vẫn tính được, nhưng người viết báo cáo phải biết nó không so được với các lần chạy khác.
    """
    current = _extractor_tag()
    if reference.extractor != current:
        warnings.warn(f"FID reference stats were made with '{reference.extractor}', this run uses '{current}'. "
                      f"FIDs from different settings are not comparable (CLAUDE.md).", stacklevel=2)
    extractor = build_feature_extractor(device)
    feats = extract_features(generated_batches(model, num_images, batch_size, seed), extractor, device)
    del extractor
    return frechet_distance(stats_from_features(feats), reference)
