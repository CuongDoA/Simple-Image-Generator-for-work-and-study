"""VAE training: loss, build() and train_step() (member A).

Hàm mục tiêu: cực đại ELBO, tức cực tiểu
    L(x) = E_q(z|x)[ -log p(x|z) ] + β · KL( q(z|x) || N(0, I) )
         ≈ ||x − x̂||² (tổng theo pixel)  + β · KL (dạng đóng)
- Số hạng tái tạo: decoder Gaussian phương sai cố định → −log p(x|z) tỉ lệ với tổng bình phương sai số (MSE "sum").
  Với MSE sum, phương sai ngầm định là σ² = 0.5 (vì −log N(x; x̂, σ²) = ||x − x̂||² / (2σ²) + hằng số).
- KL giữa hai Gaussian chéo có dạng đóng: −½ Σ (1 + logvar − mu² − exp(logvar)).

Các núm ablation (đều nằm trong `[model]` của `configs/vae.toml`, đổi là train lại được, không phải sửa code):
    `beta` (β-VAE), `kl_warmup_steps` (KL annealing), `latent_dim`, `base_channels`, `lr`.
Gợi ý bảng ablation cho báo cáo: β ∈ {0.5, 1, 2}; warmup ∈ {0, 5000}; latent ∈ {32, 128, 256} → FID, LPIPS, active_dims.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from gen.common.config import ExperimentConfig
from gen.vae.model import VAE

# Ngưỡng (nats) để coi một chiều latent là "còn hoạt động": KL trung bình theo batch của chiều đó > 0.01.
# Đây là xấp xỉ rẻ của "active units" (Burda et al., 2016), đủ để thấy posterior collapse trên log.
ACTIVE_DIM_KL_THRESHOLD: float = 0.01
# Chỉ các khóa này của `[model]` là tham số kiến trúc; còn lại (lr, betas, beta, kl_warmup_steps) là khóa train-only.
_MODEL_KWARGS: tuple[str, ...] = ("latent_dim", "base_channels")


@dataclass(slots=True)
class VAELoss:
    total: Tensor  # scalar, what you call backward() on
    recon: Tensor  # scalar
    kl: Tensor  # scalar
    kl_per_dim: Tensor  # [latent_dim], KL trung bình theo batch của từng chiều (để đo posterior collapse)


def vae_loss(x: Tensor, x_hat: Tensor, mu: Tensor, logvar: Tensor, beta: float = 1.0) -> VAELoss:
    """
    Chức năng:
        Loss ELBO âm = tái tạo + β·KL. `train_step` gọi hàm này. Đầu vào `x`, `x_hat` là `[B, 3, 64, 64]`;
        `mu`, `logvar` là `[B, latent_dim]`. Mọi số hạng là trung bình theo batch, tổng theo pixel / theo chiều latent.

    Lưu ý kỹ thuật:
        - Dùng reduction "sum theo pixel" rồi chia B: nếu lấy mean theo pixel (chia thêm 3·64·64 = 12.288) thì số hạng
          tái tạo nhỏ đi hàng vạn lần so với KL → KL áp đảo, encoder bỏ qua ảnh (posterior collapse) và ảnh mờ hẳn.
          Hai cách chỉ khác nhau một hằng số nhân, tương đương với việc đổi β rất lớn.
        - Tính loss ở float32 kể cả khi forward chạy AMP: tổng 12.288 bình phương ở fp16 dễ tràn (max ≈ 65.504).
          Hàm tự ép `.float()` để người gọi không phải nhớ.
        - Điểm yếu: MSE coi mọi pixel độc lập, phạt sai lệch nhỏ về vị trí rất nặng → decoder "đoán trung bình" → mờ.
          Cải tiến: L1 / perceptual loss / học σ của decoder (σ-VAE).
    """
    x, x_hat, mu, logvar = x.float(), x_hat.float(), mu.float(), logvar.float()
    batch = x.shape[0]
    recon = F.mse_loss(x_hat, x, reduction="sum") / batch
    # KL từng phần tử [B, latent_dim]; giữ lại trung bình theo chiều để đo active_dims, không tốn thêm phép tính lớn.
    kl_elem = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
    kl_per_dim = kl_elem.mean(dim=0)
    kl = kl_per_dim.sum()  # = tổng theo chiều / B, đúng như công thức trong hướng dẫn nhóm
    return VAELoss(total=recon + beta * kl, recon=recon, kl=kl, kl_per_dim=kl_per_dim)


def build(cfg: ExperimentConfig) -> tuple[VAE, dict[str, torch.optim.Optimizer]]:
    """
    Chức năng:
        Dựng model + optimizer từ config. `gen.train` và `registry.load_model` gọi qua registry.

    Lưu ý kỹ thuật:
        - Các khóa train-only (`lr`, `betas`, `beta`, `kl_warmup_steps`) nằm chung `[model]` nhưng không truyền vào
          `VAE(...)`; chỉ lọc `latent_dim`, `base_channels`. Truyền `**cfg.model` sẽ lỗi `unexpected keyword`.
        - `registry.load_model` dựng lại model từ config lưu trong checkpoint (dict thuần: `betas` là list), nên ép
          `tuple(...)` ở đây.
        - Adam lr 2e-4, betas (0.9, 0.999): mặc định an toàn cho VAE tích chập có BatchNorm. Không dùng weight decay vì
          KL đã là một dạng điều chuẩn trên latent. Cải tiến có thể thử: AdamW + cosine LR schedule.
        - Optimizer đặt tên "main" (DCGAN có "G"/"D"): checkpoint lưu theo tên này để resume.
    """
    model_kwargs = {k: v for k, v in cfg.model.items() if k in _MODEL_KWARGS}
    model = VAE(**model_kwargs)
    beta1, beta2 = cfg.model.get("betas", (0.9, 0.999))
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg.model["lr"]), betas=(float(beta1), float(beta2)))
    return model, {"main": opt}


def kl_weight(step: int, beta: float, warmup_steps: int) -> float:
    """
    Chức năng:
        KL annealing: tăng β tuyến tính từ 0 tới `beta` trong `warmup_steps` step đầu (giảm posterior collapse).

    Lưu ý kỹ thuật:
        - Lý do (Bowman et al., 2016): đầu quá trình train, decoder còn kém nên cách rẻ nhất để giảm loss là đẩy KL về 0
          (encoder bỏ qua ảnh). Cho β ≈ 0 lúc đầu thì model học tái tạo trước, rồi mới bị ép về prior.
        - Mặc định 5.000 step ≈ 4 epoch đầu (≈ 1.271 step/epoch ở batch 128). Ghi giá trị này vào log (`beta`) để giải
          thích đường cong loss: tổng loss có thể TĂNG trong giai đoạn warmup vì β đang tăng, không phải lỗi.
        - Điểm yếu: lịch tuyến tính một lần; có thể thử lịch chu kỳ (cyclical annealing, Fu et al., 2019) hoặc
          free bits (Kingma et al., 2016) như ablation.
    """
    if warmup_steps <= 0:
        return float(beta)
    return float(beta) * min(1.0, max(step, 0) / warmup_steps)


def train_step(model: VAE, batch: Tensor, optimizers: dict[str, torch.optim.Optimizer],
               scaler: torch.amp.GradScaler, step: int, cfg: ExperimentConfig) -> dict[str, float]:
    """
    Chức năng:
        Một bước tối ưu VAE trên một batch ảnh `[B, 3, 64, 64]` trong [-1, 1]. `gen.train` gọi lặp lại hàm này.
        Trả `{"loss", "recon", "kl", "beta", "mse_px", "active_dims"}`, mọi giá trị là float Python.

    Lưu ý kỹ thuật:
        - `model.train()` ở đầu là bắt buộc: `gen.train` gọi `model.sample()` để lưu ảnh mẫu, việc này chuyển model
          sang eval (BatchNorm sẽ dùng running stats thay vì thống kê batch).
        - `batch` đã nằm trên device (gen.train chuyển); không gọi `.to()` lần nữa.
        - AMP (fp16 + GradScaler) chỉ bật khi `cfg.train.amp` VÀ batch nằm trên CUDA: trên CPU (test) autocast "cuda"
          không có tác dụng và chỉ sinh cảnh báo. Forward chạy fp16 cho nhanh; loss tính ở fp32 trong `vae_loss`.
        - Loss NaN/inf thì raise `FloatingPointError` TRƯỚC backward, để gen.train dừng sớm, không ghi checkpoint hỏng.
        - `grad_clip` (tùy chọn, `[train]`): phải `scaler.unscale_` trước khi clip, nếu không sẽ clip trên gradient đã
          bị nhân hệ số scale (vô tác dụng).
        - Metrics phụ: `mse_px` = MSE trung bình mỗi pixel (dễ đọc hơn `recon` vốn là tổng 12.288 pixel);
          `active_dims` = số chiều latent có KL > 0.01 nats (theo dõi posterior collapse, dùng trong phần Analysis).
    """
    model.train()
    opt = optimizers["main"]
    opt.zero_grad(set_to_none=True)

    use_amp = bool(cfg.train.amp) and batch.is_cuda
    with torch.autocast(device_type=batch.device.type, dtype=torch.float16, enabled=use_amp):
        out = model(batch)

    beta = kl_weight(step, float(cfg.model.get("beta", 1.0)), int(cfg.model.get("kl_warmup_steps", 0)))
    loss = vae_loss(batch, out.x_hat, out.mu, out.logvar, beta=beta)
    if not torch.isfinite(loss.total):
        raise FloatingPointError(
            f"VAE loss is not finite at step {step}: recon={loss.recon.item()}, kl={loss.kl.item()}. "
            "Thử giảm lr hoặc tắt amp trong configs/vae.toml."
        )

    scaler.scale(loss.total).backward()
    if cfg.train.grad_clip:
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(cfg.train.grad_clip))
    scaler.step(opt)
    scaler.update()

    with torch.no_grad():
        active = int((loss.kl_per_dim > ACTIVE_DIM_KL_THRESHOLD).sum().item())
        mse_px = loss.recon.item() / math.prod(batch.shape[1:])
    return {
        "loss": loss.total.item(),
        "recon": loss.recon.item(),
        "kl": loss.kl.item(),
        "beta": beta,
        "mse_px": mse_px,
        "active_dims": float(active),
    }
