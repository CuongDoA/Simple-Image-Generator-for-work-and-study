"""VAE for 64x64 RGB (member A). Encoder → (mu, logvar) → reparameterize → Decoder.

Tổng quan thiết kế (đọc trước khi vấn đáp):
    - Mô hình: VAE gốc của Kingma & Welling (2014), encoder/decoder tích chập kiểu DCGAN (Radford et al., 2016):
      4 tầng hạ mẫu stride 2 (64→32→16→8→4) và 4 tầng tăng mẫu đối xứng. Chọn kiến trúc "giống DCGAN" có chủ ý để
      so sánh công bằng với DCGAN của nhóm: khác biệt FID chủ yếu đến từ HÀM MỤC TIÊU (ELBO vs. adversarial), không phải
      từ độ sâu mạng.
    - Latent: z ∈ R^latent_dim, prior p(z) = N(0, I), posterior q(z|x) = N(mu, diag(exp(logvar))).
    - Sinh ảnh: z ~ N(0, I) → decoder (không dùng encoder). Đó là lý do `sample()` không gọi `encode()`.
    - Nội suy: tuyến tính (`interpolation_mode = "linear"`), vì KL kéo posterior về gần N(0, I) nên không gian ẩn
      tương đối "trơn"; xem lưu ý ở `gen.common.latent.lerp` về chuẩn của điểm giữa.

Điểm yếu đã biết (nên viết trong mục Analysis / Limitations của báo cáo):
    - Ảnh mờ: loss tái tạo L2 ứng với decoder Gaussian phương sai cố định, nên decoder học giá trị TRUNG BÌNH của các
      ảnh có thể có → mất chi tiết tần số cao (tóc, nền). FID của VAE thường kém DCGAN/DDPM vì vậy.
    - "Prior hole": vùng có mật độ cao dưới prior N(0, I) mà encoder ít khi ánh xạ tới → mẫu từ prior kém hơn ảnh
      tái tạo. `VAE.reconstruct()` giúp tách hai loại lỗi này khi phân tích.
    - Posterior collapse một phần: nhiều chiều latent có KL ≈ 0 (không mang thông tin). `train.py` log `active_dims`
      để đo hiện tượng này.

Hướng cải tiến (ablation / phần mở rộng, nếu còn thời gian):
    - β-VAE: đổi `beta` trong `configs/vae.toml` (β < 1 ảnh nét hơn nhưng mẫu từ prior kém hơn; β > 1 ngược lại).
    - Học phương sai decoder (σ-VAE, Rybkin et al., 2021) hoặc thêm perceptual loss để ảnh bớt mờ.
    - Thêm ResBlock / tăng `base_channels`; prior mạnh hơn (VampPrior, hoặc hai giai đoạn: VAE → mô hình prior trên z).
    - Conditional VAE (thêm nhãn thuộc tính CelebA) — chính là phần mở rộng "conditional generation" của đề tài.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import torch
from torch import Tensor, nn

from gen.common.base import BaseGenerativeModel, InterpolationMode

# Kẹp logvar trước khi exp(): exp(20) ≈ 4.9e8 và exp(-30) ≈ 9e-14 vẫn biểu diễn được ở fp32, nhưng logvar lớn hơn
# (hay gặp ở vài step đầu khi train AMP) làm exp() ra inf → loss NaN. Kẹp chỉ cắt các giá trị cực đoan, trong khoảng
# hợp lệ gradient vẫn bình thường.
LOGVAR_MIN: float = -30.0
LOGVAR_MAX: float = 20.0
# Kích thước feature map nhỏ nhất sau 4 lần hạ mẫu stride 2: 64 / 2**4 = 4.
_BOTTLENECK_SIZE: int = 4


@dataclass(slots=True)
class VAEOutput:
    x_hat: Tensor  # [B, 3, 64, 64] in [-1, 1]
    mu: Tensor  # [B, latent_dim]
    logvar: Tensor  # [B, latent_dim]


class Encoder(nn.Module):
    """Conv encoder: [B, 3, 64, 64] → (mu, logvar), each [B, latent_dim]."""

    def __init__(self, latent_dim: int = 128, base_channels: int = 32) -> None:
        """
        Chức năng:
            Dựng encoder tích chập 4 tầng hạ mẫu 64→32→16→8→4, rồi 2 đầu Linear ra mu và logvar.

        Lưu ý kỹ thuật:
            - base_channels=32, latent_dim=128 ≈ 1,74 triệu tham số (cả VAE ≈ 2,96 triệu), batch 128 vừa 8 GB.
            - Lý do `Conv2d(k=4, s=2, p=1)`: hạ mẫu đúng một nửa mà không cần pooling (mạng tự học cách hạ mẫu);
              kernel 4 chia hết cho stride 2 nên các vùng nhận cảm chồng lên nhau đều đặn.
            - LeakyReLU(0.2) thay vì ReLU: giữ gradient cho giá trị âm, encoder ổn định hơn (giống discriminator DCGAN).
              BatchNorm giúp train nhanh và ổn định với lr 2e-4.
            - Hai đầu Linear riêng cho mu và logvar (thay vì một Linear ra 2·latent_dim rồi tách): tương đương về toán,
              nhưng đọc code rõ hơn.
            - Điểm yếu: chỉ 4 tầng conv, không có ResBlock → năng lực biểu diễn hạn chế; đổi lại train nhanh, dễ giải
              thích và cùng cỡ với DCGAN.
        """
        super().__init__()
        c = base_channels
        channels = [3, c, 2 * c, 4 * c, 8 * c]
        layers: list[nn.Module] = []
        for c_in, c_out in zip(channels[:-1], channels[1:], strict=True):
            # bias=False vì BatchNorm ngay sau đã có tham số dịch (beta) → bias của conv là thừa.
            layers += [nn.Conv2d(c_in, c_out, kernel_size=4, stride=2, padding=1, bias=False),
                       nn.BatchNorm2d(c_out),
                       nn.LeakyReLU(0.2, inplace=True)]
        self.features = nn.Sequential(*layers)  # [B, 3, 64, 64] → [B, 8c, 4, 4]
        flat = 8 * c * _BOTTLENECK_SIZE * _BOTTLENECK_SIZE
        self.fc_mu = nn.Linear(flat, latent_dim)
        self.fc_logvar = nn.Linear(flat, latent_dim)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """
        Chức năng:
            `x [B, 3, 64, 64]` → `(mu, logvar)`, mỗi cái `[B, latent_dim]`.

        Lưu ý kỹ thuật:
            - Dự đoán `logvar` (log phương sai) thay vì `std`: không cần ràng buộc dương, và KL có dạng đóng theo
              logvar. `logvar` được kẹp trong [LOGVAR_MIN, LOGVAR_MAX] để `exp()` không tràn số khi train AMP.
        """
        h = self.features(x).flatten(1)  # [B, 8c*4*4]
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h).clamp(LOGVAR_MIN, LOGVAR_MAX)
        return mu, logvar


class Decoder(nn.Module):
    """Transposed-conv decoder: z [B, latent_dim] → image [B, 3, 64, 64] in [-1, 1]."""

    def __init__(self, latent_dim: int = 128, base_channels: int = 32) -> None:
        """
        Chức năng:
            Dựng decoder đối xứng với encoder: Linear → reshape [8c, 4, 4] → 4 khối ConvTranspose2d → Tanh.

        Lưu ý kỹ thuật:
            - Tanh ở cuối là bắt buộc: dữ liệu (Normalize(0.5, 0.5)) và contract đều ở [-1, 1].
            - Thêm BatchNorm + ReLU ngay sau Linear (giống tầng đầu generator DCGAN): đưa tensor vừa reshape về cùng
              thang đo với các khối conv phía sau, train ổn định hơn so với đưa thẳng output Linear vào ConvTranspose.
            - Tầng cuối không có BatchNorm: BN sẽ ép phân phối pixel đầu ra về trung bình 0 / phương sai 1 theo batch,
              làm lệch màu.
            - Điểm yếu / cải tiến: ConvTranspose có thể sinh vân "bàn cờ" (checkerboard); thay bằng
              `Upsample(nearest) + Conv2d(k=3)` (Odena et al., 2016) là một ablation hợp lý nếu thấy vân lưới.
        """
        super().__init__()
        c = base_channels
        self.base_channels = base_channels  # forward cần để reshape về [8c, 4, 4]
        self.fc = nn.Linear(latent_dim, 8 * c * _BOTTLENECK_SIZE * _BOTTLENECK_SIZE)
        layers: list[nn.Module] = [nn.BatchNorm2d(8 * c), nn.ReLU(inplace=True)]
        channels = [8 * c, 4 * c, 2 * c, c]
        for c_in, c_out in zip(channels[:-1], channels[1:], strict=True):
            layers += [nn.ConvTranspose2d(c_in, c_out, kernel_size=4, stride=2, padding=1, bias=False),
                       nn.BatchNorm2d(c_out),
                       nn.ReLU(inplace=True)]
        layers += [nn.ConvTranspose2d(c, 3, kernel_size=4, stride=2, padding=1), nn.Tanh()]  # 32 → 64, ra [-1, 1]
        self.net = nn.Sequential(*layers)  # [B, 8c, 4, 4] → [B, 3, 64, 64]

    def forward(self, z: Tensor) -> Tensor:
        """
        Chức năng:
            `z [B, latent_dim]` → ảnh `[B, 3, 64, 64]` trong [-1, 1].

        Lưu ý kỹ thuật:
            - Không có thêm lưu ý.
        """
        h = self.fc(z).view(-1, 8 * self.base_channels, _BOTTLENECK_SIZE, _BOTTLENECK_SIZE)
        return self.net(h)


class VAE(BaseGenerativeModel):
    """Variational auto-encoder. Generation: z ~ N(0, I) → decoder."""

    name: ClassVar[str] = "vae"
    interpolation_mode: ClassVar[InterpolationMode] = "linear"

    def __init__(self, latent_dim: int = 128, base_channels: int = 32) -> None:
        """
        Chức năng:
            Gắn encoder + decoder; lưu `latent_dim`.

        Lưu ý kỹ thuật:
            - Tên tham số phải khớp khóa trong `[model]` của `configs/vae.toml`. `build()` chỉ lọc ra hai khóa này
              (không truyền cả `**cfg.model`, vì `[model]` còn chứa khóa train-only như `lr`, `beta`).
            - `latent_dim = 128`: đủ cho khuôn mặt 64×64 (các bài thường dùng 64–256). Latent nhỏ → mờ hơn; latent lớn →
              nhiều chiều bị collapse (KL ≈ 0). Ablation gợi ý: 32 / 128 / 256, so FID và `active_dims`.
        """
        super().__init__()
        if latent_dim <= 0 or base_channels <= 0:
            raise ValueError(f"latent_dim and base_channels must be positive, got {latent_dim}, {base_channels}")
        self.latent_dim = latent_dim
        self.encoder = Encoder(latent_dim, base_channels)
        self.decoder = Decoder(latent_dim, base_channels)

    @property
    def latent_shape(self) -> tuple[int, ...]:
        """
        Chức năng:
            Shape latent: `(latent_dim,)`.

        Lưu ý kỹ thuật:
            - `sample_latent`, `interpolate` và test contract đều dựa vào giá trị này.
        """
        return (self.latent_dim,)

    def encode(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """
        Chức năng:
            Ảnh `[B, 3, 64, 64]` → `(mu, logvar)`. Dùng khi train và khi nội suy giữa hai ảnh THẬT (tùy chọn cho
            báo cáo).

        Lưu ý kỹ thuật:
            - Không có thêm lưu ý.
        """
        return self.encoder(x)

    @staticmethod
    def reparameterize(mu: Tensor, logvar: Tensor) -> Tensor:
        """
        Chức năng:
            Reparameterization trick: `z = mu + exp(0.5 * logvar) * eps`, eps ~ N(0, I), để gradient đi qua phép lấy
            mẫu.

        Lưu ý kỹ thuật:
            - Vì sao cần: lấy mẫu trực tiếp z ~ N(mu, σ²) không khả vi theo mu, σ. Tách nguồn ngẫu nhiên ra eps (không
              phụ thuộc tham số) thì z là hàm khả vi của (mu, logvar) → backprop được về encoder.
            - `exp(0.5·logvar) = σ`.
            - Chỉ dùng khi train; khi sinh ảnh thì lấy z thẳng từ N(0, I). Dùng RNG toàn cục (đã seed 42 trong
              `gen.train`), không cần generator riêng vì đây không phải bước đánh giá.
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + std * eps

    def decode(self, z: Tensor) -> Tensor:
        """
        Chức năng:
            `z [B, latent_dim]` → ảnh `[B, 3, 64, 64]` trong [-1, 1].

        Lưu ý kỹ thuật:
            - Không có thêm lưu ý.
        """
        return self.decoder(z)

    def forward(self, x: Tensor) -> VAEOutput:
        """
        Chức năng:
            Lượt forward khi train: encode → reparameterize → decode.

        Lưu ý kỹ thuật:
            - Luôn lấy mẫu z, tức ước lượng ELBO bằng Monte Carlo 1 mẫu cho mỗi ảnh (đủ tốt với batch 128, như bài gốc).
              Muốn tái tạo tất định thì dùng `reconstruct()`.
        """
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return VAEOutput(self.decode(z), mu, logvar)

    def reconstruct(self, x: Tensor) -> Tensor:
        """
        Chức năng:
            Tái tạo tất định `x [B, 3, 64, 64]` → `x_hat [B, 3, 64, 64]` qua `z = mu` (không lấy mẫu). Dùng cho phân
            tích lỗi trong báo cáo: đặt cạnh nhau ảnh thật / ảnh tái tạo / ảnh sinh từ prior để tách "lỗi tái tạo"
            (decoder mờ) khỏi "lỗi prior hole" (z từ N(0, I) rơi vào vùng encoder ít dùng).

        Lưu ý kỹ thuật:
            - Không thuộc contract chung; bộ đánh giá không gọi hàm này.
            - Chạy ở eval mode + `inference_mode` như `sample()`, trả float32 trong [-1, 1].
        """
        self.eval()
        with torch.inference_mode():
            mu, _ = self.encode(x.to(self.device))
            x_hat = self.decode(mu)
        return x_hat.float().clamp(-1, 1)

    def sample_latent(self, n: int, generator: torch.Generator | None = None) -> Tensor:
        """
        Chức năng:
            z ~ N(0, I), shape `[n, latent_dim]`, trên device của model.

        Lưu ý kỹ thuật:
            - Tạo trên CPU (theo generator) rồi chuyển device: cùng seed ⇒ cùng nhiễu dù chạy CPU hay GPU (benchmark
              công bằng giữa các máy). Gọi `torch.randn(..., device="cuda", generator=g_cpu)` sẽ báo lỗi.
            - Gọi nhiều lần với CÙNG một generator thì mỗi lần ra nhiễu khác (FID gọi lặp `sample(250, generator=g)`).
        """
        return torch.randn((n, self.latent_dim), generator=generator, dtype=torch.float32).to(self.device)

    def sample(self, n: int, z: Tensor | None = None, generator: torch.Generator | None = None) -> Tensor:
        """
        Chức năng:
            Sinh `n` ảnh: z ~ N(0, I) → decoder. Trả `[n, 3, 64, 64]`, float32, trong [-1, 1].

        Lưu ý kỹ thuật:
            - `self.eval()` PHẢI đứng trước khi decode: BatchNorm ở train mode dùng thống kê của batch hiện tại → một
              ảnh phụ thuộc vào các ảnh khác trong batch (test `independent_of_batch_composition` bắt lỗi này), FID ở
              batch 250 và ảnh nội suy sẽ không khớp nhau.
            - `torch.inference_mode()`: không lưu đồ thị autograd → nhanh hơn, ít VRAM hơn khi benchmark.
            - `clamp(-1, 1)` chỉ là lưới an toàn (Tanh đã ở [-1, 1]); `.float()` phòng khi được gọi trong autocast.
            - Khi `z` được truyền vào thì `generator` không dùng: decoder VAE tất định, cùng z ⇒ cùng ảnh.
            - Ảnh VAE thường mờ: đó là đặc trưng của model (loss tái tạo L2), nên nêu trong báo cáo khi so FID.
        """
        if z is None:
            z = self.sample_latent(n, generator)
        else:
            z = z.to(device=self.device, dtype=torch.float32)
        if tuple(z.shape) != (n, self.latent_dim):
            raise ValueError(f"expected z of shape {(n, self.latent_dim)}, got {tuple(z.shape)}")
        self.eval()
        with torch.inference_mode():
            x = self.decode(z)
        return x.float().clamp(-1, 1)
