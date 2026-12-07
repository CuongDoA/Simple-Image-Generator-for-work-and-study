"""Small UNet ε-predictor for 64x64 DDPM (time embedding + ResBlocks + attention at 16x16)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def timestep_embedding(t: Tensor, dim: int, max_period: int = 10_000) -> Tensor:
    """
    Chức năng:
        Embedding sinusoidal cho bước thời gian t (như positional encoding của Transformer). `[B]` → `[B, dim]`.

    Lưu ý kỹ thuật:
        - Tạo `freqs` trên cùng device với `t`.
    """
    half = dim //2
    steps = torch.arange(half, dtype=torch.float32, device=t.device)
    freqs = torch.exp(-math.log(max_period) * steps / half)
    args = t[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat(
            [embedding, torch.zeros_like(embedding[:, :1])], dim=-1
        )
    return embedding
 


class ResBlock(nn.Module):
    """GroupNorm → SiLU → Conv, plus time-embedding projection, with a residual connection."""

    def __init__(self, in_channels: int, out_channels: int, temb_dim: int, dropout: float = 0.1) -> None:
        """
        Chức năng:
            Khối residual có điều kiện theo thời gian.

        Lưu ý kỹ thuật:
            - GroupNorm cần số kênh chia hết cho 32: base_channels phải là bội của 32 (hoặc giảm số nhóm khi test
              model tí hon).
        """
        super().__init__()
        self.norm1 = nn.GroupNorm(32, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.temb_proj = nn.Linear(temb_dim, out_channels)
        self.norm2 = nn.GroupNorm(32, out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.skip = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x: Tensor, temb: Tensor) -> Tensor:
        """
        Chức năng:
            `x [B, in, H, W]`, `temb [B, temb_dim]` → `[B, out, H, W]`.

        Lưu ý kỹ thuật:
            - Không có thêm lưu ý.
        """
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.temb_proj(F.silu(temb))[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.skip(x)


class AttentionBlock(nn.Module):
    """Single-head self-attention over spatial positions (used at 16x16)."""

    def __init__(self, channels: int) -> None:
        """
        Chức năng:
            Self-attention giúp mô hình hóa quan hệ xa (vd hai mắt đối xứng trên khuôn mặt).

        Lưu ý kỹ thuật:
            - Chỉ đặt ở 16×16: ở 64×64 ma trận attention 4096×4096 mỗi ảnh là quá nặng cho 8 GB.
        """
        super().__init__()
        self.norm = nn.GroupNorm(32, channels)
        self.qkv = nn.Conv2d(channels, 3* channels, 1)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        """
        Chức năng:
            `[B, C, H, W]` → `[B, C, H, W]` (residual).

        Lưu ý kỹ thuật:
            - SDPA nhận q/k/v cùng layout `[B, heads, L, D]`; thêm chiều heads=1.
        """
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.norm(x)).chunk(3, dim = 1)
        q = q.flatten(2).transpose(1, 2).unsqueeze(1)  # [B, 1, HW, C]
        k = k.flatten(2).transpose(1, 2).unsqueeze(1)  # [B, 1, HW, C]  (SDPA computes q @ k^T itself)
        v = v.flatten(2).transpose(1, 2).unsqueeze(1)  # [B, 1, HW, C]

        h = F.scaled_dot_product_attention(q, k, v)    # [B, 1, HW, C]
        h = h.squeeze(1).transpose(1, 2).reshape(B, C, H, W)

        return x + self.proj(h)



class UNet(nn.Module):
    """ε_θ(x_t, t): [B, 3, 64, 64], [B] → [B, 3, 64, 64]."""

    def __init__(self, in_channels: int = 3, base_channels: int = 64, channel_mult: tuple[int, ...] = (1, 2, 2, 2),
                 num_res_blocks: int = 2, attn_resolutions: tuple[int, ...] = (16,), dropout: float = 0.1,
                 image_size: int = 64) -> None:
        """
        Chức năng:
            UNet nhỏ kiểu DDPM: nhánh xuống (ResBlock ×num_res_blocks + Downsample), giữa (Res–Attn–Res),
            nhánh lên (ResBlock ×(num_res_blocks+1) có skip + Upsample), đầu ra GroupNorm → SiLU → Conv 3 kênh.

        Lưu ý kỹ thuật:
            - Bài DDPM gốc dùng base=128 (~35.7M tham số cho 32×32); base=64 nhỏ hơn khoảng 4 lần. Đếm thật bằng
              `model.num_parameters()` và ghi vào báo cáo. Batch 64 + AMP dự kiến vừa 8 GB. Hết VRAM thì giảm batch
              trong `configs/ddpm.toml`, không giảm kiến trúc giữa chừng (sẽ phải train lại từ đầu).
            - Đây là phần tốn thời gian nhất của cả đề: ước tính nhiều giờ trên RTX 4060 Laptop cho FID khá.
        """
        super().__init__()
        self.base_channels = base_channels
        time_dim = base_channels * 4
        self.time_mlp = nn.Sequential(
            nn.Linear(base_channels, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        # 3. Nhánh xuống
        self.conv_in = nn.Conv2d(in_channels, base_channels, 3, padding= 1)
        self.downs = nn.ModuleList()
        skip_channels = [base_channels]
        ch = base_channels
        curr_res = image_size
        for i, mult in enumerate(channel_mult):
            out_ch = base_channels * mult
            for _ in range(num_res_blocks):
                layers = [ResBlock(ch, out_ch, time_dim, dropout=dropout)]
                if curr_res in attn_resolutions:
                    layers.append(AttentionBlock(out_ch))
                self.downs.append(nn.ModuleList(layers))
                ch = out_ch
                skip_channels.append(ch)

            if i != len(channel_mult) - 1:
                self.downs.append(nn.ModuleList([nn.Conv2d(ch, ch, 3, stride=2, padding=1)]))
                skip_channels.append(ch)
                curr_res //= 2
        # 4. Nhánh giữa
        self.mid_block1 = ResBlock(ch, ch, time_dim, dropout=dropout)
        self.mid_attn = AttentionBlock(ch)
        self.mid_block2 = ResBlock(ch, ch, time_dim, dropout=dropout)

        # 5. Nhánh lên (Upsampling path)
        self.ups = nn.ModuleList()
        for i, mult in reversed(list(enumerate(channel_mult))):
            out_ch = base_channels * mult
            for _ in range(num_res_blocks + 1):
                skip_ch = skip_channels.pop()
                layers = [ResBlock(ch + skip_ch, out_ch, time_dim, dropout=dropout)]
                if curr_res in attn_resolutions:
                    layers.append(AttentionBlock(out_ch))
                self.ups.append(nn.ModuleList(layers))
                ch = out_ch

            if i != 0:
                upsample = nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(ch, ch, 3, padding=1))
                self.ups.append(nn.ModuleList([upsample]))
                curr_res *= 2

        # 6. Đầu ra: GroupNorm -> SiLU -> Conv (zero-init)
        self.norm_out = nn.GroupNorm(num_groups=32, num_channels=ch)
        self.act_out = nn.SiLU()
        self.conv_out = nn.Conv2d(ch, in_channels, kernel_size=3, padding=1)
        nn.init.zeros_(self.conv_out.weight)
        nn.init.zeros_(self.conv_out.bias)
         
        return None

    def forward(self, x: Tensor, t: Tensor) -> Tensor:
        """
        Chức năng:
            Dự đoán nhiễu ε đã thêm vào `x_t` ở bước `t`.

        Lưu ý kỹ thuật:
            - Đầu ra cùng shape với `x`; KHÔNG có Tanh (ε không bị chặn trong [-1, 1]).
        """
        temb = self.time_mlp(timestep_embedding(t, self.base_channels))
        h = self.conv_in(x)
        hs = [h]

        for stage in self.downs:
            for layer in stage:
                h = layer(h, temb) if isinstance(layer, ResBlock) else layer(h)
            hs.append(h)

        # 3. Nhánh giữa
        h = self.mid_block1(h, temb)
        h = self.mid_attn(h)
        h = self.mid_block2(h, temb)

        # 4. Nhánh lên & nối skip connections
        for stage in self.ups:
            if isinstance(stage[0], ResBlock):
                h = torch.cat([h, hs.pop()], dim=1)
            for layer in stage:
                h = layer(h, temb) if isinstance(layer, ResBlock) else layer(h)

        # 5. Đầu ra (không dùng Tanh)
        return self.conv_out(self.act_out(self.norm_out(h)))
