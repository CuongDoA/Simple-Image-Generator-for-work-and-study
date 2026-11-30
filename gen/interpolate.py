"""Extension: latent interpolation strips for every trained model.

    python -m gen.interpolate --ckpt vae=checkpoints/vae/.../step_X.pt --ckpt dcgan=... --ckpt ddpm=...
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import torch
from torch import Tensor

from gen.common.base import BaseGenerativeModel


def interpolation_frames(model: BaseGenerativeModel, pairs: int, steps: int, seed: int) -> Tensor:
    """
    Chức năng:
        Sinh `pairs` dải nội suy, mỗi dải `steps` ảnh. Trả `Tensor[pairs, steps, 3, 64, 64]`.

    Hướng dẫn cài đặt:
        1. `g = make_generator(seed)`; `z = model.sample_latent(2 * pairs, g)`.
        2. Với mỗi cặp `(z[2i], z[2i+1])`: `model.interpolate(z0, z1, steps)`.
        3. `torch.stack(...)` thành `[pairs, steps, 3, 64, 64]`.

    Lưu ý kỹ thuật:
        - Cùng seed cho cả 3 model chỉ cho cùng dãy số ngẫu nhiên; vì latent_shape khác nhau nên các cặp nhiễu không
          "tương ứng" giữa các model. Không so sánh từng ảnh, chỉ so độ mượt của dải.
    """
    return torch.zeros(pairs, steps, 3, 64, 64)


def run(checkpoints: dict[str, Path], pairs: int, steps: int, seed: int, out_dir: Path,
        device: str = "cuda") -> list[Path]:
    """
    Chức năng:
        Nạp từng model qua registry, sinh dải nội suy và lưu `outputs/interpolation/<model>.png`.

    Hướng dẫn cài đặt:
        1. Với mỗi `name, path`: `model = load_model(name, path, device)`.
        2. `frames = interpolation_frames(model, pairs, steps, seed)`.
        3. `save_interpolation_strips(frames, out_dir / f"{name}.png")`; thu thập đường dẫn.

    Lưu ý kỹ thuật:
        - Giải phóng model (`del model; torch.cuda.empty_cache()`) trước khi nạp model tiếp theo (8 GB VRAM).
    """
    return []


def main(argv: Sequence[str] | None = None) -> int:
    """
    Chức năng:
        CLI: `--ckpt name=path` (lặp lại), `--pairs`, `--steps`, `--seed`, `--out` (mặc định từ configs/benchmark.toml).

    Hướng dẫn cài đặt:
        1. `argparse`: `--ckpt` với `action="append"`; tách `name=path`; tên không có trong registry thì
           `parser.error(...)`.
        2. Mặc định `pairs/steps/seed` lấy từ `load_benchmark_config()` (interp_pairs, interp_steps, eval_seed).
        3. `run(...)`; in các đường dẫn; trả 0.

    Lưu ý kỹ thuật:
        - Không có thêm lưu ý.
    """
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
