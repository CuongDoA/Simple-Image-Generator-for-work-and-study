"""Extension: latent interpolation strips for every trained model.

    python -m gen.interpolate --ckpt vae=checkpoints/vae/.../step_X.pt --ckpt dcgan=... --ckpt ddpm=...
    python -m gen.interpolate --random ddpm --device cpu     # pipeline check with untrained weights
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch
from torch import Tensor

from gen.common.base import BaseGenerativeModel
from gen.common.config import load_benchmark_config, load_config
from gen.common.registry import available_models, get_build, get_spec, load_model
from gen.common.seed import make_generator
from gen.common.viz import save_interpolation_strips


def interpolation_frames(model: BaseGenerativeModel, pairs: int, steps: int, seed: int) -> Tensor:
    """
    Chức năng:
        Sinh `pairs` dải nội suy, mỗi dải `steps` ảnh: dải i đi từ `z[2i]` tới `z[2i+1]`, với
        `z = model.sample_latent(2 * pairs, make_generator(seed))`. Trả `Tensor[pairs, steps, 3, 64, 64]` (CPU).

    Lưu ý kỹ thuật:
        - Kiểu nội suy do model quyết định (`model.interpolate`): VAE lerp, DCGAN slerp, DDPM slerp + DDIM eta=0.
        - Cùng seed cho cả 3 model chỉ cho cùng dãy số ngẫu nhiên; vì latent_shape khác nhau nên các cặp nhiễu không
          "tương ứng" giữa các model. Không so sánh từng ảnh, chỉ so độ mượt của dải.
    """
    z = model.sample_latent(2 * pairs, make_generator(seed))
    strips = [model.interpolate(z[2 * i], z[2 * i + 1], steps).cpu() for i in range(pairs)]
    return torch.stack(strips)


def _random_model(name: str, device: str) -> BaseGenerativeModel:
    """Model chưa train, dựng từ `configs/<name>.toml` với seed train: chỉ để kiểm tra đường ống."""
    cfg = load_config(get_spec(name).config)
    torch.manual_seed(cfg.experiment.seed)
    model, _ = get_build(name)(cfg)
    return model.to(device).eval()


def run(checkpoints: Mapping[str, Path | None], pairs: int, steps: int, seed: int, out_dir: Path,
        device: str = "cuda") -> list[Path]:
    """
    Chức năng:
        Với mỗi model: nạp checkpoint qua registry (hoặc dựng trọng số ngẫu nhiên nếu giá trị là `None`), sinh dải nội
        suy và lưu `out_dir/<model>.png` (`<model>_random.png` với trọng số ngẫu nhiên). Trả danh sách file đã ghi.

    Lưu ý kỹ thuật:
        - Tên file `_random` để ảnh của model chưa train không bao giờ bị nhầm vào báo cáo.
        - Giải phóng model (`del model; torch.cuda.empty_cache()`) trước khi nạp model tiếp theo (8 GB VRAM).
    """
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("device='cuda' requested but CUDA is not available (use --device cpu)")
    paths: list[Path] = []
    for name, ckpt in checkpoints.items():
        model = _random_model(name, device) if ckpt is None else load_model(name, ckpt, device)
        frames = interpolation_frames(model, pairs, steps, seed)
        suffix = "_random" if ckpt is None else ""
        paths.append(save_interpolation_strips(frames, out_dir / f"{name}{suffix}.png"))
        del model, frames
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return paths


def main(argv: Sequence[str] | None = None) -> int:
    """
    Chức năng:
        CLI: `--ckpt name=path` và/hoặc `--random name` (đều lặp lại được), `--pairs`, `--steps`, `--seed`
        (mặc định từ `configs/benchmark.toml`: interp_pairs, interp_steps, eval_seed), `--out`, `--device`.

    Lưu ý kỹ thuật:
        - Kiểm tra mọi tham số (tên model, `name=path`, file tồn tại) TRƯỚC khi nạp model nào; lỗi thoát mã 2.
    """
    parser = argparse.ArgumentParser(prog="python -m gen.interpolate", description=__doc__.split("\n")[0])
    parser.add_argument("--ckpt", action="append", default=[], metavar="NAME=PATH",
                        help="trained checkpoint, repeatable (vae=..., dcgan=..., ddpm=...)")
    parser.add_argument("--random", action="append", default=[], metavar="NAME",
                        help="untrained model from configs/<NAME>.toml, for pipeline checks (file <NAME>_random.png)")
    parser.add_argument("--config", type=Path, default=Path("configs/benchmark.toml"))
    parser.add_argument("--pairs", type=int, default=None, help="strips per model (default: interp_pairs)")
    parser.add_argument("--steps", type=int, default=None, help="frames per strip (default: interp_steps)")
    parser.add_argument("--seed", type=int, default=None, help="noise seed (default: eval_seed)")
    parser.add_argument("--out", type=Path, default=Path("outputs/interpolation"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)

    valid = available_models()
    checkpoints: dict[str, Path | None] = {}
    for item in args.ckpt:
        name, sep, path = item.partition("=")
        if not sep or not path:
            parser.error(f"--ckpt expects name=path, got {item!r}")
        if name not in valid:
            parser.error(f"unknown model {name!r}; valid: {valid}")
        if not Path(path).is_file():
            parser.error(f"checkpoint not found: {path}")
        checkpoints[name] = Path(path)
    for name in args.random:
        if name not in valid:
            parser.error(f"unknown model {name!r}; valid: {valid}")
        checkpoints.setdefault(name, None)
    if not checkpoints:
        parser.error("give at least one --ckpt name=path or --random name")

    cfg = load_benchmark_config(args.config)
    pairs = args.pairs if args.pairs is not None else cfg.interp_pairs
    steps = args.steps if args.steps is not None else cfg.interp_steps
    seed = args.seed if args.seed is not None else cfg.eval_seed
    if pairs < 1 or steps < 2:
        parser.error("need --pairs >= 1 and --steps >= 2")

    for path in run(checkpoints, pairs, steps, seed, args.out, args.device):
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
