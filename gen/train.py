"""Single training entry point for all three models.

    python -m gen.train --config configs/vae.toml [--max-samples 2000] [--max-steps 300] [--resume PATH] [--device cuda]

Models are reached only through gen.common.registry (CLAUDE.md, dependency rules).
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm

from gen.common.base import BaseGenerativeModel
from gen.common.checkpoint import checkpoint_path, latest_checkpoint, load_checkpoint, save_checkpoint
from gen.common.config import ExperimentConfig, config_to_dict, load_config
from gen.common.logger import MetricLogger
from gen.common.registry import get_build, get_train_step
from gen.common.seed import make_generator, seed_everything
from gen.common.viz import plot_metrics, save_image_grid
from gen.data.celeba import get_celeba, make_dataloader

SAMPLE_GRID = 64  # images in every progress grid (always the same noise, so grids are comparable over time)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """
    Chức năng:
        Đọc tham số dòng lệnh.

    Lưu ý kỹ thuật:
        - `--max-samples` và `--max-steps` chỉ để chạy thử nhanh; benchmark chính thức dùng config đầy đủ.
    """
    parser = argparse.ArgumentParser(prog="python -m gen.train", description="Train VAE / DCGAN / DDPM on CelebA 64x64")
    parser.add_argument("--config", type=Path, required=True, help="configs/<model>.toml")
    parser.add_argument("--max-samples", type=int, default=None, help="seeded subset of the train split (quick runs)")
    parser.add_argument("--max-steps", type=int, default=None, help="stop after this many optimizer steps")
    parser.add_argument("--resume", type=Path, default=None, help="checkpoint file, or a run folder (uses its latest)")
    parser.add_argument("--device", default="cuda", help="cuda (default) or cpu")
    parser.add_argument("--run-name", default=None, help="run folder name (default: <experiment.name>-<timestamp>)")
    return parser.parse_args(argv)


def build_config(args: argparse.Namespace) -> ExperimentConfig:
    """
    Chức năng:
        Gộp file config với override từ dòng lệnh.

    Lưu ý kỹ thuật:
        - Config cuối cùng (sau override) được lưu vào checkpoint, để biết chính xác run đó train thế nào.
    """
    overrides: dict[str, Any] = {}
    if args.max_samples is not None:
        overrides["data.max_samples"] = args.max_samples
    if args.max_steps is not None:
        overrides["train.max_steps"] = args.max_steps
    return load_config(args.config, overrides)


def _resolve_resume(resume: Path) -> Path:
    """A checkpoint file, or the latest checkpoint of a run folder."""
    if resume.is_dir():
        found = latest_checkpoint(resume)
        if found is None:
            raise FileNotFoundError(f"no step_*.pt checkpoint in {resume}")
        return found
    if not resume.is_file():
        raise FileNotFoundError(f"checkpoint not found: {resume}")
    return resume


def _peak_vram_mb(cuda: bool) -> float:
    return torch.cuda.max_memory_allocated() / 2**20 if cuda else 0.0


def run(cfg: ExperimentConfig, device: str = "cuda", resume: Path | None = None, run_name: str | None = None) -> Path:
    """
    Chức năng:
        Vòng lặp huấn luyện chung: Dataset → train_step lặp lại → log / ảnh mẫu / checkpoint. Trả checkpoint cuối cùng.

    Lưu ý kỹ thuật:
        - Model chỉ lấy qua `gen.common.registry` (`get_build`, `get_train_step`): file này không import package
          model nào.
        - Chi phí huấn luyện (CLAUDE.md, "Training budget"): `train_seconds` cộng dồn qua các lần `--resume`, chỉ tính
          thời gian trong vòng lặp (gồm cả sinh ảnh mẫu); `train_peak_vram_mb` = max qua các lần chạy.
        - `--resume` tiếp tục step, optimizer state và đồng hồ; epoch dở dang được chạy lại từ đầu epoch đó (thứ tự
          batch theo seed nên vẫn tái lập được).
        - Ctrl+C: lưu checkpoint rồi mới thoát, để không mất nhiều giờ train. Loss NaN/inf (`FloatingPointError` từ
          `train_step`): dừng ngay, KHÔNG lưu checkpoint hỏng.
        - `model.sample()` chuyển model sang eval; `train_step` tự gọi lại `model.train()`.
    """
    cuda = device.startswith("cuda")
    if cuda and not torch.cuda.is_available():
        raise RuntimeError("device='cuda' requested but CUDA is not available; pass --device cpu for a CPU run")
    seed_everything(cfg.experiment.seed)
    name = cfg.experiment.model

    model: BaseGenerativeModel
    model, optimizers = get_build(name)(cfg)
    model.to(device)
    train_step = get_train_step(name)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.train.amp and cuda)

    step, completed_epochs, prev_seconds, prev_peak = 0, 0, 0.0, 0.0
    if resume is not None:
        ckpt_file = _resolve_resume(Path(resume))
        ckpt = load_checkpoint(ckpt_file, map_location="cpu")
        if ckpt.config.get("experiment", {}).get("model") != name:
            raise ValueError(f"{ckpt_file} was trained as {ckpt.config.get('experiment', {}).get('model')!r}, "
                             f"not {name!r}")
        model.load_state_dict(ckpt.model_state)
        for key, opt in optimizers.items():
            opt.load_state_dict(ckpt.optimizer_states[key])
        step, completed_epochs = ckpt.step, ckpt.epoch
        prev_seconds, prev_peak = ckpt.train_seconds, ckpt.train_peak_vram_mb
        run_dir = ckpt_file.parent
    else:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        run_dir = Path(cfg.experiment.output_dir) / name / (run_name or f"{cfg.experiment.name}-{stamp}")
    run_dir.mkdir(parents=True, exist_ok=True)

    dataset = get_celeba("train", cfg.data.root, cfg.data.max_samples, cfg.experiment.seed,
                         image_size=cfg.data.image_size)
    loader = make_dataloader(dataset, cfg.data.batch_size, shuffle=True, num_workers=cfg.data.num_workers,
                             seed=cfg.experiment.seed)
    if len(loader) == 0:
        raise ValueError(f"{len(dataset)} training images is fewer than one batch of {cfg.data.batch_size}")
    total_steps = cfg.train.epochs * len(loader)
    if cfg.train.max_steps is not None:
        total_steps = min(total_steps, cfg.train.max_steps)

    logger = MetricLogger(run_dir / "metrics.csv")
    fixed_z = model.sample_latent(SAMPLE_GRID, make_generator(cfg.experiment.seed))
    config_dict = config_to_dict(cfg)
    metrics: dict[str, float] = {}
    last_logged = step

    print(f"[gen.train] {name}: {model.num_parameters() / 1e6:.2f}M params | {len(dataset):,} images, "
          f"{len(loader):,} steps/epoch | target {total_steps:,} steps | device {device} | run {run_dir}")

    if cuda:
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    def save(epochs_done: int) -> Path:
        path = checkpoint_path(run_dir.parent.parent, run_dir.parent.name, run_dir.name, step)
        return save_checkpoint(path, model, optimizers, step=step, epoch=epochs_done, config=config_dict,
                               metrics=metrics, train_seconds=prev_seconds + time.perf_counter() - t0,
                               train_peak_vram_mb=max(prev_peak, _peak_vram_mb(cuda)))

    def save_grid() -> None:
        save_image_grid(model.sample(SAMPLE_GRID, z=fixed_z).cpu(), run_dir / "samples" / f"step_{step:07d}.png")

    progress = tqdm(total=total_steps, initial=min(step, total_steps), unit="step", dynamic_ncols=True)
    try:
        while completed_epochs < cfg.train.epochs and step < total_steps:
            for batch in loader:
                metrics = train_step(model, batch.to(device, non_blocking=True), optimizers, scaler, step, cfg)
                step += 1
                progress.update(1)
                progress.set_postfix({k: f"{v:.4g}" for k, v in list(metrics.items())[:3]})
                if step % cfg.train.log_every == 0:
                    logger.log(step, metrics)
                    last_logged = step
                if step % cfg.train.sample_every == 0:
                    save_grid()
                if step % cfg.train.ckpt_every == 0:
                    save(completed_epochs)
                if step >= total_steps:
                    break
            else:
                completed_epochs += 1
    except KeyboardInterrupt:
        progress.close()
        saved = save(completed_epochs)
        print(f"\n[gen.train] interrupted at step {step}; checkpoint saved to {saved}", file=sys.stderr)
        raise
    finally:
        progress.close()

    if metrics and last_logged != step:
        logger.log(step, metrics)
    save_grid()
    final = save(completed_epochs)
    if metrics and logger.path.is_file():
        plot_metrics(logger.path, run_dir / "metrics.png", list(metrics))
    return final


def main(argv: Sequence[str] | None = None) -> int:
    """
    Chức năng:
        Điểm vào CLI. Mã thoát: 0 xong, 2 hết VRAM, 3 loss NaN/inf, 130 bị Ctrl+C (checkpoint đã lưu).

    Lưu ý kỹ thuật:
        - Hết VRAM: giảm `data.batch_size` trong config của model đó (và ghi vào báo cáo), không sửa loader chung.
    """
    args = parse_args(argv)
    cfg = build_config(args)
    try:
        final = run(cfg, args.device, args.resume, args.run_name)
    except torch.cuda.OutOfMemoryError:
        print(f"[gen.train] CUDA out of memory with batch_size={cfg.data.batch_size}: lower data.batch_size in "
              f"{args.config} (and note it in the report).", file=sys.stderr)
        return 2
    except FloatingPointError as exc:
        print(f"[gen.train] stopped: {exc}. No checkpoint was written for the broken step.", file=sys.stderr)
        return 3
    except KeyboardInterrupt:
        return 130
    print(f"[gen.train] done. Final checkpoint: {final}")
    return 0


if __name__ == "__main__":  # required on Windows for DataLoader workers
    raise SystemExit(main())
