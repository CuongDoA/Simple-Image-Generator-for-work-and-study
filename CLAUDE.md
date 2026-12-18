# Đề tài 4 — Generative Models (VAE, DCGAN, DDPM) — Project Rules

Course project: implement and train three generative models **from scratch** on the **same dataset**,
then compare them fairly on **FID**, **inference speed** and **diversity (LPIPS)**.
Extension: latent-space interpolation.
Team guide: `TEAM_GUIDE.md`. Architecture map: `ARCHITECTURE.md` (regenerate with `/flow-mapper`).

## Architecture map — read first
- Before changing a shared module (`gen/common`, `gen/data`, `gen/eval`, `gen/train.py`), read `ARCHITECTURE.md`.
  It shows the two main flows: **Dataset → Train → Checkpoint** and **Checkpoint → Sample → Benchmark**.
- If the code disagrees with the map, trust the code, and say so.
- After finishing a model, a shared module, or a benchmark change, run `/flow-mapper`, then commit `ARCHITECTURE.md` with the change.

## Scope (hard)
- Models are implemented by hand in PyTorch: **VAE** (`gen/vae`), **DCGAN** (`gen/dcgan`), **small DDPM** (`gen/ddpm`).
  No pretrained generators, no `diffusers`, no Stable Diffusion in the core. (The old SD web app lives on branch `app/sd-inference`.)
- Training input: images. Generation input: random noise (`z ~ N(0, I)` for VAE/DCGAN, `x_T ~ N(0, I)` for DDPM).
- Ownership: one member per model package. Shared packages (`gen/common`, `gen/data`, `gen/eval`, `gen/train.py`, `configs/benchmark.toml`)
  change only through a reviewed PR, because they define what "fair" means for all three.

## Layout
```
gen/
  data/celeba.py        CelebA 64x64 RGB in [-1,1], official train/valid/test split, --max-samples subset
  common/base.py        BaseGenerativeModel: sample(), sample_latent(), interpolate()  <- the shared contract
  common/latent.py      lerp / slerp
  common/registry.py    model name -> (model class, build, train_step) via lazy import strings
  common/{checkpoint,seed,viz,config,logger}.py
  vae/  dcgan/  ddpm/   model.py (architecture) + train.py (build + train_step); ddpm also unet.py, schedule.py
  train.py              single training entry point: python -m gen.train --config configs/<model>.toml
  interpolate.py        extension: interpolation strips for every model
  eval/{fid,speed,diversity,benchmark}.py   shared measurement; benchmark writes CSV + Markdown
configs/{vae,dcgan,ddpm,benchmark}.toml
tests/                  contract + unit tests (no dataset, no GPU needed by default)
data/ checkpoints/ outputs/   gitignored runtime folders, created by the code (mkdir parents=True, exist_ok=True)
```
Dependency direction (one way only):
- `gen.data`, `gen.common` import nothing from the model packages or `gen.eval`.
- Model packages (`gen.vae`, `gen.dcgan`, `gen.ddpm`) import only `gen.common` (never each other, never `gen.eval`, never `gen.data`).
- `gen.eval` and `gen.train` reach models **only through `gen.common.registry`** and the `BaseGenerativeModel` interface.
- `/flow-mapper`'s scanner checks these rules.

## The shared contract (every model must satisfy it)
- `class <Model>(BaseGenerativeModel)` with `name: ClassVar[str]` and `interpolation_mode: ClassVar["linear" | "slerp"]`
  (VAE `linear`; DCGAN and DDPM `slerp`).
- `sample_latent(n, generator=None) -> Tensor[n, *latent_shape]` — the noise the model starts from (DDPM: `x_T`, shape `[3, 64, 64]`).
- `sample(n, z=None, generator=None) -> Tensor[n, 3, 64, 64]`, float32, values in **[-1, 1]**, on the model's device,
  run under `torch.inference_mode()` in eval mode. Same `z` ⇒ same output (DDPM: also fix the per-step noise with `generator`).
- `interpolate(z0, z1, steps) -> Tensor[steps, 3, 64, 64]`; frame 0 equals `sample(z=z0)`, last frame equals `sample(z=z1)`.
- `train_step(model, batch, optimizers, scaler) -> dict[str, float]` in `gen/<model>/train.py`; `build(cfg) -> (model, optimizers)`.
- `tests/test_contract.py` checks all of this. A model is "ready to submit" only when its contract tests pass.

## Data rules
- Dataset: **CelebA**, official partitions (`list_eval_partition.txt`): train 162,770 / valid 19,867 / test 19,962.
- Preprocessing is fixed in `gen/data/celeba.py` and identical for everyone: `CenterCrop(148) → Resize(64) → ToTensor → Normalize(0.5, 0.5)`.
  Nobody adds model-specific augmentation in the shared loader (do it inside your own `train_step` if you must, and say so in the report).
- `--max-samples N` takes a seeded random subset (same seed ⇒ same subset) for quick runs. Full runs use the full train split.
- The **test** split is used only for FID reference statistics. Never train or tune on it.

## Benchmark rules (fairness)
All values live in `configs/benchmark.toml`; change them only by PR and re-run every model.
- Seeds: training seed `42` in every model config; evaluation seed `2026`.
- **FID**: InceptionV3 pool3 (2048-d) features from `torchmetrics`/`torch-fidelity`; reference statistics computed **once** from the full
  CelebA test split with the shared transform and stored in `data/fid_stats/celeba64_test.npz`; **5,000** generated images per model
  (team decision 2026-12-17, report deadline: was 10,000; FIDs compare our three models, not papers).
  Images go to the extractor as `uint8` RGB; the extractor resizes to 299 itself. Never compare FIDs computed with different settings.
- **Speed**: `ms/image` at batch **1** and **64**, fp32, `model.eval()` + `torch.inference_mode()`, 1 warm-up run, 3 timed runs (was 3/10 until 2026-12-17),
  `torch.cuda.synchronize()` around timing, peak VRAM via `torch.cuda.max_memory_allocated()` after `reset_peak_memory_stats()`.
  DDPM is timed with its full sampler (T=1000); a DDIM variant may be reported as an extra row, never instead.
  Plug the laptop in and use the same power mode for all models (thermals change speed).
- **Diversity**: mean LPIPS (AlexNet) over **2,000** random distinct pairs drawn from **500** generated images (seeded; was 1,000 until 2026-12-17). Higher = more diverse.
- **Training budget** (team decision 2026-11-30): every model trains for the full epoch count in its config
  (VAE 20, DCGAN 20, DDPM 30) — budgets are *not* equalised. Compute cost is compared instead: every checkpoint records
  cumulative GPU wall-clock (`train_seconds`) and peak training VRAM (`train_peak_vram_mb`), and every benchmark row reports
  epochs, steps, GPU-hours, training peak VRAM and parameter count next to FID / speed / LPIPS.

## Hardware & VRAM
- Windows 11, **RTX 4060 Laptop GPU, 8 GB VRAM**. Every default config must train without OOM on 8 GB.
- Training may use AMP (`torch.autocast` fp16 + `GradScaler`); evaluation/benchmark runs in fp32.
- On OOM: lower batch size in the config (and note it), don't change the shared loader.
- DataLoader on Windows: entry points need `if __name__ == "__main__":`; use `persistent_workers=True` when `num_workers > 0`.

## Network policy
- Allowed to use the network: downloading CelebA, the InceptionV3 weights (torch-fidelity) and the LPIPS/AlexNet weights, once, at setup.
- Training, sampling and benchmarking must run offline after setup.

## Checkpoints & sharing
- `checkpoints/<model>/<run>/step_<N>.pt` holds **state_dicts only** (model, optimizers, EMA, step, config dict, metrics).
  Load with `torch.load(..., weights_only=True)`; never unpickle arbitrary objects.
- Checkpoints and images are gitignored. Share final checkpoints through the team drive (see `TEAM_GUIDE.md`), never through git.

## Stub convention (skeleton phase)
- Unimplemented functions have a docstring with three sections, `Chức năng:` / `Hướng dẫn cài đặt:` / `Lưu ý kỹ thuật:`, and end with a typed placeholder `return`.
- When you implement a function, follow its `Hướng dẫn cài đặt` steps, then **delete that section** and keep a normal docstring.
  `/flow-mapper` and the contract tests use that section as the stub marker (contract tests for a stubbed function are skipped, not failed).

## Conventions
- Python 3.13, venv at `.venv`. Lint: `ruff check .`. Tests: `pytest` (fast, CPU, synthetic tensors).
  `@pytest.mark.gpu` = needs CUDA; `@pytest.mark.data` = needs CelebA on disk; both skipped by default.
- Type hints everywhere; tensors document their shape in the docstring (`[B, 3, 64, 64]`).
- Windows paths: `pathlib` only.
- Git: `CLAUDE.md`, `ARCHITECTURE.md` and `.claude/skills/flow-mapper/` are shared; the rest of `.claude/` is ignored.
  `gen/data/` tracks `celeba.py` and the CelebA metadata CSVs; its images (`gen/data/img_align_celeba/`) are ignored.
  Never commit secrets, images, checkpoints, or generated outputs.
