"""Model side of the demo: load each final checkpoint once, then sample, interpolate and trace through gen's own API.

No sampler is re-implemented here. Progress and the intermediate x_t of DDPM are observed with a forward pre-hook on
`ema_unet`, so every image comes from exactly the `sample()` / `sample_ddim()` / `interpolate()` that were benchmarked.
"""

from __future__ import annotations

import csv
import math
import re
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import Tensor

from gen.common.base import BaseGenerativeModel
from gen.common.registry import load_model
from gen.common.seed import make_generator
from gen.common.viz import to_uint8

ROOT = Path(__file__).resolve().parents[1]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODELS = ("vae", "dcgan", "ddpm")
DDIM_STEPS = 50
DDIM, DDPM = "DDIM-50", "DDPM-1000"
RESULT_FILES = (ROOT / "outputs/benchmark/final/results.csv", ROOT / "outputs/benchmark/results.csv")

_lock = threading.RLock()  # one job on the GPU at a time: correct timings, no VRAM spikes
StepCallback = Callable[[int, int], None]  # (network calls done, total)


def find_checkpoint(name: str) -> Path:
    """Checkpoint with the highest step in the full training run `checkpoints/<name>/<name>-kaggle/`."""
    run = ROOT / "checkpoints" / name / f"{name}-kaggle"
    found = sorted(run.glob("step_*.pt"), key=lambda p: int(re.sub(r"\D", "", p.stem)))
    if not found:
        raise FileNotFoundError(f"Không thấy checkpoint step_*.pt trong {run}")
    return found[-1]


@cache
def get_model(name: str) -> BaseGenerativeModel:
    """Load once, keep on the device. A short first pass absorbs CUDA start-up so it never shows up in a timing."""
    with _lock:
        model = load_model(name, find_checkpoint(name), DEVICE)
        if name == "ddpm":
            model.sample_ddim(1, steps=2)
        else:
            model.sample(1)
        return model


@contextmanager
def _watch_unet(model: BaseGenerativeModel, on_input: Callable[[Tensor, int], None]) -> Iterator[None]:
    """Call `on_input(x_t, t)` before every U-Net evaluation of whichever sampler is running."""
    handle = model.ema_unet.register_forward_pre_hook(lambda _m, args: on_input(args[0], int(args[1][0])))
    try:
        yield
    finally:
        handle.remove()


def _sync() -> None:
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def _run_ddpm(n: int, seed: int, mode: str, on_input: Callable[[Tensor, int], None]) -> tuple[Tensor, float]:
    model, generator = get_model("ddpm"), make_generator(seed)
    with _watch_unet(model, on_input):
        _sync()
        start = time.perf_counter()
        if mode == DDIM:
            images = model.sample_ddim(n, steps=DDIM_STEPS, generator=generator)
        else:
            images = model.sample(n, generator=generator)
        _sync()
    return images, time.perf_counter() - start


def sample(name: str, n: int, seed: int, mode: str = DDIM, on_step: StepCallback | None = None) -> tuple[Tensor, float]:
    """`n` images `[n, 3, 64, 64]` in [-1, 1] and the measured seconds. `mode` matters for DDPM only."""
    with _lock:
        if name != "ddpm":
            model = get_model(name)
            z = model.sample_latent(n, make_generator(seed))
            model.sample(n, z=z)  # untimed: first call at a new batch size allocates memory
            _sync()
            start = time.perf_counter()
            images = model.sample(n, z=z)
            _sync()
            return images, time.perf_counter() - start

        total, done = num_steps(mode), 0

        def count(_x: Tensor, _t: int) -> None:
            nonlocal done
            done += 1
            if on_step and (done % 10 == 0 or done == total):
                on_step(done, total)

        return _run_ddpm(n, seed, mode, count)


def num_steps(mode: str) -> int:
    return DDIM_STEPS if mode == DDIM else get_model("ddpm").schedule.timesteps


def interpolate(name: str, seed_start: int, seed_end: int, steps: int) -> Tensor:
    """`steps` frames from the latent of `seed_start` to that of `seed_end` (VAE lerp; DCGAN and DDPM slerp)."""
    with _lock:
        model = get_model(name)
        z0, z1 = (model.sample_latent(1, make_generator(s))[0] for s in (seed_start, seed_end))
        return model.interpolate(z0, z1, steps)


def denoise_trace(seed: int, mode: str, on_step: StepCallback | None = None) -> tuple[list[tuple[int, Tensor]], float]:
    """Frames `(t, x_t)` from pure noise to the final image (t = -1), taken from the real sampler run."""
    milestones = (999, 900, 800, 700, 600, 500, 400, 300, 200, 100, 40)  # the face appears mostly below t = 500
    with _lock:
        total, seen = num_steps(mode), []

        def keep(x: Tensor, t: int) -> None:
            seen.append((t, x))
            if on_step and (len(seen) % 10 == 0 or len(seen) == total):
                on_step(len(seen), total)

        final, seconds = _run_ddpm(1, seed, mode, keep)
        frames = [min(seen, key=lambda item, m=m: abs(item[0] - m)) for m in milestones]
        return [(t, x[0].float().cpu()) for t, x in frames] + [(-1, final[0].cpu())], seconds


# ---------------------------------------------------------------- images


def to_pil(image: Tensor, size: int = 256) -> Image.Image:
    """One `[3, 64, 64]` image, enlarged without smoothing so the true 64x64 pixels stay visible."""
    array = to_uint8(image.detach().cpu()).permute(1, 2, 0).numpy()
    return Image.fromarray(array).resize((size, size), Image.Resampling.NEAREST)


def grid(images: Tensor, columns: int, tile: int = 192, gap: int = 6) -> Image.Image:
    """`[N, 3, 64, 64]` tiled row by row on a white background."""
    rows = math.ceil(len(images) / columns)
    canvas = Image.new("RGB", (columns * (tile + gap) - gap, rows * (tile + gap) - gap), "white")
    for i, image in enumerate(images):
        canvas.paste(to_pil(image, tile), ((i % columns) * (tile + gap), (i // columns) * (tile + gap)))
    return canvas


def to_arrays(images: Tensor) -> np.ndarray:
    """`[N, 3, 64, 64]` -> uint8 `[N, 64, 64, 3]`; small enough to keep per browser session."""
    return to_uint8(images.detach().cpu()).permute(0, 2, 3, 1).numpy()


# ---------------------------------------------------------------- benchmark


@dataclass(frozen=True)
class Benchmark:
    path: Path
    rows: list[dict[str, str]]

    def value(self, model: str, column: str) -> float:
        for row in self.rows:
            if row["model"] == model:
                return number(row.get(column))
        return math.nan


def number(text: str | None) -> float:
    try:
        return float(text or "nan")
    except ValueError:
        return math.nan


def read_benchmark() -> Benchmark:
    """Read the merged result table again on every call, so a new benchmark shows up without a restart."""
    for path in RESULT_FILES:
        if path.exists():
            with path.open(encoding="utf-8", newline="") as f:
                return Benchmark(path, list(csv.DictReader(f)))
    raise FileNotFoundError("Không thấy results.csv: " + " hoặc ".join(str(p) for p in RESULT_FILES))
