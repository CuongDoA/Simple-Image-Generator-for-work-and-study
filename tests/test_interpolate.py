"""Extension CLI `gen.interpolate`: strips of latent interpolations for every model (CPU, tiny models)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from PIL import Image

from gen.common.checkpoint import save_checkpoint
from gen.common.config import config_to_dict, load_config
from gen.common.registry import MODELS
from gen.common.seed import make_generator
from gen.interpolate import interpolation_frames, main, run
from tests.conftest import TINY_MODEL_KWARGS, resolve

TILE = 64 + 2  # torchvision grid: 64 px image + 2 px padding


def _strip_size(pairs: int, steps: int) -> tuple[int, int]:
    """(width, height) of a grid with one row per pair and one column per frame."""
    return steps * TILE + 2, pairs * TILE + 2


def _tiny(name: str) -> torch.nn.Module:
    torch.manual_seed(0)
    return resolve(MODELS[name].model_cls)(**TINY_MODEL_KWARGS[name]).eval()


@pytest.fixture
def tiny_vae_ckpt(tmp_path: Path) -> Path:
    cfg = load_config(MODELS["vae"].config)
    cfg.model.update(TINY_MODEL_KWARGS["vae"])
    torch.manual_seed(0)
    model, optimizers = resolve(MODELS["vae"].build)(cfg)
    return save_checkpoint(tmp_path / "ckpt" / "step_0000001.pt", model, optimizers, step=1, epoch=0,
                           config=config_to_dict(cfg))


@pytest.mark.parametrize("name", ["vae", "dcgan"])
def test_frames_have_one_strip_per_pair_built_from_consecutive_latents(name: str) -> None:
    model = _tiny(name)

    frames = interpolation_frames(model, pairs=3, steps=4, seed=7)

    assert frames.shape == (3, 4, 3, 64, 64)
    z = model.sample_latent(6, make_generator(7))
    # strip 1 runs from z[2] to z[3]: catches pairing z[i]/z[i+1] or reusing one pair
    torch.testing.assert_close(frames[1, 0], model.sample(1, z=z[2:3])[0], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(frames[1, -1], model.sample(1, z=z[3:4])[0], atol=1e-5, rtol=1e-4)
    assert frames.min() >= -1 and frames.max() <= 1


def test_frames_are_reproducible_from_the_seed() -> None:
    model = _tiny("dcgan")

    a = interpolation_frames(model, pairs=2, steps=3, seed=5)
    b = interpolation_frames(model, pairs=2, steps=3, seed=5)
    c = interpolation_frames(model, pairs=2, steps=3, seed=6)

    torch.testing.assert_close(a, b)
    assert not torch.allclose(a, c)


def test_ddpm_frames_use_the_deterministic_sampler() -> None:
    model = _tiny("ddpm")

    a = interpolation_frames(model, pairs=1, steps=3, seed=1)
    b = interpolation_frames(model, pairs=1, steps=3, seed=1)

    assert a.shape == (1, 3, 3, 64, 64)
    assert not torch.allclose(a[0, 0], a[0, -1])  # the strip really goes somewhere
    torch.testing.assert_close(a, b)  # ancestral sampling without a generator would differ run to run


def test_run_writes_one_strip_image_per_checkpoint(tiny_vae_ckpt: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"

    paths = run({"vae": tiny_vae_ckpt}, pairs=2, steps=3, seed=1, out_dir=out, device="cpu")

    assert paths == [out / "vae.png"]
    assert Image.open(paths[0]).size == _strip_size(2, 3)


def test_run_with_random_weights_marks_the_file_name(tmp_path: Path) -> None:
    paths = run({"dcgan": None}, pairs=1, steps=2, seed=1, out_dir=tmp_path, device="cpu")

    assert paths == [tmp_path / "dcgan_random.png"]
    assert Image.open(paths[0]).size == _strip_size(1, 2)


def test_cli_runs_checkpoints_and_random_models(tiny_vae_ckpt: Path, tmp_path: Path) -> None:
    code = main(["--ckpt", f"vae={tiny_vae_ckpt}", "--random", "dcgan", "--pairs", "2", "--steps", "3",
                 "--seed", "3", "--device", "cpu", "--out", str(tmp_path)])

    assert code == 0
    assert Image.open(tmp_path / "vae.png").size == _strip_size(2, 3)
    assert Image.open(tmp_path / "dcgan_random.png").size == _strip_size(2, 3)


def test_cli_takes_pairs_and_steps_from_the_benchmark_config(tmp_path: Path) -> None:
    cfg = tmp_path / "bench.toml"
    cfg.write_text("[benchmark]\ninterp_pairs = 1\ninterp_steps = 4\n", encoding="utf-8")

    code = main(["--config", str(cfg), "--random", "vae", "--device", "cpu", "--out", str(tmp_path)])

    assert code == 0
    assert Image.open(tmp_path / "vae_random.png").size == _strip_size(1, 4)


@pytest.mark.parametrize("argv", [
    [],                                   # nothing to do
    ["--ckpt", "gan=x.pt"],               # unknown model
    ["--ckpt", "vae"],                    # not name=path
    ["--ckpt", "vae=does/not/exist.pt"],  # missing file: fail before loading anything
    ["--random", "unet"],                 # unknown model
])
def test_cli_rejects_bad_arguments(argv: list[str], tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exc:
        main([*argv, "--device", "cpu", "--out", str(tmp_path)])
    assert exc.value.code == 2
