"""The shared contract (CLAUDE.md) for every model. Run before submitting a checkpoint:

    pytest tests/test_contract.py -k vae -v

Each test SKIPS while the functions it needs are still stubs, and turns on when they are implemented.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from pathlib import Path

import pytest
import torch

from gen.common.base import BaseGenerativeModel
from gen.common.checkpoint import load_checkpoint, save_checkpoint
from gen.common.config import ExperimentConfig, load_config
from gen.common.registry import MODELS
from tests.conftest import TINY_MODEL_KWARGS, require_implemented, resolve

NAMES = sorted(MODELS)


def _model_cls(name: str) -> type[BaseGenerativeModel]:
    return resolve(MODELS[name].model_cls)


def _tiny_model(name: str) -> BaseGenerativeModel:
    cls = _model_cls(name)
    require_implemented(cls.__init__, cls.latent_shape, cls.sample_latent, cls.sample)
    torch.manual_seed(0)
    return cls(**TINY_MODEL_KWARGS[name]).eval()


def _gen(seed: int = 123) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


@pytest.mark.parametrize("name", NAMES)
def test_sample_returns_n_images_3x64x64_float32_in_range(name: str) -> None:
    model = _tiny_model(name)

    x = model.sample(4, generator=_gen())

    assert x.shape == (4, 3, 64, 64)
    assert x.dtype == torch.float32
    assert torch.isfinite(x).all()
    assert x.min() >= -1.0 and x.max() <= 1.0


@pytest.mark.parametrize("name", NAMES)
def test_sample_latent_has_declared_shape_and_follows_the_generator(name: str) -> None:
    model = _tiny_model(name)

    a = model.sample_latent(5, _gen(7))
    b = model.sample_latent(5, _gen(7))
    c = model.sample_latent(5, _gen(8))

    assert a.shape == (5, *model.latent_shape)
    assert torch.equal(a, b)
    assert not torch.equal(a, c)


@pytest.mark.parametrize("name", NAMES)
def test_same_z_gives_same_images(name: str) -> None:
    model = _tiny_model(name)
    z = model.sample_latent(3, _gen(1))

    first = model.sample(3, z=z.clone(), generator=_gen(2))
    second = model.sample(3, z=z.clone(), generator=_gen(2))

    assert torch.equal(first, second)


@pytest.mark.parametrize("name", NAMES)
def test_sample_is_independent_of_batch_composition(name: str) -> None:
    # Break caught: BatchNorm left in train mode -> an image depends on the other images in the batch.
    if name == "ddpm":
        pytest.skip("DDPM's per-step noise is drawn per batch; covered by test_same_z_gives_same_images")
    model = _tiny_model(name)
    z = model.sample_latent(4, _gen(3))

    together = model.sample(4, z=z)
    alone = model.sample(1, z=z[:1])

    torch.testing.assert_close(together[:1], alone, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("name", NAMES)
def test_interpolate_shape_and_endpoints(name: str) -> None:
    model = _tiny_model(name)
    require_implemented(type(model).interpolate)
    z = model.sample_latent(3, _gen(4))

    frames = model.interpolate(z[0], z[1], steps=5)
    other = model.interpolate(z[0], z[2], steps=5)
    reversed_ = model.interpolate(z[2], z[1], steps=5)

    assert frames.shape == (5, 3, 64, 64)
    torch.testing.assert_close(frames[0], other[0], atol=1e-5, rtol=1e-4)  # frame 0 depends only on z0
    torch.testing.assert_close(frames[-1], reversed_[-1], atol=1e-5, rtol=1e-4)  # last frame only on z1
    assert not torch.allclose(frames[0], frames[-1])
    if name != "ddpm":  # DDPM interpolates with deterministic DDIM, not with sample()
        torch.testing.assert_close(frames[0], model.sample(1, z=z[:1])[0], atol=1e-5, rtol=1e-4)


def _tiny_training_setup(name: str, **model_overrides: object) -> tuple[
        ExperimentConfig, BaseGenerativeModel, dict[str, torch.optim.Optimizer],
        Callable[..., dict[str, float]], torch.amp.GradScaler]:
    spec = MODELS[name]
    build, train_step = resolve(spec.build), resolve(spec.train_step)
    require_implemented(load_config, build, train_step)
    cfg = load_config(spec.config)
    cfg.model.update(TINY_MODEL_KWARGS[name])
    cfg.model.update(model_overrides)
    cfg.train.amp = False
    torch.manual_seed(0)
    model, optimizers = build(cfg)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    return cfg, model, optimizers, train_step, scaler


@pytest.mark.parametrize("name", NAMES)
def test_train_step_returns_finite_metrics_and_updates_weights(name: str) -> None:
    cfg, model, optimizers, train_step, scaler = _tiny_training_setup(name)
    batch = torch.rand(4, 3, 64, 64, generator=_gen(5)) * 2 - 1
    before = copy.deepcopy(model.state_dict())

    metrics = train_step(model, batch, optimizers, scaler, 0, cfg)

    assert metrics, "train_step must return at least one metric"
    assert all(isinstance(v, float) and math.isfinite(v) for v in metrics.values()), metrics
    changed = [k for k, v in model.state_dict().items() if v.is_floating_point() and not torch.equal(v, before[k])]
    assert changed, "no parameter changed after one optimizer step"


@pytest.mark.parametrize("name", ["vae", "ddpm"])  # GAN losses do not decrease monotonically by design
def test_loss_decreases_when_overfitting_one_batch(name: str) -> None:
    overrides: dict[str, object] = {"lr": 1e-3, "warmup_steps": 0, "kl_warmup_steps": 0}
    if name == "ddpm":
        # With the tiny T=10 the betas are so small that x_t is almost the clean image and eps is nearly unlearnable;
        # a real-length schedule only changes training (no sampling here), so the test stays fast.
        overrides["timesteps"] = 1000
    cfg, model, optimizers, train_step, scaler = _tiny_training_setup(name, **overrides)
    # Smooth images (8x8 noise upsampled): learnable structure. Pure per-pixel noise has none, so a small VAE
    # correctly collapses to predicting the mean and its loss plateaus (~4100) instead of dropping.
    coarse = torch.rand(8, 3, 8, 8, generator=_gen(6)) * 2 - 1
    batch = torch.nn.functional.interpolate(coarse, size=64, mode="bilinear", align_corners=False)

    losses = [train_step(model, batch, optimizers, scaler, step, cfg)["loss"] for step in range(60)]

    assert sum(losses[-10:]) / 10 < 0.8 * sum(losses[:10]) / 10, losses


@pytest.mark.parametrize("name", NAMES)
def test_checkpoint_roundtrip_reproduces_samples(name: str, tmp_path: Path) -> None:
    cfg, model, optimizers, _, _ = _tiny_training_setup(name)
    require_implemented(save_checkpoint, load_checkpoint)
    build = resolve(MODELS[name].build)
    z = model.sample_latent(2, _gen(9))
    path = save_checkpoint(tmp_path / "step_0000001.pt", model, optimizers, step=1, epoch=0, config={"x": 1})

    fresh, _ = build(cfg)
    fresh.load_state_dict(load_checkpoint(path).model_state)

    torch.testing.assert_close(fresh.sample(2, z=z, generator=_gen(1)), model.sample(2, z=z, generator=_gen(1)))
