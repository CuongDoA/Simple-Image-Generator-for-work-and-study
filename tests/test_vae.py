"""Unit tests riêng cho VAE (member A), bổ sung cho tests/test_contract.py. Chạy: pytest tests/test_vae.py -v"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from gen.common.config import load_config
from gen.vae.model import LOGVAR_MAX, LOGVAR_MIN, VAE, Decoder, Encoder
from gen.vae.train import build, kl_weight, train_step, vae_loss
from tests.conftest import TINY_MODEL_KWARGS

TINY = TINY_MODEL_KWARGS["vae"]


def test_encoder_decoder_shapes_and_decoder_range() -> None:
    enc, dec = Encoder(**TINY), Decoder(**TINY)
    x = torch.rand(2, 3, 64, 64) * 2 - 1

    mu, logvar = enc(x)
    x_hat = dec(mu)

    assert mu.shape == logvar.shape == (2, TINY["latent_dim"])
    assert x_hat.shape == (2, 3, 64, 64)
    assert x_hat.min() >= -1 and x_hat.max() <= 1  # Tanh


def test_encoder_clamps_logvar() -> None:
    enc = Encoder(**TINY)
    with torch.no_grad():
        enc.fc_logvar.bias.fill_(1e4)
    _, logvar = enc(torch.zeros(1, 3, 64, 64))
    assert logvar.max() <= LOGVAR_MAX and logvar.min() >= LOGVAR_MIN


def test_default_size_is_about_three_million_parameters() -> None:
    n = VAE().num_parameters()
    assert 2.5e6 < n < 4e6, n


def test_kl_is_zero_when_posterior_equals_prior() -> None:
    x = torch.rand(4, 3, 64, 64)
    mu, logvar = torch.zeros(4, 8), torch.zeros(4, 8)

    loss = vae_loss(x, x, mu, logvar, beta=1.0)

    assert loss.kl.item() == pytest.approx(0.0, abs=1e-7)
    assert loss.recon.item() == pytest.approx(0.0, abs=1e-7)
    assert loss.kl_per_dim.shape == (8,)


def test_recon_is_summed_over_pixels_and_averaged_over_batch() -> None:
    x = torch.zeros(2, 3, 64, 64)
    x_hat = torch.full_like(x, 0.5)
    loss = vae_loss(x, x_hat, torch.zeros(2, 4), torch.zeros(2, 4))
    assert loss.recon.item() == pytest.approx(0.25 * 3 * 64 * 64)


def test_kl_matches_closed_form_for_one_dimension() -> None:
    mu, logvar = torch.tensor([[1.0]]), torch.tensor([[0.0]])  # KL(N(1,1) || N(0,1)) = 0.5
    loss = vae_loss(torch.zeros(1, 3, 64, 64), torch.zeros(1, 3, 64, 64), mu, logvar, beta=2.0)
    assert loss.kl.item() == pytest.approx(0.5)
    assert loss.total.item() == pytest.approx(1.0)  # beta * kl


def test_loss_is_float32_even_for_half_inputs() -> None:
    x = torch.zeros(1, 3, 64, 64, dtype=torch.float16)
    loss = vae_loss(x, x + 0.5, torch.zeros(1, 4, dtype=torch.float16), torch.zeros(1, 4, dtype=torch.float16))
    assert loss.total.dtype == torch.float32 and torch.isfinite(loss.total)


@pytest.mark.parametrize(("step", "expected"), [(0, 0.0), (2500, 0.5), (5000, 1.0), (99999, 1.0)])
def test_kl_weight_warms_up_linearly(step: int, expected: float) -> None:
    assert kl_weight(step, beta=1.0, warmup_steps=5000) == pytest.approx(expected)


def test_kl_weight_without_warmup_is_beta() -> None:
    assert kl_weight(0, beta=0.7, warmup_steps=0) == pytest.approx(0.7)


def test_reparameterize_keeps_shape_and_passes_gradient() -> None:
    mu = torch.zeros(3, 5, requires_grad=True)
    logvar = torch.zeros(3, 5, requires_grad=True)

    z = VAE.reparameterize(mu, logvar)
    z.sum().backward()

    assert z.shape == (3, 5)
    assert mu.grad is not None and logvar.grad is not None


def test_sample_rejects_wrong_z_shape() -> None:
    model = VAE(**TINY)
    with pytest.raises(ValueError):
        model.sample(2, z=torch.zeros(3, TINY["latent_dim"]))


def test_reconstruct_is_deterministic_and_in_range() -> None:
    torch.manual_seed(0)
    model = VAE(**TINY)
    x = torch.rand(2, 3, 64, 64) * 2 - 1
    a, b = model.reconstruct(x), model.reconstruct(x)
    assert torch.equal(a, b)
    assert a.shape == (2, 3, 64, 64) and a.min() >= -1 and a.max() <= 1


def test_build_ignores_train_only_keys_and_uses_config_lr() -> None:
    cfg = load_config(Path("configs/vae.toml"))
    cfg.model.update(TINY)
    cfg.model["warmup_steps"] = 0  # foreign key (DDPM) must not reach VAE(...)

    model, opts = build(cfg)

    assert model.latent_dim == TINY["latent_dim"]
    assert set(opts) == {"main"}
    assert opts["main"].param_groups[0]["lr"] == pytest.approx(cfg.model["lr"])


def test_train_step_reports_extra_metrics_and_raises_on_nan() -> None:
    cfg = load_config(Path("configs/vae.toml"))
    cfg.model.update(TINY)
    cfg.train.amp = False
    torch.manual_seed(0)
    model, opts = build(cfg)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    batch = torch.rand(4, 3, 64, 64) * 2 - 1

    metrics = train_step(model, batch, opts, scaler, 0, cfg)
    assert {"loss", "recon", "kl", "beta", "mse_px", "active_dims"} <= set(metrics)
    assert metrics["beta"] == 0.0  # step 0 of the KL warm-up
    assert 0 <= metrics["active_dims"] <= TINY["latent_dim"]

    with pytest.raises(FloatingPointError):
        train_step(model, torch.full_like(batch, float("nan")), opts, scaler, 1, cfg)
