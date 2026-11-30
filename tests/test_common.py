"""Unit tests for gen.common and gen.data. Each test skips while its target is still a stub."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from PIL import Image

from gen.common.checkpoint import checkpoint_path
from gen.common.config import config_from_dict, config_to_dict, load_benchmark_config, load_config
from gen.common.latent import interpolation_weights, lerp, slerp
from gen.common.seed import make_generator
from gen.common.viz import to_uint8
from gen.data.celeba import build_transform, subset_indices
from tests.conftest import require_implemented

# ---------------- latent interpolation ----------------


def test_interpolation_weights_cover_both_endpoints() -> None:
    require_implemented(interpolation_weights)

    assert torch.allclose(interpolation_weights(5), torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0]))
    with pytest.raises(ValueError):
        interpolation_weights(1)


def test_lerp_endpoints_and_midpoint() -> None:
    require_implemented(lerp, interpolation_weights)
    z0, z1 = torch.tensor([0.0, 2.0]), torch.tensor([4.0, -2.0])

    out = lerp(z0, z1, interpolation_weights(3))

    assert torch.allclose(out, torch.tensor([[0.0, 2.0], [2.0, 0.0], [4.0, -2.0]]))


def test_slerp_hits_endpoints_and_keeps_the_norm_between_orthogonal_vectors() -> None:
    require_implemented(slerp, interpolation_weights)
    z0, z1 = torch.tensor([3.0, 0.0]), torch.tensor([0.0, 3.0])

    out = slerp(z0, z1, interpolation_weights(5))

    assert torch.allclose(out[0], z0, atol=1e-6) and torch.allclose(out[-1], z1, atol=1e-6)
    assert torch.allclose(out.norm(dim=1), torch.full((5,), 3.0), atol=1e-5)  # lerp's midpoint norm would be 2.12
    assert torch.allclose(out[2], torch.tensor([3 / 2**0.5, 3 / 2**0.5]), atol=1e-5)


def test_slerp_of_parallel_vectors_falls_back_to_lerp_without_nan() -> None:
    require_implemented(slerp, interpolation_weights)
    z = torch.tensor([1.0, 2.0, 3.0])

    out = slerp(z, 2 * z, interpolation_weights(3))

    assert torch.isfinite(out).all()
    assert torch.allclose(out[1], 1.5 * z, atol=1e-5)


def test_slerp_preserves_latent_shape_for_ddpm_noise() -> None:
    require_implemented(slerp, interpolation_weights)
    z0, z1 = torch.randn(3, 64, 64, generator=make_generator(0)), torch.randn(3, 64, 64, generator=make_generator(1))

    assert slerp(z0, z1, interpolation_weights(4)).shape == (4, 3, 64, 64)


# ---------------- seed / viz / checkpoint paths ----------------


def test_make_generator_is_reproducible() -> None:
    require_implemented(make_generator)

    assert torch.equal(torch.randn(4, generator=make_generator(5)), torch.randn(4, generator=make_generator(5)))


def test_to_uint8_maps_minus_one_zero_one_to_0_128_255() -> None:
    require_implemented(to_uint8)

    out = to_uint8(torch.tensor([-1.0, 0.0, 1.0, -3.0, 3.0]))

    assert out.dtype == torch.uint8
    assert out.tolist() == [0, 128, 255, 0, 255]


def test_checkpoint_path_sorts_by_step() -> None:
    require_implemented(checkpoint_path)
    a = checkpoint_path(Path("checkpoints"), "vae", "run1", 900)
    b = checkpoint_path(Path("checkpoints"), "vae", "run1", 10_000)

    assert a.parent == Path("checkpoints/vae/run1")
    assert sorted([b.name, a.name]) == [a.name, b.name]


# ---------------- config ----------------


def test_load_config_reads_sections_and_applies_overrides() -> None:
    require_implemented(load_config)

    cfg = load_config(Path("configs/vae.toml"), {"data.max_samples": 500, "train.max_steps": 20})

    got = (cfg.experiment.model, cfg.data.image_size, cfg.data.max_samples, cfg.train.max_steps)
    assert got == ("vae", 64, 500, 20)
    assert cfg.model["latent_dim"] == 128
    assert isinstance(cfg.data.root, Path)


def test_load_config_rejects_unknown_keys_and_wrong_image_size(tmp_path: Path) -> None:
    require_implemented(load_config)
    typo = tmp_path / "typo.toml"
    typo.write_text('[experiment]\nname="x"\nmodel="vae"\n[data]\nbatchsize=8\n', encoding="utf-8")
    wrong = tmp_path / "wrong.toml"
    wrong.write_text('[experiment]\nname="x"\nmodel="vae"\n[data]\nimage_size=32\n', encoding="utf-8")

    with pytest.raises(TypeError):
        load_config(typo)
    with pytest.raises(ValueError):
        load_config(wrong)


def _plain_leaves(value: object) -> list[str]:
    """Paths of every leaf that is not a plain str/int/float/bool/None (what weights_only=True accepts)."""
    if isinstance(value, dict):
        return [f"{k}.{p}" for k, v in value.items() for p in _plain_leaves(v)]
    if isinstance(value, (list, tuple)):
        return [f"[{i}].{p}" for i, v in enumerate(value) for p in _plain_leaves(v)]
    return [] if value is None or isinstance(value, (str, int, float, bool)) else [type(value).__name__]


def test_config_dict_roundtrip_survives_a_weights_only_checkpoint(tmp_path: Path) -> None:
    # Break caught: a Path/dataclass left in the dict -> torch.load(weights_only=True) refuses the checkpoint,
    # or from_dict drops a field -> registry.load_model rebuilds a different model than was trained.
    require_implemented(load_config, config_to_dict, config_from_dict)
    cfg = load_config(Path("configs/ddpm.toml"), {"data.max_samples": 500, "model.lr": 1e-3})

    data = config_to_dict(cfg)
    torch.save({"config": data}, tmp_path / "c.pt")
    restored = config_from_dict(torch.load(tmp_path / "c.pt", weights_only=True)["config"])

    assert _plain_leaves(data) == []
    assert data["data"]["root"] == "data" and data["experiment"]["output_dir"] == "checkpoints"
    assert restored == cfg
    assert isinstance(restored.data.root, Path) and isinstance(restored.experiment.output_dir, Path)
    assert restored.model["lr"] == 1e-3 and restored.model["channel_mult"] == [1, 2, 2, 2]


def test_load_config_rejects_override_of_unknown_key() -> None:
    require_implemented(load_config)

    with pytest.raises(TypeError):
        load_config(Path("configs/vae.toml"), {"data.batchsize": 8})  # typo of batch_size


def test_load_benchmark_config_rejects_more_lpips_pairs_than_exist(tmp_path: Path) -> None:
    require_implemented(load_benchmark_config)
    bad = tmp_path / "benchmark.toml"
    bad.write_text("[benchmark]\nlpips_num_images = 4\nlpips_num_pairs = 7\n", encoding="utf-8")  # only 6 pairs

    with pytest.raises(ValueError):
        load_benchmark_config(bad)


# ---------------- data ----------------


def test_subset_indices_is_deterministic_sorted_and_bounded() -> None:
    require_implemented(subset_indices)

    a = subset_indices(1000, 50, seed=42)
    b = subset_indices(1000, 50, seed=42)
    c = subset_indices(1000, 50, seed=43)

    assert a == b and a != c
    assert a == sorted(a) and len(set(a)) == 50 and all(0 <= i < 1000 for i in a)
    assert subset_indices(1000, None, seed=42) is None
    assert subset_indices(1000, 5000, seed=42) is None
    with pytest.raises(ValueError):
        subset_indices(1000, 0, seed=42)


@pytest.mark.parametrize(("color", "expected"), [((255, 255, 255), 1.0), ((0, 0, 0), -1.0)])
def test_transform_turns_a_celeba_sized_image_into_3x64x64_in_range(color: tuple[int, int, int],
                                                                     expected: float) -> None:
    require_implemented(build_transform)
    image = Image.new("RGB", (178, 218), color)  # aligned CelebA size

    x = build_transform()(image)

    assert x.shape == (3, 64, 64) and x.dtype == torch.float32
    assert torch.allclose(x, torch.full_like(x, expected), atol=1e-6)


def test_transform_keeps_the_center_and_drops_the_border() -> None:
    require_implemented(build_transform)
    image = Image.new("RGB", (178, 218), (255, 0, 0))  # red border
    image.paste((0, 0, 255), (15, 35, 163, 183))  # blue 148x148 center = exactly the crop

    x = build_transform()(image)

    assert torch.allclose(x[2], torch.ones(64, 64), atol=1e-6)  # all blue after crop
    assert torch.allclose(x[0], -torch.ones(64, 64), atol=1e-6)
