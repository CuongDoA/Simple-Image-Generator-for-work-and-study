"""Unit tests for the shared evaluation code (no InceptionV3/LPIPS download needed)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from gen.common.config import BenchmarkConfig, load_benchmark_config
from gen.eval.benchmark import BenchmarkRow, format_markdown
from gen.eval.diversity import sample_pairs
from gen.eval.fid import FIDStats, frechet_distance, load_stats, save_stats, stats_from_features
from tests.conftest import require_implemented


def _stats(mu: list[float], sigma: np.ndarray) -> FIDStats:
    return FIDStats(mu=np.array(mu, dtype=np.float64), sigma=sigma, num_images=100)


# ---------------- FID math ----------------


def test_frechet_distance_of_identical_stats_is_zero() -> None:
    require_implemented(frechet_distance)
    rng = np.random.default_rng(0)
    a = rng.normal(size=(500, 8))
    s = _stats(list(a.mean(0)), np.cov(a, rowvar=False))

    assert frechet_distance(s, s) == pytest.approx(0.0, abs=1e-6)


def test_frechet_distance_with_equal_covariance_is_squared_mean_gap() -> None:
    require_implemented(frechet_distance)
    sigma = np.diag([1.0, 2.0, 3.0])

    # ||(0,0,0) - (1,2,2)||^2 = 1 + 4 + 4 = 9, trace term cancels when covariances are equal
    assert frechet_distance(_stats([0, 0, 0], sigma), _stats([1, 2, 2], sigma)) == pytest.approx(9.0, abs=1e-6)


def test_frechet_distance_with_different_diagonal_covariances() -> None:
    require_implemented(frechet_distance)

    # same mean, sigma diag(1) vs diag(4): Tr(1 + 4 - 2*sqrt(4)) = 1 per dim -> 2 dims = 2
    assert frechet_distance(_stats([0, 0], np.eye(2)), _stats([0, 0], 4 * np.eye(2))) == pytest.approx(2.0, abs=1e-6)


def test_stats_from_features_and_npz_roundtrip(tmp_path: Path) -> None:
    require_implemented(stats_from_features, save_stats, load_stats)
    feats = np.array([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]])

    stats = stats_from_features(feats)
    loaded = load_stats(save_stats(stats, tmp_path / "s.npz"))

    assert np.allclose(stats.mu, [2.0, 3.0])
    assert np.allclose(stats.sigma, [[4.0, 4.0], [4.0, 4.0]])
    assert stats.num_images == 3
    assert np.array_equal(loaded.mu, stats.mu) and np.array_equal(loaded.sigma, stats.sigma)


# ---------------- LPIPS pairs ----------------


def test_sample_pairs_are_distinct_ordered_unique_and_seeded() -> None:
    require_implemented(sample_pairs)

    pairs = sample_pairs(num_images=50, num_pairs=300, seed=2026)

    assert pairs.shape == (300, 2) and pairs.dtype == torch.long
    assert (pairs[:, 0] < pairs[:, 1]).all()
    assert pairs.min() >= 0 and pairs.max() < 50
    assert len({tuple(p) for p in pairs.tolist()}) == 300
    assert torch.equal(pairs, sample_pairs(50, 300, seed=2026))


def test_sample_pairs_rejects_more_pairs_than_exist() -> None:
    require_implemented(sample_pairs)

    with pytest.raises(ValueError):
        sample_pairs(num_images=4, num_pairs=7, seed=0)  # only 6 pairs exist


# ---------------- benchmark config + report ----------------


def test_load_benchmark_config_matches_the_toml() -> None:
    require_implemented(load_benchmark_config)

    cfg = load_benchmark_config(Path("configs/benchmark.toml"))

    assert cfg.speed_batch_sizes == (1, 64)
    assert cfg.fid_stats_path == Path("data/fid_stats/celeba64_test.npz")
    got = (cfg.fid_num_samples, cfg.lpips_num_images, cfg.lpips_num_pairs, cfg.eval_seed)
    assert got == (10_000, 1_000, 2_000, 2026)


def test_markdown_report_has_one_row_per_model_and_the_measurement_settings() -> None:
    require_implemented(format_markdown)
    rows = [BenchmarkRow(model=m, checkpoint=f"{m}.pt", params_million=1.0, train_epochs=20, train_steps=10,
                         train_gpu_hours=3.25, train_peak_vram_mb=6143.0, fid=12.3456, ms_per_image_b1=1.0,
                         ms_per_image_b64=0.1, peak_vram_mb_b64=100.0, lpips_mean=0.25, lpips_std=0.01, device="RTX")
            for m in ("vae", "dcgan", "ddpm")]

    md = format_markdown(rows, BenchmarkConfig())

    lines = [ln for ln in md.splitlines() if ln.startswith("|")]
    assert len(lines) == 2 + 3  # header + separator + 3 models
    assert all(any(ln.startswith(f"| {m} ") for ln in lines) for m in ("vae", "dcgan", "ddpm"))
    assert "12.35" in md
    assert "3.25" in md and "6143" in md  # training cost (GPU-hours, peak VRAM) is reported
    assert "10000" in md.replace(",", "").replace(".", "") and "2026" in md
