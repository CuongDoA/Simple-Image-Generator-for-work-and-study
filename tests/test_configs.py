"""Fairness guards on the TOML configs. These run now (no stubs involved)."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from gen.common.registry import MODELS

MODEL_CONFIGS = {name: spec.config for name, spec in MODELS.items()}


def _load(path: Path) -> dict:
    with path.open("rb") as f:
        return tomllib.load(f)


@pytest.mark.parametrize("name", sorted(MODEL_CONFIGS))
def test_model_config_names_its_registry_model(name: str) -> None:
    cfg = _load(MODEL_CONFIGS[name])

    assert cfg["experiment"]["model"] == name
    assert cfg["data"]["image_size"] == 64


def test_all_models_share_the_same_data_settings_and_seed() -> None:
    # Break caught: one member silently trains on another root/size/subset or another seed -> unfair benchmark.
    # batch_size may differ (VRAM), everything else in [data] must match.
    configs = {name: _load(path) for name, path in MODEL_CONFIGS.items()}
    data = {name: {k: v for k, v in c["data"].items() if k != "batch_size"} for name, c in configs.items()}
    seeds = {name: c["experiment"]["seed"] for name, c in configs.items()}

    assert len({tuple(sorted(d.items())) for d in data.values()}) == 1, data
    assert len(set(seeds.values())) == 1, seeds


def test_benchmark_config_is_internally_consistent() -> None:
    b = _load(Path("configs/benchmark.toml"))["benchmark"]
    n = b["lpips_num_images"]

    assert b["lpips_num_pairs"] <= n * (n - 1) // 2
    assert {1, 64} <= set(b["speed_batch_sizes"])
    assert b["fid_num_samples"] >= 5_000  # FID is biased upward for small N; team decision 2026-12-17: 5k for all
    assert b["eval_seed"] not in {c["experiment"]["seed"] for c in map(_load, MODEL_CONFIGS.values())}
