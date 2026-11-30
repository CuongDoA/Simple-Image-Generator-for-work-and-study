"""Experiment and benchmark configuration (TOML files in configs/)."""

from __future__ import annotations

import dataclasses
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

_T = TypeVar("_T")
REQUIRED_IMAGE_SIZE = 64  # Đề tài 4: every model works on 64x64
_SECTION_NAMES = ("experiment", "data", "train")
_PATH_FIELDS: dict[str, frozenset[str]] = {
    "experiment": frozenset({"output_dir"}),
    "data": frozenset({"root"}),
    "train": frozenset(),
}


@dataclass(slots=True)
class ExperimentSection:
    name: str
    model: str  # registry key: "vae" | "dcgan" | "ddpm"
    seed: int = 42
    output_dir: Path = Path("checkpoints")


@dataclass(slots=True)
class DataSection:
    root: Path = Path("data")
    image_size: int = 64
    batch_size: int = 128
    num_workers: int = 4
    max_samples: int | None = None  # None = full train split


@dataclass(slots=True)
class TrainSection:
    epochs: int = 20
    max_steps: int | None = None  # stop early when reached (quick runs)
    amp: bool = True
    log_every: int = 100
    sample_every: int = 1000
    ckpt_every: int = 5000
    grad_clip: float | None = None


@dataclass(slots=True)
class ExperimentConfig:
    experiment: ExperimentSection
    data: DataSection = field(default_factory=DataSection)
    train: TrainSection = field(default_factory=TrainSection)
    model: dict[str, Any] = field(default_factory=dict)  # model-specific hyper-parameters, passed to build()


@dataclass(slots=True)
class BenchmarkConfig:
    eval_seed: int = 2026
    fid_num_samples: int = 10_000
    fid_batch_size: int = 250
    fid_stats_path: Path = Path("data/fid_stats/celeba64_test.npz")
    speed_batch_sizes: tuple[int, ...] = (1, 64)
    speed_warmup: int = 3
    speed_runs: int = 10
    lpips_net: str = "alex"
    lpips_num_images: int = 1_000
    lpips_num_pairs: int = 2_000
    interp_pairs: int = 8
    interp_steps: int = 10
    output_dir: Path = Path("outputs/benchmark")


def load_config(path: Path, overrides: dict[str, Any] | None = None) -> ExperimentConfig:
    """
    Chức năng:
        Đọc `configs/<model>.toml` thành `ExperimentConfig`. `gen.train` gọi hàm này đầu tiên.

    Lưu ý kỹ thuật:
        - Khóa lạ trong `[experiment]/[data]/[train]` thì raise (`TypeError` từ dataclass), không lặng lẽ bỏ qua:
          gõ sai tên khóa sẽ âm thầm làm hai lần chạy khác nhau.
    """
    path = Path(path)
    with path.open("rb") as f:
        raw = tomllib.load(f)

    unknown = set(raw) - {*_SECTION_NAMES, "model"}
    if unknown:
        raise TypeError(f"{path}: unknown table(s) {sorted(unknown)}; expected {[*_SECTION_NAMES, 'model']}")
    if "experiment" not in raw:
        raise ValueError(f"{path}: missing [experiment] table")

    for key, value in (overrides or {}).items():
        section, _, name = key.partition(".")
        if not name or section not in (*_SECTION_NAMES, "model"):
            raise TypeError(f"override {key!r}: expected '<section>.<key>' with section in "
                            f"{[*_SECTION_NAMES, 'model']}")
        raw.setdefault(section, {})[name] = value

    cfg = ExperimentConfig(
        experiment=_build_section(ExperimentSection, "experiment", raw["experiment"], path),
        data=_build_section(DataSection, "data", raw.get("data", {}), path),
        train=_build_section(TrainSection, "train", raw.get("train", {}), path),
        model=dict(raw.get("model", {})),
    )
    if cfg.data.image_size != REQUIRED_IMAGE_SIZE:
        raise ValueError(f"{path}: data.image_size must be {REQUIRED_IMAGE_SIZE}, got {cfg.data.image_size}")
    return cfg


def _build_section(cls: type[_T], section: str, values: dict[str, Any], source: Path | str) -> _T:
    """Create one config dataclass, turning path fields into `Path` and naming the file on a bad key."""
    kwargs = {k: Path(v) if k in _PATH_FIELDS[section] and v is not None else v for k, v in values.items()}
    try:
        return cls(**kwargs)
    except TypeError as exc:
        raise TypeError(f"{source}: [{section}] {exc}") from None


def load_benchmark_config(path: Path = Path("configs/benchmark.toml")) -> BenchmarkConfig:
    """
    Chức năng:
        Đọc `configs/benchmark.toml` — bộ thông số đánh giá CHUNG cho cả 3 model.

    Lưu ý kỹ thuật:
        - Đổi file này nghĩa là phải chạy lại benchmark cho CẢ 3 model (CLAUDE.md, "Benchmark rules").
    """
    path = Path(path)
    with path.open("rb") as f:
        raw = tomllib.load(f)
    if "benchmark" not in raw:
        raise ValueError(f"{path}: missing [benchmark] table")

    table = dict(raw["benchmark"])
    for key in ("fid_stats_path", "output_dir"):
        if key in table:
            table[key] = Path(table[key])
    if "speed_batch_sizes" in table:
        table["speed_batch_sizes"] = tuple(int(b) for b in table["speed_batch_sizes"])
    try:
        cfg = BenchmarkConfig(**table)
    except TypeError as exc:
        raise TypeError(f"{path}: [benchmark] {exc}") from None

    max_pairs = cfg.lpips_num_images * (cfg.lpips_num_images - 1) // 2
    if cfg.lpips_num_pairs > max_pairs:
        raise ValueError(f"{path}: lpips_num_pairs={cfg.lpips_num_pairs} but only {max_pairs} distinct pairs exist "
                         f"among lpips_num_images={cfg.lpips_num_images}")
    return cfg


def config_to_dict(cfg: ExperimentConfig) -> dict[str, Any]:
    """
    Chức năng:
        Chuyển config sang dict thuần (chỉ str/int/float/bool/list/dict) để lưu trong checkpoint.

    Lưu ý kỹ thuật:
        - Checkpoint nạp với `weights_only=True`, nên không được chứa `Path` hay dataclass.
        - Path lưu dạng posix (`data/celeba`) để checkpoint tạo trên Windows vẫn đọc đúng trên máy khác.
    """
    return _to_plain(dataclasses.asdict(cfg))


def _to_plain(value: Any) -> Any:
    """Recursively turn Path -> posix str and tuple -> list, leaving JSON-like values untouched."""
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, dict):
        return {k: _to_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_plain(v) for v in value]
    return value


def config_from_dict(data: dict[str, Any]) -> ExperimentConfig:
    """
    Chức năng:
        Dựng lại `ExperimentConfig` từ dict đã lưu trong checkpoint (dùng khi `registry.load_model` cần build model).

    Lưu ý kỹ thuật:
        - Khóa lạ (checkpoint từ phiên bản config khác) thì raise `TypeError`, không lặng lẽ bỏ qua.
    """
    source = "checkpoint config"
    return ExperimentConfig(
        experiment=_build_section(ExperimentSection, "experiment", data["experiment"], source),
        data=_build_section(DataSection, "data", data.get("data", {}), source),
        train=_build_section(TrainSection, "train", data.get("train", {}), source),
        model=dict(data.get("model", {})),
    )
