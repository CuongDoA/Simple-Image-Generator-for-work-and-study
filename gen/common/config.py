"""Experiment and benchmark configuration (TOML files in configs/)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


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

    Hướng dẫn cài đặt:
        1. `tomllib.load(open(path, "rb"))`.
        2. Map bảng `[experiment]`, `[data]`, `[train]` sang dataclass tương ứng; `[model]` giữ nguyên dạng dict.
        3. Áp `overrides` dạng khóa chấm (vd `{"data.max_samples": 1000, "train.max_steps": 200}`).
        4. Đổi các trường path sang `Path`. Kiểm tra `data.image_size == 64` (đề yêu cầu 64×64), sai thì raise
           `ValueError`.

    Lưu ý kỹ thuật:
        - Khóa lạ trong `[experiment]/[data]/[train]` thì raise (`TypeError` từ dataclass), không lặng lẽ bỏ qua:
          gõ sai tên khóa sẽ âm thầm làm hai lần chạy khác nhau.
    """
    return ExperimentConfig(experiment=ExperimentSection(name="", model=""))


def load_benchmark_config(path: Path = Path("configs/benchmark.toml")) -> BenchmarkConfig:
    """
    Chức năng:
        Đọc `configs/benchmark.toml` — bộ thông số đánh giá CHUNG cho cả 3 model.

    Hướng dẫn cài đặt:
        1. `tomllib.load`; lấy bảng `[benchmark]`; tạo `BenchmarkConfig(**table)`.
        2. Đổi `speed_batch_sizes` sang tuple, các path sang `Path`.
        3. Kiểm tra `lpips_num_pairs <= lpips_num_images * (lpips_num_images - 1) // 2`.

    Lưu ý kỹ thuật:
        - Đổi file này nghĩa là phải chạy lại benchmark cho CẢ 3 model (CLAUDE.md, "Benchmark rules").
    """
    return BenchmarkConfig()


def config_to_dict(cfg: ExperimentConfig) -> dict[str, Any]:
    """
    Chức năng:
        Chuyển config sang dict thuần (chỉ str/int/float/bool/list/dict) để lưu trong checkpoint.

    Hướng dẫn cài đặt:
        1. `dataclasses.asdict(cfg)`; đổi mọi `Path` sang `str` (đệ quy).

    Lưu ý kỹ thuật:
        - Checkpoint nạp với `weights_only=True`, nên không được chứa `Path` hay dataclass.
    """
    return {}


def config_from_dict(data: dict[str, Any]) -> ExperimentConfig:
    """
    Chức năng:
        Dựng lại `ExperimentConfig` từ dict đã lưu trong checkpoint (dùng khi `registry.load_model` cần build model).

    Hướng dẫn cài đặt:
        1. Ngược lại với `config_to_dict`: tạo từng section, đổi path về `Path`.

    Lưu ý kỹ thuật:
        - Không có thêm lưu ý.
    """
    return ExperimentConfig(experiment=ExperimentSection(name="", model=""))
