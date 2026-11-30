"""Shared benchmark: FID + speed + LPIPS diversity for every model, written as CSV and Markdown.

    python -m gen.eval.benchmark --ckpt vae=... --ckpt dcgan=... --ckpt ddpm=... [--config configs/benchmark.toml]
    python -m gen.eval.benchmark --reference-stats      # one-time: compute FID statistics of the CelebA test split
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from gen.common.config import BenchmarkConfig


@dataclass(slots=True)
class BenchmarkRow:
    model: str
    checkpoint: str  # file name only
    params_million: float
    train_epochs: int
    train_steps: int
    train_gpu_hours: float  # checkpoint.train_seconds / 3600
    train_peak_vram_mb: float  # checkpoint.train_peak_vram_mb
    fid: float
    ms_per_image_b1: float
    ms_per_image_b64: float
    peak_vram_mb_b64: float  # sampling at batch 64
    lpips_mean: float
    lpips_std: float
    device: str
    note: str = ""


def benchmark_model(name: str, checkpoint: Path, cfg: BenchmarkConfig, device: str = "cuda") -> BenchmarkRow:
    """
    Chức năng:
        Chạy đủ 3 phép đo cho MỘT model theo đúng `cfg`, trả một dòng kết quả.

    Hướng dẫn cài đặt:
        1. `seed_everything(cfg.eval_seed)`; `model = load_model(name, checkpoint, device)`; `ckpt =
           load_checkpoint(checkpoint)`.
        2. `fid = compute_fid(model, load_stats(cfg.fid_stats_path), cfg.fid_num_samples, cfg.fid_batch_size,
           cfg.eval_seed, device)`.
        3. `speeds = {b: measure_speed(model, b, cfg.speed_warmup, cfg.speed_runs, cfg.eval_seed) for b in
           cfg.speed_batch_sizes}`.
        4. `div = lpips_diversity(model, cfg.lpips_num_images, cfg.lpips_num_pairs, seed=cfg.eval_seed,
           net=cfg.lpips_net)`.
        5. Ghép `BenchmarkRow`: params từ `model.num_parameters()`; `train_epochs`, `train_steps`, `train_gpu_hours`,
           `train_peak_vram_mb` từ checkpoint; `cuda_device_name()`.
        6. Lưu thêm lưới 64 ảnh mẫu `cfg.output_dir / f"{name}_samples.png"` (cùng seed) cho báo cáo.

    Lưu ý kỹ thuật:
        - Thiếu file thống kê FID thì báo lỗi hướng dẫn chạy `--reference-stats`, không tự tính âm thầm.
        - Giải phóng VRAM giữa các phép đo nặng (`torch.cuda.empty_cache()`), để đỉnh VRAM đo được không lẫn bộ đệm cũ.
    """
    return BenchmarkRow(model=name, checkpoint=checkpoint.name, params_million=0.0, train_epochs=0, train_steps=0,
                        train_gpu_hours=0.0, train_peak_vram_mb=0.0, fid=0.0, ms_per_image_b1=0.0,
                        ms_per_image_b64=0.0, peak_vram_mb_b64=0.0, lpips_mean=0.0, lpips_std=0.0, device=device)


def format_markdown(rows: Sequence[BenchmarkRow], cfg: BenchmarkConfig) -> str:
    """
    Chức năng:
        Bảng Markdown để dán vào báo cáo, kèm dòng chú thích cấu hình đo (N ảnh FID, số cặp LPIPS, seed, GPU).

    Hướng dẫn cài đặt:
        1. Header: Model | Params (M) | Epochs | Steps | Train GPU-h ↓ | Train VRAM (MB) ↓ | FID ↓ | ms/img b1 ↓ |
           ms/img b64 ↓ | Sample VRAM b64 (MB) ↓ | LPIPS ↑ | Note.
        2. Mỗi row một dòng; số làm tròn (FID 2 chữ số, ms 2, LPIPS 4 ± 4).
        3. Dòng chú thích: `FID: {cfg.fid_num_samples} ảnh vs CelebA test; LPIPS: {cfg.lpips_num_pairs}
           cặp/{cfg.lpips_num_images} ảnh; seed {cfg.eval_seed}`.

    Lưu ý kỹ thuật:
        - Mũi tên ↓/↑ cho biết chiều "tốt hơn", tránh hiểu nhầm khi đọc bảng.
    """
    return ""


def write_results(rows: Sequence[BenchmarkRow], cfg: BenchmarkConfig) -> tuple[Path, Path]:
    """
    Chức năng:
        Ghi `results.csv` và `results.md` vào `cfg.output_dir`.

    Hướng dẫn cài đặt:
        1. `cfg.output_dir.mkdir(parents=True, exist_ok=True)`.
        2. CSV: `csv.DictWriter` với `dataclasses.asdict(row)`.
        3. MD: `format_markdown(rows, cfg)`; trả `(csv_path, md_path)`.

    Lưu ý kỹ thuật:
        - Ghi đè file cũ nhưng sao lưu bản trước thành `results.<timestamp>.csv` để không mất kết quả đã chạy lâu.
    """
    return cfg.output_dir / "results.csv", cfg.output_dir / "results.md"


def main(argv: Sequence[str] | None = None) -> int:
    """
    Chức năng:
        CLI benchmark (hoặc tính thống kê tham chiếu với `--reference-stats`).

    Hướng dẫn cài đặt:
        1. `argparse`: `--config` (mặc định configs/benchmark.toml), `--ckpt name=path` (lặp lại), `--reference-stats`,
           `--data-root` (mặc định "data"), `--device`.
        2. `--reference-stats`: `compute_reference_stats(data_root, cfg.fid_stats_path)`; trả 0.
        3. Ngược lại: `rows = [benchmark_model(n, p, cfg, device) for n, p in ckpts]`; `write_results(rows, cfg)`; in
           bảng.

    Lưu ý kỹ thuật:
        - Chạy từng model một (tuần tự): chạy song song trên cùng GPU làm sai số đo tốc độ.
    """
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
