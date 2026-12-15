"""Shared benchmark: FID + speed + LPIPS diversity for every model, written as CSV and Markdown.

    python -m gen.eval.benchmark --ckpt vae=... --ckpt dcgan=... --ckpt ddpm=... [--config configs/benchmark.toml]
    python -m gen.eval.benchmark --reference-stats      # one-time: compute FID statistics of the CelebA test split
    python -m gen.eval.benchmark --real-baseline        # optional: FID / LPIPS of REAL images, the "floor" row
    python -m gen.eval.benchmark --ckpt ddpm=... --ddim-steps 50  # extra DDPM row with DDIM (never instead)
    python -m gen.eval.benchmark --ckpt vae=... --smoke --device cpu  # pipeline check with tiny N, NOT for the report

Tổng quan (đọc trước khi vấn đáp):
    - File này chỉ ĐIỀU PHỐI: nạp từng model qua `gen.common.registry.load_model` (không import package model nào —
      quy tắc phụ thuộc), gọi 3 phép đo trong `gen.eval.{fid,speed,diversity}` với ĐÚNG thông số trong
      `configs/benchmark.toml`, rồi ghi một bảng CSV (cho máy) + Markdown (dán vào báo cáo).
    - Công bằng giữa 3 model đến từ: cùng seed đánh giá (2026), cùng số ảnh, cùng thống kê tham chiếu FID, cùng phần
      cứng, đo tuần tự (không chạy song song trên cùng GPU), fp32. Mỗi dòng kèm chi phí huấn luyện (epoch, step,
      giờ GPU, VRAM đỉnh) vì nhóm KHÔNG cân bằng ngân sách train (quyết định 2026-11-30, CLAUDE.md).
    - DDPM được đo bằng sampler đầy đủ T = 1000 bước. DDIM chỉ là DÒNG THÊM (`--ddim-steps`), không thay thế.

Điểm yếu đã biết:
    - Mỗi phép đo chạy một lần với một seed → không có khoảng tin cậy. Với thời gian cho phép, chạy lại FID với 2–3
      seed đánh giá khác nhau và báo trung bình ± độ lệch (đổi `eval_seed` cho CẢ 3 model).
    - Chạy lại một model ghi đè cả bảng (bản cũ được sao lưu theo timestamp). Muốn chạy DDPM riêng qua đêm thì chạy
      lại cả 3 hoặc ghép thủ công từ các bản sao lưu.
    - `--ddim-steps` không nằm trong `configs/benchmark.toml` vì `BenchmarkConfig` (gen/common, ngoài phạm vi file
      này) chưa có khóa đó; đề xuất thêm khóa `ddim_steps = 50` qua PR để con số này cũng được cố định.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import gc
import math
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import ClassVar

import torch
from torch import Tensor

from gen.common.base import BaseGenerativeModel, InterpolationMode
from gen.common.checkpoint import load_checkpoint
from gen.common.config import BenchmarkConfig, load_benchmark_config
from gen.common.registry import available_models, load_model
from gen.common.seed import make_generator, seed_everything
from gen.common.viz import save_image_grid
from gen.eval.diversity import build_lpips, lpips_diversity, lpips_of_images
from gen.eval.fid import compute_fid, compute_reference_stats, load_stats, real_baseline_fid
from gen.eval.speed import cuda_device_name, measure_speed

METRICS = ("fid", "speed", "lpips")
NAN = float("nan")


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
    sample_params_million: float = NAN  # parameters actually used by sample() (DCGAN: generator only, VAE: decoder)


class _DDIMView(BaseGenerativeModel):
    """Read-only view that makes `sample()` call `inner.sample_ddim(steps, eta=0)`, so the SAME eval code measures
    the DDIM row. The eval package still only sees the BaseGenerativeModel interface."""

    name: ClassVar[str] = "ddim-view"
    interpolation_mode: ClassVar[InterpolationMode] = "slerp"

    def __init__(self, inner: BaseGenerativeModel, steps: int) -> None:
        super().__init__()
        if not callable(getattr(inner, "sample_ddim", None)):
            raise TypeError(f"{type(inner).__name__} has no sample_ddim(); --ddim-steps only applies to DDPM")
        self.inner = inner
        self.steps = steps

    @property
    def latent_shape(self) -> tuple[int, ...]:
        return self.inner.latent_shape

    def sample_latent(self, n: int, generator: torch.Generator | None = None) -> Tensor:
        return self.inner.sample_latent(n, generator)

    def sample(self, n: int, z: Tensor | None = None, generator: torch.Generator | None = None) -> Tensor:
        return self.inner.sample_ddim(n, steps=self.steps, eta=0.0, z=z, generator=generator)  # type: ignore[operator]


def sampling_parameters(model: BaseGenerativeModel) -> int:
    """
    Chức năng:
        Đếm số tham số THỰC SỰ được dùng khi sinh ảnh, bằng cách chạy `model.sample(1)` một lần với forward hook trên
        mọi module và cộng tham số của các module đã chạy.

    Lưu ý kỹ thuật:
        - Vì sao cần: `num_parameters()` đếm cả mạng chỉ dùng khi train (encoder của VAE, discriminator của DCGAN;
          DDPM thì `ema_unet` không có gradient nên ngược lại bị loại). Hook đo trực tiếp những gì `sample()` chạy, nên
          áp dụng chung cho cả 3 model mà `gen.eval` không cần biết cấu trúc bên trong của model nào.
        - Chỉ cộng tham số "của riêng" mỗi module (`recurse=False`), khử trùng theo `id` → không đếm hai lần.
        - Chi phí: một lần `sample(1)` (DDPM: 1000 bước UNet ở batch 1, vài giây trên GPU).
    """
    seen: set[int] = set()
    total = 0

    def hook(module: torch.nn.Module, _inputs: object, _output: object) -> None:
        nonlocal total
        for p in module.parameters(recurse=False):
            if id(p) not in seen:
                seen.add(id(p))
                total += p.numel()

    handles = [m.register_forward_hook(hook) for m in model.modules()]
    try:
        model.sample(1, generator=make_generator(0))
    finally:
        for h in handles:
            h.remove()
    return total


def _free_cuda() -> None:
    """Release cached blocks so the next measurement's peak VRAM is not inflated by the previous one."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def benchmark_model(name: str, checkpoint: Path, cfg: BenchmarkConfig, device: str = "cuda",
                    metrics: Sequence[str] = METRICS, ddim_steps: int = 0, note: str = "") -> BenchmarkRow:
    """
    Chức năng:
        Chạy đủ 3 phép đo cho MỘT model theo đúng `cfg`, trả một dòng kết quả.

    Lưu ý kỹ thuật:
        - Thiếu file thống kê FID thì báo lỗi hướng dẫn chạy `--reference-stats`, không tự tính âm thầm. Nạp thống kê
          TRƯỚC khi chạy phép đo nào, để không mất hàng giờ đo tốc độ rồi mới phát hiện thiếu file.
        - Giải phóng VRAM giữa các phép đo nặng (`torch.cuda.empty_cache()`), để đỉnh VRAM đo được không lẫn bộ đệm cũ.
        - `seed_everything(cfg.eval_seed)` ở đầu mỗi model: các phép đo dùng generator riêng nên không phụ thuộc RNG
          toàn cục, nhưng gọi lại để mọi thứ khác (vd. dropout nếu model quên `eval()`) cũng giống nhau giữa các model.
        - Thứ tự đo: FID → speed → LPIPS. Thứ tự không ảnh hưởng kết quả vì mỗi phép đo tự tạo generator từ seed.
        - `ddim_steps > 0` thì `sample()` được thay bằng DDIM (eta=0) qua `_DDIMView`; tên dòng thành
          `<name>-ddim<steps>` để không bao giờ lẫn với dòng chính.
        - Phép đo bị bỏ qua (`metrics`) ghi NaN, bảng Markdown hiện "–".
    """
    unknown = set(metrics) - set(METRICS)
    if unknown:
        raise ValueError(f"unknown metrics {sorted(unknown)}; valid: {list(METRICS)}")

    seed_everything(cfg.eval_seed)
    reference = load_stats(cfg.fid_stats_path) if "fid" in metrics else None
    ckpt = load_checkpoint(checkpoint)  # CPU, weights_only=True; only the training metadata is used here
    model: BaseGenerativeModel = load_model(name, checkpoint, device)
    row_name = name
    if ddim_steps > 0:
        model = _DDIMView(model, ddim_steps).eval()
        row_name = f"{name}-ddim{ddim_steps}"
        note = "; ".join(filter(None, [note, f"DDIM {ddim_steps} steps, eta=0 (extra row)"]))

    params = model.num_parameters() / 1e6
    sample_params = sampling_parameters(model) / 1e6

    fid = NAN
    if reference is not None:
        fid = compute_fid(model, reference, cfg.fid_num_samples, cfg.fid_batch_size, cfg.eval_seed, device)
        _free_cuda()

    speeds = {}
    if "speed" in metrics:
        for b in cfg.speed_batch_sizes:
            speeds[b] = measure_speed(model, b, cfg.speed_warmup, cfg.speed_runs, cfg.eval_seed)
            _free_cuda()

    lp_mean = lp_std = NAN
    if "lpips" in metrics:
        div = lpips_diversity(model, cfg.lpips_num_images, cfg.lpips_num_pairs, seed=cfg.eval_seed, net=cfg.lpips_net)
        lp_mean, lp_std = div.mean, div.std
        _free_cuda()

    # Cùng seed cho lưới ảnh của cả 3 model → các hình trong báo cáo được chọn theo cùng một quy tắc (không chọn tay).
    grid = model.sample(64, generator=make_generator(cfg.eval_seed))
    save_image_grid(grid.cpu(), cfg.output_dir / f"{row_name}_samples.png")

    b1, b64 = speeds.get(1), speeds.get(64)
    row = BenchmarkRow(
        model=row_name,
        checkpoint=checkpoint.name,
        params_million=params,
        train_epochs=ckpt.epoch,
        train_steps=ckpt.step,
        train_gpu_hours=ckpt.train_seconds / 3600.0,
        train_peak_vram_mb=ckpt.train_peak_vram_mb,
        fid=fid,
        ms_per_image_b1=b1.ms_per_image if b1 else NAN,
        ms_per_image_b64=b64.ms_per_image if b64 else NAN,
        peak_vram_mb_b64=b64.peak_vram_mb if b64 else NAN,
        lpips_mean=lp_mean,
        lpips_std=lp_std,
        device=cuda_device_name(device),
        note=note,
        sample_params_million=sample_params,
    )
    del model, grid
    _free_cuda()
    return row


def real_baseline_row(cfg: BenchmarkConfig, data_root: Path, device: str = "cuda") -> BenchmarkRow:
    """
    Chức năng:
        Dòng tham chiếu "ảnh thật" (split valid): FID với cùng N, LPIPS với cùng số ảnh/cặp. Cho người đọc biết một
        model hoàn hảo đạt khoảng bao nhiêu, nên FID 25 hay LPIPS 0,25 mới có ý nghĩa.

    Lưu ý kỹ thuật:
        - Không có tốc độ/tham số/chi phí train (để NaN/0): ảnh thật không "được sinh".
        - Dùng split valid: không train trên nó, và test chỉ đóng vai tham chiếu FID (CLAUDE.md, Data rules).
    """
    from gen.data.celeba import get_celeba, make_dataloader

    reference = load_stats(cfg.fid_stats_path)
    fid = real_baseline_fid(data_root, reference, cfg.fid_num_samples, cfg.fid_batch_size, cfg.eval_seed, device)
    _free_cuda()
    ds = get_celeba("valid", data_root, max_samples=cfg.lpips_num_images, seed=cfg.eval_seed)
    images = torch.cat(list(make_dataloader(ds, 250, shuffle=False, num_workers=0, seed=cfg.eval_seed,
                                            drop_last=False)))
    div = lpips_of_images(images, cfg.lpips_num_pairs, seed=cfg.eval_seed, net=cfg.lpips_net, device=device,
                          metric=build_lpips(cfg.lpips_net, device))
    return BenchmarkRow(model="real (valid)", checkpoint="-", params_million=NAN, train_epochs=0, train_steps=0,
                        train_gpu_hours=NAN, train_peak_vram_mb=NAN, fid=fid, ms_per_image_b1=NAN,
                        ms_per_image_b64=NAN, peak_vram_mb_b64=NAN, lpips_mean=div.mean, lpips_std=div.std,
                        device=cuda_device_name(device), note="real images: reference floor/ceiling")


def _fmt(value: float, digits: int) -> str:
    """Fixed-point number, or an en dash for a metric that was not measured (NaN)."""
    return "–" if value is None or (isinstance(value, float) and math.isnan(value)) else f"{value:.{digits}f}"


def format_markdown(rows: Sequence[BenchmarkRow], cfg: BenchmarkConfig) -> str:
    """
    Chức năng:
        Bảng Markdown để dán vào báo cáo, kèm dòng chú thích cấu hình đo (N ảnh FID, số cặp LPIPS, seed, GPU).

    Lưu ý kỹ thuật:
        - Mũi tên ↓/↑ cho biết chiều "tốt hơn", tránh hiểu nhầm khi đọc bảng.
        - Làm tròn: FID 2 chữ số (sai số do seed thường ~0,1–0,5 nên chữ số thứ 3 vô nghĩa), ms 2, LPIPS 4 ± 4,
          VRAM số nguyên MB, giờ GPU 2.
        - Hai cột tham số: tổng tham số train được và tham số thực sự dùng khi sinh ảnh (`sampling_parameters`).
        - Chú thích ghi GPU + phiên bản torch: tốc độ chỉ so được trên cùng phần cứng/phần mềm.
    """
    header = ("| Model | Params (M) | Sample params (M) | Epochs | Steps | Train GPU-h ↓ | Train VRAM (MB) ↓ | FID ↓ "
              "| ms/img b1 ↓ | ms/img b64 ↓ | Sample VRAM b64 (MB) ↓ | LPIPS ↑ | Note |")
    sep = "|" + "---|" * (header.count("|") - 1)
    lines = [header, sep]
    for r in rows:
        lpips_cell = "–" if math.isnan(r.lpips_mean) else f"{r.lpips_mean:.4f} ± {r.lpips_std:.4f}"
        lines.append(
            f"| {r.model} | {_fmt(r.params_million, 2)} | {_fmt(r.sample_params_million, 2)} | {r.train_epochs} "
            f"| {r.train_steps} | {_fmt(r.train_gpu_hours, 2)} | {_fmt(r.train_peak_vram_mb, 0)} | {_fmt(r.fid, 2)} "
            f"| {_fmt(r.ms_per_image_b1, 2)} | {_fmt(r.ms_per_image_b64, 2)} | {_fmt(r.peak_vram_mb_b64, 0)} "
            f"| {lpips_cell} | {r.note} |"
        )
    devices = sorted({r.device for r in rows}) or ["?"]
    footer = (f"\nFID: {cfg.fid_num_samples} ảnh vs CelebA test (InceptionV3 pool3, 2048-d); "
              f"LPIPS ({cfg.lpips_net}): {cfg.lpips_num_pairs} cặp/{cfg.lpips_num_images} ảnh; "
              f"tốc độ: fp32, {cfg.speed_warmup} warm-up + {cfg.speed_runs} lượt đo; seed {cfg.eval_seed}; "
              f"thiết bị: {', '.join(devices)}; torch {torch.__version__}.")
    return "\n".join(lines) + "\n" + footer + "\n"


def write_results(rows: Sequence[BenchmarkRow], cfg: BenchmarkConfig) -> tuple[Path, Path]:
    """
    Chức năng:
        Ghi `results.csv` và `results.md` vào `cfg.output_dir`.

    Lưu ý kỹ thuật:
        - Ghi đè file cũ nhưng sao lưu bản trước thành `results.<timestamp>.csv` để không mất kết quả đã chạy lâu.
        - CSV giữ số đầy đủ (không làm tròn) để phân tích/vẽ biểu đồ sau; Markdown làm tròn để đọc.
        - `newline=""` + `utf-8`: tránh dòng trống thừa trên Windows và giữ được ký tự tiếng Việt trong cột note.
    """
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_path, md_path = out / "results.csv", out / "results.md"
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    for p in (csv_path, md_path):
        if p.exists():
            shutil.copy2(p, p.with_name(f"{p.stem}.{stamp}{p.suffix}"))

    fields = [f.name for f in dataclasses.fields(BenchmarkRow)]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(dataclasses.asdict(row))
    md_path.write_text(format_markdown(rows, cfg), encoding="utf-8")
    return csv_path, md_path


def smoke_config(cfg: BenchmarkConfig) -> BenchmarkConfig:
    """
    Chức năng:
        Bản thu nhỏ của cấu hình để kiểm tra đường ống chạy được từ đầu đến cuối (vài phút, CPU được).

    Lưu ý kỹ thuật:
        - Ghi vào thư mục con `smoke/` và mọi dòng có note "SMOKE": con số với N nhỏ KHÔNG được đưa vào báo cáo
          (FID với 256 ảnh lệch lên rất nhiều so với 10.000).
    """
    return dataclasses.replace(cfg, fid_num_samples=256, fid_batch_size=64, speed_warmup=1, speed_runs=2,
                               lpips_num_images=64, lpips_num_pairs=128, output_dir=Path(cfg.output_dir) / "smoke")


def _parse_ckpts(values: Sequence[str], parser: argparse.ArgumentParser) -> list[tuple[str, Path]]:
    """`name=path` pairs -> [(name, Path)], rejecting unknown model names and missing files early."""
    out: list[tuple[str, Path]] = []
    for item in values:
        name, sep, path = item.partition("=")
        if not sep or not path:
            parser.error(f"--ckpt expects name=path, got {item!r}")
        if name not in available_models():
            parser.error(f"unknown model {name!r}; valid: {available_models()}")
        if not Path(path).is_file():
            parser.error(f"checkpoint not found: {path}")
        out.append((name, Path(path)))
    return out


def main(argv: Sequence[str] | None = None) -> int:
    """
    Chức năng:
        CLI benchmark (hoặc tính thống kê tham chiếu với `--reference-stats`).

    Lưu ý kỹ thuật:
        - Chạy từng model một (tuần tự): chạy song song trên cùng GPU làm sai số đo tốc độ.
        - Kiểm tra mọi `--ckpt` (tên hợp lệ, file tồn tại) TRƯỚC khi đo model đầu tiên: lỗi gõ ở model thứ 3 không
          được phát hiện sau 2 giờ đo.
        - `--device` mặc định "cuda"; không có CUDA thì `load_model` báo lỗi rõ (không lặng lẽ đo trên CPU).
        - `--metrics` cho phép tách phép đo dài (FID DDPM qua đêm) nhưng phép đo đã chọn luôn dùng thông số chung.
    """
    parser = argparse.ArgumentParser(prog="python -m gen.eval.benchmark", description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, default=Path("configs/benchmark.toml"))
    parser.add_argument("--ckpt", action="append", default=[], metavar="NAME=PATH",
                        help="checkpoint to benchmark, repeatable (vae=..., dcgan=..., ddpm=...)")
    parser.add_argument("--reference-stats", action="store_true",
                        help="compute FID reference statistics of the CelebA test split once, then exit")
    parser.add_argument("--real-baseline", action="store_true",
                        help="add a 'real (valid)' reference row (FID/LPIPS of real images)")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--metrics", default=",".join(METRICS),
                        help=f"comma-separated subset of {','.join(METRICS)} (skipped ones are reported as –)")
    parser.add_argument("--ddim-steps", type=int, default=0,
                        help="also report an extra DDPM row sampled with DDIM (eta=0) in this many steps")
    parser.add_argument("--smoke", action="store_true", help="tiny N, separate folder; for pipeline checks only")
    args = parser.parse_args(argv)

    cfg = load_benchmark_config(args.config)
    if args.smoke:
        cfg = smoke_config(cfg)

    if args.reference_stats:
        stats = compute_reference_stats(args.data_root, cfg.fid_stats_path, cfg.fid_batch_size, args.device)
        print(f"saved FID reference statistics of {stats.num_images} test images to {cfg.fid_stats_path}")
        return 0

    metrics = tuple(m.strip() for m in args.metrics.split(",") if m.strip())
    if set(metrics) - set(METRICS):
        parser.error(f"--metrics: unknown {sorted(set(metrics) - set(METRICS))}; valid: {list(METRICS)}")
    ckpts = _parse_ckpts(args.ckpt, parser)
    if not ckpts and not args.real_baseline:
        parser.error("give at least one --ckpt name=path (or --reference-stats / --real-baseline)")
    if args.ddim_steps < 0:
        parser.error("--ddim-steps must be >= 0")

    note = "SMOKE: tiny N, not for the report" if args.smoke else ""
    rows: list[BenchmarkRow] = []
    if args.real_baseline:
        rows.append(real_baseline_row(cfg, args.data_root, args.device))
    for name, path in ckpts:
        print(f"[benchmark] {name}: {path}")
        rows.append(benchmark_model(name, path, cfg, args.device, metrics, note=note))
        if args.ddim_steps and name == "ddpm":
            rows.append(benchmark_model(name, path, cfg, args.device, metrics, args.ddim_steps, note=note))

    csv_path, md_path = write_results(rows, cfg)
    print(format_markdown(rows, cfg))
    print(f"wrote {csv_path} and {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
