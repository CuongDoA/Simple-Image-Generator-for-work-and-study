"""Gradio demo: compare VAE / DCGAN / DDPM, morph faces, watch DDPM denoise, read the benchmark.

Run with the project venv:  .venv\\Scripts\\python.exe demo\\app.py [--port 7860] [--open]
Everything is local: no telemetry, no web fonts, no downloads, no public link.
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
from pathlib import Path

# `python demo/app.py` (or an IDE Run button) puts demo/ on sys.path instead of the repo root, so `demo` and `gen`
# would not be found. `python -m demo.app` from the root does not need this.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Must be set before gradio is imported.
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["HF_HUB_OFFLINE"] = "1"

import gradio as gr
import numpy as np
from PIL import Image

from demo import engine as E
from gen.common.config import load_benchmark_config

TITLES = {"vae": "VAE", "dcgan": "DCGAN", "ddpm": "DDPM"}
MODEL_CHOICES = [(title, name) for name, title in TITLES.items()]
MODE_CHOICES = [("DDIM 50 bước (mặc định, nhanh hơn khoảng 20 lần)", E.DDIM),
                ("DDPM 1.000 bước (khoảng 17 giây cho 1 ảnh)", E.DDPM)]
MORPH_FRAMES = 41  # slider step 1/40: every slider position is a frame the model really generated
MAX_SEED = 2**32 - 1
GPU = {"concurrency_limit": 1, "concurrency_id": "gpu"}

CSS = """
.gradio-container {max-width: 1280px !important; margin: 0 auto !important}
.head {display:flex; align-items:center; gap:8px; min-height:32px; font-size:18px; font-weight:700}
.badge {font-size:13px; font-weight:700; padding:3px 10px; border-radius:6px; color:#fff; white-space:nowrap}
.vae {background:#0b7d6e} .dcgan {background:#b4560a} .ddpm {background:#6238d8}
.time {min-height:44px; line-height:1.45} .time b {font-size:20px; font-variant-numeric:tabular-nums}
.sub {opacity:.75; font-size:13px}
.pixel img {image-rendering:pixelated}
.scroll {overflow-x:auto}
table.bench {width:100%; border-collapse:collapse; font-variant-numeric:tabular-nums}
table.bench th, table.bench td {padding:10px 12px; text-align:right; white-space:nowrap;
  border:0; border-bottom:1px solid var(--border-color-primary)}
table.bench th:first-child, table.bench td:first-child {text-align:left}
table.bench td.best {font-weight:800; color:#15803d} .dark table.bench td.best {color:#4ade80}
table.bench tr.extra td {opacity:.75}
.trace .grid-wrap {height:auto !important; max-height:none !important}
"""


# ---------------------------------------------------------------- helpers


def vn(value: float, digits: int) -> str:
    """Vietnamese number format: 31.820,45. NaN becomes a dash."""
    if math.isnan(value):
        return "–"
    return f"{value:,.{digits}f}".translate(str.maketrans(",.", ".,"))


def duration(seconds: float) -> str:
    return f"{vn(seconds, 2)} s" if seconds >= 1 else f"{vn(seconds * 1000, 2)} ms"


def check_seed(value: float | None, label: str = "Seed") -> int:
    if value is None or value != int(value) or not 0 <= value <= MAX_SEED:
        raise gr.Error(f"{label} phải là số nguyên từ 0 đến {MAX_SEED}.")
    return int(value)


def head(name: str, label: str = "") -> str:
    """Model title plus the label of the sampler that produced the image below it."""
    badge = f'<span class="badge {name}">{label}</span>' if label else ""
    return f'<div class="head">{TITLES[name]} {badge}</div>'


def timing(seconds: float, n: int) -> str:
    return (f'<div class="time"><b>{duration(seconds / n)}</b> / ảnh<br>'
            f'<span class="sub">{n} ảnh trong {duration(seconds)}</span></div>')


def random_seed() -> int:
    return random.randrange(100_000)


def step_progress(progress: gr.Progress, mode: str) -> E.StepCallback:
    return lambda done, total: progress((done, total), desc=f"{mode}: bước {done}/{total}", unit="bước")


# ---------------------------------------------------------------- tab 1: compare


def compare(seed: float, n: int, mode: str, progress: gr.Progress = gr.Progress()):  # noqa: B008  (Gradio idiom)
    """Fill the three columns one after another; a column never shows an old image next to a new seed."""
    seed = check_seed(seed)
    waiting = '<div class="time sub">Đang chờ…</div>'
    state = {name: [head(name), None, waiting] for name in E.MODELS}
    flat = lambda: [item for name in E.MODELS for item in state[name]]  # noqa: E731
    yield flat()
    for name in E.MODELS:
        callback = step_progress(progress, mode) if name == "ddpm" else None
        images, seconds = E.sample(name, n, seed, mode, callback)
        label = mode if name == "ddpm" else "1 bước"
        state[name] = [head(name, label), E.grid(images, columns=math.isqrt(n)), timing(seconds, n)]
        yield flat()


# ---------------------------------------------------------------- tab 2: interpolation


def morph_label(name: str, start: int, end: int) -> str:
    title = head(name, {"vae": "nội suy thẳng (lerp)", "dcgan": "nội suy cầu (slerp)",
                       "ddpm": f"{E.DDIM} · slerp"}[name])
    return f'{title}<span class="sub">seed {start} → {end}</span>'


def show_frame(frames: np.ndarray | None, t: float) -> Image.Image | None:
    """Pure lookup: no model call while the slider moves, so DDPM is as smooth as the other two."""
    if frames is None:
        return None
    frame = frames[round(t * (len(frames) - 1))]
    return Image.fromarray(frame).resize((448, 448), Image.Resampling.NEAREST)


def build_morph(name: str, seed_start: float, seed_end: float, t: float):
    start, end = check_seed(seed_start, "seed_start"), check_seed(seed_end, "seed_end")
    frames = E.to_arrays(E.interpolate(name, start, end, MORPH_FRAMES))
    return frames, show_frame(frames, t), morph_label(name, start, end), None, ""


def build_strip(name: str, seed_start: float, seed_end: float, k: int):
    start, end = check_seed(seed_start, "seed_start"), check_seed(seed_end, "seed_end")
    k = int(k)
    strip = E.grid(E.interpolate(name, start, end, k), columns=k, tile=128)
    return strip, f"**{TITLES[name]}**, seed {start} → {end}, {k} bước, t từ 0 (trái) đến 1 (phải)"


# ---------------------------------------------------------------- tab 3: denoising


def denoise(seed: float, mode: str, progress: gr.Progress = gr.Progress()):  # noqa: B008
    seed = check_seed(seed)
    frames, seconds = E.denoise_trace(seed, mode, step_progress(progress, mode))
    items = []
    for i, (t, image) in enumerate(frames):
        caption = "x₀ · ảnh cuối" if t < 0 else ("x_T · nhiễu thuần" if i == 0 else f"t = {t}")
        items.append((E.to_pil(image), caption))
    return items, head("ddpm", mode), timing(seconds, 1)


# ---------------------------------------------------------------- tab 4: benchmark

ROW_NAMES = {"vae": "VAE", "dcgan": "DCGAN", "ddpm": "DDPM (DDPM-1000)", "ddpm-ddim50": "DDPM (DDIM-50), dòng bổ sung",
             "real (valid)": "Ảnh thật, mốc tham chiếu"}
COLUMNS = [  # (header, csv column, digits, better)
    ("FID ↓", "fid", 2, min), ("LPIPS ↑", "lpips_mean", 4, max),
    ("ms/ảnh, batch 1 ↓", "ms_per_image_b1", 2, min), ("ms/ảnh, batch 64 ↓", "ms_per_image_b64", 3, min),
    ("VRAM sinh, MB ↓", "peak_vram_mb_b64", 0, min), ("VRAM train, MB ↓", "train_peak_vram_mb", 0, min),
    ("Giờ GPU train ↓", "train_gpu_hours", 2, min), ("Tham số, triệu", "params_million", 2, None),
]


def benchmark_html() -> str:
    bench = E.read_benchmark()
    cfg = load_benchmark_config(E.ROOT / "configs/benchmark.toml")
    best = {}
    for _, column, _, better in COLUMNS:
        values = [v for m in E.MODELS if not math.isnan(v := bench.value(m, column))]
        if better and len(values) == len(E.MODELS):
            best[column] = better(values)
    order = list(ROW_NAMES)
    rows = sorted(bench.rows, key=lambda r: order.index(r["model"]) if r["model"] in order else len(order))
    body = ""
    for row in rows:
        is_model = row["model"] in E.MODELS
        cells = "".join(
            f'<td class="{"best" if is_model and best.get(c) == E.number(row.get(c)) else ""}">'
            f"{vn(E.number(row.get(c)), d)}</td>" for _, c, d, _ in COLUMNS)
        title = ROW_NAMES.get(row["model"], row["model"])
        body += f'<tr class="{"" if is_model else "extra"}"><td>{title}</td>{cells}</tr>'
    notes = [
        f"FID: {vn(cfg.fid_num_samples, 0)} ảnh sinh so với tập test CelebA. LPIPS: {vn(cfg.lpips_num_pairs, 0)} cặp "
        f"từ {cfg.lpips_num_images} ảnh. Tốc độ: trung bình {cfg.speed_runs} lượt đo, fp32.",
        "Chữ xanh đậm là tốt nhất trong 3 mô hình chính. “–” là chưa đo.",
        "FID và LPIPS của DDPM đo trên Kaggle T4; tốc độ của cả 3 mô hình đo trên RTX 4060.",
    ]
    if bench.value("ddpm", "ms_per_image_b1") > 25_000:  # the 2026-12-17 run; see outputs/benchmark/README.md
        notes.append("Số batch 1 của DDPM trong file cao bất thường: đo lại ngày 18/12/2026 được khoảng 17.461 ms.")
    items = "".join(f"<li>{n}</li>" for n in notes)
    source = bench.path.relative_to(E.ROOT).as_posix()
    header = "".join(f"<th>{h}</th>" for h, *_ in COLUMNS)
    return (f'<div class="scroll"><table class="bench"><tr><th>Mô hình</th>{header}</tr>{body}'
            f'</table></div><ul class="sub">{items}<li>Nguồn: <code>{source}</code></li></ul>')


# ---------------------------------------------------------------- layout


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Đề tài 4: VAE, DCGAN, DDPM", analytics_enabled=False) as ui:
        gr.Markdown("# Sinh ảnh khuôn mặt: VAE, DCGAN và DDPM\n"
                    f"Ba mô hình tự cài đặt, train trên CelebA 64×64. Đang chạy trên `{E.DEVICE}`.")

        with gr.Tab("Sinh ảnh & so sánh"):
            with gr.Row(equal_height=True):
                seed = gr.Number(2026, label="Seed", precision=0, minimum=0, maximum=MAX_SEED, scale=1)
                count = gr.Radio([1, 4, 9, 16], value=4, label="Số ảnh mỗi mô hình", scale=2)
                mode = gr.Radio(MODE_CHOICES, value=E.DDIM, label="Cách sinh của DDPM", scale=3)
            with gr.Row():
                dice = gr.Button("Seed ngẫu nhiên")
                go = gr.Button("Sinh ảnh", variant="primary")
            outputs = []
            with gr.Row():
                for name in E.MODELS:
                    with gr.Column(min_width=260):
                        outputs += [gr.HTML(head(name)),
                                    gr.Image(show_label=False, format="png", interactive=False, height=390,
                                             elem_classes="pixel", buttons=["download", "fullscreen"]),
                                    gr.HTML('<div class="time sub">Bấm “Sinh ảnh” để bắt đầu.</div>')]
            gr.Markdown("Ba mô hình chạy lần lượt trên cùng GPU để thời gian đo không ảnh hưởng nhau. Đây là thời gian "
                        "của lần bấm này; số đo chuẩn nằm ở tab Benchmark.", elem_classes="sub")
            on_ddpm = {"show_progress_on": outputs[-2]}  # only DDPM is slow enough to need a progress bar
            go.click(compare, [seed, count, mode], outputs, **on_ddpm, **GPU)
            dice.click(random_seed, None, seed).then(compare, [seed, count, mode], outputs, **on_ddpm, **GPU)

        with gr.Tab("Biến hình khuôn mặt"):
            frames = gr.State(None)
            with gr.Row(equal_height=True):
                model = gr.Radio(MODEL_CHOICES, value="vae", label="Mô hình", scale=2)
                seed_start = gr.Number(1, label="seed_start (t = 0)", precision=0, minimum=0, maximum=MAX_SEED)
                seed_end = gr.Number(2, label="seed_end (t = 1)", precision=0, minimum=0, maximum=MAX_SEED)
                make = gr.Button("Tạo biến hình", variant="primary")
            with gr.Row():
                with gr.Column(scale=2):
                    morph_head = gr.HTML()
                    morph_image = gr.Image(show_label=False, format="png", interactive=False, height=448,
                                           elem_classes="pixel", buttons=["download"])
                with gr.Column(scale=3):
                    t = gr.Slider(0, 1, value=0, step=1 / (MORPH_FRAMES - 1), label="t")
                    gr.Markdown(f"Kéo thanh trượt để đi từ khuôn mặt A (t = 0) sang B (t = 1). Nút “Tạo biến hình” "
                                f"sinh sẵn {MORPH_FRAMES} khung, nên kéo không phải chờ.\n\nVới DDPM, biến hình luôn "
                                f"dùng **{E.DDIM}**: cách sinh này không thêm nhiễu giữa chừng, nên dải "
                                "ảnh không bị giật.")
                    k = gr.Slider(3, 12, value=8, step=1, label="Số bước K của dải ảnh")
                    strip_button = gr.Button("Hiện dải K bước")
            strip_label = gr.Markdown()
            strip = gr.Image(show_label=False, format="png", interactive=False, elem_classes="pixel",
                             buttons=["download", "fullscreen"])
            morph_in = [model, seed_start, seed_end, t]
            morph_out = [frames, morph_image, morph_head, strip, strip_label]
            make.click(build_morph, morph_in, morph_out, **GPU)
            model.change(build_morph, morph_in, morph_out, **GPU)
            gr.on([seed_start.submit, seed_end.submit], build_morph, morph_in, morph_out, **GPU)
            t.change(show_frame, [frames, t], morph_image, show_progress="hidden", trigger_mode="always_last",
                     concurrency_limit=None)
            strip_button.click(build_strip, [model, seed_start, seed_end, k], [strip, strip_label], **GPU)
            ui.load(build_morph, morph_in, morph_out, **GPU)

        with gr.Tab("Quá trình gỡ nhiễu"):
            with gr.Row(equal_height=True):
                trace_seed = gr.Number(2026, label="Seed", precision=0, minimum=0, maximum=MAX_SEED, scale=1)
                trace_mode = gr.Radio(MODE_CHOICES, value=E.DDIM, label="Cách sinh", scale=3)
                trace_go = gr.Button("Gỡ nhiễu", variant="primary", scale=1)
            trace_head = gr.HTML(head("ddpm"))
            trace = gr.Gallery(show_label=False, columns=6, object_fit="contain", height="auto", format="png",
                               interactive=False, elem_classes=["pixel", "trace"])
            trace_time = gr.HTML()
            gr.Markdown("Đọc từ trái sang phải, trên xuống dưới. Mỗi khung là ảnh x_t thật mà U-Net nhận ở bước t. "
                        "DDIM và DDPM bắt đầu từ cùng một nhiễu nhưng đi hai đường khác nhau, nên ảnh cuối có thể "
                        "khác.", elem_classes="sub")
            trace_go.click(denoise, [trace_seed, trace_mode], [trace, trace_head, trace_time],
                           show_progress_on=trace, **GPU)

        with gr.Tab("Benchmark"):
            table = gr.HTML()
            gr.Button("Đọc lại file kết quả").click(benchmark_html, None, table)
            ui.load(benchmark_html, None, table)
    return ui


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m demo.app", description=__doc__.split("\n")[0])
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--open", action="store_true", help="open the browser")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles may default to cp1252

    for name in E.MODELS:  # fail here with a clear message, not on the first click
        print(f"Nạp {TITLES[name]}: {E.find_checkpoint(name).relative_to(E.ROOT)}", flush=True)
        E.get_model(name)
    fonts = ["Segoe UI", "system-ui", "sans-serif"]  # plain strings = local fonts; the default theme uses Google Fonts
    theme = gr.themes.Soft(primary_hue="violet", font=fonts, font_mono=["Consolas", "monospace"]).set(
        block_title_background_fill="none", block_title_text_color="*body_text_color", block_title_padding="0")
    build_ui().queue().launch(server_name="127.0.0.1", server_port=args.port, inbrowser=args.open, share=False,
                              theme=theme, css=CSS, footer_links=[])


if __name__ == "__main__":
    main()
