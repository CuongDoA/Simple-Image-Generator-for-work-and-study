"""gen.data.celeba (CelebA loader) and gen.train (training loop) on a tiny fake CelebA, CPU only, no real dataset."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
import torch
from PIL import Image

from gen.common.checkpoint import latest_checkpoint, load_checkpoint
from gen.common.config import load_config
from gen.data.celeba import get_celeba, make_dataloader
from gen.train import build_config, parse_args, run
from tests.conftest import TINY_MODEL_KWARGS

SPLITS = {"train": 8, "valid": 2, "test": 2}  # partition codes 0 / 1 / 2, like the real CelebA


def _write_images(folder: Path, names: list[str]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(names):
        Image.new("RGB", (178, 218), (20 * i % 256, 40 * i % 256, 255 - 15 * i % 256)).save(folder / name)


@pytest.fixture
def kaggle_celeba(tmp_path: Path) -> Path:
    """The team's layout (gen/data/): list_eval_partition.csv + img_align_celeba/img_align_celeba/*.jpg."""
    root = tmp_path / "celeba_kaggle"
    names = [f"{i:06d}.jpg" for i in range(1, sum(SPLITS.values()) + 1)]
    codes = [0] * SPLITS["train"] + [1] * SPLITS["valid"] + [2] * SPLITS["test"]
    _write_images(root / "img_align_celeba" / "img_align_celeba", names)
    with (root / "list_eval_partition.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "partition"])
        w.writerows(zip(names, codes, strict=True))
    return root


# ---------------- gen.data.celeba ----------------


def test_kaggle_csv_layout_gives_the_official_splits_as_64x64_tensors(kaggle_celeba: Path) -> None:
    sizes = {split: len(get_celeba(split, kaggle_celeba)) for split in SPLITS}
    x = get_celeba("train", kaggle_celeba)[0]

    assert sizes == SPLITS
    assert x.shape == (3, 64, 64) and x.dtype == torch.float32
    assert x.min() >= -1.0 and x.max() <= 1.0


def test_official_txt_layout_under_root_celeba_also_works(tmp_path: Path) -> None:
    # torchvision / official download layout: <root>/celeba/list_eval_partition.txt + img_align_celeba/*.jpg
    folder = tmp_path / "celeba"
    names = ["000001.jpg", "000002.jpg", "000003.jpg"]
    _write_images(folder / "img_align_celeba", names)
    (folder / "list_eval_partition.txt").write_text("000001.jpg 0\n000002.jpg 0\n000003.jpg 2\n", encoding="utf-8")

    assert (len(get_celeba("train", tmp_path)), len(get_celeba("test", tmp_path))) == (2, 1)


def test_splits_never_share_an_image(kaggle_celeba: Path) -> None:
    files = {split: set(get_celeba(split, kaggle_celeba).image_paths) for split in SPLITS}

    assert files["train"].isdisjoint(files["test"]) and files["train"].isdisjoint(files["valid"])


def test_max_samples_is_a_seeded_subset(kaggle_celeba: Path) -> None:
    a = get_celeba("train", kaggle_celeba, max_samples=3, seed=1)
    b = get_celeba("train", kaggle_celeba, max_samples=3, seed=1)
    c = get_celeba("train", kaggle_celeba, max_samples=3, seed=2)

    assert len(a) == 3
    assert a.image_paths == b.image_paths
    assert a.image_paths != c.image_paths


def test_missing_dataset_raises_file_not_found_naming_the_paths_tried(tmp_path: Path,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    # Isolate the package fallback (gen/data/ holds the real CelebA on the team's machines).
    monkeypatch.setattr("gen.data.celeba.PACKAGE_DIR", tmp_path / "empty_package")

    with pytest.raises(FileNotFoundError, match="list_eval_partition"):
        get_celeba("train", tmp_path / "nowhere")


def test_falls_back_to_the_package_folder_when_root_has_no_celeba(kaggle_celeba: Path, tmp_path: Path,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    # configs keep [data].root = "data"; the team's copy lives in gen/data/ (the package folder).
    monkeypatch.setattr("gen.data.celeba.PACKAGE_DIR", kaggle_celeba)

    assert len(get_celeba("train", tmp_path / "data")) == SPLITS["train"]


def test_dataloader_with_worker_processes_runs_on_windows(kaggle_celeba: Path) -> None:
    # Windows spawns workers: worker_init_fn must be picklable (a lambda would crash here).
    loader = make_dataloader(get_celeba("train", kaggle_celeba), batch_size=4, num_workers=1, seed=0)

    batch = next(iter(loader))

    assert batch.shape == (4, 3, 64, 64)


# ---------------- gen.train ----------------


def _tiny_cfg(data_root: Path, out: Path, max_steps: int):  # noqa: ANN202  (ExperimentConfig, built by the code under test)
    cfg = load_config(Path("configs/vae.toml"), {
        "data.root": str(data_root), "data.batch_size": 4, "data.num_workers": 0,
        "train.max_steps": max_steps, "train.amp": False,
        "train.log_every": 1, "train.sample_every": 2, "train.ckpt_every": 2,
        "experiment.output_dir": str(out),
    })
    cfg.model.update(TINY_MODEL_KWARGS["vae"])
    return cfg


def test_cli_overrides_reach_the_config() -> None:
    cfg = build_config(parse_args(["--config", "configs/vae.toml", "--max-samples", "50", "--max-steps", "7"]))

    assert (cfg.experiment.model, cfg.data.max_samples, cfg.train.max_steps) == ("vae", 50, 7)


def test_run_trains_and_writes_checkpoint_metrics_samples_and_cost(kaggle_celeba: Path, tmp_path: Path) -> None:
    final = run(_tiny_cfg(kaggle_celeba, tmp_path / "ckpt", max_steps=3), device="cpu", run_name="t1")

    data = load_checkpoint(final)
    run_dir = final.parent
    rows = list(csv.DictReader((run_dir / "metrics.csv").open(encoding="utf-8")))
    assert data.step == 3 and data.config["experiment"]["model"] == "vae"
    assert data.train_seconds > 0 and data.train_peak_vram_mb >= 0
    assert [int(r["step"]) for r in rows] == [1, 2, 3]
    assert latest_checkpoint(run_dir) == final
    assert any((run_dir / "samples").glob("*.png"))


def test_resume_continues_the_step_count_and_the_training_clock(kaggle_celeba: Path, tmp_path: Path) -> None:
    first = run(_tiny_cfg(kaggle_celeba, tmp_path / "ckpt", max_steps=3), device="cpu", run_name="t2")
    seconds_before = load_checkpoint(first).train_seconds

    second = run(_tiny_cfg(kaggle_celeba, tmp_path / "ckpt", max_steps=5), device="cpu", resume=first)

    data = load_checkpoint(second)
    rows = list(csv.DictReader((second.parent / "metrics.csv").open(encoding="utf-8")))
    assert second.parent == first.parent and data.step == 5
    assert data.train_seconds > seconds_before
    assert [int(r["step"]) for r in rows] == [1, 2, 3, 4, 5]
