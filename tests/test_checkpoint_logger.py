"""gen.common.checkpoint and gen.common.logger: save/resume/share checkpoints and CSV training logs."""

from __future__ import annotations

import pickle
from pathlib import Path

import pytest
import torch
from torch import nn

from gen.common.checkpoint import checkpoint_path, latest_checkpoint, load_checkpoint, save_checkpoint
from gen.common.logger import MetricLogger


class _NotAllowed:
    """An arbitrary object: must never come back out of a shared checkpoint (weights_only=True)."""


def _model_and_optimizer() -> tuple[nn.Module, torch.optim.Optimizer]:
    torch.manual_seed(0)
    model = nn.Linear(3, 2)
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    model(torch.ones(1, 3)).sum().backward()
    opt.step()  # creates momentum buffers, so optimizer state is non-trivial
    return model, opt


# ---------------- checkpoint ----------------


def test_save_then_load_restores_weights_optimizer_and_training_cost(tmp_path: Path) -> None:
    model, opt = _model_and_optimizer()
    ema = nn.Linear(3, 2)
    path = checkpoint_path(tmp_path, "ddpm", "run1", 1200)

    save_checkpoint(path, model, {"main": opt}, step=1200, epoch=3, config={"experiment": {"model": "ddpm"}},
                    metrics={"loss": 0.125}, train_seconds=5400.0, train_peak_vram_mb=6143.5, ema=ema)
    data = load_checkpoint(path)

    assert all(torch.equal(data.model_state[k], v) for k, v in model.state_dict().items())
    restored = nn.Linear(3, 2)
    restored_opt = torch.optim.SGD(restored.parameters(), lr=0.5, momentum=0.9)
    restored_opt.load_state_dict(data.optimizer_states["main"])
    assert restored_opt.param_groups[0]["lr"] == 0.1
    assert (data.step, data.epoch, data.config) == (1200, 3, {"experiment": {"model": "ddpm"}})
    assert data.metrics == {"loss": 0.125}
    assert (data.train_seconds, data.train_peak_vram_mb) == (5400.0, 6143.5)
    assert data.ema_state is not None and torch.equal(data.ema_state["weight"], ema.state_dict()["weight"])


def test_save_without_metrics_or_ema_stores_empty_metrics_and_no_ema(tmp_path: Path) -> None:
    model, opt = _model_and_optimizer()
    path = save_checkpoint(tmp_path / "a" / "b" / "step_0000001.pt", model, {"main": opt}, step=1, epoch=0, config={})

    data = load_checkpoint(path)

    assert data.metrics == {}
    assert data.ema_state is None


def test_save_creates_folders_and_leaves_no_temporary_file(tmp_path: Path) -> None:
    model, opt = _model_and_optimizer()
    path = checkpoint_path(tmp_path, "vae", "run1", 5)

    returned = save_checkpoint(path, model, {"main": opt}, step=5, epoch=0, config={})

    assert returned == path and path.is_file()
    assert [p.name for p in path.parent.iterdir()] == [path.name]  # the .tmp file was renamed, not left behind


def test_checkpoint_path_has_pt_suffix_so_latest_checkpoint_can_find_it(tmp_path: Path) -> None:
    path = checkpoint_path(tmp_path, "vae", "run1", 42)

    assert path == tmp_path / "vae" / "run1" / "step_0000042.pt"


def test_latest_checkpoint_picks_the_highest_step(tmp_path: Path) -> None:
    model, opt = _model_and_optimizer()
    run = tmp_path / "dcgan" / "run1"
    for step in (9, 10, 1_000_000, 999):  # crosses digit boundaries; zero padding keeps name order == step order
        save_checkpoint(checkpoint_path(tmp_path, "dcgan", "run1", step), model, {"main": opt}, step, 0, {})

    latest = latest_checkpoint(run)

    assert latest is not None and load_checkpoint(latest).step == 1_000_000


@pytest.mark.parametrize("make_dir", [True, False], ids=["empty-run-dir", "missing-run-dir"])
def test_latest_checkpoint_returns_none_when_there_is_nothing_to_resume(tmp_path: Path, make_dir: bool) -> None:
    run = tmp_path / "vae" / "run1"
    if make_dir:
        run.mkdir(parents=True)

    assert latest_checkpoint(run) is None


def test_load_checkpoint_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path / "nope.pt")


def test_load_checkpoint_with_missing_fields_raises_key_error(tmp_path: Path) -> None:
    path = tmp_path / "broken.pt"
    torch.save({"step": 1}, path)

    with pytest.raises(KeyError):
        load_checkpoint(path)


def test_load_checkpoint_refuses_pickled_objects_from_untrusted_files(tmp_path: Path) -> None:
    # Checkpoints are shared through a team drive: an arbitrary pickled object must never be unpickled.
    path = tmp_path / "evil.pt"
    torch.save({"model_state": {}, "optimizer_states": {}, "step": 0, "epoch": 0, "config": {"x": _NotAllowed()}}, path)

    with pytest.raises(pickle.UnpicklingError):
        load_checkpoint(path)


# ---------------- logger ----------------


def test_logger_writes_one_header_then_one_row_per_call(tmp_path: Path) -> None:
    path = tmp_path / "runs" / "r1" / "metrics.csv"  # parent folders do not exist yet
    log = MetricLogger(path)

    log.log(100, {"loss": 0.5, "kl": 0.25})
    log.log(200, {"loss": 0.25, "kl": 0.125})

    assert path.read_text(encoding="utf-8").splitlines() == ["step,kl,loss", "100,0.25,0.5", "200,0.125,0.25"]


def test_logger_resumed_on_an_existing_file_appends_without_a_second_header(tmp_path: Path) -> None:
    path = tmp_path / "metrics.csv"
    MetricLogger(path).log(1, {"loss": 1.0})

    MetricLogger(path).log(2, {"loss": 0.5})  # e.g. after --resume

    assert path.read_text(encoding="utf-8").splitlines() == ["step,loss", "1,1.0", "2,0.5"]


def test_logger_allows_a_subset_of_columns_but_rejects_new_ones(tmp_path: Path) -> None:
    path = tmp_path / "metrics.csv"
    log = MetricLogger(path)
    log.log(1, {"loss_d": 0.7, "loss_g": 1.2})

    log.log(2, {"loss_d": 0.6})  # a missing column is written empty
    with pytest.raises(ValueError):
        log.log(3, {"loss_d": 0.5, "d_real": 0.9})  # a column the header does not have

    assert path.read_text(encoding="utf-8").splitlines() == ["step,loss_d,loss_g", "1,0.7,1.2", "2,0.6,"]
