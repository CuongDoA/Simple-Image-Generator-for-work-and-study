"""Checkpoint save/load (state_dicts only, safe to load with weights_only=True)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn


@dataclass(slots=True)
class CheckpointData:
    model_state: dict[str, Any]
    optimizer_states: dict[str, dict[str, Any]]
    step: int
    epoch: int
    config: dict[str, Any]  # config_to_dict(cfg)
    metrics: dict[str, float] = field(default_factory=dict)
    train_seconds: float = 0.0  # cumulative GPU wall-clock across resumes
    train_peak_vram_mb: float = 0.0  # max torch.cuda.max_memory_allocated() over the whole run
    ema_state: dict[str, Any] | None = None


def checkpoint_path(root: Path, model: str, run: str, step: int) -> Path:
    """
    Chức năng:
        Đường dẫn chuẩn `checkpoints/<model>/<run>/step_<N>.pt`, để mọi thành viên lưu cùng một kiểu.

    Lưu ý kỹ thuật:
        - Không tạo thư mục ở đây; `save_checkpoint` làm việc đó.
    """
    return root / model / run / f"step_{step:07d}.pt"


def save_checkpoint(path: Path, model: nn.Module, optimizers: dict[str, torch.optim.Optimizer], step: int,
                    epoch: int, config: dict[str, Any], metrics: dict[str, float] | None = None,
                    train_seconds: float = 0.0, train_peak_vram_mb: float = 0.0,
                    ema: nn.Module | None = None) -> Path:
    """
    Chức năng:
        Lưu trạng thái huấn luyện để resume và để benchmark nạp lại.

    Lưu ý kỹ thuật:
        - Chỉ lưu tensor/số/chuỗi/dict/list: `load_checkpoint` dùng `weights_only=True`.
        - DDPM ~ vài chục MB/checkpoint; chỉ giữ vài checkpoint gần nhất nếu ổ đĩa đầy (việc của `gen.train`).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint: dict[str, Any] = {
        "model_state": model.state_dict(),
        "optimizer_states": {k: opt.state_dict() for k, opt in optimizers.items()},
        "step": int(step),
        "epoch": int(epoch),
        "config": config,
        "metrics": dict(metrics or {}),
        "train_seconds": float(train_seconds),
        "train_peak_vram_mb": float(train_peak_vram_mb),
        "ema_state": ema.state_dict() if ema is not None else None,
    }

    tmp_path = path.with_suffix(path.suffix + ".tmp") if path.suffix else path.with_suffix(".tmp")
    torch.save(checkpoint, tmp_path)
    tmp_path.replace(path)

    return path



def load_checkpoint(path: Path, map_location: str | torch.device = "cpu") -> CheckpointData:
    """
    Chức năng:
        Nạp checkpoint an toàn.

    Lưu ý kỹ thuật:
        - `weights_only=True` chặn việc unpickle object tùy ý từ file người khác gửi (bảo mật khi chia sẻ qua drive).
    """
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {path}")
    raw = torch.load(path, map_location=map_location, weights_only= True)
    try:
        return CheckpointData(**raw)
    except TypeError as exc:
        raise KeyError(f"Invalid or missing checkpoint keys: {exc}") from exc


def latest_checkpoint(run_dir: Path) -> Path | None:
    """
    Chức năng:
        Tìm checkpoint mới nhất trong một run (dùng cho `--resume`).

    Lưu ý kỹ thuật:
        - Dựa vào tên file đệm số 0 của `checkpoint_path`.
    """
    found = sorted(run_dir.glob("step_*.pt")) if run_dir.is_dir() else []
    return found[-1] if found else None
