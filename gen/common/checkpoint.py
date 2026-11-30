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

    Hướng dẫn cài đặt:
        1. `return root / model / run / f"step_{step:07d}.pt"` (đệm số 0 để sắp xếp đúng theo tên).

    Lưu ý kỹ thuật:
        - Không tạo thư mục ở đây; `save_checkpoint` làm việc đó.
    """
    return root


def save_checkpoint(path: Path, model: nn.Module, optimizers: dict[str, torch.optim.Optimizer], step: int,
                    epoch: int, config: dict[str, Any], metrics: dict[str, float] | None = None,
                    train_seconds: float = 0.0, train_peak_vram_mb: float = 0.0,
                    ema: nn.Module | None = None) -> Path:
    """
    Chức năng:
        Lưu trạng thái huấn luyện để resume và để benchmark nạp lại.

    Hướng dẫn cài đặt:
        1. `path.parent.mkdir(parents=True, exist_ok=True)`.
        2. Dựng dict thuần: model.state_dict(), {k: opt.state_dict()}, step, epoch, config, metrics, train_seconds,
           train_peak_vram_mb, ema.state_dict() hoặc None.
        3. Ghi ra `path.with_suffix(".tmp")` bằng `torch.save`, rồi `replace(path)` (ghi atomic, không để file hỏng
           nếu bị ngắt).
        4. Trả `path`.

    Lưu ý kỹ thuật:
        - Chỉ lưu tensor/số/chuỗi/dict/list: `load_checkpoint` dùng `weights_only=True`.
        - DDPM ~ vài chục MB/checkpoint; chỉ giữ vài checkpoint gần nhất nếu ổ đĩa đầy (việc của `gen.train`).
    """
    return path


def load_checkpoint(path: Path, map_location: str | torch.device = "cpu") -> CheckpointData:
    """
    Chức năng:
        Nạp checkpoint an toàn.

    Hướng dẫn cài đặt:
        1. Không tồn tại thì raise `FileNotFoundError` kèm đường dẫn.
        2. `raw = torch.load(path, map_location=map_location, weights_only=True)`.
        3. Trả `CheckpointData(**raw)`; thiếu khóa bắt buộc thì raise `KeyError` có tên khóa.

    Lưu ý kỹ thuật:
        - `weights_only=True` chặn việc unpickle object tùy ý từ file người khác gửi (bảo mật khi chia sẻ qua drive).
    """
    return CheckpointData(model_state={}, optimizer_states={}, step=0, epoch=0, config={})


def latest_checkpoint(run_dir: Path) -> Path | None:
    """
    Chức năng:
        Tìm checkpoint mới nhất trong một run (dùng cho `--resume`).

    Hướng dẫn cài đặt:
        1. `sorted(run_dir.glob("step_*.pt"))`; rỗng thì None, ngược lại phần tử cuối.

    Lưu ý kỹ thuật:
        - Dựa vào tên file đệm số 0 của `checkpoint_path`.
    """
    return None
