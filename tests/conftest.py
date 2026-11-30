"""Shared test helpers.

Skeleton-phase rule: a function whose docstring still contains "Hướng dẫn cài đặt:" is a stub. Tests that need it
are SKIPPED (not failed), and switch on automatically once the owner implements it and deletes that section.
"""

from __future__ import annotations

import importlib
import inspect
from typing import Any

import pytest

STUB_MARKER = "Hướng dẫn cài đặt:"

# Small hyper-parameters so contract tests run on CPU in seconds.
TINY_MODEL_KWARGS: dict[str, dict[str, Any]] = {
    "vae": {"latent_dim": 16, "base_channels": 8},
    "dcgan": {"nz": 16, "ngf": 8, "ndf": 8},
    "ddpm": {"timesteps": 10, "base_channels": 32, "channel_mult": (1, 2), "num_res_blocks": 1,
             "attn_resolutions": (), "dropout": 0.0},
}
EXPECTED_INTERPOLATION = {"vae": "linear", "dcgan": "slerp", "ddpm": "slerp"}


def is_stub(obj: Any) -> bool:
    """True if `obj` (function, method, property or class __init__) still carries the stub docstring section."""
    if isinstance(obj, property):
        obj = obj.fget
    return STUB_MARKER in (inspect.getdoc(obj) or "")


def require_implemented(*objs: Any) -> None:
    """Skip the current test while any of `objs` is still a stub."""
    def _name(o: Any) -> str:
        return getattr(o.fget if isinstance(o, property) else o, "__qualname__", repr(o))

    stubs = [_name(o) for o in objs if is_stub(o)]
    if stubs:
        pytest.skip("still a stub: " + ", ".join(stubs))


def resolve(target: str) -> Any:
    """Test-side twin of gen.common.registry.resolve (which is itself a stub until implemented)."""
    module_name, _, attr = target.partition(":")
    return getattr(importlib.import_module(module_name), attr)
