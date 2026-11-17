"""deps.py contract: each dependency hands out the ONE singleton created in the lifespan.

Break caught: a dependency that builds a fresh object per request. That would give every request its
own empty JobManager (jobs vanish), its own EventBus (WebSocket never sees progress), or default
Settings (local overrides ignored).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from imagegen.api import deps


def _request(**state: Any) -> Any:
    """Minimal stand-in for starlette Request: deps only read `request.app.state.<name>`."""
    return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(**state)))


@pytest.mark.parametrize(
    ("func", "attr"),
    [
        (deps.get_settings, "settings"),
        (deps.get_jobs, "jobs"),
        (deps.get_registry, "registry"),
        (deps.get_history, "history"),
        (deps.get_outputs, "outputs"),
        (deps.get_events, "events"),
    ],
    ids=["get_settings", "get_jobs", "get_registry", "get_history", "get_outputs", "get_events"],
)
def test_dependency_returns_the_lifespan_singleton(func: Any, attr: str) -> None:
    singleton = object()
    request = _request(**{attr: singleton})

    first = func(request)
    second = func(request)

    assert first is singleton
    assert second is singleton
