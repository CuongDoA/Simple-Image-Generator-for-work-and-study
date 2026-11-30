"""Enforce the one-way dependency rules from CLAUDE.md with a static import scan. Runs now."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

MODEL_PACKAGES = ("gen.vae", "gen.dcgan", "gen.ddpm")

# (importing package prefix, forbidden import prefixes, why)
RULES = [
    ("gen.data", (*MODEL_PACKAGES, "gen.eval", "gen.train"), "data must not depend on models or eval"),
    ("gen.common", (*MODEL_PACKAGES, "gen.eval", "gen.data", "gen.train"),
     "common is the shared contract; models are reached by registry strings"),
    ("gen.eval", MODEL_PACKAGES, "eval reaches models only through gen.common.registry"),
    ("gen.train", MODEL_PACKAGES, "train reaches models only through gen.common.registry"),
    ("gen.interpolate", MODEL_PACKAGES, "interpolate reaches models only through gen.common.registry"),
    *[(pkg, tuple(p for p in MODEL_PACKAGES if p != pkg) + ("gen.eval", "gen.data"),
       "a model package must not import another model, eval or data") for pkg in MODEL_PACKAGES],
]


def _module_name(path: Path) -> str:
    parts = list(path.with_suffix("").parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _imports(path: Path, module: str) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")[: len(package.split(".")) - (node.level - 1)]
                found.add(".".join(base + ([node.module] if node.module else [])))
            elif node.module:
                found.add(node.module)
    return found


SOURCES = sorted(Path("gen").rglob("*.py"))


@pytest.mark.parametrize("path", SOURCES, ids=[p.as_posix() for p in SOURCES])
def test_module_respects_dependency_direction(path: Path) -> None:
    module = _module_name(path)
    imports = _imports(path, module)
    violations = [
        f"{module} imports {imp} ({why})"
        for owner, forbidden, why in RULES
        if module == owner or module.startswith(owner + ".")
        for imp in imports
        if any(imp == f or imp.startswith(f + ".") for f in forbidden)
    ]
    assert violations == []
