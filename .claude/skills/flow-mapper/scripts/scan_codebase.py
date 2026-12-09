"""Scan the Đề tài 4 codebase (package gen/) and print a JSON inventory for flow-mapper.

Usage:  python .claude/skills/flow-mapper/scripts/scan_codebase.py [project_root]

Stdlib only. Read-only: never imports or executes project code (uses ast/regex).
Output keys:
  git        - short HEAD hash and whether the tree is dirty
  python     - one entry per module under gen/: symbols, imports, CLI entry points, status, stub counts
  configs    - configs/*.toml summary (model, seed, data, batch size) + benchmark settings
  frontend   - JS modules if a frontend/ exists (empty otherwise)
  violations - dependency-rule breaches from CLAUDE.md, plus config fairness breaches
  summary    - counts per package and per status
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from pathlib import Path

HTTP_METHODS = {"get", "post", "put", "patch", "delete", "websocket", "api_route"}
WATCHED_THIRD_PARTY = {"torch", "torchvision", "torchmetrics", "torch_fidelity", "lpips", "scipy", "numpy",
                       "matplotlib", "PIL", "diffusers", "transformers", "peft"}
MODEL_PKGS = ("vae", "dcgan", "ddpm")

# (package, forbidden import prefix, rule text) — mirrors CLAUDE.md "Dependency direction" / "Scope"
RULES = [
    *[("data", f"gen.{m}", "data must not depend on a model package") for m in MODEL_PKGS],
    ("data", "gen.eval", "data must not depend on eval"),
    *[("common", f"gen.{m}", "common reaches models only through registry import strings") for m in MODEL_PKGS],
    ("common", "gen.eval", "common must not depend on eval"),
    ("common", "gen.data", "common must not depend on data"),
    *[(pkg, f"gen.{m}", "eval/train/interpolate reach models only through gen.common.registry")
      for pkg in ("eval", "train", "interpolate") for m in MODEL_PKGS],
    *[(a, f"gen.{b}", "a model package must not import another model package")
      for a in MODEL_PKGS for b in MODEL_PKGS if a != b],
    *[(m, dep, "a model package imports only gen.common") for m in MODEL_PKGS for dep in ("gen.eval", "gen.data")],
    *[(m, lib, "core models are hand-written (no pretrained generators)")
      for m in MODEL_PKGS for lib in ("diffusers", "transformers", "peft")],
]


def git_info(root: Path) -> dict:
    def run(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], cwd=root, capture_output=True,
                                  text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""
    return {"head": run("rev-parse", "--short", "HEAD") or None,
            "dirty": bool(run("status", "--porcelain"))}


def resolve_relative(module: str, level: int, name: str | None) -> str:
    parts = module.split(".")
    base = parts[: len(parts) - level] if level else parts
    return ".".join(base + ([name] if name else []))


def decorator_route(dec: ast.expr) -> dict | None:
    if not (isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute)):
        return None
    method = dec.func.attr
    if method not in HTTP_METHODS:
        return None
    path = None
    if dec.args and isinstance(dec.args[0], ast.Constant) and isinstance(dec.args[0].value, str):
        path = dec.args[0].value
    target = dec.func.value.id if isinstance(dec.func.value, ast.Name) else None
    return {"method": method.upper(), "path": path, "router": target}


def scan_python(root: Path) -> list[dict]:
    pkg_root = root
    results = []
    for path in sorted((pkg_root / "gen").rglob("*.py")):
        rel = path.relative_to(pkg_root).with_suffix("")
        parts = list(rel.parts)
        is_pkg = parts[-1] == "__init__"
        if is_pkg:
            parts = parts[:-1]
        module = ".".join(parts)
        pkg_for_relative = module if is_pkg else ".".join(parts[:-1])
        entry = {"module": module, "file": path.relative_to(root).as_posix(),
                 "package": parts[1] if len(parts) > 1 else "(root)",
                 "classes": [], "functions": [], "routes": [],
                 "internal_imports": [], "third_party": [], "status": "empty"}
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except SyntaxError as exc:
            entry["status"] = f"syntax-error: {exc.msg} (line {exc.lineno})"
            results.append(entry)
            continue

        meaningful = [n for n in tree.body
                      if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))
                      and not isinstance(n, ast.Pass)]
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    base = resolve_relative(pkg_for_relative, node.level - 1, node.module)
                else:
                    base = node.module or ""
                names = [base]
            else:
                names = []
            for name in names:
                top = name.split(".")[0]
                if top == "gen":
                    entry["internal_imports"].append(name)
                elif top in WATCHED_THIRD_PARTY:
                    entry["third_party"].append(top)

        prefixes = _router_prefixes(tree)
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                entry["classes"].append({"name": node.name, "line": node.lineno})
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                entry["functions"].append({"name": node.name, "line": node.lineno,
                                           "async": isinstance(node, ast.AsyncFunctionDef)})
                for dec in node.decorator_list:
                    route = decorator_route(dec)
                    if route:
                        prefix = prefixes.get(route["router"] or "", "")
                        route["path"] = prefix + (route["path"] or "")
                        entry["routes"].append({**route, "handler": node.name,
                                                "line": node.lineno})

        funcs = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                 and not _is_nested(n, tree) and not _is_abstract(n)]
        stub_names = [f.name for f in funcs if _is_stub(f)]
        entry["stub_functions"] = len(stub_names)
        entry["total_functions"] = len(funcs)
        if not meaningful:
            entry["status"] = "empty"
        elif not funcs or not stub_names:
            entry["status"] = "implemented"  # includes data-only modules (dataclasses, enums)
        elif len(stub_names) == len(funcs):
            entry["status"] = "stub"
        else:
            entry["status"] = "partial"
        entry["internal_imports"] = sorted(set(entry["internal_imports"]))
        entry["third_party"] = sorted(set(entry["third_party"]))
        results.append(entry)
    return results


def _router_prefixes(tree: ast.Module) -> dict[str, str]:
    """Map module-level `name = APIRouter(prefix="...")` to its prefix."""
    out: dict[str, str] = {}
    for node in tree.body:
        if (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
                and getattr(node.value.func, "id", None) == "APIRouter"):
            prefix = next((k.value.value for k in node.value.keywords
                           if k.arg == "prefix" and isinstance(k.value, ast.Constant)), "")
            for t in node.targets:
                if isinstance(t, ast.Name):
                    out[t.id] = prefix
    return out


def _is_abstract(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """@abstractmethod defines the contract for subclasses; it is never "a stub to implement"."""
    return any((getattr(d, "id", None) or getattr(d, "attr", None)) == "abstractmethod" for d in fn.decorator_list)


STUB_MARKER = "Hướng dẫn cài đặt:"  # stub docstring section; removed once implemented


def _is_nested(fn: ast.AST, tree: ast.Module) -> bool:
    """True if `fn` is defined inside another function (placeholder closures are ignored)."""
    for outer in ast.walk(tree):
        if outer is fn or not isinstance(outer, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if any(inner is fn for inner in ast.walk(outer)):
            return True
    return False


def _is_stub(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Stub = docstring still has the implementation-guide section, or body is pass/NotImplementedError."""
    if STUB_MARKER in (ast.get_docstring(fn) or ""):
        return True
    for stmt in fn.body:
        if isinstance(stmt, ast.Pass):
            continue
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
            continue
        if isinstance(stmt, ast.Raise):
            exc = stmt.exc
            if getattr(getattr(exc, "func", exc), "id", None) == "NotImplementedError":
                continue
        return False
    return True


JS_IMPORT = re.compile(r"""^\s*import\s+(?:[^'"]*\s+from\s+)?['"]([^'"]+)['"]""", re.M)
JS_FETCH = re.compile(r"""fetch\(\s*[`'"]([^`'"]+)[`'"](?:\s*,\s*\{[^}]*method\s*:\s*['"](\w+)['"])?""")
JS_WS = re.compile(r"""new\s+WebSocket\(\s*([^)]+)\)""")
JS_EXPORT = re.compile(r"""^\s*export\s+(?:default\s+)?(?:async\s+)?(?:function|class|const|let)\s+(\w+)""", re.M)


def scan_frontend(root: Path) -> list[dict]:
    results = []
    for path in sorted((root / "frontend").rglob("*.js")):
        if "node_modules" in path.parts:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        results.append({
            "file": path.relative_to(root).as_posix(),
            "imports": JS_IMPORT.findall(text),
            "fetch": [{"url": u, "method": (m or "GET").upper()} for u, m in JS_FETCH.findall(text)],
            "websocket": [w.strip() for w in JS_WS.findall(text)],
            "exports": JS_EXPORT.findall(text),
            "status": "implemented" if text.strip() else "empty",
        })
    html = root / "frontend" / "index.html"
    if html.exists():
        scripts = re.findall(r"""<script[^>]*src=['"]([^'"]+)['"]""", html.read_text(encoding="utf-8"))
        results.append({"file": "frontend/index.html", "scripts": scripts, "status": "implemented"})
    return results


def scan_configs(root: Path) -> dict:
    """Summarise configs/*.toml and flag fairness breaches between the model configs."""
    import tomllib

    models, benchmark, problems = {}, None, []
    for path in sorted((root / "configs").glob("*.toml")):
        try:
            data = tomllib.loads(path.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as exc:
            problems.append({"file": path.name, "rule": f"invalid TOML: {exc}"})
            continue
        if "benchmark" in data:
            benchmark = data["benchmark"]
            continue
        exp, dat = data.get("experiment", {}), data.get("data", {})
        models[path.stem] = {"model": exp.get("model"), "seed": exp.get("seed"),
                             "batch_size": dat.get("batch_size"),
                             "shared_data": {k: v for k, v in dat.items() if k != "batch_size"},
                             "epochs": data.get("train", {}).get("epochs")}
    shared = {json.dumps(m["shared_data"], sort_keys=True) for m in models.values()}
    if len(shared) > 1:
        problems.append({"file": "configs/*.toml",
                         "rule": "fairness: [data] differs between models (besides batch_size)"})
    if len({m["seed"] for m in models.values()}) > 1:
        problems.append({"file": "configs/*.toml", "rule": "fairness: training seeds differ between models"})
    for name, m in models.items():
        if m["model"] != name:
            problems.append({"file": f"configs/{name}.toml",
                             "rule": f"experiment.model is {m['model']!r}, expected {name!r}"})
    return {"models": models, "benchmark": benchmark, "problems": problems}


def check_rules(modules: list[dict]) -> list[dict]:
    out = []
    for m in modules:
        imports = m["internal_imports"] + m["third_party"]
        for package, prefix, rule in RULES:
            if m["package"] != package:
                continue
            for imp in imports:
                if imp == prefix or imp.startswith(prefix + "."):
                    out.append({"file": m["file"], "import": imp, "rule": rule})
    return out


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    if not (root / "gen").is_dir():
        print(json.dumps({"error": f"gen/ package not found under {root}"}))
        return 1
    py = scan_python(root)
    fe = scan_frontend(root) if (root / "frontend").is_dir() else []
    configs = scan_configs(root) if (root / "configs").is_dir() else {"models": {}, "benchmark": None, "problems": []}
    summary: dict[str, dict[str, int]] = {}
    for m in py:
        summary.setdefault(m["package"], {}).setdefault(m["status"], 0)
        summary[m["package"]][m["status"]] += 1
    report = {"git": git_info(root), "python": py, "configs": configs, "frontend": fe,
              "violations": check_rules(py) + configs["problems"], "summary": summary}
    print(json.dumps(report, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
