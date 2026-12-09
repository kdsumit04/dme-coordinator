import ast
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
PURE_PACKAGES = ("domain", "policy", "engine", "agents")
SIM_FENCED_MODULES = (
    "dme.store",
    "dme.ports",
    "dme.llm",
    "dme.obs",
    "dme.adapters.files",
    "dme.config",
    "dme.errors",
)
PURE_CORE_BREACHES = [
    (module, forbidden)
    for module in (*(f"dme.{package}" for package in PURE_PACKAGES), *SIM_FENCED_MODULES)
    for forbidden in ("dme.adapters.sim", "evals")
]
ANTHROPIC_BREACH_MODULES = ("dme", "dme.domain", "dme.store", "dme.api", "dme.newmod")
COPIED_PATHS = ("src", "evals", ".importlinter")


def _lint_imports_executable() -> Path:
    return Path(sys.executable).with_name("lint-imports")


def _run_lint_imports(project_root: Path) -> subprocess.CompletedProcess[str]:
    environment = {**os.environ, "PYTHONPATH": f"{project_root / 'src'}{os.pathsep}{project_root}"}
    return subprocess.run(
        [str(_lint_imports_executable())],
        cwd=project_root,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )


def _copy_project_under_test(destination: Path) -> Path:
    for name in COPIED_PATHS:
        source = REPO_ROOT / name
        target = destination / name
        if source.is_dir():
            shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copy2(source, target)
    return destination


def _append_import(project_root: Path, module_file: Path, statement: str) -> None:
    (project_root / module_file).parent.mkdir(parents=True, exist_ok=True)
    with (project_root / module_file).open("a", encoding="utf-8") as handle:
        handle.write(f"\n{statement}\n")


def _module_file(module: str) -> Path:
    parts = module.split(".")
    package_init = Path("src", *parts, "__init__.py")
    return (
        package_init
        if (REPO_ROOT / package_init).exists()
        else Path("src", *parts).with_suffix(".py")
    )


def _assert_fence_breach_reported(
    result: subprocess.CompletedProcess[str], module: str, forbidden: str
) -> None:
    output = result.stdout + result.stderr
    assert result.returncode != 0, output
    assert re.search(rf"{re.escape(module)} -> {re.escape(forbidden)}", output), output


def test_real_repo_passes_import_fences() -> None:
    result = _run_lint_imports(REPO_ROOT)

    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(("module", "forbidden"), PURE_CORE_BREACHES)
def test_pure_core_import_breaches_fence(tmp_path: Path, module: str, forbidden: str) -> None:
    project_root = _copy_project_under_test(tmp_path / "project")
    _append_import(project_root, _module_file(module), f"import {forbidden}")

    result = _run_lint_imports(project_root)

    _assert_fence_breach_reported(result, module, forbidden)


@pytest.mark.parametrize("module", ANTHROPIC_BREACH_MODULES)
def test_anthropic_import_outside_llm_breaches_fence(tmp_path: Path, module: str) -> None:
    project_root = _copy_project_under_test(tmp_path / "project")
    _append_import(project_root, _module_file(module), "import anthropic")

    result = _run_lint_imports(project_root)

    _assert_fence_breach_reported(result, module, "anthropic")


def test_anthropic_import_in_llm_is_allowed(tmp_path: Path) -> None:
    project_root = _copy_project_under_test(tmp_path / "project")
    _append_import(project_root, _module_file("dme.llm.probe"), "import anthropic")

    result = _run_lint_imports(project_root)

    assert result.returncode == 0, result.stdout + result.stderr


def test_pure_packages_never_mention_scenarios(repo_root: Path) -> None:
    offending_files = [
        str(source)
        for package in PURE_PACKAGES
        for source in (repo_root / "src" / "dme" / package).rglob("*.py")
        if "scenarios" in source.read_text(encoding="utf-8")
    ]

    assert offending_files == []


LLM_PACKAGE = Path("src", "dme", "llm")
DYNAMIC_IMPORTERS = {"import_module", "__import__"}


def _mentions_anthropic(node: ast.AST) -> bool:
    if isinstance(node, ast.Import):
        return any(alias.name.split(".")[0] == "anthropic" for alias in node.names)
    if isinstance(node, ast.ImportFrom):
        return (node.module or "").split(".")[0] == "anthropic" or any(
            alias.name == "anthropic" for alias in node.names
        )
    if isinstance(node, ast.Attribute):
        return node.attr == "anthropic"
    if isinstance(node, ast.Call):
        return _is_dynamic_anthropic_import(node)
    return False


def _is_dynamic_anthropic_import(call: ast.Call) -> bool:
    func = call.func
    name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
    first = call.args[0] if call.args else None
    return (
        name in DYNAMIC_IMPORTERS
        and isinstance(first, ast.Constant)
        and isinstance(first.value, str)
        and "anthropic" in first.value
    )


def anthropic_side_doors(project_root: Path) -> list[str]:
    offenders = []
    for source in sorted((project_root / "src" / "dme").rglob("*.py")):
        if (project_root / LLM_PACKAGE) in source.parents:
            continue
        tree = ast.parse(source.read_text(encoding="utf-8"))
        offenders += [
            f"{source.relative_to(project_root)}:{node.lineno}"
            for node in ast.walk(tree)
            if _mentions_anthropic(node)
        ]
    return offenders


def test_no_module_outside_llm_reaches_anthropic_by_any_route(repo_root: Path) -> None:
    assert anthropic_side_doors(repo_root) == []


@pytest.mark.parametrize(
    "snippet",
    [
        "import anthropic",
        "import anthropic.types",
        "from anthropic import AsyncAnthropic",
        "from anthropic.types import Message",
        "import dme.llm.gateway as g\nclient = g.anthropic",
        "from dme.llm.gateway import anthropic",
        "import importlib\nimportlib.import_module('anthropic')",
        "from importlib import import_module\nimport_module('anthropic.types')",
        "__import__('anthropic')",
    ],
)
def test_side_door_detector_flags_every_route(tmp_path: Path, snippet: str) -> None:
    module = tmp_path / "src" / "dme" / "api" / "leak.py"
    module.parent.mkdir(parents=True)
    module.write_text(snippet + "\n", encoding="utf-8")

    assert anthropic_side_doors(tmp_path) == ["src/dme/api/leak.py:" + str(_flagged_line(snippet))]


def _flagged_line(snippet: str) -> int:
    return snippet.count("\n") + 1


def test_side_door_detector_ignores_the_llm_package(tmp_path: Path) -> None:
    module = tmp_path / "src" / "dme" / "llm" / "gateway.py"
    module.parent.mkdir(parents=True)
    module.write_text("import anthropic\n", encoding="utf-8")

    assert anthropic_side_doors(tmp_path) == []
