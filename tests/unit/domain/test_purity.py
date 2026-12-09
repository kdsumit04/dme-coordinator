import ast
from pathlib import Path

import pytest

PURE_PACKAGES = ("domain", "policy")
FORBIDDEN_CLOCK_METHODS = {"now", "today", "utcnow"}


def _pure_sources(repo_root: Path) -> list[Path]:
    return [
        path
        for package in PURE_PACKAGES
        for path in sorted((repo_root / "src/dme" / package).rglob("*.py"))
    ]


def _clock_reads(source: str) -> list[str]:
    reads: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        owner = node.func.value
        if node.func.attr in FORBIDDEN_CLOCK_METHODS:
            reads.append(f".{node.func.attr}(")
        if node.func.attr == "time" and isinstance(owner, ast.Name) and owner.id == "time":
            reads.append("time.time(")
    return reads


def test_pure_packages_make_no_clock_reads(repo_root: Path) -> None:
    sources = _pure_sources(repo_root)

    assert sources
    assert {
        path: _clock_reads(path.read_text()) for path in sources if _clock_reads(path.read_text())
    } == {}


@pytest.mark.parametrize(
    "snippet", ["datetime.now()", "date.today()", "datetime.utcnow()", "time.time()"]
)
def test_the_scanner_detects_each_forbidden_call(snippet: str) -> None:
    assert _clock_reads(f"x = {snippet}\n") != []
