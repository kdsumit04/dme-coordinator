from pathlib import Path

import pytest

from dme.config import PolicyConfig
from tests.unit.engine.support import load_test_policy

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def cfg() -> PolicyConfig:
    return load_test_policy()
