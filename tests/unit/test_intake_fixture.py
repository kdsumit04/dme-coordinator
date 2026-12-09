import json
import re
from datetime import date
from pathlib import Path
from typing import Any

import pytest

INTAKE_PATH = Path("data/intake/eleanor.json")
BRIEF_KEYS = {"patient", "medicare", "equipment", "pcp", "status", "suppliers", "synthetic"}
SYNTHETIC_KEYS = {"label", "dob", "mbi", "pcp_npi"}
NPI_LUHN_PREFIX = "80840"
REFERENCE_DATE = date(2026, 12, 9)
EXPECTED_AGE = 72
MBI_PATTERN = re.compile(
    r"[1-9][AC-HJKMNP-RT-Y][AC-HJKMNP-RT-Y0-9][0-9]"
    r"[AC-HJKMNP-RT-Y][AC-HJKMNP-RT-Y0-9][0-9]"
    r"[AC-HJKMNP-RT-Y]{2}[0-9]{2}"
)


@pytest.fixture
def intake(repo_root: Path) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((repo_root / INTAKE_PATH).read_text(encoding="utf-8"))
    return loaded


def _luhn_valid(digits: str) -> bool:
    total = 0
    for position, character in enumerate(reversed(digits)):
        value = int(character)
        if position % 2 == 1:
            value = value * 2 - 9 if value > 4 else value * 2
        total += value
    return total % 10 == 0


def _age_on(birth_date: date, on_date: date) -> int:
    had_birthday = (on_date.month, on_date.day) >= (birth_date.month, birth_date.day)
    return on_date.year - birth_date.year - (0 if had_birthday else 1)


def test_intake_has_exactly_the_brief_keys(intake: dict[str, Any]) -> None:
    assert set(intake) == BRIEF_KEYS
    assert set(intake["synthetic"]) == SYNTHETIC_KEYS


def test_synthetic_label_marks_data_as_fabricated(intake: dict[str, Any]) -> None:
    assert "SYNTHETIC" in intake["synthetic"]["label"]


def test_npi_passes_luhn_with_80840_prefix(intake: dict[str, Any]) -> None:
    npi = intake["synthetic"]["pcp_npi"]

    assert re.fullmatch(r"\d{10}", npi)
    assert _luhn_valid(NPI_LUHN_PREFIX + npi)


def test_mbi_matches_cms_pattern(intake: dict[str, Any]) -> None:
    assert MBI_PATTERN.fullmatch(intake["synthetic"]["mbi"])


def test_dob_gives_expected_age_on_reference_date(intake: dict[str, Any]) -> None:
    birth_date = date.fromisoformat(intake["synthetic"]["dob"])

    assert _age_on(birth_date, REFERENCE_DATE) == EXPECTED_AGE
    assert intake["patient"]["age"] == EXPECTED_AGE
