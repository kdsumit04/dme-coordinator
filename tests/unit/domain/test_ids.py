import hashlib

import pytest

from dme.domain.ids import (
    CROCKFORD_BASE32,
    CaseId,
    InvalidCaseId,
    activity_key,
    case_ref,
    parse_case_id,
)
from dme.domain.models import ActivityKind, ActivitySubject


def test_case_ref_has_prefix_and_six_crockford_characters() -> None:
    reference = case_ref(CaseId("case-eleanor-001"))

    assert reference.startswith("MM-")
    assert len(reference) == 9
    assert set(reference[3:]) <= set(CROCKFORD_BASE32)


def test_case_ref_is_the_top_30_bits_of_sha256() -> None:
    digest = hashlib.sha256(b"case-eleanor-001").digest()
    top_30_bits = int.from_bytes(digest[:4], "big") >> 2
    expected = "".join(CROCKFORD_BASE32[(top_30_bits >> s) & 31] for s in range(25, -1, -5))

    assert case_ref(CaseId("case-eleanor-001")) == "MM-" + expected


def test_case_ref_is_deterministic_and_distinguishes_cases() -> None:
    assert case_ref(CaseId("a")) == case_ref(CaseId("a"))
    assert case_ref(CaseId("a")) != case_ref(CaseId("b"))


def test_activity_key_format() -> None:
    subject = ActivitySubject(kind=ActivityKind.PLACE_CALL, target_id="belmont")

    assert activity_key(CaseId("c1"), subject, 2) == "c1:place_call:belmont:2"


@pytest.mark.parametrize(
    "raw", ["", "../etc/passwd", "a/b", "a:b", "x" * 65, "sp ace", ".hidden", "UPPER"]
)
def test_unsafe_case_ids_are_rejected(raw: str) -> None:
    with pytest.raises(InvalidCaseId):
        parse_case_id(raw)


def test_safe_case_id_is_accepted() -> None:
    assert parse_case_id("case_01-a") == "case_01-a"
