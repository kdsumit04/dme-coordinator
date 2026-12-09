import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest
import structlog
from pydantic import BaseModel

from dme.domain.models import Intake
from dme.obs.logging import REDACTED, RedactionPolicy, configure_logging

REPO_ROOT = Path(__file__).resolve().parents[3]
UNSEEN_MBI = "1EG4TE5MK73"
UNSEEN_DOB_US = "07/04/1949"
UNSEEN_DOB_ISO = "1949-07-04"
UNSEEN_PHONE = "773-555-0147"


@pytest.fixture
def policy() -> RedactionPolicy:
    intake = Intake.model_validate_json(
        (REPO_ROOT / "data" / "intake" / "eleanor.json").read_text(encoding="utf-8")
    )
    return RedactionPolicy.from_intake(intake)


CONFIGURED_IDENTIFIERS = [
    "Eleanor Martinez",
    "eleanor martinez",
    "Martinez",
    "1954-03-17",
    "03/17/1954",
    "7RX2DM4PK58",
    "(312) 555-0198",
    "4821 N Damen Ave",
]


@pytest.mark.parametrize("leaked", CONFIGURED_IDENTIFIERS)
def test_t3_8_configured_identifiers_are_masked(policy: RedactionPolicy, leaked: str) -> None:
    result = policy.redact({"event": f"patient said {leaked} twice"})

    assert result == {"event": f"patient said {REDACTED} twice"}


def test_t3_8_unconfigured_mbi_shaped_string_is_masked(policy: RedactionPolicy) -> None:
    assert policy.redact({"event": f"id {UNSEEN_MBI}."}) == {"event": f"id {REDACTED}."}


@pytest.mark.parametrize("shaped", [UNSEEN_DOB_ISO, UNSEEN_DOB_US, UNSEEN_PHONE, "(847) 555-0101"])
def test_t3_8_unconfigured_dob_and_phone_shapes_are_masked(
    policy: RedactionPolicy, shaped: str
) -> None:
    assert policy.redact({"event": f"on {shaped} ok"}) == {"event": f"on {REDACTED} ok"}


def test_t3_8_nested_values_are_masked(policy: RedactionPolicy) -> None:
    event: dict[str, Any] = {
        "event": "call_started",
        "case_id": "case-1",
        "payload": {
            "transcript": [f"hello, DOB {UNSEEN_DOB_US}", {"mbi": UNSEEN_MBI}],
            "who": ("Eleanor Martinez", 7),
            "when": date(1954, 3, 17),
        },
    }

    redacted = policy.redact(event)

    assert redacted == {
        "event": "call_started",
        "case_id": "case-1",
        "payload": {
            "transcript": [f"hello, DOB {REDACTED}", {"mbi": REDACTED}],
            "who": [REDACTED, 7],
            "when": REDACTED,
        },
    }


def test_redaction_leaves_ordinary_text_alone_and_does_not_mutate_input(
    policy: RedactionPolicy,
) -> None:
    event = {"event": "supplier contacted", "count": 3, "nested": {"case_ref": "MM-4F7K2Q"}}

    assert policy.redact(event) == event
    assert event["nested"] == {"case_ref": "MM-4F7K2Q"}


def test_configured_logger_emits_redacted_json_lines(
    policy: RedactionPolicy, capsys: pytest.CaptureFixture[str]
) -> None:
    configure_logging(policy)

    structlog.get_logger().info("note", detail=f"MBI {UNSEEN_MBI} for Eleanor", case_id="case-1")

    line = json.loads(capsys.readouterr().out)
    assert line["detail"] == f"MBI {REDACTED} for {REDACTED}"
    assert line["case_id"] == "case-1"
    assert line["event"] == "note"
    assert line["level"] == "info"
    structlog.reset_defaults()


@pytest.mark.parametrize(
    "mbi",
    ["1eg4te5mk73", "1EG4-TE5-MK73", "1EG4 TE5 MK73", "1eg4-te5-mk73"],
)
def test_mbi_matching_is_case_insensitive_and_tolerates_separators(
    policy: RedactionPolicy, mbi: str
) -> None:
    assert policy.redact({"event": f"mbi={mbi}."}) == {"event": f"mbi={REDACTED}."}


@pytest.mark.parametrize(
    "dob",
    [
        "3/17/54",
        "03/17/54",
        "1949/07/04",
        "07-04-1949",
        "04.07.1949",
        "July 4, 1949",
        "jul 4 1949",
        "July 4th, 1949",
        "Sept. 9, 1950",
    ],
)
def test_additional_dob_shapes_are_masked(policy: RedactionPolicy, dob: str) -> None:
    assert policy.redact({"event": f"born {dob} ok"}) == {"event": f"born {REDACTED} ok"}


@pytest.mark.parametrize(
    "street",
    [
        "4821 N Damen Ave",
        "4821 North Damen Avenue",
        "4821 n. damen ave",
        "4821 Damen",
        "4821 North Damen",
    ],
)
def test_street_is_masked_with_directional_and_suffix_variants(
    policy: RedactionPolicy, street: str
) -> None:
    assert policy.redact({"event": f"lives at {street}, Chicago"}) == {
        "event": f"lives at {REDACTED}, Chicago"
    }


def test_street_matching_does_not_mask_other_numbers_or_streets(policy: RedactionPolicy) -> None:
    event = {"event": "4822 N Damen Ave and 4821 N Clark St and 12 Damen"}

    assert policy.redact(event) == event


def test_api_keys_are_masked(policy: RedactionPolicy) -> None:
    assert policy.redact({"event": "key sk-ant-api03-AbC_dEf-123 used"}) == {
        "event": f"key {REDACTED} used"
    }


def test_redaction_literals_cover_values_the_pattern_classes_would_miss(
    policy: RedactionPolicy,
) -> None:
    intake = Intake.model_validate_json(
        (REPO_ROOT / "data" / "intake" / "eleanor.json").read_text(encoding="utf-8")
    )
    odd = intake.model_copy(
        update={
            "synthetic": intake.synthetic.model_copy(update={"mbi": "SYNTH-ID-007"}),
            "pcp": intake.pcp.model_copy(update={"phone": "555 0198"}),
        }
    )
    odd_policy = RedactionPolicy.from_intake(odd)

    redacted = odd_policy.redact({"event": "SYNTH-ID-007 via 555 0198"})

    assert redacted == {"event": f"{REDACTED} via {REDACTED}"}


def test_non_primitive_values_are_converted_then_redacted(policy: RedactionPolicy) -> None:
    class Holder(BaseModel):
        name: str

    redacted = policy.redact(
        {
            "event": "x",
            "error": ValueError("bad MBI 1EG4TE5MK73"),
            "model": Holder(name="Eleanor Martinez"),
            "raw": b"call 773-555-0147",
            "path": Path("/tmp/Eleanor Martinez/notes"),
            "phone_int": 3125550198,
            "plain_int": 42,
            "ratio": 0.5,
            "flag": True,
            "nothing": None,
        }
    )

    assert redacted == {
        "event": "x",
        "error": f"bad MBI {REDACTED}",
        "model": f"name='{REDACTED}'",
        "raw": f"b'call {REDACTED}'",
        "path": f"/tmp/{REDACTED}/notes",
        "phone_int": REDACTED,
        "plain_int": 42,
        "ratio": 0.5,
        "flag": True,
        "nothing": None,
    }


def test_dict_keys_are_redacted_too(policy: RedactionPolicy) -> None:
    redacted = policy.redact({"event": "x", "Eleanor Martinez": {"1EG4TE5MK73": 1, 3125550198: 2}})

    assert redacted == {"event": "x", REDACTED: {REDACTED: 2}}


def test_event_string_and_traceback_are_redacted_and_kept(
    policy: RedactionPolicy, capsys: pytest.CaptureFixture[str]
) -> None:
    configure_logging(policy)

    try:
        raise ValueError("lookup failed for 1EG4TE5MK73")
    except ValueError as error:
        structlog.get_logger().error("failed for Eleanor Martinez", exc_info=error)
    structlog.reset_defaults()

    line = json.loads(capsys.readouterr().out)
    assert line["event"] == f"failed for {REDACTED}"
    assert "Traceback (most recent call last)" in line["exception"]
    assert f"ValueError: lookup failed for {REDACTED}" in line["exception"]
    assert "1EG4TE5MK73" not in line["exception"]
    assert "exc_info" not in line


@pytest.mark.parametrize(
    "shaped",
    [
        "17 March 1954",
        "17-Mar-1954",
        "17 Mar. 1954",
        "3rd June 1949",
        "19490704",
        "20011231",
        "1949.07.04",
        "555-0147",
    ],
)
def test_day_first_compact_dotted_and_local_phone_shapes_are_masked(
    policy: RedactionPolicy, shaped: str
) -> None:
    assert policy.redact({"event": f"on {shaped} ok"}) == {"event": f"on {REDACTED} ok"}


@pytest.mark.parametrize(
    "benign",
    ["December 2026", "Order 4821", "ref 19491304", "ref 19490732", "id 119490704", "ZIP 60647"],
)
def test_month_year_zip_short_numbers_and_invalid_compact_dates_stay_unmasked(
    policy: RedactionPolicy, benign: str
) -> None:
    assert policy.redact({"event": benign}) == {"event": benign}


@pytest.mark.parametrize("form", ["1954-03-17", "3/17/1954", "03/17/1954", "March 17, 1954"])
def test_intake_dob_is_masked_in_every_literal_form(policy: RedactionPolicy, form: str) -> None:
    assert policy.redact({"event": f"born {form}."}) == {"event": f"born {REDACTED}."}


def test_date_value_in_an_event_dict_is_masked(policy: RedactionPolicy) -> None:
    assert policy.redact({"dob": date(1949, 7, 4)}) == {"dob": REDACTED}
