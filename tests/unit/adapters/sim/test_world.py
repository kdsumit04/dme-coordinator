from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from dme.adapters.sim.world import (
    PATIENT_COUNTERPARTY_ID,
    PCP_COUNTERPARTY_ID,
    AttemptScript,
    ReleaseSchedule,
    ScenarioSpec,
    SimOutcome,
    SimWorld,
    load_scenario,
)
from dme.domain.models import CallPurpose, CaseStatus, SupplierField
from tests.unit.adapters.sim.support import (
    HAPPY_PATH,
    NORTHSIDE,
    raw_scenario,
    world_with_card_fields,
)


def test_happy_path_loads_with_its_expected_outcome(repo_root: Path) -> None:
    spec = load_scenario(repo_root / HAPPY_PATH)
    assert spec.name == "happy_path"
    assert spec.start.isoformat() == "2026-12-14T09:00:00-06:00"
    assert len(spec.suppliers) == 12
    assert spec.expected.end_status is CaseStatus.COMPLETED
    assert spec.expected.escalation_reasons == ()
    assert spec.sim_timing.ring_seconds == 20


def test_happy_path_suppliers_match_the_directory_ids(repo_root: Path) -> None:
    spec = load_scenario(repo_root / HAPPY_PATH)
    assert list(spec.suppliers)[:3] == [
        NORTHSIDE,
        "prairie-state-medical-supply",
        "belmont-medical-equipment",
    ]
    assert all(
        set(card.hard_fields.values()) == {"YES"} and len(card.hard_fields) == 4
        for card in spec.suppliers.values()
    )


def test_t4_6_unknown_top_level_key_is_rejected_by_name(repo_root: Path) -> None:
    raw = raw_scenario(repo_root)
    raw["surprise_key"] = 1
    with pytest.raises(ValidationError, match="surprise_key"):
        ScenarioSpec.model_validate(raw)


@pytest.mark.parametrize(
    ("path", "key"),
    [
        (("suppliers", NORTHSIDE), "mystery_flag"),
        (("suppliers", NORTHSIDE, "attempts", 0), "mystery_outcome"),
        (("pcp", "documents", 0), "mystery_delay"),
        (("pcp", "card"), "mystery_card_key"),
        (("expected",), "mystery_status"),
        (("sim_timing",), "mystery_seconds"),
    ],
)
def test_t4_6_unknown_nested_key_is_rejected_by_name(
    repo_root: Path, path: tuple[str | int, ...], key: str
) -> None:
    raw = raw_scenario(repo_root)
    node: Any = raw
    for step in path:
        node = node[step]
    node[key] = "x"
    with pytest.raises(ValidationError) as raised:
        ScenarioSpec.model_validate(raw)
    assert key in str(raised.value)
    assert "Extra inputs are not permitted" in str(raised.value)


def test_naive_start_is_rejected(repo_root: Path) -> None:
    raw = raw_scenario(repo_root)
    raw["start"] = "2026-12-14T09:00:00"
    with pytest.raises(ValidationError, match="start"):
        ScenarioSpec.model_validate(raw)


def test_a_hard_field_in_soft_fields_is_rejected(repo_root: Path) -> None:
    raw = raw_scenario(repo_root)
    raw["suppliers"][NORTHSIDE]["soft_fields"]["k0001_in_stock"] = "YES"
    with pytest.raises(ValidationError, match="misplaced fields"):
        ScenarioSpec.model_validate(raw)


def test_undetected_voicemail_requires_a_greeting() -> None:
    with pytest.raises(ValidationError, match="requires voicemail_greeting"):
        AttemptScript(outcome=SimOutcome.VOICEMAIL_UNDETECTED)


def test_attempts_beyond_the_list_repeat_the_last_entry(repo_root: Path) -> None:
    card = load_scenario(repo_root / HAPPY_PATH).suppliers[NORTHSIDE]
    assert card.script_for(CallPurpose.QUALIFY, 1) is card.attempts[0]
    assert card.script_for(CallPurpose.QUALIFY, 9) is card.attempts[0]


def test_party_card_resolves_suppliers_pcp_and_patient(repo_root: Path) -> None:
    world = SimWorld(load_scenario(repo_root / HAPPY_PATH))
    assert world.party_card(NORTHSIDE) is world.spec.suppliers[NORTHSIDE]
    assert world.party_card(PCP_COUNTERPARTY_ID) is world.spec.pcp.card
    assert world.party_card(PATIENT_COUNTERPARTY_ID) is world.spec.patient.card
    assert world.party_card("nobody") is None


def test_release_schedule_pending_is_pure_and_marks_release_once() -> None:
    sent_at = datetime(2026, 12, 14, 15, 0, tzinfo=UTC)
    schedule: ReleaseSchedule[str] = ReleaseSchedule([(2, timedelta(minutes=10))])
    schedule.on_send(1, sent_at, "first")
    assert schedule.next_due() is None
    schedule.on_send(2, sent_at, "second")
    assert schedule.next_due() == sent_at + timedelta(minutes=10)
    assert schedule.pending(sent_at + timedelta(minutes=9)) == ()
    due = sent_at + timedelta(minutes=10)
    assert [(r.index, r.source) for r in schedule.pending(due)] == [(0, "second")]
    assert [(r.index, r.source) for r in schedule.pending(due)] == [(0, "second")]
    schedule.mark_released(0)
    assert schedule.pending(sent_at + timedelta(days=1)) == ()
    assert schedule.next_due() is None


def test_purpose_attempts_replace_the_default_list_and_repeat_their_last_entry(
    repo_root: Path,
) -> None:
    world = world_with_card_fields(
        repo_root,
        purpose_attempts={"COMMIT": [{"outcome": "BUSY"}, {"outcome": "NO_ANSWER"}]},
    )
    card = world.spec.suppliers[NORTHSIDE]
    assert card.script_for(CallPurpose.COMMIT, 1).outcome is SimOutcome.BUSY
    assert card.script_for(CallPurpose.COMMIT, 7).outcome is SimOutcome.NO_ANSWER
    assert card.script_for(CallPurpose.QUALIFY, 1).outcome is SimOutcome.CONNECTED


def test_attempt_override_hard_fields_must_be_hard_fields() -> None:
    with pytest.raises(ValidationError, match="hard fields only"):
        AttemptScript(outcome=SimOutcome.CONNECTED, hard_fields={SupplierField.CONTACT_NAME: "YES"})


def test_overrides_replace_notes_and_hard_fields_for_that_attempt_only(repo_root: Path) -> None:
    world = world_with_card_fields(repo_root)
    card = world.spec.suppliers[NORTHSIDE]
    script = AttemptScript(
        outcome=SimOutcome.CONNECTED,
        persona_notes="Grumpy.",
        hard_fields={SupplierField.K0001_IN_STOCK: "NO"},
    )
    effective = card.with_overrides(script)
    assert effective.persona_notes == "Grumpy."
    assert effective.hard_fields == {SupplierField.K0001_IN_STOCK: "NO"}
    assert card.hard_fields[SupplierField.K0001_IN_STOCK] == "YES"
    assert card.with_overrides(AttemptScript(outcome=SimOutcome.CONNECTED)) is card
