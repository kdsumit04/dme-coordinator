from datetime import datetime, timedelta, timezone

import pytest
from pydantic import TypeAdapter, ValidationError

from dme.domain import events as ev
from dme.domain.ids import ActivityKey, CaseId, SupplierId
from dme.domain.models import ActivityKind, Actor, ActorKind, Workstream
from tests.unit.domain.event_samples import KEY, LATER, NOON, sample_payloads

CASE = CaseId("case-1")
ENGINE = Actor(kind=ActorKind.ENGINE)


def _stored(payload: ev.EventPayload, seq: int = 1) -> ev.Event:
    return ev.Event(
        payload=payload,
        occurred_at=NOON,
        actor=ENGINE,
        event_id=f"{CASE}:{seq}",
        case_id=CASE,
        seq=seq,
        type=payload.type,
        recorded_at=LATER,
    )


def test_every_union_member_has_exactly_one_sample() -> None:
    member_names = sorted(member.__name__ for member in ev.payload_types())
    sample_names = sorted(type(payload).__name__ for payload in sample_payloads())

    assert sample_names == member_names
    assert len(member_names) == 46


@pytest.mark.parametrize("payload", sample_payloads(), ids=lambda p: p.type)
def test_event_round_trips_through_json(payload: ev.EventPayload) -> None:
    event = _stored(payload)

    assert ev.Event.model_validate_json(event.model_dump_json()) == event


def test_discriminator_selects_the_concrete_payload_class() -> None:
    adapter = TypeAdapter(ev.EventPayload)
    restored = adapter.validate_json(ev.ActivityCompleted(activity_key=KEY).model_dump_json())

    assert type(restored) is ev.ActivityCompleted


def test_envelope_type_must_match_payload_type() -> None:
    with pytest.raises(ValidationError, match="envelope type"):
        ev.Event(
            payload=ev.CaseSuspended(),
            occurred_at=NOON,
            actor=ENGINE,
            event_id=f"{CASE}:1",
            case_id=CASE,
            seq=1,
            type="CaseClosed",
            recorded_at=NOON,
        )


def test_event_id_is_deterministic_case_and_seq() -> None:
    assert _stored(ev.CaseSuspended(), seq=7).event_id == "case-1:7"
    with pytest.raises(ValidationError, match="event_id"):
        ev.Event(
            payload=ev.CaseSuspended(),
            occurred_at=NOON,
            actor=ENGINE,
            event_id="random-uuid",
            case_id=CASE,
            seq=1,
            type="CaseSuspended",
            recorded_at=NOON,
        )


def test_naive_timestamps_are_rejected() -> None:
    with pytest.raises(ValidationError):
        ev.NewEvent(payload=ev.CaseSuspended(), occurred_at=datetime(2026, 12, 14), actor=ENGINE)


def test_timestamps_are_normalised_to_utc() -> None:
    chicago = timezone(timedelta(hours=-6))
    new_event = ev.NewEvent(
        payload=ev.CaseSuspended(),
        occurred_at=datetime(2026, 12, 14, 12, tzinfo=chicago),
        actor=ENGINE,
    )

    assert new_event.occurred_at.utcoffset() == timedelta(0)
    assert new_event.occurred_at == NOON


def test_unknown_payload_fields_are_forbidden() -> None:
    with pytest.raises(ValidationError):
        ev.ActivityCompleted.model_validate({"activity_key": "k", "surprise": 1})


COMMANDS = [
    ev.StartActivity(
        workstream=Workstream.SOURCING,
        key=ActivityKey("case-1:place_call:s1:0"),
        kind=ActivityKind.PLACE_CALL,
        target_id="s1",
        input={"purpose": "QUALIFY"},
    ),
    ev.RecordDecision(
        workstream=Workstream.SOURCING,
        payloads=(ev.SupplierVerified(supplier_id=SupplierId("s1")),),
    ),
]


@pytest.mark.parametrize("command", COMMANDS, ids=lambda c: c.command)
def test_command_round_trips_and_discriminates(
    command: ev.StartActivity | ev.RecordDecision,
) -> None:
    adapter = TypeAdapter(ev.Command)
    restored = adapter.validate_json(command.model_dump_json())

    assert restored == command
    assert type(restored) is type(command)
