from datetime import timedelta

from dme.config import PolicyConfig
from dme.domain import events as ev
from dme.domain.models import ActivityKind, CallOutcome, CallPurpose, Workstream
from dme.policy.sourcing import SourcingWorkstream
from dme.policy.wake import Wake
from tests.unit.engine.support import CASE, ct
from tests.unit.policy.sourcing_support import (
    CANDIDATES,
    EARLIER,
    NOW,
    S1,
    S2,
    S3,
    S4,
    S5,
    S6,
    Floor,
    reconcile,
    targets,
    tune_sourcing,
)

NEXT_DAY = ct(12, 15, 9)


def _qualify_call(supplier: str, attempt_no: int = 1, n: int = 0) -> ev.StartActivity:
    phone = next(c.phone for c in CANDIDATES if c.supplier_id == supplier)
    return ev.StartActivity(
        workstream=Workstream.SOURCING,
        key=f"{CASE}:place_call:{supplier}:{n}",  # type: ignore[arg-type]
        kind=ActivityKind.PLACE_CALL,
        target_id=supplier,
        input={"purpose": "QUALIFY", "attempt_no": attempt_no, "fields": [], "phone": phone},
    )


def _first_wave_done() -> Floor:
    floor = Floor()
    floor.retrying(S1, NEXT_DAY)
    floor.disqualified(S2)
    floor.verified(S3)
    return floor


def test_t5_2_wave_two_starts_while_a_wave_one_contact_is_retry_scheduled(
    cfg: PolicyConfig,
) -> None:
    commands = reconcile(_first_wave_done().state(), cfg)

    assert commands == [_qualify_call(S4), _qualify_call(S5), _qualify_call(S6)]


def test_t5_2_no_wave_while_a_contact_is_calling(cfg: PolicyConfig) -> None:
    floor = Floor()
    floor.retrying(S1, NEXT_DAY)
    floor.in_call(S2)
    floor.verified(S3)

    assert reconcile(floor.state(), cfg) == []


def test_t5_2_no_wave_while_a_call_awaits_extraction(cfg: PolicyConfig) -> None:
    floor = Floor()
    floor.retrying(S1, NEXT_DAY)
    floor.called(S2)

    commands = reconcile(floor.state(), cfg)

    assert [
        (c.kind, c.target_id, c.input) for c in commands if isinstance(c, ev.StartActivity)
    ] == [(ActivityKind.EXTRACT_CALL, S2, {"call_id": "call-s2-0"})]


def test_t5_2_concurrency_never_exceeds_the_configured_maximum(cfg: PolicyConfig) -> None:
    tuned = tune_sourcing(cfg, max_concurrent_calls=2, wave_size=3)

    commands = reconcile(Floor().state(), tuned)

    assert targets(commands, ActivityKind.PLACE_CALL) == [S1, S2]


def test_t5_2_wave_size_caps_the_wave_when_slots_are_plentiful(cfg: PolicyConfig) -> None:
    tuned = tune_sourcing(cfg, max_concurrent_calls=6, wave_size=2)

    commands = reconcile(Floor().state(), tuned)

    assert targets(commands, ActivityKind.PLACE_CALL) == [S1, S2]


def test_t5_2_no_wave_once_qualified_plus_verified_reaches_the_target(cfg: PolicyConfig) -> None:
    floor = Floor()
    floor.retrying(S1, NEXT_DAY)
    floor.qualified(S2)
    floor.verified(S3)

    commands = reconcile(floor.state(), cfg)

    assert [(c.kind, c.target_id) for c in commands if isinstance(c, ev.StartActivity)] == [
        (ActivityKind.VERIFY_SUPPLIER, S2)
    ]


def test_a_due_retry_runs_with_the_next_business_attempt_and_blocks_a_new_wave(
    cfg: PolicyConfig,
) -> None:
    floor = Floor()
    floor.retrying(S1, EARLIER + timedelta(hours=1))

    assert reconcile(floor.state(), cfg) == [_qualify_call(S1, attempt_no=2, n=1)]


def test_a_retry_that_is_not_due_yet_waits(cfg: PolicyConfig) -> None:
    floor = Floor()
    floor.retrying(S1, NOW + timedelta(minutes=1))
    for supplier in (S2, S3, S4, S5, S6):
        floor.disqualified(supplier)

    assert reconcile(floor.state(), cfg) == []


def test_an_abandoned_call_retries_with_the_same_attempt_number_and_a_new_key(
    cfg: PolicyConfig,
) -> None:
    floor = Floor()
    floor.abandon(floor.dial(S1, EARLIER), EARLIER + timedelta(minutes=1))

    assert reconcile(floor.state(), cfg) == [_qualify_call(S1, attempt_no=1, n=1)]


def test_a_retry_repeats_the_clarification_fields_of_the_call_it_retries(
    cfg: PolicyConfig,
) -> None:
    floor = Floor()
    floor.needs_clarification(S1)
    floor.abandon(
        floor.request(
            ActivityKind.PLACE_CALL,
            S1,
            EARLIER + timedelta(hours=1),
            purpose="CLARIFY",
            attempt_no=2,
            fields=["delivers_to_patient_zip"],
            phone="555-0101",
        ),
        EARLIER + timedelta(hours=1, minutes=1),
    )

    commands = reconcile(floor.state(), cfg)

    assert [c.input for c in commands if isinstance(c, ev.StartActivity)] == [
        {
            "purpose": "CLARIFY",
            "attempt_no": 2,
            "fields": ["delivers_to_patient_zip"],
            "phone": "555-0101",
        }
    ]


def test_pending_wakes_list_every_scheduled_retry_time(cfg: PolicyConfig) -> None:
    floor = Floor()
    floor.retrying(S1, ct(12, 14, 11))
    floor.retrying(S2, NEXT_DAY)
    floor.verified(S3)
    state = floor.state()

    wakes = SourcingWorkstream(CANDIDATES).pending_wakes(state, cfg)

    assert wakes == [
        Wake(ct(12, 14, 11), "place_call:s1"),
        Wake(NEXT_DAY, "place_call:s2"),
    ]


def test_pending_wakes_include_a_commit_retry(cfg: PolicyConfig) -> None:
    floor = Floor()
    floor.verified(S1)
    floor.add(ev.SupplierSelected(supplier_id=S1, rank_explanation="x", standby_ids=()), NOW)
    key = floor.dial(S1, NOW, CallPurpose.COMMIT)
    retry_at = ct(12, 14, 13)
    floor.hang_up(
        key,
        S1,
        NOW + timedelta(minutes=2),
        CallPurpose.COMMIT,
        outcome=CallOutcome.NO_ANSWER,
        retry_at=retry_at,
    )

    wakes = SourcingWorkstream(CANDIDATES).pending_wakes(floor.state(), cfg)

    assert wakes == [Wake(retry_at, "place_call:s1")]


def test_extraction_input_names_the_call_that_just_finished(cfg: PolicyConfig) -> None:
    floor = Floor()
    floor.retrying(S1, EARLIER + timedelta(hours=1), at=EARLIER)
    floor.called(S1, EARLIER + timedelta(hours=2), attempt_no=2)

    commands = reconcile(floor.state(), cfg, NOW + timedelta(hours=3))

    starts = [c for c in commands if isinstance(c, ev.StartActivity)]
    assert [(c.key, c.input) for c in starts] == [
        (f"{CASE}:extract_call:s1:0", {"call_id": "call-s1-1"})
    ]


def test_clarification_asks_only_the_unknown_field(cfg: PolicyConfig) -> None:
    floor = Floor()
    floor.needs_clarification(S1)

    commands = reconcile(floor.state(), cfg)

    assert [c.input["fields"] for c in commands if isinstance(c, ev.StartActivity)] == [
        ["delivers_to_patient_zip"]
    ]
