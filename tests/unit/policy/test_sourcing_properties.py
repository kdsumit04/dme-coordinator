from datetime import timedelta

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from dme.config import PolicyConfig
from dme.domain import events as ev
from dme.domain.models import (
    ActivityKind,
    ActivityStatus,
    EscalationReason,
    SupplierContactStatus,
    Workstream,
)
from dme.domain.state import CaseState
from dme.policy.reconciler import build_reconciler
from tests.unit.engine.support import OPENED_AT, StateBuilder, ct
from tests.unit.policy.sourcing_support import (
    CANDIDATES,
    EARLIER,
    IDS,
    NOW,
    Floor,
    reconcile,
    targets,
)

NEXT_DAY = ct(12, 15, 9)
SHAPES = ("untried", "disqualified", "verified", "qualified", "retry_future", "retry_due",
          "unreachable", "clarify", "calling", "extract_pending")  # fmt: skip
CASE_SETTINGS = settings(
    max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)


def _build(shapes: tuple[str, ...]) -> Floor:
    floor = Floor()
    for supplier, shape in zip(IDS, shapes, strict=True):
        {
            "untried": lambda s: None,
            "disqualified": floor.disqualified,
            "verified": floor.verified,
            "qualified": floor.qualified,
            "retry_future": lambda s: floor.retrying(s, NEXT_DAY),
            "retry_due": lambda s: floor.retrying(s, EARLIER + timedelta(hours=1)),
            "unreachable": floor.unreachable,
            "clarify": floor.needs_clarification,
            "calling": floor.in_call,
            "extract_pending": floor.called,
        }[shape](supplier)
    return floor


def _in_flight_calls(state: CaseState) -> int:
    return sum(
        1
        for r in state.activities.values()
        if r.kind is ActivityKind.PLACE_CALL and r.status is ActivityStatus.REQUESTED
    )


def _apply(floor: Floor, commands: list[ev.Command]) -> CaseState:
    for command in commands:
        if isinstance(command, ev.RecordDecision):
            for payload in command.payloads:
                floor.add(payload, NOW)
        else:
            floor.request(command.kind, command.target_id, NOW, **command.input)
    return floor.state()


@given(st.tuples(*[st.sampled_from(SHAPES)] * len(IDS)))
@CASE_SETTINGS
def test_reconcile_is_pure_deterministic_and_keys_match_the_state_machine(
    cfg: PolicyConfig, shapes: tuple[str, ...]
) -> None:
    state = _build(shapes).state()
    before = _build(shapes).state()

    commands = reconcile(state, cfg)

    assert commands == reconcile(state, cfg)
    assert commands == reconcile(_build(shapes).state(), cfg)
    assert state == before
    assert {c.workstream for c in commands} <= {Workstream.SOURCING}


@given(st.tuples(*[st.sampled_from(SHAPES)] * len(IDS)))
@CASE_SETTINGS
def test_concurrent_calls_never_exceed_the_maximum(
    cfg: PolicyConfig, shapes: tuple[str, ...]
) -> None:
    state = _build(shapes).state()

    new_calls = len(targets(reconcile(state, cfg), ActivityKind.PLACE_CALL))

    assert _in_flight_calls(state) + new_calls <= max(
        cfg.sourcing.max_concurrent_calls, _in_flight_calls(state)
    )


@given(st.tuples(*[st.sampled_from(SHAPES)] * len(IDS)))
@CASE_SETTINGS
def test_every_command_is_legal_against_the_fold_and_keeps_its_key(
    cfg: PolicyConfig, shapes: tuple[str, ...]
) -> None:
    floor = _build(shapes)
    commands = reconcile(floor.state(), cfg)
    expected_keys = [c.key for c in commands if isinstance(c, ev.StartActivity)]

    folded = _apply(floor, commands)

    requested = [k for k, r in folded.activities.items() if r.requested_at == NOW]
    assert requested == expected_keys
    assert all(
        folded.suppliers[s].status is not SupplierContactStatus.UNTRIED
        for s in targets(commands, ActivityKind.PLACE_CALL)
    )


@given(st.tuples(*[st.sampled_from(SHAPES)] * len(IDS)))
@CASE_SETTINGS
def test_a_second_reconcile_after_applying_the_commands_proposes_nothing_new_to_dial(
    cfg: PolicyConfig, shapes: tuple[str, ...]
) -> None:
    floor = _build(shapes)
    first = reconcile(floor.state(), cfg)
    dialled = set(targets(first, ActivityKind.PLACE_CALL))

    again = reconcile(_apply(floor, first), cfg)

    assert not dialled & set(targets(again, ActivityKind.PLACE_CALL))


def test_a_reconciler_built_without_candidates_is_exhausted_and_escalates(
    cfg: PolicyConfig,
) -> None:
    state = StateBuilder().state()

    commands = build_reconciler(()).reconcile(state, OPENED_AT, cfg)

    (decision,) = [c for c in commands if c.workstream is Workstream.SOURCING]

    assert isinstance(decision, ev.RecordDecision)
    (escalation,) = decision.payloads
    assert isinstance(escalation, ev.EscalationRaised)
    assert escalation.reason is EscalationReason.NO_QUALIFIED_SUPPLIER


def test_build_reconciler_starts_the_first_wave_ordered_by_target(cfg: PolicyConfig) -> None:
    commands = build_reconciler(CANDIDATES).reconcile(Floor().state(), NOW, cfg)

    assert [
        (c.workstream, c.target_id)
        for c in commands
        if isinstance(c, ev.StartActivity) and c.workstream is Workstream.SOURCING
    ] == [
        (Workstream.SOURCING, "s1"),
        (Workstream.SOURCING, "s2"),
        (Workstream.SOURCING, "s3"),
    ]


def test_build_reconciler_wakes_at_the_retry_time(cfg: PolicyConfig) -> None:
    floor = Floor()
    floor.retrying(IDS[0], NEXT_DAY)

    wake = build_reconciler(CANDIDATES).next_wake_at(floor.state(), cfg)

    assert wake is not None
    assert NEXT_DAY <= wake <= NEXT_DAY + timedelta(minutes=cfg.scheduler.open_jitter_minutes)
