from datetime import timedelta

from dme.config import PolicyConfig
from dme.domain import events as ev
from dme.domain.models import (
    ActivityKind,
    Actor,
    ActorKind,
    EscalationReason,
    ResolutionAction,
)
from dme.policy.reconciler import build_reconciler
from dme.policy.sourcing import SourcingWorkstream, commit_next_standby
from dme.policy.wake import Wake, jittered_at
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
)
from tests.unit.policy.test_sourcing_flow import _all_dead_but, _commit_declined, _selected

FRIDAY_EVENING = ct(12, 18, 17, 30)
MONDAY_OPEN = ct(12, 21, 9)
CHRISTMAS = ct(12, 25, 10)
AFTER_CHRISTMAS = ct(12, 28, 9)
OPERATOR = Actor(kind=ActorKind.OPERATOR)
WINDOW = "place_call:window"


def _wakes(floor: Floor, cfg: PolicyConfig, now):  # type: ignore[no-untyped-def]
    return SourcingWorkstream(CANDIDATES).pending_wakes_after(floor.state(), cfg, now)


def _calls(commands: list[ev.Command]) -> list[str]:
    return targets(commands, ActivityKind.PLACE_CALL)


def test_t5_hours_friday_evening_issues_no_call_and_wakes_monday_at_open(
    cfg: PolicyConfig,
) -> None:
    floor = Floor()

    assert _calls(reconcile(floor.state(), cfg, FRIDAY_EVENING)) == []
    assert _wakes(floor, cfg, FRIDAY_EVENING) == [Wake(MONDAY_OPEN, WINDOW)]


def test_t5_hours_the_wake_is_jittered_by_the_shared_wake_rules(cfg: PolicyConfig) -> None:
    floor = Floor()
    reconciler = build_reconciler(CANDIDATES)

    wake = reconciler.next_wake_after(floor.state(), cfg, FRIDAY_EVENING)

    assert wake == jittered_at(Wake(MONDAY_OPEN, WINDOW), floor.state().case_id, cfg)
    assert MONDAY_OPEN <= wake <= MONDAY_OPEN + timedelta(minutes=cfg.scheduler.open_jitter_minutes)


def test_t5_hours_a_holiday_is_skipped(cfg: PolicyConfig) -> None:
    floor = Floor()

    assert _calls(reconcile(floor.state(), cfg, CHRISTMAS)) == []
    assert _wakes(floor, cfg, CHRISTMAS) == [Wake(AFTER_CHRISTMAS, WINDOW)]


def test_t5_hours_the_first_wave_goes_out_when_open_and_needs_no_wake(cfg: PolicyConfig) -> None:
    floor = Floor()

    assert _calls(reconcile(floor.state(), cfg, MONDAY_OPEN)) == [S1, S2, S3]
    assert _wakes(floor, cfg, MONDAY_OPEN) == []


def test_t5_hours_closing_time_is_closed(cfg: PolicyConfig) -> None:
    assert _calls(reconcile(Floor().state(), cfg, ct(12, 18, 17))) == []


def test_t5_hours_a_due_retry_waits_for_opening(cfg: PolicyConfig) -> None:
    floor = Floor()
    floor.retrying(S1, EARLIER + timedelta(hours=1))
    for supplier in (S2, S3, S4, S5, S6):
        floor.disqualified(supplier)

    assert _calls(reconcile(floor.state(), cfg, FRIDAY_EVENING)) == []
    assert _wakes(floor, cfg, FRIDAY_EVENING) == [Wake(MONDAY_OPEN, WINDOW)]
    assert _calls(reconcile(floor.state(), cfg, NOW)) == [S1]


def test_t5_hours_a_clarification_call_waits_for_opening(cfg: PolicyConfig) -> None:
    floor = Floor()
    floor.needs_clarification(S1)
    _all_dead_but(floor)

    assert _calls(reconcile(floor.state(), cfg, FRIDAY_EVENING)) == []
    assert _calls(reconcile(floor.state(), cfg, NOW)) == [S1]


def test_t5_hours_a_commit_call_waits_for_opening(cfg: PolicyConfig) -> None:
    floor = Floor()
    _selected(floor, (S1, 2), (S2, 3))
    _all_dead_but(floor, S2)

    assert _calls(reconcile(floor.state(), cfg, FRIDAY_EVENING)) == []
    assert _wakes(floor, cfg, FRIDAY_EVENING) == [Wake(MONDAY_OPEN, WINDOW)]
    assert _calls(reconcile(floor.state(), cfg, NOW)) == [S1]


def test_t5_hours_a_requalify_call_for_a_stale_standby_waits_for_opening(
    cfg: PolicyConfig,
) -> None:
    floor = Floor()
    _selected(floor, (S1, 2), (S2, 3))
    _commit_declined(floor)
    _all_dead_but(floor, S2)
    stale_closed = ct(12, 18, 17, 30)

    assert commit_next_standby(floor.state(), stale_closed, cfg) == []
    assert _calls(reconcile(floor.state(), cfg, ct(12, 18, 10))) == [S2]


def test_t5_hours_extraction_and_verification_are_not_gated(cfg: PolicyConfig) -> None:
    floor = Floor()
    floor.called(S1)
    floor.qualified(S2)
    _all_dead_but(floor, S1, S2)

    commands = reconcile(floor.state(), cfg, FRIDAY_EVENING)

    kinds = sorted(c.kind for c in commands if isinstance(c, ev.StartActivity))
    assert kinds == [ActivityKind.EXTRACT_CALL, ActivityKind.VERIFY_SUPPLIER]


def test_t5_hours_selection_is_not_gated_and_needs_no_call_wake(cfg: PolicyConfig) -> None:
    floor = Floor()
    floor.verified(S1)
    _all_dead_but(floor)

    (decision,) = reconcile(floor.state(), cfg, FRIDAY_EVENING)

    assert isinstance(decision, ev.RecordDecision)
    assert _wakes(floor, cfg, FRIDAY_EVENING) == []


def _exhausted_floor() -> Floor:
    floor = Floor()
    for supplier in (S1, S2, S3, S4, S5, S6):
        floor.disqualified(supplier)
    return floor


def _escalation(commands: list[ev.Command]) -> ev.EscalationRaised:
    (decision,) = commands
    assert isinstance(decision, ev.RecordDecision)
    (payload,) = decision.payloads
    assert isinstance(payload, ev.EscalationRaised)
    return payload


def test_exhaustion_escalates_again_after_the_first_escalation_is_resolved(
    cfg: PolicyConfig,
) -> None:
    floor = _exhausted_floor()
    first = _escalation(reconcile(floor.state(), cfg))
    floor.add(first, NOW)
    assert reconcile(floor.state(), cfg) == []
    resolved = ev.EscalationResolved(
        escalation_id=first.escalation_id,
        action=ResolutionAction.ADD_SUPPLIER_CONTACT,
        data={},
        note="",
        actor=OPERATOR,
    )
    floor.add(resolved, NOW + timedelta(minutes=1))

    second = _escalation(reconcile(floor.state(), cfg, NOW + timedelta(minutes=2)))

    assert (first.escalation_id, second.escalation_id) == (
        f"{CASE}:{EscalationReason.NO_QUALIFIED_SUPPLIER}:0",
        f"{CASE}:{EscalationReason.NO_QUALIFIED_SUPPLIER}:1",
    )


def test_exhaustion_with_no_candidates_escalates(cfg: PolicyConfig) -> None:
    state = Floor().state()

    commands = SourcingWorkstream(()).reconcile(state, NOW, cfg)

    assert _escalation(commands).reason is EscalationReason.NO_QUALIFIED_SUPPLIER


def test_exhaustion_escalates_even_outside_business_hours(cfg: PolicyConfig) -> None:
    commands = reconcile(_exhausted_floor().state(), cfg, FRIDAY_EVENING)

    assert _escalation(commands).reason is EscalationReason.NO_QUALIFIED_SUPPLIER
