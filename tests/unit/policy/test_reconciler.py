from datetime import datetime, timedelta

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from dme.config import PolicyConfig
from dme.domain import events as ev
from dme.domain.ids import ActivityKey, EscalationId
from dme.domain.models import (
    ActivityKind,
    Actor,
    ActorKind,
    EscalationReason,
    ResolutionAction,
    Workstream,
)
from dme.domain.state import CaseState
from dme.policy.escalation import EscalationContext, build_escalation
from dme.policy.reconciler import WorkstreamReconciler
from dme.policy.wake import Wake, jittered_at
from tests.unit.engine.support import CASE, OPENED_AT, StateBuilder, ct, key_for
from tests.unit.engine.toy_workstream import FixedWorkstream, WantsEveryTarget

SUBJECT = ActivityKind.EXTRACT_CALL
TARGET = "call-1"
FIRST_FAILURE_AT = ct(12, 14, 10, 0)
FAILURE_SPACING = timedelta(hours=2)
OPERATOR = Actor(kind=ActorKind.OPERATOR)


def _start(workstream: Workstream, target: str, n: int = 0) -> ev.StartActivity:
    return ev.StartActivity(
        workstream=workstream,
        key=key_for(SUBJECT, target, n),
        kind=SUBJECT,
        target_id=target,
        input={},
    )


def _failed_state(failures: int, retryable: bool = True) -> tuple[CaseState, datetime]:
    builder = StateBuilder()
    failed_at = FIRST_FAILURE_AT
    for index in range(failures):
        failed_at = FIRST_FAILURE_AT + index * FAILURE_SPACING
        key = builder.request(SUBJECT, TARGET, failed_at - timedelta(minutes=1))
        builder.fail(key, failed_at, retryable)
    return builder.state(), failed_at


def _wanting(workstream: Workstream = Workstream.SOURCING) -> WorkstreamReconciler:
    return WorkstreamReconciler((WantsEveryTarget(workstream, SUBJECT, [TARGET]),))


def _raised(cfg: PolicyConfig, state: CaseState, reason: EscalationReason) -> ev.EscalationRaised:
    return build_escalation(reason, EscalationContext(state, OPENED_AT, cfg))


def _state_with_escalation(
    cfg: PolicyConfig, reason: EscalationReason, resolved_by: ResolutionAction | None = None
) -> CaseState:
    builder = StateBuilder()
    raised = _raised(cfg, builder.state(), reason)
    builder.add(raised, OPENED_AT)
    if resolved_by is not None:
        resolution = ev.EscalationResolved(
            escalation_id=raised.escalation_id,
            action=resolved_by,
            data={},
            note="",
            actor=OPERATOR,
        )
        builder.add(resolution, OPENED_AT + timedelta(minutes=1))
    return builder.state()


def test_a_reconciler_without_workstreams_is_empty(cfg: PolicyConfig) -> None:
    state = StateBuilder().state()
    reconciler = WorkstreamReconciler(())

    assert reconciler.reconcile(state, OPENED_AT, cfg) == []
    assert reconciler.next_wake_at(state, cfg) is None


def test_commands_are_ordered_by_workstream_then_target(cfg: PolicyConfig) -> None:
    decision = ev.RecordDecision(workstream=Workstream.ORDER, payloads=(ev.CaseSuspended(),))
    workstreams = (
        FixedWorkstream([_start(Workstream.PATIENT, "a"), _start(Workstream.ORDER, "b")]),
        FixedWorkstream(
            [_start(Workstream.SOURCING, "z"), _start(Workstream.ORDER, "a"), decision]
        ),
    )
    state = StateBuilder().state()

    commands = WorkstreamReconciler(workstreams).reconcile(state, OPENED_AT, cfg)
    reversed_commands = WorkstreamReconciler(workstreams[::-1]).reconcile(state, OPENED_AT, cfg)

    assert [(c.workstream, getattr(c, "target_id", "")) for c in commands] == [
        (Workstream.SOURCING, "z"),
        (Workstream.ORDER, ""),
        (Workstream.ORDER, "a"),
        (Workstream.ORDER, "b"),
        (Workstream.PATIENT, "a"),
    ]
    assert reversed_commands == commands


def test_commands_of_a_workstream_blocked_by_an_open_escalation_are_dropped(
    cfg: PolicyConfig,
) -> None:
    state = _state_with_escalation(cfg, EscalationReason.NO_QUALIFIED_SUPPLIER)
    decision = ev.RecordDecision(workstream=Workstream.FULFILLMENT, payloads=(ev.CaseSuspended(),))
    reconciler = WorkstreamReconciler(
        (
            FixedWorkstream(
                [
                    _start(Workstream.SOURCING, "s"),
                    _start(Workstream.ORDER, "o"),
                    _start(Workstream.FULFILLMENT, "f"),
                    decision,
                ]
            ),
        )
    )

    commands = reconciler.reconcile(state, OPENED_AT, cfg)

    assert [(c.workstream, getattr(c, "target_id", "")) for c in commands] == [
        (Workstream.ORDER, "o")
    ]


def test_a_resolved_escalation_no_longer_blocks(cfg: PolicyConfig) -> None:
    state = _state_with_escalation(
        cfg, EscalationReason.NO_QUALIFIED_SUPPLIER, ResolutionAction.CLOSE_CASE
    )
    reconciler = WorkstreamReconciler((FixedWorkstream([_start(Workstream.SOURCING, "s")]),))

    assert len(reconciler.reconcile(state, OPENED_AT, cfg)) == 1


def test_a_retryable_failure_delays_the_same_subject_until_its_backoff_elapses(
    cfg: PolicyConfig,
) -> None:
    state, failed_at = _failed_state(1)
    schedule = cfg.llm.retry_schedule_minutes[0]
    retry_at = failed_at + timedelta(minutes=schedule)

    early = _wanting().reconcile(state, retry_at - timedelta(seconds=1), cfg)
    on_time = _wanting().reconcile(state, retry_at, cfg)

    assert early == []
    assert [c.key for c in on_time if isinstance(c, ev.StartActivity)] == [
        ActivityKey(f"{CASE}:extract_call:call-1:1")
    ]


@pytest.mark.parametrize("failures", [1, 2, 3])
def test_backoff_uses_the_schedule_entry_for_the_failure_count(
    cfg: PolicyConfig, failures: int
) -> None:
    state, failed_at = _failed_state(failures)
    wait = timedelta(minutes=cfg.llm.retry_schedule_minutes[failures - 1])

    assert _wanting().reconcile(state, failed_at + wait - timedelta(seconds=1), cfg) == []
    assert len(_wanting().reconcile(state, failed_at + wait, cfg)) == 1


def test_a_non_retryable_failure_is_not_re_emitted_and_raises_llm_unavailable_once(
    cfg: PolicyConfig,
) -> None:
    state, failed_at = _failed_state(1, retryable=False)

    commands = _wanting(Workstream.ORDER).reconcile(state, failed_at, cfg)

    (decision,) = commands
    assert isinstance(decision, ev.RecordDecision)
    (raised,) = decision.payloads
    assert isinstance(raised, ev.EscalationRaised)
    assert raised.reason is EscalationReason.LLM_UNAVAILABLE
    assert raised.blocked_workstreams == (Workstream.ORDER,)
    assert _wanting().next_wake_at(state, cfg) is None


def test_a_non_retryable_failure_stays_quiet_while_the_escalation_is_open(
    cfg: PolicyConfig,
) -> None:
    builder = StateBuilder()
    failed_at = FIRST_FAILURE_AT
    builder.fail(builder.request(SUBJECT, TARGET, failed_at), failed_at, retryable=False)
    builder.add(_llm_unavailable(cfg, builder.state(), failed_at, Workstream.SOURCING), failed_at)

    assert _wanting().reconcile(builder.state(), failed_at, cfg) == []


def _llm_unavailable(
    cfg: PolicyConfig, state: CaseState, at: datetime, workstream: Workstream
) -> ev.EscalationRaised:
    context = EscalationContext(state, at, cfg, workstream_override=workstream)
    return build_escalation(EscalationReason.LLM_UNAVAILABLE, context)


def _retry_now(escalation: ev.EscalationRaised) -> ev.EscalationResolved:
    return ev.EscalationResolved(
        escalation_id=escalation.escalation_id,
        action=ResolutionAction.RETRY_NOW,
        data={},
        note="",
        actor=OPERATOR,
    )


def test_retry_now_for_one_workstream_does_not_reset_another_workstreams_failures(
    cfg: PolicyConfig,
) -> None:
    builder = StateBuilder()
    failed_at = FIRST_FAILURE_AT
    builder.fail(builder.request(SUBJECT, TARGET, failed_at), failed_at, retryable=False)
    raised = _llm_unavailable(cfg, builder.state(), failed_at, Workstream.ORDER)
    builder.add(raised, failed_at + timedelta(minutes=1))
    builder.add(_retry_now(raised), failed_at + timedelta(minutes=2))
    now = failed_at + timedelta(minutes=3)

    other_workstream = _wanting(Workstream.SOURCING).reconcile(builder.state(), now, cfg)
    same_workstream = _wanting(Workstream.ORDER).reconcile(builder.state(), now, cfg)

    assert [type(c) for c in other_workstream] == [ev.RecordDecision]
    assert [type(c) for c in same_workstream] == [ev.StartActivity]


def test_t2_5_escalation_target_does_not_depend_on_module_order(cfg: PolicyConfig) -> None:
    builder = StateBuilder()
    for target in ("a", "b"):
        builder.fail(builder.request(SUBJECT, target, FIRST_FAILURE_AT), FIRST_FAILURE_AT, False)
    state = builder.state()
    sourcing = WantsEveryTarget(Workstream.SOURCING, SUBJECT, ["a"])
    patient = WantsEveryTarget(Workstream.PATIENT, SUBJECT, ["b"])

    forward = WorkstreamReconciler((sourcing, patient)).reconcile(state, FIRST_FAILURE_AT, cfg)
    backward = WorkstreamReconciler((patient, sourcing)).reconcile(state, FIRST_FAILURE_AT, cfg)

    assert forward == backward
    assert [c.workstream for c in forward] == [Workstream.SOURCING]


def test_a_past_workstream_wake_does_not_hide_a_later_backoff_wake(cfg: PolicyConfig) -> None:
    state, failed_at = _failed_state(1)
    backoff_at = failed_at + timedelta(minutes=cfg.llm.retry_schedule_minutes[0])
    stale = Wake(failed_at - timedelta(minutes=70), "stale")
    reconciler = WorkstreamReconciler((FixedWorkstream(wakes=[stale]),))

    assert reconciler.next_wake_at(state, cfg) == stale.at
    assert reconciler.next_wake_after(state, cfg, failed_at) == backoff_at


def test_a_completed_attempt_clears_the_failure_streak(cfg: PolicyConfig) -> None:
    builder = StateBuilder()
    failed = builder.request(SUBJECT, TARGET, FIRST_FAILURE_AT)
    builder.fail(failed, FIRST_FAILURE_AT)
    retried = builder.request(SUBJECT, TARGET, FIRST_FAILURE_AT + timedelta(minutes=2))
    builder.complete(retried, FIRST_FAILURE_AT + timedelta(minutes=3))

    commands = _wanting().reconcile(builder.state(), FIRST_FAILURE_AT + timedelta(minutes=3), cfg)

    assert len(commands) == 1


def test_exhausting_the_schedule_raises_llm_unavailable_for_the_failed_workstream_once(
    cfg: PolicyConfig,
) -> None:
    attempts = len(cfg.llm.retry_schedule_minutes) + 1
    state, failed_at = _failed_state(attempts)

    commands = _wanting(Workstream.ORDER).reconcile(state, failed_at, cfg)

    assert len(commands) == 1
    decision = commands[0]
    assert isinstance(decision, ev.RecordDecision)
    assert decision.workstream is Workstream.ORDER
    (raised,) = decision.payloads
    assert isinstance(raised, ev.EscalationRaised)
    assert raised.reason is EscalationReason.LLM_UNAVAILABLE
    assert raised.blocked_workstreams == (Workstream.ORDER,)
    assert raised.escalation_id == EscalationId(f"{CASE}:LLM_UNAVAILABLE:0")


def test_llm_unavailable_is_not_raised_again_while_open(cfg: PolicyConfig) -> None:
    builder = StateBuilder()
    for index in range(len(cfg.llm.retry_schedule_minutes) + 1):
        failed_at = FIRST_FAILURE_AT + index * FAILURE_SPACING
        builder.fail(builder.request(SUBJECT, TARGET, failed_at), failed_at)
    state = builder.state()
    raised = build_escalation(
        EscalationReason.LLM_UNAVAILABLE,
        EscalationContext(state, failed_at, cfg, workstream_override=Workstream.SOURCING),
    )
    builder.add(raised, failed_at)

    assert _wanting().reconcile(builder.state(), failed_at, cfg) == []


def test_after_retry_now_the_old_failures_no_longer_count(cfg: PolicyConfig) -> None:
    builder = StateBuilder()
    for index in range(len(cfg.llm.retry_schedule_minutes) + 1):
        failed_at = FIRST_FAILURE_AT + index * FAILURE_SPACING
        builder.fail(builder.request(SUBJECT, TARGET, failed_at), failed_at)
    raised = build_escalation(
        EscalationReason.LLM_UNAVAILABLE,
        EscalationContext(builder.state(), failed_at, cfg, workstream_override=Workstream.SOURCING),
    )
    builder.add(raised, failed_at)
    builder.add(
        ev.EscalationResolved(
            escalation_id=raised.escalation_id,
            action=ResolutionAction.RETRY_NOW,
            data={},
            note="",
            actor=OPERATOR,
        ),
        failed_at + timedelta(minutes=1),
    )
    state = builder.state()
    resumed_at = failed_at + timedelta(minutes=2)

    commands = _wanting().reconcile(state, resumed_at, cfg)

    assert [type(c) for c in commands] == [ev.StartActivity]
    assert _wanting().next_wake_at(state, cfg) is None


def test_t2_4_next_wake_is_the_earliest_of_workstream_wakes_and_backoff(
    cfg: PolicyConfig,
) -> None:
    state, failed_at = _failed_state(1)
    backoff_at = failed_at + timedelta(minutes=cfg.llm.retry_schedule_minutes[0])
    workstream_wake = Wake(failed_at + timedelta(hours=1), "order:follow-up")
    reconciler = WorkstreamReconciler((FixedWorkstream(wakes=[workstream_wake]),))

    assert reconciler.next_wake_at(state, cfg) == backoff_at
    assert WorkstreamReconciler((FixedWorkstream(),)).next_wake_at(state, cfg) == backoff_at


def test_t2_4_next_wake_without_backoff_is_the_workstream_wake(cfg: PolicyConfig) -> None:
    state = StateBuilder().state()
    wakes = [Wake(ct(12, 16, 13, 0), "b"), Wake(ct(12, 15, 13, 0), "a")]

    assert WorkstreamReconciler((FixedWorkstream(wakes=wakes),)).next_wake_at(state, cfg) == ct(
        12, 15, 13, 0
    )


def test_t2_4_next_wake_at_a_window_open_is_jittered_deterministically(cfg: PolicyConfig) -> None:
    state = StateBuilder().state()
    at_open = Wake(ct(12, 15, 9, 0), "supplier:alpha")
    reconciler = WorkstreamReconciler((FixedWorkstream(wakes=[at_open]),))

    first = reconciler.next_wake_at(state, cfg)

    assert first == jittered_at(at_open, CASE, cfg)
    assert first == reconciler.next_wake_at(state, cfg)
    assert ct(12, 15, 9, 0) <= first <= ct(12, 15, 9, cfg.scheduler.open_jitter_minutes)


OUTCOMES = st.sampled_from(["completed", "failed", "fatal", "abandoned", "in_flight"])


@st.composite
def _histories(draw: st.DrawFn) -> dict[str, list[str]]:
    targets = draw(st.lists(st.sampled_from(["a", "b", "c"]), unique=True, max_size=3))
    return {
        target: draw(st.lists(OUTCOMES.filter(lambda o: o != "in_flight"), max_size=5))
        + draw(st.lists(st.just("in_flight"), max_size=1))
        for target in targets
    }


def _state_from(history: dict[str, list[str]]) -> CaseState:
    builder = StateBuilder()
    moment = FIRST_FAILURE_AT
    for target, outcomes in history.items():
        for outcome in outcomes:
            moment += timedelta(minutes=7)
            key = builder.request(SUBJECT, target, moment)
            if outcome == "in_flight":
                continue
            moment += timedelta(minutes=1)
            if outcome == "completed":
                builder.complete(key, moment)
            elif outcome == "abandoned":
                builder.abandon(key, moment)
            else:
                builder.fail(key, moment, retryable=outcome == "failed")
    return builder.state()


@settings(derandomize=True)
@given(history=_histories(), offset_minutes=st.integers(min_value=0, max_value=600))
def test_t2_5_reconcile_is_pure_and_deterministic(
    cfg: PolicyConfig, history: dict[str, list[str]], offset_minutes: int
) -> None:
    state = _state_from(history)
    untouched = _state_from(history)
    now = FIRST_FAILURE_AT + timedelta(minutes=offset_minutes)
    workstreams = (
        WantsEveryTarget(Workstream.SOURCING, SUBJECT, ["a", "b"]),
        WantsEveryTarget(Workstream.ORDER, SUBJECT, ["c", "a"]),
    )

    first = WorkstreamReconciler(workstreams).reconcile(state, now, cfg)
    second = WorkstreamReconciler(workstreams).reconcile(state, now, cfg)
    swapped = WorkstreamReconciler(workstreams[::-1]).reconcile(state, now, cfg)
    wake = WorkstreamReconciler(workstreams).next_wake_at(state, cfg)

    assert first == second == swapped
    assert state == untouched
    assert wake == WorkstreamReconciler(workstreams).next_wake_at(state, cfg)
