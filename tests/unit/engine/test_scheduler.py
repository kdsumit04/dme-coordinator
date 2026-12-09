import asyncio
from datetime import datetime, timedelta

import pytest

from dme.config import PolicyConfig
from dme.domain import events as ev
from dme.domain.ids import CaseId, SupplierId
from dme.domain.models import ActivityKind, CaseStatus, EscalationReason, Workstream
from dme.domain.state import CaseState, derive_case_status, fold
from dme.engine.activities import ActivityOutput, ActivityRequest
from dme.engine.case_engine import CaseEngine
from dme.engine.clock import SimulatedClock, SystemClock
from dme.engine.scheduler import Scheduler, SimulatedClockRequired
from dme.errors import ProviderError, ProviderErrorKind, ProviderFailure
from dme.policy.reconciler import WorkstreamReconciler
from dme.policy.wake import Wake, jitter_minutes
from dme.store.event_store import EventStore
from dme.store.memory import InMemoryEventStore
from tests.unit.engine.support import (
    CASE,
    RecordingSmsExecutor,
    ct,
    make_engine,
    open_case,
)
from tests.unit.engine.toy_workstream import (
    FixedWorkstream,
    NoAnswerCaller,
    ToyCallWorkstream,
    WantsCompletions,
)

SCHEDULER_TIMEOUT_SECONDS = 10
SLOW_ACTIVITY_SECONDS = 0.1
SUPPLIER = SupplierId("northside")
CALL = ActivityKind.PLACE_CALL


def _call_engine(
    store: EventStore, clock: SimulatedClock, cfg: PolicyConfig
) -> tuple[CaseEngine, NoAnswerCaller]:
    caller = NoAnswerCaller(clock, cfg)
    reconciler = WorkstreamReconciler((ToyCallWorkstream(SUPPLIER),))
    return make_engine(store, clock, cfg, reconciler, {CALL: caller}), caller


def _call_times(store: EventStore, case_id: CaseId = CASE) -> list[datetime]:
    return [
        e.occurred_at for e in store.read(case_id) if isinstance(e.payload, ev.ActivityRequested)
    ]


def _state(store: EventStore, case_id: CaseId = CASE) -> CaseState:
    return fold(store.read(case_id))


async def test_scheduler_retries_a_no_answer_call_across_the_holiday_and_weekend(
    cfg: PolicyConfig, store_at_christmas: tuple[EventStore, SimulatedClock]
) -> None:
    store, clock = store_at_christmas
    open_case(store, at=clock.now())
    engine, caller = _call_engine(store, clock, cfg)

    report = await Scheduler(engine, store, clock).run_until()

    jitter = timedelta(minutes=jitter_minutes(CASE, f"supplier:{SUPPLIER}", cfg))
    assert jitter > timedelta(0)
    assert _call_times(store) == [
        ct(12, 24, 16, 0),
        ct(12, 28, 10, 0) + jitter,
        ct(12, 29, 10, 0) + jitter,
    ]
    assert caller.keys_called == [f"{CASE}:place_call:{SUPPLIER}:{n}" for n in range(3)]
    assert report.clock_advances == 2
    assert report.ended_at == ct(12, 29, 10, 0) + jitter
    assert [e.type for e in store.read(CASE)][-2:] == ["SupplierUnreachable", "CaseClosed"]
    assert derive_case_status(_state(store), clock.now(), None) is CaseStatus.CLOSED


async def test_scheduler_stops_before_a_wake_that_is_after_until(
    cfg: PolicyConfig, store_at_christmas: tuple[EventStore, SimulatedClock]
) -> None:
    store, clock = store_at_christmas
    open_case(store, at=clock.now())
    engine, _ = _call_engine(store, clock, cfg)

    report = await Scheduler(engine, store, clock).run_until(until=ct(12, 27, 12, 0))

    assert _call_times(store) == [ct(12, 24, 16, 0)]
    assert report.clock_advances == 0
    assert clock.now() == ct(12, 24, 16, 0)


async def test_scheduler_ticks_every_case(
    cfg: PolicyConfig, store_at_christmas: tuple[EventStore, SimulatedClock]
) -> None:
    store, clock = store_at_christmas
    cases = [CaseId("case-a"), CaseId("case-b")]
    for case_id in cases:
        open_case(store, case_id, clock.now())
    engine, _ = _call_engine(store, clock, cfg)

    await Scheduler(engine, store, clock).run_until()

    assert [len(_call_times(store, case_id)) for case_id in cases] == [3, 3]


async def test_scheduler_never_moves_the_clock_to_a_wake_that_is_not_in_the_future(
    cfg: PolicyConfig, store_at_christmas: tuple[EventStore, SimulatedClock]
) -> None:
    store, clock = store_at_christmas
    open_case(store, at=clock.now())
    stale = Wake(clock.now() - timedelta(hours=5), "stale")
    reconciler = WorkstreamReconciler((FixedWorkstream(wakes=[stale]),))
    engine = make_engine(store, clock, cfg, reconciler, {})
    started = clock.now()

    report = await Scheduler(engine, store, clock).run_until()

    assert clock.now() == started
    assert report.clock_advances == 0
    state = _state(store)
    assert [e.reason for e in state.escalations.values()] == [EscalationReason.ENGINE_STUCK]


async def test_scheduler_requires_a_simulated_clock(cfg: PolicyConfig) -> None:
    store = InMemoryEventStore(SimulatedClock(ct(12, 14, 9, 0)))
    engine = make_engine(store, SystemClock(), cfg, WorkstreamReconciler(()), {})

    with pytest.raises(SimulatedClockRequired):
        await Scheduler(engine, store, SystemClock()).run_until()


async def test_retryable_failures_back_off_then_escalate_llm_unavailable(
    cfg: PolicyConfig, store_at_christmas: tuple[EventStore, SimulatedClock]
) -> None:
    store, clock = store_at_christmas
    open_case(store, at=clock.now())
    attempts: list[datetime] = []

    async def always_down(request: ActivityRequest) -> ActivityOutput:
        attempts.append(clock.now())
        raise ProviderError(ProviderFailure("llm", "extract", ProviderErrorKind.RATE_LIMITED))

    reconciler = WorkstreamReconciler(
        (WantsCompletions(Workstream.ORDER, ActivityKind.EXTRACT_CALL, "doc-1", 1),)
    )
    engine = make_engine(store, clock, cfg, reconciler, {ActivityKind.EXTRACT_CALL: always_down})
    started = clock.now()

    await Scheduler(engine, store, clock).run_until()

    schedule = [timedelta(minutes=m) for m in cfg.llm.retry_schedule_minutes]
    assert attempts == [
        started,
        started + schedule[0],
        started + schedule[0] + schedule[1],
        started + schedule[0] + schedule[1] + schedule[2],
    ]
    state = _state(store)
    (escalation,) = state.escalations.values()
    assert escalation.reason is EscalationReason.LLM_UNAVAILABLE
    assert escalation.blocked_workstreams == (Workstream.ORDER,)
    assert derive_case_status(state, clock.now(), None) is CaseStatus.ESCALATED


class ExplodingFor:
    def __init__(self, bad_case: CaseId, inner: WorkstreamReconciler) -> None:
        self._bad_case = bad_case
        self._inner = inner

    def reconcile(self, state: CaseState, now: datetime, cfg: PolicyConfig) -> list[ev.Command]:
        if state.case_id == self._bad_case:
            raise RuntimeError("reconciler bug")
        return self._inner.reconcile(state, now, cfg)

    def next_wake_at(self, state: CaseState, cfg: PolicyConfig) -> datetime | None:
        return self._inner.next_wake_at(state, cfg)

    def next_wake_after(
        self, state: CaseState, cfg: PolicyConfig, now: datetime
    ) -> datetime | None:
        return self._inner.next_wake_after(state, cfg, now)


async def test_a_case_whose_tick_raises_gets_engine_stuck_and_other_cases_continue(
    cfg: PolicyConfig, store_at_christmas: tuple[EventStore, SimulatedClock]
) -> None:
    store, clock = store_at_christmas
    bad, good = CaseId("case-bad"), CaseId("case-good")
    for case_id in (bad, good):
        open_case(store, case_id, clock.now())
    inner = WorkstreamReconciler(
        (WantsCompletions(Workstream.PATIENT, ActivityKind.SEND_SMS, "p1", 1),)
    )
    sms = RecordingSmsExecutor()
    engine = make_engine(store, clock, cfg, ExplodingFor(bad, inner), {ActivityKind.SEND_SMS: sms})

    await Scheduler(engine, store, clock).run_until()

    stuck = [e.reason for e in _state(store, bad).escalations.values()]
    assert stuck == [EscalationReason.ENGINE_STUCK]
    assert _state(store, good).patient.messages_sent == 1


async def _run_cases(
    cfg: PolicyConfig,
    store: EventStore,
    clock: SimulatedClock,
    activities_per_case: int,
) -> RecordingSmsExecutor:
    for number in range(3):
        open_case(store, CaseId(f"case-{number}"), clock.now())
    reconciler = WorkstreamReconciler(
        tuple(
            WantsCompletions(Workstream.PATIENT, ActivityKind.SEND_SMS, f"p{n}", 1)
            for n in range(activities_per_case)
        )
    )
    sms = RecordingSmsExecutor(SLOW_ACTIVITY_SECONDS)
    engine = make_engine(store, clock, cfg, reconciler, {ActivityKind.SEND_SMS: sms})
    await Scheduler(engine, store, clock).run_until()
    return sms


async def test_scheduler_ticks_cases_concurrently(
    cfg: PolicyConfig, store_at_christmas: tuple[EventStore, SimulatedClock]
) -> None:
    store, clock = store_at_christmas

    sms = await _run_cases(cfg, store, clock, activities_per_case=1)

    assert len(sms.calls) == 3
    assert sms.peak_running > 1


async def test_concurrent_case_ticks_stay_within_the_per_engine_cap(
    cfg: PolicyConfig, store_at_christmas: tuple[EventStore, SimulatedClock]
) -> None:
    store, clock = store_at_christmas

    sms = await _run_cases(cfg, store, clock, activities_per_case=3)

    assert len(sms.calls) == 9
    assert 1 < sms.peak_running <= cfg.sourcing.max_concurrent_calls


async def test_scheduler_terminates_when_a_wake_is_exactly_now(
    cfg: PolicyConfig, store_at_christmas: tuple[EventStore, SimulatedClock]
) -> None:
    store, clock = store_at_christmas
    open_case(store, at=clock.now())
    reconciler = WorkstreamReconciler((FixedWorkstream(wakes=[Wake(clock.now(), "due")]),))
    engine = make_engine(store, clock, cfg, reconciler, {})

    async with asyncio.timeout(SCHEDULER_TIMEOUT_SECONDS):
        report = await Scheduler(engine, store, clock).run_until()

    assert report.clock_advances == 0
