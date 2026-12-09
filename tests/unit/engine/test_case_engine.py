import asyncio
from datetime import timedelta

import pytest
import structlog

from dme.config import PolicyConfig
from dme.domain import events as ev
from dme.domain.models import (
    ActivityKind,
    ActivityStatus,
    ActorKind,
    CaseStatus,
    EscalationReason,
    LlmProvenance,
    OrderStatus,
    Workstream,
)
from dme.domain.state import CaseState, fold
from dme.domain.transitions import IllegalTransition
from dme.engine.activities import ActivityOutput, ActivityRequest
from dme.engine.case_engine import INCONSISTENT_RESULT, ActivityNotInFlight
from dme.engine.clock import SimulatedClock
from dme.errors import ProviderError, ProviderErrorKind, ProviderFailure
from dme.policy.reconciler import WorkstreamReconciler
from dme.policy.wake import Wake
from dme.store.event_store import EventStore
from tests.unit.engine.support import (
    CASE,
    FixedReconciler,
    RecordingSmsExecutor,
    key_for,
    make_engine,
    open_case,
    sms_sent,
    start_command,
)
from tests.unit.engine.toy_workstream import FixedWorkstream, WantsCompletions

SMS = ActivityKind.SEND_SMS
THREE_TARGETS = ["p1", "p2", "p3"]


def _state_of(store: EventStore) -> CaseState:
    return fold(store.read(CASE))


def _types(store: EventStore) -> list[str]:
    return [event.type for event in store.read(CASE)]


def _sms_commands(targets: list[str]) -> list[ev.Command]:
    return [start_command(SMS, target) for target in targets]


async def test_tick_journals_runs_and_completes_every_requested_activity(
    store: EventStore, clock: SimulatedClock, cfg: PolicyConfig
) -> None:
    open_case(store)
    sms = RecordingSmsExecutor()
    engine = make_engine(
        store, clock, cfg, FixedReconciler(_sms_commands(["p1", "p2"])), {SMS: sms}
    )

    result = await engine.tick(CASE)

    state = _state_of(store)
    assert sorted(sms.calls) == [key_for(SMS, "p1", 0), key_for(SMS, "p2", 0)]
    assert [r.status for r in state.activities.values()] == [ActivityStatus.COMPLETED] * 2
    assert state.patient.messages_sent == 2
    assert _types(store).count("ActivityRequested") == 2
    assert result.appended == len(store.read(CASE)) - 1


async def test_completion_batch_carries_the_activity_key_as_causation(
    store: EventStore, clock: SimulatedClock, cfg: PolicyConfig
) -> None:
    open_case(store)
    engine = make_engine(
        store, clock, cfg, FixedReconciler(_sms_commands(["p1"])), {SMS: RecordingSmsExecutor()}
    )

    await engine.tick(CASE)

    key = key_for(SMS, "p1", 0)
    _, requested, sent, completed, *_ = store.read(CASE)
    assert [e.type for e in (requested, sent, completed)] == [
        "ActivityRequested",
        "PatientMessageSent",
        "ActivityCompleted",
    ]
    assert requested.causation_id is None
    assert (sent.causation_id, completed.causation_id) == (key, key)
    assert (sent.activity_key, completed.activity_key) == (key, key)
    assert {e.actor.kind for e in (requested, sent, completed)} == {ActorKind.ENGINE}
    assert {e.occurred_at for e in (requested, sent, completed)} == {clock.now()}


async def test_t2_10_the_same_reconcile_output_delivered_twice_runs_each_activity_once(
    store: EventStore, clock: SimulatedClock, cfg: PolicyConfig
) -> None:
    open_case(store)
    sms = RecordingSmsExecutor()
    engine = make_engine(
        store, clock, cfg, FixedReconciler(_sms_commands(THREE_TARGETS)), {SMS: sms}
    )

    await engine.tick(CASE)
    await engine.tick(CASE)

    assert sorted(sms.calls) == [key_for(SMS, t, 0) for t in THREE_TARGETS]
    assert _types(store).count("ActivityRequested") == 3
    assert _state_of(store).patient.messages_sent == 3


async def test_t2_10_concurrent_ticks_on_one_engine_run_each_activity_once(
    store: EventStore, clock: SimulatedClock, cfg: PolicyConfig
) -> None:
    open_case(store)
    sms = RecordingSmsExecutor()
    engine = make_engine(
        store, clock, cfg, FixedReconciler(_sms_commands(THREE_TARGETS)), {SMS: sms}
    )

    await asyncio.gather(engine.tick(CASE), engine.tick(CASE), engine.tick(CASE))

    assert sorted(sms.calls) == [key_for(SMS, t, 0) for t in THREE_TARGETS]
    assert _types(store).count("ActivityCompleted") == 3


async def test_duplicate_commands_in_one_batch_request_the_activity_once(
    store: EventStore, clock: SimulatedClock, cfg: PolicyConfig
) -> None:
    open_case(store)
    sms = RecordingSmsExecutor()
    duplicated = _sms_commands(["p1", "p1"])
    engine = make_engine(store, clock, cfg, FixedReconciler(duplicated), {SMS: sms})

    await engine.tick(CASE)

    assert sms.calls == [key_for(SMS, "p1", 0)]


async def test_a_new_attempt_after_completion_gets_the_next_key(
    store: EventStore, clock: SimulatedClock, cfg: PolicyConfig
) -> None:
    open_case(store)
    sms = RecordingSmsExecutor()
    reconciler = WorkstreamReconciler((WantsCompletions(Workstream.PATIENT, SMS, "p1", 2),))
    engine = make_engine(store, clock, cfg, reconciler, {SMS: sms})

    await engine.tick(CASE)

    assert sms.calls == [key_for(SMS, "p1", 0), key_for(SMS, "p1", 1)]


async def test_t2_11_a_case_with_no_work_wake_or_escalation_raises_engine_stuck(
    store: EventStore, clock: SimulatedClock, cfg: PolicyConfig
) -> None:
    open_case(store)
    engine = make_engine(store, clock, cfg, WorkstreamReconciler(()), {})

    with structlog.testing.capture_logs() as logs:
        first = await engine.tick(CASE)
        second = await engine.tick(CASE)

    (stuck,) = [e.payload for e in store.read(CASE) if isinstance(e.payload, ev.EscalationRaised)]
    assert stuck.reason is EscalationReason.ENGINE_STUCK
    assert stuck.blocked_workstreams == tuple(Workstream)
    stuck_logs = [entry for entry in logs if entry["event"] == "engine_stuck"]
    assert [(entry["case_id"], len(entry["state_digest"])) for entry in stuck_logs] == [(CASE, 64)]
    assert (first.appended, second.appended) == (1, 0)
    assert first.status is CaseStatus.ESCALATED


async def test_a_quiet_case_with_a_future_wake_is_waiting_not_stuck(
    store: EventStore, clock: SimulatedClock, cfg: PolicyConfig
) -> None:
    open_case(store)
    wake = Wake(clock.now() + timedelta(hours=3), "later")
    engine = make_engine(
        store, clock, cfg, WorkstreamReconciler((FixedWorkstream(wakes=[wake]),)), {}
    )

    result = await engine.tick(CASE)

    assert result.appended == 0
    assert result.status is CaseStatus.WAITING
    assert result.next_wake_at == wake.at
    assert _types(store) == ["CaseOpened"]


async def test_a_retryable_provider_failure_is_journaled_and_backed_off(
    store: EventStore, clock: SimulatedClock, cfg: PolicyConfig
) -> None:
    open_case(store)
    outcomes: list[ProviderErrorKind | None] = [ProviderErrorKind.TIMEOUT, None]

    async def flaky(request: ActivityRequest) -> ActivityOutput:
        failure = outcomes.pop(0)
        if failure is not None:
            raise ProviderError(ProviderFailure("telephony", "send", failure))
        return ActivityOutput((sms_sent(),))

    reconciler = WorkstreamReconciler((WantsCompletions(Workstream.PATIENT, SMS, "p1", 1),))
    engine = make_engine(store, clock, cfg, reconciler, {SMS: flaky})
    backoff = timedelta(minutes=cfg.llm.retry_schedule_minutes[0])

    failed_at = clock.now()
    first = await engine.tick(CASE)
    still_waiting = await engine.tick(CASE)
    clock.advance(backoff)
    resumed = await engine.tick(CASE)

    failed = [e.payload for e in store.read(CASE) if isinstance(e.payload, ev.ActivityFailed)]
    assert [(f.activity_key, f.error_kind, f.retryable) for f in failed] == [
        (key_for(SMS, "p1", 0), "TIMEOUT", True)
    ]
    assert first.next_wake_at == failed_at + backoff
    assert still_waiting.appended == 0
    assert resumed.appended > 0
    assert _state_of(store).patient.messages_sent == 1


async def test_an_unexpected_exception_is_journaled_and_siblings_still_finish(
    store: EventStore, clock: SimulatedClock, cfg: PolicyConfig
) -> None:
    open_case(store)
    sms = RecordingSmsExecutor()

    async def sometimes_broken(request: ActivityRequest) -> ActivityOutput:
        if request.target_id == "p2":
            raise ValueError("patient Eleanor Martinez 1954-03-17")
        return await sms(request)

    engine = make_engine(
        store,
        clock,
        cfg,
        FixedReconciler(_sms_commands(THREE_TARGETS)),
        {SMS: sometimes_broken},
    )

    with structlog.testing.capture_logs() as logs:
        await engine.tick(CASE)

    records = _state_of(store).activities
    assert {key: record.status for key, record in records.items()} == {
        key_for(SMS, "p1", 0): ActivityStatus.COMPLETED,
        key_for(SMS, "p2", 0): ActivityStatus.FAILED,
        key_for(SMS, "p3", 0): ActivityStatus.COMPLETED,
    }
    failed = [e.payload for e in store.read(CASE) if isinstance(e.payload, ev.ActivityFailed)]
    assert [(f.error_kind, f.retryable) for f in failed] == [("UNEXPECTED_ERROR", False)]
    (entry,) = [log for log in logs if log["event"] == "activity_unexpected_error"]
    assert entry["case_id"] == CASE
    assert entry["activity_key"] == key_for(SMS, "p2", 0)
    assert entry["error_type"] == "ValueError"
    assert "Eleanor" not in repr(logs)


async def test_an_unregistered_activity_kind_is_journaled_not_left_in_flight(
    store: EventStore, clock: SimulatedClock, cfg: PolicyConfig
) -> None:
    open_case(store)
    engine = make_engine(store, clock, cfg, FixedReconciler(_sms_commands(["p1"])), {})

    await engine.tick(CASE)

    record = _state_of(store).activities[key_for(SMS, "p1", 0)]
    assert record.status is ActivityStatus.FAILED
    assert record.retryable is False


async def test_an_inconsistent_activity_result_is_never_appended(
    store: EventStore, clock: SimulatedClock, cfg: PolicyConfig
) -> None:
    open_case(store)

    async def impossible(request: ActivityRequest) -> ActivityOutput:
        return ActivityOutput((ev.OrderFollowUpMade(attempt=1, office_response="x"),))

    engine = make_engine(
        store, clock, cfg, FixedReconciler(_sms_commands(["p1"])), {SMS: impossible}
    )

    with structlog.testing.capture_logs() as logs:
        await engine.tick(CASE)

    state = _state_of(store)
    failed = [e.payload for e in store.read(CASE) if isinstance(e.payload, ev.ActivityFailed)]
    assert [(f.error_kind, f.retryable) for f in failed] == [(INCONSISTENT_RESULT, False)]
    assert "OrderFollowUpMade" not in _types(store)
    assert state.order.status is OrderStatus.NOT_STARTED
    assert state.activities[key_for(SMS, "p1", 0)].status is ActivityStatus.FAILED
    assert [e["event"] for e in logs if e["event"] == "activity_result_inconsistent"] == [
        "activity_result_inconsistent"
    ]


async def test_an_illegal_reconcile_decision_is_rejected_before_the_append(
    store: EventStore, clock: SimulatedClock, cfg: PolicyConfig
) -> None:
    open_case(store)
    illegal = ev.RecordDecision(
        workstream=Workstream.ORDER,
        payloads=(ev.OrderFollowUpMade(attempt=1, office_response="x"),),
    )
    engine = make_engine(store, clock, cfg, FixedReconciler([illegal]), {})

    with pytest.raises(IllegalTransition):
        await engine.tick(CASE)

    assert _types(store) == ["CaseOpened"]


async def test_an_activity_that_is_not_in_flight_is_never_executed(
    store: EventStore, clock: SimulatedClock, cfg: PolicyConfig
) -> None:
    open_case(store)
    sms = RecordingSmsExecutor()
    engine = make_engine(store, clock, cfg, FixedReconciler(_sms_commands(["p1"])), {SMS: sms})
    await engine.tick(CASE)
    key = key_for(SMS, "p1", 0)
    finished = ActivityRequest(CASE, key, SMS, "p1", {}, "x")
    never_journaled = ActivityRequest(CASE, key_for(SMS, "p9", 0), SMS, "p9", {}, "x")
    before = len(store.read(CASE))

    for request in (finished, never_journaled):
        with pytest.raises(ActivityNotInFlight):
            await engine._run_activities([request])

    assert sms.calls == [key]
    assert len(store.read(CASE)) == before


async def test_activity_concurrency_is_bounded_by_the_configured_cap(
    store: EventStore, clock: SimulatedClock, cfg: PolicyConfig
) -> None:
    open_case(store)
    sms = RecordingSmsExecutor(delay_seconds=0.1)
    targets = [f"p{n}" for n in range(cfg.sourcing.max_concurrent_calls * 3)]
    engine = make_engine(store, clock, cfg, FixedReconciler(_sms_commands(targets)), {SMS: sms})

    await engine.tick(CASE)

    assert sms.peak_running == cfg.sourcing.max_concurrent_calls
    assert len(sms.calls) == len(targets)


async def test_llm_provenance_rides_on_the_first_completion_event_and_is_costed(
    store: EventStore, clock: SimulatedClock, cfg: PolicyConfig
) -> None:
    open_case(store)
    provenance = LlmProvenance(
        role="CALLER", model="m", prompt_version="v", input_tokens=1, output_tokens=2, cost_usd=0.25
    )

    async def costly(request: ActivityRequest) -> ActivityOutput:
        return ActivityOutput((sms_sent(),), provenance)

    engine = make_engine(store, clock, cfg, FixedReconciler(_sms_commands(["p1"])), {SMS: costly})

    await engine.tick(CASE)

    sent = next(e for e in store.read(CASE) if e.type == "PatientMessageSent")
    completed = next(e for e in store.read(CASE) if e.type == "ActivityCompleted")
    assert (sent.llm, completed.llm) == (provenance, None)
    assert _state_of(store).production_llm_cost_usd == 0.25


async def test_commands_that_all_dedupe_away_do_not_count_as_progress(
    store: EventStore, clock: SimulatedClock, cfg: PolicyConfig
) -> None:
    open_case(store)
    engine = make_engine(
        store, clock, cfg, FixedReconciler(_sms_commands(["p1"])), {SMS: RecordingSmsExecutor()}
    )

    await engine.tick(CASE)

    reasons = [e.reason for e in _state_of(store).escalations.values()]
    assert reasons == [EscalationReason.ENGINE_STUCK]
