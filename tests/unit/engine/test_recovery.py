from datetime import timedelta

from dme.config import PolicyConfig
from dme.domain import events as ev
from dme.domain.ids import ActivityKey, SupplierId
from dme.domain.models import (
    ActivityKind,
    ActivityStatus,
    CallPurpose,
    SupplierContactStatus,
)
from dme.domain.state import CaseState, fold
from dme.engine.activities import ActivityOutput, ActivityRequest
from dme.engine.case_engine import CaseEngine, EngineDeps
from dme.engine.clock import SimulatedClock
from dme.engine.recovery import recover
from dme.errors import ProviderError, ProviderErrorKind, ProviderFailure
from dme.policy.reconciler import WorkstreamReconciler
from dme.store.event_store import EventStore
from tests.unit.engine.support import (
    CASE,
    FaxExecutor,
    FaxPort,
    StateBuilder,
    key_for,
    make_deps,
    open_case,
    request_event,
)
from tests.unit.engine.toy_workstream import NoAnswerCaller, ToyCallWorkstream

SUPPLIER = SupplierId("northside")
FAX = ActivityKind.SEND_FAX
CALL = ActivityKind.PLACE_CALL
RECOVERY_RUNS = 3


def _state(store: EventStore) -> CaseState:
    return fold(store.read(CASE))


def _append(store: EventStore, *events: ev.NewEvent) -> None:
    store.append(CASE, list(events), expected_version=len(store.read(CASE)))


def _types(store: EventStore) -> list[str]:
    return [event.type for event in store.read(CASE)]


def _fax_deps(
    store: EventStore, clock: SimulatedClock, cfg: PolicyConfig, port: FaxPort
) -> EngineDeps:
    return make_deps(store, clock, cfg, WorkstreamReconciler(()), {FAX: FaxExecutor(port)})


async def test_t2_8_crash_before_the_send_is_redriven_with_the_same_key_exactly_once(
    store: EventStore, clock: SimulatedClock, cfg: PolicyConfig
) -> None:
    open_case(store)
    key = key_for(FAX, "pcp", 0)
    _append(store, request_event(key, FAX, "pcp", clock.now()))
    port = FaxPort()
    deps = _fax_deps(store, clock, cfg, port)

    for _ in range(RECOVERY_RUNS):
        await recover(deps, CASE)

    assert port.delivered_keys == {key}
    assert port.attempts == 1
    assert _state(store).activities[key].status is ActivityStatus.COMPLETED
    assert _types(store).count("ActivityCompleted") == 1
    assert _state(store).order.fax_sends == 1


async def test_t2_8_crash_after_the_send_but_before_the_journal_does_not_duplicate_the_fax(
    store: EventStore, clock: SimulatedClock, cfg: PolicyConfig
) -> None:
    open_case(store)
    key = key_for(FAX, "pcp", 0)
    _append(store, request_event(key, FAX, "pcp", clock.now()))
    port = FaxPort()
    port.send(key)
    deps = _fax_deps(store, clock, cfg, port)

    for _ in range(RECOVERY_RUNS):
        await recover(deps, CASE)

    assert port.delivered_keys == {key}
    assert port.attempts == 2
    assert _types(store).count("ActivityCompleted") == 1


async def test_recovery_redrives_llm_kinds_with_the_same_key_and_journals_failures(
    store: EventStore, clock: SimulatedClock, cfg: PolicyConfig
) -> None:
    open_case(store)
    key = key_for(ActivityKind.EXTRACT_CALL, "call-1", 0)
    _append(store, request_event(key, ActivityKind.EXTRACT_CALL, "call-1", clock.now()))
    seen: list[str] = []

    async def down(request: ActivityRequest) -> ActivityOutput:
        seen.append(request.key)
        raise ProviderError(ProviderFailure("llm", "extract", ProviderErrorKind.UPSTREAM_5XX))

    deps = make_deps(store, clock, cfg, WorkstreamReconciler(()), {ActivityKind.EXTRACT_CALL: down})

    for _ in range(RECOVERY_RUNS):
        await recover(deps, CASE)

    failed = [e.payload for e in store.read(CASE) if isinstance(e.payload, ev.ActivityFailed)]
    assert seen == [key]
    assert [(f.error_kind, f.retryable) for f in failed] == [("UPSTREAM_5XX", True)]


def _in_flight_call(store: EventStore, clock: SimulatedClock, purpose: CallPurpose) -> ActivityKey:
    key = key_for(CALL, SUPPLIER, 0)
    _append(store, request_event(key, CALL, SUPPLIER, clock.now(), purpose=purpose.value))
    return key


async def test_t2_9_a_call_in_flight_at_the_crash_is_abandoned_and_the_next_call_gets_the_next_key(
    store: EventStore, clock: SimulatedClock, cfg: PolicyConfig
) -> None:
    open_case(store)
    abandoned_key = _in_flight_call(store, clock, CallPurpose.QUALIFY)
    caller = NoAnswerCaller(clock, cfg)
    reconciler = WorkstreamReconciler((ToyCallWorkstream(SUPPLIER),))
    deps = make_deps(store, clock, cfg, reconciler, {CALL: caller})

    for _ in range(RECOVERY_RUNS):
        await recover(deps, CASE)
    await CaseEngine(deps).tick(CASE)

    state = _state(store)
    new_key = key_for(CALL, SUPPLIER, 1)
    abandoned = [e.payload for e in store.read(CASE) if isinstance(e.payload, ev.ActivityAbandoned)]
    completed_calls = [
        e.payload for e in store.read(CASE) if isinstance(e.payload, ev.CallCompleted)
    ]
    assert [(a.activity_key, a.reason) for a in abandoned] == [(abandoned_key, "process_restart")]
    assert state.activities[abandoned_key].status is ActivityStatus.ABANDONED
    assert caller.keys_called == [new_key]
    assert [c.attempt_no for c in completed_calls] == [1]
    assert state.suppliers[SUPPLIER].qualify_attempts == 1
    assert state.activities[new_key].input["attempt_no"] == 1


async def test_an_abandoned_commit_call_marks_the_referral_as_possibly_placed(
    store: EventStore, clock: SimulatedClock, cfg: PolicyConfig
) -> None:
    builder = StateBuilder()
    qualify = builder.request(CALL, SUPPLIER, clock.now(), purpose="QUALIFY")
    builder.complete(qualify, clock.now())
    for payload in (
        ev.SupplierQualified(supplier_id=SUPPLIER),
        ev.SupplierVerified(supplier_id=SUPPLIER),
        ev.SupplierSelected(supplier_id=SUPPLIER, rank_explanation="r", standby_ids=()),
    ):
        builder.add(payload, clock.now())
    commit_key = builder.request(CALL, SUPPLIER, clock.now(), purpose="COMMIT")
    store.append(CASE, builder.new_events(), expected_version=0)
    deps = make_deps(store, clock, cfg, WorkstreamReconciler(()), {})

    for _ in range(RECOVERY_RUNS):
        await recover(deps, CASE)

    contact = _state(store).suppliers[SUPPLIER]
    assert contact.status is SupplierContactStatus.COMMIT_RETRY
    assert contact.referral_possibly_placed is True
    tail = [e.type for e in store.read(CASE)][-2:]
    assert tail == ["ActivityAbandoned", "ReferralPossiblyPlaced"]
    assert _state(store).activities[commit_key].status is ActivityStatus.ABANDONED


async def test_an_abandoned_qualify_call_does_not_mark_a_referral(
    store: EventStore, clock: SimulatedClock, cfg: PolicyConfig
) -> None:
    open_case(store)
    _in_flight_call(store, clock, CallPurpose.QUALIFY)
    deps = make_deps(store, clock, cfg, WorkstreamReconciler(()), {})

    await recover(deps, CASE)

    assert "ReferralPossiblyPlaced" not in _types(store)
    assert _state(store).suppliers[SUPPLIER].referral_possibly_placed is False


async def test_recovery_is_a_no_op_when_nothing_is_in_flight(
    store: EventStore, clock: SimulatedClock, cfg: PolicyConfig
) -> None:
    open_case(store)
    deps = make_deps(store, clock, cfg, WorkstreamReconciler(()), {})
    clock.advance(timedelta(minutes=1))

    await recover(deps, CASE)

    assert _types(store) == ["CaseOpened"]
