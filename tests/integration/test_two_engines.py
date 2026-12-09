import asyncio
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from dme.config import PolicyConfig
from dme.domain import events as ev
from dme.domain.ids import CaseId
from dme.domain.models import ActivityKind, ActivityStatus
from dme.domain.state import fold
from dme.engine.activities import ActivityOutput, ActivityRequest
from dme.engine.clock import SimulatedClock
from dme.policy.reconciler import WorkstreamReconciler
from dme.store.event_store import ConcurrencyConflict, EventStore
from dme.store.jsonl import JsonlEventStore
from tests.unit.engine.support import (
    CASE,
    OPENED_AT,
    key_for,
    make_engine,
    open_case,
    request_event,
    sms_sent,
)

SMS = ActivityKind.SEND_SMS
TARGETS = ["p1", "p2", "p3"]
STEP_TIMEOUT_SECONDS = 10


@dataclass(frozen=True)
class AppendStep:
    announce: threading.Event | None = None
    wait_for: threading.Event | None = None
    release: threading.Event | None = None


class ScriptedAppendStore:
    def __init__(self, inner: EventStore, script: Sequence[AppendStep]) -> None:
        self._inner = inner
        self._script = list(script)
        self._lock = threading.Lock()
        self._calls = 0
        self.conflicts = 0

    def append(
        self, case_id: CaseId, events: Sequence[ev.NewEvent], expected_version: int
    ) -> list[ev.Event]:
        step = self._next_step()
        if step.announce:
            step.announce.set()
        if step.wait_for and not step.wait_for.wait(STEP_TIMEOUT_SECONDS):
            raise TimeoutError("append script step never released")
        try:
            return self._inner.append(case_id, events, expected_version)
        except ConcurrencyConflict:
            self.conflicts += 1
            raise
        finally:
            if step.release:
                step.release.set()

    def _next_step(self) -> AppendStep:
        with self._lock:
            index = self._calls
            self._calls += 1
        return self._script[index] if index < len(self._script) else AppendStep()

    def read(self, case_id: CaseId, after_seq: int = 0, limit: int | None = None) -> list[ev.Event]:
        return self._inner.read(case_id, after_seq, limit)

    def list_case_ids(self) -> list[CaseId]:
        return self._inner.list_case_ids()


async def _sms(request: ActivityRequest) -> ActivityOutput:
    await asyncio.sleep(0)
    return ActivityOutput((sms_sent(),))


def _requests() -> list[ActivityRequest]:
    return [
        ActivityRequest(CASE, key_for(SMS, target, 0), SMS, target, {}, "MM-X")
        for target in TARGETS
    ]


async def test_t2_7_two_engines_complete_three_activities_of_one_case_concurrently(
    tmp_path: Path, cfg: PolicyConfig
) -> None:
    clock = SimulatedClock(OPENED_AT)
    shared = JsonlEventStore(tmp_path, clock)
    open_case(shared)
    shared.append(
        CASE,
        [request_event(key_for(SMS, target, 0), SMS, target, OPENED_AT) for target in TARGETS],
        expected_version=1,
    )
    second_at_append = threading.Event()
    first_committed = threading.Event()
    second_committed = threading.Event()
    first_store = ScriptedAppendStore(
        shared,
        [
            AppendStep(wait_for=second_at_append, release=first_committed),
            AppendStep(wait_for=second_committed),
        ],
    )
    second_store = ScriptedAppendStore(
        shared,
        [
            AppendStep(announce=second_at_append, wait_for=first_committed),
            AppendStep(release=second_committed),
        ],
    )
    first = make_engine(first_store, clock, cfg, WorkstreamReconciler(()), {SMS: _sms})
    second = make_engine(second_store, clock, cfg, WorkstreamReconciler(()), {SMS: _sms})
    requests = _requests()

    await asyncio.gather(first._run_activities(requests[:2]), second._run_activities(requests[2:]))

    events = shared.read(CASE)
    assert (first_store.conflicts, second_store.conflicts) == (1, 1)
    state = fold(events)
    completions = [
        e.payload.activity_key for e in events if isinstance(e.payload, ev.ActivityCompleted)
    ]
    assert sorted(completions) == [key_for(SMS, t, 0) for t in TARGETS]
    assert [e.type for e in events].count("PatientMessageSent") == 3
    assert [e.seq for e in events] == list(range(1, len(events) + 1))
    assert {r.status for r in state.activities.values()} == {ActivityStatus.COMPLETED}
    assert state.patient.messages_sent == 3
