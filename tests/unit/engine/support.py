import asyncio
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from zoneinfo import ZoneInfo

from pydantic import JsonValue

from dme.config import PolicyConfig, load_policy
from dme.domain import events as ev
from dme.domain.ids import ActivityKey, CaseId, case_ref
from dme.domain.models import ActivityKind, Actor, ActorKind, Intake, Milestone, Workstream
from dme.domain.state import CaseState, fold
from dme.engine.activities import (
    ActivityExecutor,
    ActivityOutput,
    ActivityRequest,
    ActivityRunner,
)
from dme.engine.case_engine import CaseEngine, EngineDeps
from dme.engine.clock import Clock
from dme.policy.reconciler import Reconciler
from dme.store.event_store import EventStore, Stamp, stamp_events
from tests.unit.domain.full_gauntlet_trace import INTAKE

REPO_ROOT = Path(__file__).resolve().parents[3]
CHICAGO = ZoneInfo("America/Chicago")
CASE = CaseId("case-1")
OPENED_AT = datetime(2026, 12, 14, 15, 0, tzinfo=UTC)
ENGINE = Actor(kind=ActorKind.ENGINE)


def ct(month: int, day: int, hour: int, minute: int = 0, year: int = 2026) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=CHICAGO)


@cache
def load_test_policy() -> PolicyConfig:
    return load_policy(REPO_ROOT / "config" / "policy.yaml")


def opened_event(case_id: CaseId = CASE, at: datetime = OPENED_AT) -> ev.NewEvent:
    payload = ev.CaseOpened(intake=Intake.model_validate(INTAKE), case_ref=case_ref(case_id))
    return ev.NewEvent(payload=payload, occurred_at=at, actor=ENGINE)


def open_case(store: EventStore, case_id: CaseId = CASE, at: datetime = OPENED_AT) -> None:
    store.append(case_id, [opened_event(case_id, at)], expected_version=0)


def request_event(
    key: ActivityKey,
    kind: ActivityKind,
    target: str,
    at: datetime,
    **fields: JsonValue,
) -> ev.NewEvent:
    payload = ev.ActivityRequested(activity_key=key, kind=kind, target_id=target, input=fields)
    return ev.NewEvent(payload=payload, occurred_at=at, actor=ENGINE, activity_key=key)


def key_for(kind: ActivityKind, target: str, n: int, case_id: CaseId = CASE) -> ActivityKey:
    return ActivityKey(f"{case_id}:{kind.value}:{target}:{n}")


class StateBuilder:
    def __init__(self, case_id: CaseId = CASE, at: datetime = OPENED_AT) -> None:
        self._case_id = case_id
        self._pending: list[ev.NewEvent] = [opened_event(case_id, at)]
        self._finished: Counter[tuple[ActivityKind, str]] = Counter()
        self._subjects: dict[ActivityKey, tuple[ActivityKind, str]] = {}

    def add(self, payload: ev.EventPayload, at: datetime) -> None:
        self._pending.append(ev.NewEvent(payload=payload, occurred_at=at, actor=ENGINE))

    def request(
        self, kind: ActivityKind, target: str, at: datetime, **fields: JsonValue
    ) -> ActivityKey:
        key = key_for(kind, target, self._finished[(kind, target)], self._case_id)
        self._subjects[key] = (kind, target)
        self._pending.append(request_event(key, kind, target, at, **fields))
        return key

    def complete(self, key: ActivityKey, at: datetime) -> None:
        self._finish(ev.ActivityCompleted(activity_key=key), key, at)

    def fail(self, key: ActivityKey, at: datetime, retryable: bool = True) -> None:
        failed = ev.ActivityFailed(activity_key=key, error_kind="TIMEOUT", retryable=retryable)
        self._finish(failed, key, at)

    def abandon(self, key: ActivityKey, at: datetime) -> None:
        self._finish(ev.ActivityAbandoned(activity_key=key, reason="process_restart"), key, at)

    def new_events(self) -> list[ev.NewEvent]:
        return list(self._pending)

    def state(self) -> CaseState:
        stamped = stamp_events(self._case_id, self._pending, Stamp(0, OPENED_AT))
        return fold(stamped)

    def _finish(self, payload: ev.EventPayload, key: ActivityKey, at: datetime) -> None:
        self._finished[self._subjects[key]] += 1
        self.add(payload, at)


class FixedReconciler:
    def __init__(self, commands: Sequence[ev.Command]) -> None:
        self._commands = list(commands)

    def reconcile(self, state: CaseState, now: datetime, cfg: PolicyConfig) -> list[ev.Command]:
        return list(self._commands)

    def next_wake_at(self, state: CaseState, cfg: PolicyConfig) -> datetime | None:
        return None

    def next_wake_after(
        self, state: CaseState, cfg: PolicyConfig, now: datetime
    ) -> datetime | None:
        return None


class FaxPort:
    def __init__(self) -> None:
        self.attempts = 0
        self.delivered_keys: set[str] = set()

    def send(self, key: str) -> None:
        self.attempts += 1
        self.delivered_keys.add(key)


class FaxExecutor:
    def __init__(self, port: FaxPort) -> None:
        self._port = port

    async def __call__(self, request: ActivityRequest) -> ActivityOutput:
        self._port.send(request.key)
        return ActivityOutput((ev.OrderRequested(follow_up_due=()),))


class RecordingSmsExecutor:
    def __init__(self, delay_seconds: float = 0) -> None:
        self._delay_seconds = delay_seconds
        self.calls: list[str] = []
        self.running = 0
        self.peak_running = 0

    async def __call__(self, request: ActivityRequest) -> ActivityOutput:
        self.calls.append(request.key)
        self.running += 1
        self.peak_running = max(self.peak_running, self.running)
        await asyncio.sleep(self._delay_seconds)
        self.running -= 1
        return ActivityOutput((sms_sent(),))


def sms_sent() -> ev.PatientMessageSent:
    return ev.PatientMessageSent(
        milestone=Milestone.CASE_STARTED, slots_hash="hash", text="hello", template_fallback=False
    )


def start_command(
    kind: ActivityKind, target: str, workstream: Workstream = Workstream.PATIENT, n: int = 0
) -> ev.StartActivity:
    return ev.StartActivity(
        workstream=workstream,
        key=key_for(kind, target, n),
        kind=kind,
        target_id=target,
        input={},
    )


def make_deps(
    store: EventStore,
    clock: Clock,
    cfg: PolicyConfig,
    reconciler: Reconciler,
    executors: Mapping[ActivityKind, ActivityExecutor],
) -> EngineDeps:
    return EngineDeps(store, clock, cfg, reconciler, ActivityRunner(executors))


def make_engine(
    store: EventStore,
    clock: Clock,
    cfg: PolicyConfig,
    reconciler: Reconciler,
    executors: Mapping[ActivityKind, ActivityExecutor],
) -> CaseEngine:
    return CaseEngine(make_deps(store, clock, cfg, reconciler, executors))
