import asyncio
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from functools import reduce

import structlog

from dme.config import PolicyConfig
from dme.domain import events as ev
from dme.domain.ids import ActivityKey, CaseId
from dme.domain.models import (
    Actor,
    ActorKind,
    CaseStatus,
    EscalationReason,
    EscalationStatus,
)
from dme.domain.state import (
    CaseState,
    InconsistentEvent,
    apply,
    derive_case_status,
    fold,
    in_flight,
)
from dme.domain.transitions import IllegalTransition
from dme.engine.activities import ActivityOutput, ActivityRequest, ActivityRunner
from dme.engine.clock import Clock
from dme.policy.escalation import EscalationContext, build_escalation
from dme.policy.invariants import ProgressContext, ProgressStatus, check_progress
from dme.policy.reconciler import Reconciler
from dme.store.event_store import ConcurrencyConflict, EventStore, Stamp, stamp_events

MAX_CONFLICT_RETRIES = 20
MAX_TICK_ROUNDS = 50
INCONSISTENT_RESULT = "INCONSISTENT_RESULT"
UNEXPECTED_ERROR = "UNEXPECTED_ERROR"
ENGINE_ACTOR = Actor(kind=ActorKind.ENGINE)

log = structlog.get_logger()

Decide = Callable[[CaseState], list[ev.NewEvent]]


class ConflictRetriesExhausted(Exception):
    pass


class TickDidNotSettle(Exception):
    pass


class ActivityNotInFlight(Exception):
    pass


@dataclass(frozen=True)
class EngineDeps:
    store: EventStore
    clock: Clock
    cfg: PolicyConfig
    reconciler: Reconciler
    runner: ActivityRunner


@dataclass(frozen=True)
class Committed:
    state: CaseState
    events: tuple[ev.Event, ...]


@dataclass(frozen=True)
class TickResult:
    case_id: CaseId
    appended: int
    next_wake_at: datetime | None
    status: CaseStatus


def new_event(
    payload: ev.EventPayload, at: datetime, activity_key: ActivityKey | None = None
) -> ev.NewEvent:
    return ev.NewEvent(
        payload=payload, occurred_at=at, actor=ENGINE_ACTOR, activity_key=activity_key
    )


def activity_result_event(
    payload: ev.EventPayload, at: datetime, activity_key: ActivityKey
) -> ev.NewEvent:
    return new_event(payload, at, activity_key).model_copy(update={"causation_id": activity_key})


def request_for(state: CaseState, key: ActivityKey) -> ActivityRequest:
    record = state.activities[key]
    return ActivityRequest(
        case_id=state.case_id,
        key=key,
        kind=record.kind,
        target_id=record.target_id,
        input=record.input,
        case_ref=state.case_ref,
    )


def fold_candidate(state: CaseState, events: Sequence[ev.NewEvent], at: datetime) -> CaseState:
    provisional = stamp_events(state.case_id, events, Stamp(state.version, at))
    return reduce(apply, provisional, state)


class CaseEngine:
    def __init__(self, deps: EngineDeps) -> None:
        self._deps = deps
        self._locks: dict[CaseId, asyncio.Lock] = {}
        self._slots = asyncio.Semaphore(deps.cfg.sourcing.max_concurrent_calls)

    def now(self) -> datetime:
        return self._deps.clock.now()

    async def load(self, case_id: CaseId) -> CaseState:
        stored = await asyncio.to_thread(self._deps.store.read, case_id)
        return fold(stored)

    async def commit(self, case_id: CaseId, decide: Decide) -> Committed:
        lock = self._locks.setdefault(case_id, asyncio.Lock())
        async with lock:
            for _ in range(MAX_CONFLICT_RETRIES):
                state = await self.load(case_id)
                events = decide(state)
                if not events:
                    return Committed(state, ())
                advanced = fold_candidate(state, events, self.now())
                try:
                    stored = await asyncio.to_thread(
                        self._deps.store.append, case_id, events, state.version
                    )
                except ConcurrencyConflict:
                    continue
                return Committed(advanced, tuple(stored))
        raise ConflictRetriesExhausted(case_id)

    async def tick(self, case_id: CaseId) -> TickResult:
        appended = 0
        for _ in range(MAX_TICK_ROUNDS):
            committed = await self.commit(case_id, self._reconcile_round)
            appended += len(committed.events)
            if not committed.events:
                return await self._summarize(case_id, appended)
            appended += await self._run_activities(self._requests_in(committed))
        raise TickDidNotSettle(case_id)

    async def raise_engine_stuck(self, case_id: CaseId) -> TickResult:
        committed = await self.commit(case_id, self._stuck_unless_open)
        return TickResult(case_id, len(committed.events), None, CaseStatus.ESCALATED)

    async def redrive_in_flight(self, case_id: CaseId) -> int:
        state = await self.load(case_id)
        return await self._run_activities([request_for(state, key) for key in in_flight(state)])

    async def _run_activities(self, requests: Sequence[ActivityRequest]) -> int:
        completed: list[int] = []
        outcomes = await asyncio.gather(
            *(self._run_one(request, completed) for request in requests), return_exceptions=True
        )
        for outcome in outcomes:
            if isinstance(outcome, BaseException):
                raise outcome
        return sum(completed)

    def _reconcile_round(self, state: CaseState) -> list[ev.NewEvent]:
        deps = self._deps
        now = deps.clock.now()
        commands = self._fresh_commands(state, deps.reconciler.reconcile(state, now, deps.cfg))
        wake = deps.reconciler.next_wake_after(state, deps.cfg, now)
        verdict = check_progress(state, ProgressContext(commands, wake, now))
        if verdict.status is ProgressStatus.STUCK:
            log.error("engine_stuck", case_id=state.case_id, state_digest=verdict.state_digest)
            return [self._stuck_event(state, now)]
        return self._events_for(commands, now)

    def _stuck_unless_open(self, state: CaseState) -> list[ev.NewEvent]:
        already_open = any(
            escalation.reason is EscalationReason.ENGINE_STUCK
            and escalation.status is EscalationStatus.OPEN
            for escalation in state.escalations.values()
        )
        return [] if already_open else [self._stuck_event(state, self.now())]

    def _stuck_event(self, state: CaseState, now: datetime) -> ev.NewEvent:
        context = EscalationContext(state, now, self._deps.cfg)
        return new_event(build_escalation(EscalationReason.ENGINE_STUCK, context), now)

    def _fresh_commands(self, state: CaseState, commands: Sequence[ev.Command]) -> list[ev.Command]:
        requested_keys = set(state.activities)
        fresh: list[ev.Command] = []
        for command in commands:
            if isinstance(command, ev.StartActivity):
                if command.key in requested_keys:
                    continue
                requested_keys.add(command.key)
            fresh.append(command)
        return fresh

    def _events_for(self, commands: Sequence[ev.Command], now: datetime) -> list[ev.NewEvent]:
        events: list[ev.NewEvent] = []
        for command in commands:
            if isinstance(command, ev.RecordDecision):
                events.extend(new_event(payload, now) for payload in command.payloads)
                continue
            requested = ev.ActivityRequested(
                activity_key=command.key,
                kind=command.kind,
                target_id=command.target_id,
                input=command.input,
            )
            events.append(new_event(requested, now, command.key))
        return events

    def _requests_in(self, committed: Committed) -> list[ActivityRequest]:
        return [
            request_for(committed.state, event.payload.activity_key)
            for event in committed.events
            if isinstance(event.payload, ev.ActivityRequested)
        ]

    async def _run_one(self, request: ActivityRequest, completed: list[int]) -> None:
        state = await self.load(request.case_id)
        if request.key not in in_flight(state):
            raise ActivityNotInFlight(request.key)
        output = await self._execute(request)
        committed = await self._journal_result(request, output)
        completed.append(len(committed.events))

    async def _execute(self, request: ActivityRequest) -> ActivityOutput:
        try:
            async with self._slots:
                return await self._deps.runner.run(request)
        except Exception as error:
            log.error(
                "activity_unexpected_error",
                case_id=request.case_id,
                activity_key=request.key,
                error_type=type(error).__name__,
            )
            return _failure_output(request.key, UNEXPECTED_ERROR)

    async def _journal_result(self, request: ActivityRequest, output: ActivityOutput) -> Committed:
        try:
            return await self.commit(
                request.case_id, lambda state: self._completion_events(state, request, output)
            )
        except (IllegalTransition, InconsistentEvent) as error:
            log.error(
                "activity_result_inconsistent",
                case_id=request.case_id,
                key=request.key,
                reason=str(error),
            )
            failure = _failure_output(request.key, INCONSISTENT_RESULT)
            return await self.commit(
                request.case_id, lambda state: self._completion_events(state, request, failure)
            )

    def _completion_events(
        self, state: CaseState, request: ActivityRequest, output: ActivityOutput
    ) -> list[ev.NewEvent]:
        if request.key not in in_flight(state):
            log.info("activity_result_discarded", case_id=state.case_id, key=request.key)
            return []
        now = self._deps.clock.now()
        events = [activity_result_event(p, now, request.key) for p in output.payloads]
        if output.llm is not None:
            events[0] = events[0].model_copy(update={"llm": output.llm})
        return events

    async def _summarize(self, case_id: CaseId, appended: int) -> TickResult:
        state = await self.load(case_id)
        now = self._deps.clock.now()
        wake = self._deps.reconciler.next_wake_after(state, self._deps.cfg, now)
        return TickResult(case_id, appended, wake, derive_case_status(state, now, wake))


def _failure_output(key: ActivityKey, error_kind: str) -> ActivityOutput:
    failed = ev.ActivityFailed(activity_key=key, error_kind=error_kind, retryable=False)
    return ActivityOutput((failed,))
