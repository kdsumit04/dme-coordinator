from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from itertools import takewhile
from typing import Protocol, runtime_checkable

from dme.config import PolicyConfig
from dme.domain import events as ev
from dme.domain.models import (
    ActivityStatus,
    ActivitySubject,
    EscalationReason,
    EscalationStatus,
    Workstream,
)
from dme.domain.state import ActivityRecord, CaseState
from dme.policy import fulfillment, order, patient
from dme.policy.escalation import EscalationContext, build_escalation
from dme.policy.geo import SupplierCandidate
from dme.policy.retry import llm_retry_at
from dme.policy.sourcing import SourcingWorkstream
from dme.policy.wake import Wake, earliest_wake_after, earliest_wake_at

WORKSTREAM_ORDER = {workstream: index for index, workstream in enumerate(Workstream)}


class WorkstreamModule(Protocol):
    def reconcile(self, state: CaseState, now: datetime, cfg: PolicyConfig) -> list[ev.Command]: ...

    def pending_wakes(self, state: CaseState, cfg: PolicyConfig) -> list[Wake]: ...


def workstreams_for(candidates: Sequence[SupplierCandidate]) -> tuple[WorkstreamModule, ...]:
    return (SourcingWorkstream(candidates), order, fulfillment, patient)


@runtime_checkable
class ClockAwareWorkstream(Protocol):
    def pending_wakes_after(
        self, state: CaseState, cfg: PolicyConfig, now: datetime
    ) -> list[Wake]: ...


class Reconciler(Protocol):
    def reconcile(self, state: CaseState, now: datetime, cfg: PolicyConfig) -> list[ev.Command]: ...

    def next_wake_at(self, state: CaseState, cfg: PolicyConfig) -> datetime | None: ...

    def next_wake_after(
        self, state: CaseState, cfg: PolicyConfig, now: datetime
    ) -> datetime | None: ...


@dataclass(frozen=True)
class FailureStreak:
    count: int
    last_failed_at: datetime
    fatal: bool


@dataclass(frozen=True)
class Round:
    state: CaseState
    now: datetime
    cfg: PolicyConfig


def _subject_records(state: CaseState, subject: ActivitySubject) -> list[ActivityRecord]:
    return [
        record
        for record in state.activities.values()
        if record.kind is subject.kind and record.target_id == subject.target_id
    ]


def _last_llm_unavailable_at(state: CaseState, workstream: Workstream) -> datetime | None:
    raised = [
        escalation.raised_at
        for escalation in state.escalations.values()
        if escalation.reason is EscalationReason.LLM_UNAVAILABLE
        and workstream in escalation.blocked_workstreams
    ]
    return max(raised, default=None)


def _failure_time(record: ActivityRecord, after: datetime | None) -> datetime | None:
    if record.status is not ActivityStatus.FAILED:
        return None
    if after is not None and (record.finished_at is None or record.finished_at <= after):
        return None
    return record.finished_at


def failure_streak(
    state: CaseState, subject: ActivitySubject, after: datetime | None
) -> FailureStreak | None:
    records = list(reversed(_subject_records(state, subject)))
    last_failed_at = _failure_time(records[0], after) if records else None
    if last_failed_at is None:
        return None
    if records[0].retryable is not True:
        return FailureStreak(1, last_failed_at, fatal=True)
    streak = list(
        takewhile(
            lambda record: record.retryable is True and _failure_time(record, after) is not None,
            records,
        )
    )
    return FailureStreak(len(streak), last_failed_at, fatal=False)


def _subject_of(command: ev.StartActivity) -> ActivitySubject:
    return ActivitySubject(kind=command.kind, target_id=command.target_id)


def _subjects(state: CaseState) -> list[ActivitySubject]:
    seen = dict.fromkeys(
        ActivitySubject(kind=record.kind, target_id=record.target_id)
        for record in state.activities.values()
    )
    return list(seen)


def _blocked_workstreams(state: CaseState) -> frozenset[Workstream]:
    return frozenset(
        workstream
        for escalation in state.escalations.values()
        if escalation.status is EscalationStatus.OPEN
        for workstream in escalation.blocked_workstreams
    )


def _drop_blocked(state: CaseState, commands: Iterable[ev.Command]) -> list[ev.Command]:
    blocked = _blocked_workstreams(state)
    return [command for command in commands if command.workstream not in blocked]


def _llm_unavailable_decision(round_: Round, workstream: Workstream) -> ev.RecordDecision:
    context = EscalationContext(
        round_.state, round_.now, round_.cfg, workstream_override=workstream
    )
    escalation = build_escalation(EscalationReason.LLM_UNAVAILABLE, context)
    return ev.RecordDecision(workstream=workstream, payloads=(escalation,))


def _retry_at(streak: FailureStreak, cfg: PolicyConfig) -> datetime | None:
    if streak.fatal:
        return None
    return llm_retry_at(streak.count, streak.last_failed_at, cfg.llm.retry_schedule_minutes)


def _command_streak(state: CaseState, command: ev.Command) -> FailureStreak | None:
    if not isinstance(command, ev.StartActivity):
        return None
    after = _last_llm_unavailable_at(state, command.workstream)
    return failure_streak(state, _subject_of(command), after)


def _apply_failure_backoff(round_: Round, commands: Iterable[ev.Command]) -> list[ev.Command]:
    kept: list[ev.Command] = []
    escalation: ev.RecordDecision | None = None
    for command in commands:
        streak = _command_streak(round_.state, command)
        if streak is None:
            kept.append(command)
            continue
        retry_at = _retry_at(streak, round_.cfg)
        if retry_at is None and escalation is None:
            escalation = _llm_unavailable_decision(round_, command.workstream)
        elif retry_at is not None and retry_at <= round_.now:
            kept.append(command)
    return [*kept, escalation] if escalation is not None else kept


def _sort_key(command: ev.Command) -> tuple[int, str, int, str]:
    if isinstance(command, ev.StartActivity):
        return (WORKSTREAM_ORDER[command.workstream], command.target_id, 1, command.key)
    return (WORKSTREAM_ORDER[command.workstream], "", 0, "")


def _backoff_wakes(state: CaseState, cfg: PolicyConfig) -> list[Wake]:
    wakes: list[Wake] = []
    for subject in _subjects(state):
        streak = failure_streak(state, subject, None)
        retry_at = None if streak is None else _retry_at(streak, cfg)
        if retry_at is not None:
            wakes.append(Wake(retry_at, f"{subject.kind}:{subject.target_id}"))
    return wakes


class WorkstreamReconciler:
    def __init__(self, workstreams: tuple[WorkstreamModule, ...]) -> None:
        self._workstreams = workstreams

    def reconcile(self, state: CaseState, now: datetime, cfg: PolicyConfig) -> list[ev.Command]:
        proposed = sorted(
            (
                command
                for workstream in self._workstreams
                for command in workstream.reconcile(state, now, cfg)
            ),
            key=_sort_key,
        )
        allowed = _apply_failure_backoff(Round(state, now, cfg), _drop_blocked(state, proposed))
        return sorted(allowed, key=_sort_key)

    def next_wake_at(self, state: CaseState, cfg: PolicyConfig) -> datetime | None:
        return earliest_wake_at(self._wakes(state, cfg), state.case_id, cfg)

    def next_wake_after(
        self, state: CaseState, cfg: PolicyConfig, now: datetime
    ) -> datetime | None:
        wakes = [*self._wakes(state, cfg), *self._opening_wakes(state, cfg, now)]
        return earliest_wake_after(wakes, state.case_id, cfg, now)

    def _opening_wakes(self, state: CaseState, cfg: PolicyConfig, now: datetime) -> list[Wake]:
        return [
            wake
            for workstream in self._workstreams
            if isinstance(workstream, ClockAwareWorkstream)
            for wake in workstream.pending_wakes_after(state, cfg, now)
        ]

    def _wakes(self, state: CaseState, cfg: PolicyConfig) -> list[Wake]:
        wakes = [
            wake
            for workstream in self._workstreams
            for wake in workstream.pending_wakes(state, cfg)
        ]
        return [*wakes, *_backoff_wakes(state, cfg)]


def build_reconciler(candidates: Sequence[SupplierCandidate]) -> WorkstreamReconciler:
    return WorkstreamReconciler(workstreams_for(candidates))
