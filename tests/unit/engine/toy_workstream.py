from collections.abc import Sequence
from datetime import datetime

from dme.config import PolicyConfig
from dme.domain import events as ev
from dme.domain.ids import CallId, SupplierId
from dme.domain.models import (
    ActivityKind,
    ActivityStatus,
    ActivitySubject,
    CallOutcome,
    CallPurpose,
    ResolutionAction,
    SupplierContactStatus,
    Workstream,
)
from dme.domain.state import CaseState, in_flight, next_activity_key
from dme.engine.activities import ActivityOutput, ActivityRequest
from dme.engine.clock import Clock
from dme.policy.business_calendar import BusinessCalendar, CounterpartyKind
from dme.policy.retry import RetryContext, next_attempt
from dme.policy.wake import Wake


class FixedWorkstream:
    def __init__(self, commands: Sequence[ev.Command] = (), wakes: Sequence[Wake] = ()) -> None:
        self._commands = list(commands)
        self._wakes = list(wakes)

    def reconcile(self, state: CaseState, now: datetime, cfg: PolicyConfig) -> list[ev.Command]:
        return list(self._commands)

    def pending_wakes(self, state: CaseState, cfg: PolicyConfig) -> list[Wake]:
        return list(self._wakes)


class WantsEveryTarget:
    def __init__(self, workstream: Workstream, kind: ActivityKind, targets: Sequence[str]) -> None:
        self._workstream = workstream
        self._kind = kind
        self._targets = tuple(targets)

    def reconcile(self, state: CaseState, now: datetime, cfg: PolicyConfig) -> list[ev.Command]:
        return [
            ev.StartActivity(
                workstream=self._workstream,
                key=next_activity_key(state, ActivitySubject(kind=self._kind, target_id=target)),
                kind=self._kind,
                target_id=target,
                input={},
            )
            for target in self._targets
        ]

    def pending_wakes(self, state: CaseState, cfg: PolicyConfig) -> list[Wake]:
        return []


QUALIFY_INPUT = {"purpose": CallPurpose.QUALIFY.value}


class ToyCallWorkstream:
    def __init__(self, supplier_id: SupplierId) -> None:
        self._supplier_id = supplier_id

    def reconcile(self, state: CaseState, now: datetime, cfg: PolicyConfig) -> list[ev.Command]:
        contact = state.suppliers.get(self._supplier_id)
        status = contact.status if contact else SupplierContactStatus.UNTRIED
        if in_flight(state):
            return []
        if status is SupplierContactStatus.CALLING:
            payload = ev.SupplierUnreachable(supplier_id=self._supplier_id)
            return [ev.RecordDecision(workstream=Workstream.SOURCING, payloads=(payload,))]
        if status is SupplierContactStatus.UNREACHABLE and state.closed_by_action is None:
            closed = ev.CaseClosed(action=ResolutionAction.CLOSE_CASE)
            return [ev.RecordDecision(workstream=Workstream.SOURCING, payloads=(closed,))]
        due = contact.retry_not_before if contact else None
        if status is SupplierContactStatus.RETRY_SCHEDULED and due is not None and due > now:
            return []
        if status in {SupplierContactStatus.UNTRIED, SupplierContactStatus.RETRY_SCHEDULED}:
            return [self._start_call(state, contact.qualify_attempts + 1 if contact else 1)]
        return []

    def pending_wakes(self, state: CaseState, cfg: PolicyConfig) -> list[Wake]:
        contact = state.suppliers.get(self._supplier_id)
        if contact is None or contact.retry_not_before is None:
            return []
        waiting = contact.status is SupplierContactStatus.RETRY_SCHEDULED
        return [Wake(contact.retry_not_before, f"supplier:{self._supplier_id}")] if waiting else []

    def _start_call(self, state: CaseState, attempt_no: int) -> ev.StartActivity:
        subject = ActivitySubject(kind=ActivityKind.PLACE_CALL, target_id=self._supplier_id)
        return ev.StartActivity(
            workstream=Workstream.SOURCING,
            key=next_activity_key(state, subject),
            kind=ActivityKind.PLACE_CALL,
            target_id=self._supplier_id,
            input={**QUALIFY_INPUT, "attempt_no": attempt_no},
        )


class NoAnswerCaller:
    def __init__(self, clock: Clock, cfg: PolicyConfig) -> None:
        self._clock = clock
        self._cfg = cfg
        self.keys_called: list[str] = []

    async def __call__(self, request: ActivityRequest) -> ActivityOutput:
        self.keys_called.append(request.key)
        attempt_no = int(str(request.input["attempt_no"]))
        context = RetryContext(
            now=self._clock.now(),
            outcome_count=attempt_no,
            kind=CounterpartyKind.SUPPLIER,
            calendar=BusinessCalendar.from_policy(self._cfg),
            policy=self._cfg.retry,
        )
        completed = ev.CallCompleted(
            call_id=CallId(f"call-{request.key}"),
            purpose=CallPurpose.QUALIFY,
            counterparty_id=request.target_id,
            attempt_no=attempt_no,
            outcome=CallOutcome.NO_ANSWER,
            transcript=(),
            retry_not_before=next_attempt(CallOutcome.NO_ANSWER, context),
        )
        return ActivityOutput((completed,))


class WantsCompletions:
    def __init__(self, workstream: Workstream, kind: ActivityKind, target: str, times: int) -> None:
        self._workstream = workstream
        self._subject = ActivitySubject(kind=kind, target_id=target)
        self._times = times

    def reconcile(self, state: CaseState, now: datetime, cfg: PolicyConfig) -> list[ev.Command]:
        done = sum(
            1
            for record in state.activities.values()
            if record.kind is self._subject.kind
            and record.target_id == self._subject.target_id
            and record.status is ActivityStatus.COMPLETED
        )
        if done >= self._times or in_flight(state):
            return []
        return [
            ev.StartActivity(
                workstream=self._workstream,
                key=next_activity_key(state, self._subject),
                kind=self._subject.kind,
                target_id=self._subject.target_id,
                input={},
            )
        ]

    def pending_wakes(self, state: CaseState, cfg: PolicyConfig) -> list[Wake]:
        return []
