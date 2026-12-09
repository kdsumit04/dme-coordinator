import hashlib
import json
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from dme.domain.events import Command
from dme.domain.models import CaseStatus, EscalationStatus
from dme.domain.state import CaseState, derive_case_status, in_flight

TERMINAL_STATUSES = frozenset({CaseStatus.COMPLETED, CaseStatus.CLOSED})


class ProgressStatus(StrEnum):
    OK = "OK"
    STUCK = "STUCK"


@dataclass(frozen=True)
class ProgressContext:
    commands: list[Command]
    next_wake_at: datetime | None
    now: datetime


@dataclass(frozen=True)
class ProgressVerdict:
    status: ProgressStatus
    state_digest: str | None = None


def _future_wake(ctx: ProgressContext) -> bool:
    return ctx.next_wake_at is not None and ctx.next_wake_at > ctx.now


def _state_digest(state: CaseState) -> str:
    summary = {
        "suppliers": {sid: contact.status for sid, contact in sorted(state.suppliers.items())},
        "order": state.order.status,
        "fulfillment": state.fulfillment.status,
        "patient": state.patient.status,
        "escalations": sorted(f"{e.reason}:{e.status}" for e in state.escalations.values()),
        "activities": sorted(f"{r.kind}:{r.status}" for r in state.activities.values()),
    }
    return hashlib.sha256(json.dumps(summary, sort_keys=True).encode()).hexdigest()


def _has_open_escalation(state: CaseState) -> bool:
    return any(e.status is EscalationStatus.OPEN for e in state.escalations.values())


def check_progress(state: CaseState, ctx: ProgressContext) -> ProgressVerdict:
    terminal = derive_case_status(state, ctx.now, ctx.next_wake_at) in TERMINAL_STATUSES
    if (
        ctx.commands
        or in_flight(state)
        or _future_wake(ctx)
        or _has_open_escalation(state)
        or terminal
    ):
        return ProgressVerdict(ProgressStatus.OK)
    return ProgressVerdict(ProgressStatus.STUCK, _state_digest(state))
