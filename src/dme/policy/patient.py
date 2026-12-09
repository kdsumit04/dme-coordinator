import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

from dme.config import PolicyConfig, SmsTemplates
from dme.domain import events as ev
from dme.domain.models import (
    ActivityKind,
    ActivityStatus,
    ActivitySubject,
    EscalationStatus,
    Milestone,
    Workstream,
)
from dme.domain.state import CaseState
from dme.policy.business_calendar import BusinessCalendar, CounterpartyKind
from dme.policy.outbound import SmsJob, start_job
from dme.policy.wake import Wake

PATIENT_WINDOW_SUBJECT = "patient_window"
SENT_STATUSES = frozenset({ActivityStatus.REQUESTED, ActivityStatus.COMPLETED})


@dataclass(frozen=True)
class MessagePoint:
    milestone: Milestone
    reached: Callable[[CaseState], bool]
    template_name: str


def _promise_days(state: CaseState) -> int:
    supplier_id = state.fulfillment.supplier_id
    contact = state.suppliers.get(supplier_id) if supplier_id else None
    return contact.promised_business_days if contact else 0


MESSAGE_POINTS = (
    MessagePoint(
        Milestone.SUPPLIER_FOUND,
        lambda state: state.sourcing.committed_supplier_id is not None,
        "supplier_found",
    ),
    MessagePoint(
        Milestone.ORDER_REQUESTED,
        lambda state: state.fulfillment.handoff_sent_at is not None,
        "order_sent_to_supplier",
    ),
    MessagePoint(
        Milestone.DELIVERY_SCHEDULED,
        lambda state: state.fulfillment.scheduled_window is not None and _promise_days(state) > 0,
        "delivery_promise",
    ),
)


def cost_line(cfg: PolicyConfig) -> str:
    return cfg.patient.cost_line_template.format(
        coinsurance_pct=f"{cfg.medicare.coinsurance_pct:g}"
    )


def message_slots(state: CaseState, cfg: PolicyConfig) -> dict[str, str]:
    return {
        "first_name": state.intake.patient.name.split()[0],
        "pcp_name": state.intake.pcp.name,
        "cost_line": cost_line(cfg),
        "promise_days": str(_promise_days(state)),
    }


def render_message(state: CaseState, cfg: PolicyConfig, template_name: str) -> tuple[str, str]:
    templates: SmsTemplates = cfg.patient.sms_templates
    slots = message_slots(state, cfg)
    text = getattr(templates, template_name).format(**slots)
    slots_hash = hashlib.sha256(json.dumps(slots, sort_keys=True).encode()).hexdigest()
    return text, slots_hash


def _already_started(state: CaseState, milestone: Milestone) -> bool:
    return any(
        record.kind is ActivityKind.SEND_SMS
        and record.target_id == milestone.value
        and record.status in SENT_STATUSES
        for record in state.activities.values()
    )


def _send(state: CaseState, cfg: PolicyConfig, point: MessagePoint) -> ev.StartActivity:
    text, slots_hash = render_message(state, cfg, point.template_name)
    sent = ev.PatientMessageSent(
        milestone=point.milestone, slots_hash=slots_hash, text=text, template_fallback=False
    )
    job = SmsJob(to_number=cfg.patient.sms_number, on_sent=sent)
    subject = ActivitySubject(kind=ActivityKind.SEND_SMS, target_id=point.milestone.value)
    return start_job(state, Workstream.PATIENT, subject, job)


def _escalated(state: CaseState) -> bool:
    return any(e.status is EscalationStatus.OPEN for e in state.escalations.values())


def _due_points(state: CaseState) -> list[MessagePoint]:
    return [
        point
        for point in MESSAGE_POINTS
        if point.reached(state) and not _already_started(state, point.milestone)
    ]


def reconcile(state: CaseState, now: datetime, cfg: PolicyConfig) -> list[ev.Command]:
    calendar = BusinessCalendar.from_policy(cfg)
    if _escalated(state) or not calendar.is_open(now, CounterpartyKind.PATIENT):
        return []
    due = _due_points(state)
    return [_send(state, cfg, due[0])] if due else []


def pending_wakes(state: CaseState, cfg: PolicyConfig) -> list[Wake]:
    return []


def pending_wakes_after(state: CaseState, cfg: PolicyConfig, now: datetime) -> list[Wake]:
    calendar = BusinessCalendar.from_policy(cfg)
    if _escalated(state) or calendar.is_open(now, CounterpartyKind.PATIENT):
        return []
    if not _due_points(state):
        return []
    return [Wake(calendar.next_open(now, CounterpartyKind.PATIENT), PATIENT_WINDOW_SUBJECT)]
