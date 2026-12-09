from datetime import datetime, timedelta

from dme.config import PolicyConfig
from dme.domain import events as ev
from dme.domain.models import (
    DeliveryWindow,
    FulfillmentStatus,
    OrderStatus,
    Workstream,
)
from dme.domain.state import CaseState, SupplierContactState
from dme.policy.business_calendar import BusinessCalendar, CounterpartyKind
from dme.policy.order import parse_order
from dme.policy.outbound import FaxJob, fax_subject, start_job
from dme.policy.selection import delivery_business_days
from dme.policy.wake import Wake

DELIVERY_WAKE_SUBJECT = "delivery"
MIN_WINDOW = timedelta(minutes=1)  # DeliveryWindow requires start < end


def _decision(*payloads: ev.EventPayload) -> ev.RecordDecision:
    return ev.RecordDecision(workstream=Workstream.FULFILLMENT, payloads=payloads)


def handoff_text(state: CaseState, cfg: PolicyConfig) -> str | None:
    signed_on = parse_order(state.order.last_document_text or "").signed_on
    if signed_on is None:
        return None
    return cfg.fulfillment.handoff_fax_template.format(
        case_ref=state.case_ref,
        patient_name=state.intake.patient.name,
        dob=state.intake.synthetic.dob.isoformat(),
        description=cfg.order.expected_description,
        hcpcs=cfg.medicare.hcpcs,
        prescriber=state.intake.pcp.name,
        signed_on=signed_on.isoformat(),
    )


def _handoff(state: CaseState, now: datetime, cfg: PolicyConfig) -> list[ev.Command]:
    supplier_id = state.sourcing.committed_supplier_id
    contact = None if supplier_id is None else state.suppliers.get(supplier_id)
    if state.order.status is not OrderStatus.VALID or supplier_id is None or contact is None:
        return []
    text = handoff_text(state, cfg)
    if not contact.fax_number or text is None:
        return []
    job = FaxJob(
        to_number=contact.fax_number,
        document_text=text,
        on_sent=ev.HandoffSent(supplier_id=supplier_id),
    )
    return [start_job(state, Workstream.FULFILLMENT, fax_subject(supplier_id), job)]


def expected_delivery(
    contact: SupplierContactState, handoff_sent_at: datetime, cfg: PolicyConfig
) -> DeliveryWindow:
    earliest = delivery_business_days(contact.last_answers) or 0
    days = contact.promised_business_days + earliest
    due = BusinessCalendar.from_policy(cfg).add_business_days(
        handoff_sent_at, days, CounterpartyKind.SUPPLIER
    )
    return DeliveryWindow(start=handoff_sent_at, end=max(due, handoff_sent_at + MIN_WINDOW))


def _schedule(state: CaseState, now: datetime, cfg: PolicyConfig) -> list[ev.Command]:
    fulfillment = state.fulfillment
    contact = state.suppliers.get(fulfillment.supplier_id) if fulfillment.supplier_id else None
    if contact is None or fulfillment.handoff_sent_at is None:
        return []
    window = expected_delivery(contact, fulfillment.handoff_sent_at, cfg)
    return [
        _decision(
            ev.HandoffConfirmed(billing_line=cfg.medicare.hcpcs),
            ev.DeliveryWindowProposed(window=window),
            ev.DeliveryScheduled(window=window),
        )
    ]


def _confirm_delivery(state: CaseState, now: datetime, cfg: PolicyConfig) -> list[ev.Command]:
    window = state.fulfillment.scheduled_window
    if window is None or now < window.end:
        return []
    return [_decision(ev.ProofOfDeliveryReceived(), ev.DeliveryCompleted())]


HANDLERS = {
    FulfillmentStatus.BLOCKED: _handoff,
    FulfillmentStatus.HANDOFF_SENT: _schedule,
    FulfillmentStatus.DELIVERY_SCHEDULED: _confirm_delivery,
}


def reconcile(state: CaseState, now: datetime, cfg: PolicyConfig) -> list[ev.Command]:
    handler = HANDLERS.get(state.fulfillment.status)
    return handler(state, now, cfg) if handler else []


def pending_wakes(state: CaseState, cfg: PolicyConfig) -> list[Wake]:
    window = state.fulfillment.scheduled_window
    if state.fulfillment.status is not FulfillmentStatus.DELIVERY_SCHEDULED or window is None:
        return []
    return [Wake(window.end, DELIVERY_WAKE_SUBJECT)]
