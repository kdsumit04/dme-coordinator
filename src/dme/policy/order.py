import re
from dataclasses import dataclass
from datetime import date, datetime

from dme.config import PolicyConfig
from dme.domain import events as ev
from dme.domain.models import (
    ActivityKind,
    ActivityStatus,
    ActivitySubject,
    CorrectionKind,
    DocumentationDecision,
    EscalationReason,
    Intake,
    OrderDefect,
    OrderStatus,
    Workstream,
)
from dme.domain.state import ActivityRecord, CaseState, next_activity_key
from dme.policy.business_calendar import BusinessCalendar, CounterpartyKind
from dme.policy.escalation import EscalationContext, build_escalation
from dme.policy.outbound import FaxJob, fax_subject, start_job
from dme.policy.wake import Wake

PCP_TARGET = "pcp"
ITEM_LINE = re.compile(r"(?P<description>.+?)\s*\(HCPCS\s+(?P<hcpcs>\w+)\)")
SIGNATURE_LINE = re.compile(r"(?P<signer>.+?)\s*\(signed (?P<signed_on>\d{4}-\d{2}-\d{2})\)")
INBOX_SUBJECT = ActivitySubject(kind=ActivityKind.EXTRACT_ORDER, target_id=PCP_TARGET)
CHECK_WAKE_SUBJECT = f"{ActivityKind.EXTRACT_ORDER.value}:{PCP_TARGET}"
NUDGE_WAKE_SUBJECT = f"{ActivityKind.SEND_FAX.value}:{PCP_TARGET}:nudge"
NUDGE_REASON = "no order received at follow-up {step}"
NO_CRITERIA = DocumentationDecision(verified_criteria=())


@dataclass(frozen=True)
class OrderedItem:
    description: str
    hcpcs: str


@dataclass(frozen=True)
class ParsedOrder:
    beneficiary: str | None
    dob: str | None
    item: OrderedItem | None
    quantity: str | None
    practitioner: str | None
    signed_on: date | None


def _line(text: str, label: str) -> str | None:
    found = re.search(rf"^{label}:[ \t]*(.+?)[ \t]*$", text, re.M)
    return found[1] if found else None


def _parse_item(value: str | None) -> OrderedItem | None:
    found = ITEM_LINE.fullmatch(value) if value else None
    return OrderedItem(found["description"], found["hcpcs"]) if found else None


def _parse_signed_on(value: str | None) -> date | None:
    found = SIGNATURE_LINE.fullmatch(value) if value else None
    if found is None:
        return None
    try:
        return date.fromisoformat(found["signed_on"])
    except ValueError:
        return None


def parse_order(document_text: str) -> ParsedOrder:
    return ParsedOrder(
        beneficiary=_line(document_text, "Beneficiary"),
        dob=_line(document_text, "DOB"),
        item=_parse_item(_line(document_text, "Item")),
        quantity=_line(document_text, "Quantity"),
        practitioner=_line(document_text, "Practitioner"),
        signed_on=_parse_signed_on(_line(document_text, "Signature")),
    )


def _beneficiary_defects(order: ParsedOrder, intake: Intake) -> list[OrderDefect]:
    if order.beneficiary is None:
        return [OrderDefect.MISSING_BENEFICIARY]
    same_name = order.beneficiary.casefold() == intake.patient.name.casefold()
    if same_name and order.dob == intake.synthetic.dob.isoformat():
        return []
    return [OrderDefect.BENEFICIARY_MISMATCH]


def _item_defects(item: OrderedItem | None, cfg: PolicyConfig) -> list[OrderDefect]:
    if item is None:
        return [OrderDefect.MISSING_ITEM_DESCRIPTION]
    defects: list[OrderDefect] = []
    if item.hcpcs.upper() != cfg.medicare.hcpcs.upper():
        defects.append(OrderDefect.HCPCS_MISMATCH)
    if item.description.casefold() != cfg.order.expected_description.casefold():
        defects.append(OrderDefect.MISSING_ITEM_DESCRIPTION)
    return defects


def _authority_defects(order: ParsedOrder, intake: Intake, cfg: PolicyConfig) -> list[OrderDefect]:
    defects: list[OrderDefect] = []
    if order.quantity != str(cfg.order.expected_quantity):
        defects.append(OrderDefect.MISSING_QUANTITY)
    if order.practitioner is None or intake.synthetic.pcp_npi not in order.practitioner:
        defects.append(OrderDefect.MISSING_PRACTITIONER)
    if order.signed_on is None:
        defects.append(OrderDefect.SIGNATURE_MISSING)
    return defects


def order_defects(document_text: str, intake: Intake, cfg: PolicyConfig) -> tuple[OrderDefect, ...]:
    order = parse_order(document_text)
    return tuple(
        [
            *_beneficiary_defects(order, intake),
            *_item_defects(order.item, cfg),
            *_authority_defects(order, intake, cfg),
        ]
    )


def request_text(state: CaseState, cfg: PolicyConfig, template: str) -> str:
    return template.format(
        case_ref=state.case_ref,
        patient_name=state.intake.patient.name,
        dob=state.intake.synthetic.dob.isoformat(),
        description=cfg.order.expected_description,
        hcpcs=cfg.medicare.hcpcs,
    )


def _pcp_records(state: CaseState, kind: ActivityKind) -> list[ActivityRecord]:
    return [
        record
        for record in state.activities.values()
        if record.kind is kind and record.target_id == PCP_TARGET
    ]


def _completed(records: list[ActivityRecord]) -> list[ActivityRecord]:
    return [record for record in records if record.status is ActivityStatus.COMPLETED]


def _awaiting_inbox_check(state: CaseState) -> bool:
    faxes = _pcp_records(state, ActivityKind.SEND_FAX)
    polls = _completed(_pcp_records(state, ActivityKind.EXTRACT_ORDER))
    return (
        bool(faxes)
        and faxes[-1].status is ActivityStatus.COMPLETED
        and len(polls) < len(_completed(faxes))
    )


def _poll_due_at(state: CaseState, cfg: PolicyConfig) -> datetime | None:
    last_fax = _pcp_records(state, ActivityKind.SEND_FAX)[-1]
    if last_fax.finished_at is None:
        return None
    return BusinessCalendar.from_policy(cfg).add_business_days(
        last_fax.finished_at, cfg.order.receipt_confirmation_business_days, CounterpartyKind.PCP
    )


def _nudges_sent(state: CaseState) -> int:
    return state.order.fax_sends - 1


def _nudge_due_at(state: CaseState, cfg: PolicyConfig) -> datetime | None:
    steps = cfg.order.follow_up_schedule_business_days
    requested_at = state.order.requested_at
    nudges = _nudges_sent(state)
    if state.order.status is not OrderStatus.REQUESTED or requested_at is None:
        return None
    if nudges >= len(steps):
        return None
    return BusinessCalendar.from_policy(cfg).add_business_days(
        requested_at, steps[nudges], CounterpartyKind.PCP
    )


def _decision(*payloads: ev.EventPayload) -> ev.RecordDecision:
    return ev.RecordDecision(workstream=Workstream.ORDER, payloads=payloads)


def _send_request(
    state: CaseState,
    cfg: PolicyConfig,
    template: str,
    on_sent: ev.OrderRequested | ev.OrderCorrectionRequested | ev.OrderFaxResent,
) -> ev.StartActivity:
    job = FaxJob(
        to_number=state.intake.pcp.phone,
        document_text=request_text(state, cfg, template),
        on_sent=on_sent,
    )
    return start_job(state, Workstream.ORDER, fax_subject(PCP_TARGET), job)


def _request(state: CaseState, now: datetime, cfg: PolicyConfig) -> list[ev.Command]:
    sent = ev.OrderRequested(follow_up_due=())
    return [_send_request(state, cfg, cfg.order.request_fax_template, sent)]


def _poll_inbox(state: CaseState, now: datetime, cfg: PolicyConfig) -> list[ev.Command]:
    due = _poll_due_at(state, cfg)
    if due is None or now < due:
        return []
    poll = ev.StartActivity(
        workstream=Workstream.ORDER,
        key=next_activity_key(state, INBOX_SUBJECT),
        kind=INBOX_SUBJECT.kind,
        target_id=INBOX_SUBJECT.target_id,
        input={},
    )
    return [poll]


def _chase(state: CaseState, now: datetime, cfg: PolicyConfig) -> list[ev.Command]:
    due = _nudge_due_at(state, cfg)
    if due is None:
        return _escalate(state, now, cfg, EscalationReason.ORDER_STALLED)
    if now < due:
        return []
    step = cfg.order.follow_up_schedule_business_days[_nudges_sent(state)]
    sent = ev.OrderFaxResent(reason=NUDGE_REASON.format(step=step))
    return [_send_request(state, cfg, cfg.order.request_fax_template, sent)]


def _check_inbox(state: CaseState, now: datetime, cfg: PolicyConfig) -> list[ev.Command]:
    if _awaiting_inbox_check(state):
        return _poll_inbox(state, now, cfg)
    return _chase(state, now, cfg)


def _validate(state: CaseState, now: datetime, cfg: PolicyConfig) -> list[ev.Command]:
    text = state.order.last_document_text or ""
    defects = order_defects(text, state.intake, cfg)
    if not defects:
        return [_decision(ev.OrderValidated(documentation=NO_CRITERIA))]
    return [_decision(ev.OrderDefectsFound(defects=defects, missing_criteria=()))]


def _correct(state: CaseState, now: datetime, cfg: PolicyConfig) -> list[ev.Command]:
    if state.order.correction_rounds >= cfg.order.max_correction_rounds:
        return _escalate(state, now, cfg, EscalationReason.ORDER_INVALID_UNRESOLVED)
    kind = (
        CorrectionKind.CLARIFICATION
        if OrderDefect.HCPCS_MISMATCH in state.order.defects
        else CorrectionKind.CORRECTION
    )
    sent = ev.OrderCorrectionRequested(round=state.order.correction_rounds + 1, kind=kind)
    return [_send_request(state, cfg, cfg.order.correction_fax_template, sent)]


def _escalate(
    state: CaseState, now: datetime, cfg: PolicyConfig, reason: EscalationReason
) -> list[ev.Command]:
    return [_decision(build_escalation(reason, EscalationContext(state, now, cfg)))]


HANDLERS = {
    OrderStatus.NOT_STARTED: _request,
    OrderStatus.REQUESTED: _check_inbox,
    OrderStatus.AWAITING: _check_inbox,
    OrderStatus.RECEIVED: _validate,
    OrderStatus.DEFECTIVE: _correct,
}


def reconcile(state: CaseState, now: datetime, cfg: PolicyConfig) -> list[ev.Command]:
    handler = HANDLERS.get(state.order.status)
    return handler(state, now, cfg) if handler else []


def pending_wakes(state: CaseState, cfg: PolicyConfig) -> list[Wake]:
    if state.order.status not in (OrderStatus.REQUESTED, OrderStatus.AWAITING):
        return []
    if _awaiting_inbox_check(state):
        due = _poll_due_at(state, cfg)
        return [] if due is None else [Wake(due, CHECK_WAKE_SUBJECT)]
    nudge_due = _nudge_due_at(state, cfg)
    return [] if nudge_due is None else [Wake(nudge_due, NUDGE_WAKE_SUBJECT)]
