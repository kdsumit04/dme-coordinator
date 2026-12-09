from collections.abc import Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from datetime import datetime
from functools import reduce, singledispatch
from types import MappingProxyType
from typing import Any

from pydantic import JsonValue

from dme.domain import events as ev
from dme.domain.ids import ActivityKey, CaseId, EscalationId, SupplierId, activity_key, case_ref
from dme.domain.models import (
    ESCALATING_INTENTS,
    ORDER_STALLING_REASONS,
    QUALIFY_PURPOSES,
    REPLY_MILESTONES,
    SIM_COUNTERPARTY_ROLE,
    TERMINAL_ACTIVITY_STATUSES,
    ActivityKind,
    ActivityStatus,
    ActivitySubject,
    Answer,
    CallOutcome,
    CallPurpose,
    CaseStatus,
    Checkpoint,
    DeliveryWindow,
    DomainModel,
    EscalationReason,
    EscalationStatus,
    FulfillmentStatus,
    Intake,
    Intent,
    Milestone,
    OrderDefect,
    OrderStatus,
    PatientStatus,
    ResolutionAction,
    Severity,
    SupplierContactStatus,
    SupplierField,
    SupplierPromise,
    Turn,
    Workstream,
)
from dme.domain.transitions import (
    ESCALATION_TRANSITIONS,
    FULFILLMENT_TRANSITIONS,
    ORDER_TRANSITIONS,
    PATIENT_TRANSITIONS,
    SUPPLIER_CONTACT_TRANSITIONS,
    transition,
)

NEVER_CONNECTED_OUTCOMES = frozenset(
    {
        CallOutcome.NO_ANSWER,
        CallOutcome.BUSY,
        CallOutcome.VOICEMAIL,
        CallOutcome.DISCONNECTED,
        CallOutcome.IVR_DEAD_END,
    }
)
RESCHEDULABLE = frozenset({FulfillmentStatus.WINDOW_PROPOSED, FulfillmentStatus.DELIVERY_SCHEDULED})


class InconsistentEvent(Exception):
    pass


# A hang-up with a transcript (WRONG_NUMBER) means the agent spoke to a live line.
def commit_call_may_have_connected(outcome: CallOutcome, transcript: Sequence[Turn]) -> bool:
    if outcome is CallOutcome.DISCONNECTED:
        return bool(transcript)
    return outcome not in NEVER_CONNECTED_OUTCOMES


@dataclass(frozen=True, slots=True)
class ActivityRecord:
    kind: ActivityKind
    target_id: str
    status: ActivityStatus
    requested_at: datetime
    input: Mapping[str, JsonValue]
    finished_at: datetime | None = None
    retryable: bool | None = None


@dataclass(frozen=True, slots=True)
class SupplierContactState:
    status: SupplierContactStatus = SupplierContactStatus.UNTRIED
    qualify_attempts: int = 0
    commit_attempts: int = 0
    clarification_calls: int = 0
    retry_not_before: datetime | None = None
    last_answers: Mapping[SupplierField, Answer] = field(
        default_factory=lambda: MappingProxyType({})
    )
    verified_at: datetime | None = None
    disputed_fields: tuple[SupplierField, ...] = ()
    referral_possibly_placed: bool = False
    missed_checkpoints: int = 0
    promise: SupplierPromise | None = None
    committed_at: datetime | None = None
    fax_number: str | None = None

    @property
    def promised_business_days(self) -> int:
        return self.promise.within_business_days if self.promise else 0


@dataclass(frozen=True, slots=True)
class SourcingState:
    selected_supplier_id: SupplierId | None = None
    standby_ids: tuple[SupplierId, ...] = ()
    committed_supplier_id: SupplierId | None = None
    defaults_count: int = 0


@dataclass(frozen=True, slots=True)
class OrderState:
    status: OrderStatus = OrderStatus.NOT_STARTED
    requested_at: datetime | None = None
    follow_up_due: tuple[datetime, ...] = ()
    follow_ups_made: int = 0
    fax_sends: int = 0
    receipt_confirmed_by: str | None = None
    correction_rounds: int = 0
    defects: tuple[OrderDefect, ...] = ()
    missing_criteria: tuple[str, ...] = ()
    last_document_text: str | None = None


@dataclass(frozen=True, slots=True)
class FulfillmentState:
    status: FulfillmentStatus = FulfillmentStatus.BLOCKED
    supplier_id: SupplierId | None = None
    handoff_sent_at: datetime | None = None
    billing_line: str | None = None
    proposed_window: DeliveryWindow | None = None
    scheduled_window: DeliveryWindow | None = None
    patient_confirmed_delivery: bool = False
    proof_of_delivery: bool = False
    missed_checkpoints: tuple[Checkpoint, ...] = ()


@dataclass(frozen=True, slots=True)
class PatientState:
    status: PatientStatus = PatientStatus.IDLE
    awaiting_since: datetime | None = None
    awaiting_milestone: Milestone | None = None
    messages_sent: int = 0
    identity_confirmed_call_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class EscalationState:
    reason: EscalationReason
    severity: Severity
    blocked_workstreams: tuple[Workstream, ...]
    allowed_actions: tuple[ResolutionAction, ...]
    raised_at: datetime
    due_by: datetime
    status: EscalationStatus = EscalationStatus.OPEN
    resolution_action: ResolutionAction | None = None


@dataclass(frozen=True, slots=True)
class CaseState:
    case_id: CaseId
    case_ref: str
    intake: Intake
    version: int
    closed_by_action: ResolutionAction | None = None
    suspended: bool = False
    activities: dict[ActivityKey, ActivityRecord] = field(default_factory=dict)
    suppliers: dict[SupplierId, SupplierContactState] = field(default_factory=dict)
    sourcing: SourcingState = SourcingState()
    order: OrderState = OrderState()
    fulfillment: FulfillmentState = FulfillmentState()
    patient: PatientState = PatientState()
    escalations: dict[EscalationId, EscalationState] = field(default_factory=dict)
    production_llm_cost_usd: float = 0.0


def in_flight(state: CaseState) -> tuple[ActivityKey, ...]:
    return tuple(
        key for key, record in state.activities.items() if record.status is ActivityStatus.REQUESTED
    )


def next_activity_key(state: CaseState, subject: ActivitySubject) -> ActivityKey:
    finished = sum(
        1
        for record in state.activities.values()
        if record.kind is subject.kind
        and record.target_id == subject.target_id
        and record.status in TERMINAL_ACTIVITY_STATUSES
    )
    return activity_key(state.case_id, subject, finished)


def derive_case_status(
    state: CaseState, now: datetime, next_wake_at: datetime | None
) -> CaseStatus:
    if state.fulfillment.status is FulfillmentStatus.DELIVERED:
        return CaseStatus.COMPLETED
    if state.closed_by_action is not None:
        return CaseStatus.CLOSED
    if any(e.status is EscalationStatus.OPEN for e in state.escalations.values()):
        return CaseStatus.ESCALATED
    if in_flight(state) or (next_wake_at is not None and next_wake_at <= now):
        return CaseStatus.ACTIVE
    return CaseStatus.WAITING


def _contact(state: CaseState, supplier_id: SupplierId) -> SupplierContactState:
    return state.suppliers.get(supplier_id, SupplierContactState())


def _update_contact(state: CaseState, supplier_id: SupplierId, **changes: Any) -> CaseState:
    updated = replace(_contact(state, supplier_id), **changes)
    return replace(state, suppliers={**state.suppliers, supplier_id: updated})


def _move_contact(
    state: CaseState, supplier_id: SupplierId, target: SupplierContactStatus, **changes: Any
) -> CaseState:
    current = _contact(state, supplier_id).status
    moved = transition(SUPPLIER_CONTACT_TRANSITIONS, current, target)
    return _update_contact(state, supplier_id, status=moved, **changes)


def _move_order(state: CaseState, target: OrderStatus, **changes: Any) -> CaseState:
    moved = transition(ORDER_TRANSITIONS, state.order.status, target)
    return replace(state, order=replace(state.order, status=moved, **changes))


def _move_fulfillment(state: CaseState, target: FulfillmentStatus, **changes: Any) -> CaseState:
    moved = transition(FULFILLMENT_TRANSITIONS, state.fulfillment.status, target)
    return replace(state, fulfillment=replace(state.fulfillment, status=moved, **changes))


def _move_patient(state: CaseState, target: PatientStatus, **changes: Any) -> CaseState:
    moved = transition(PATIENT_TRANSITIONS, state.patient.status, target)
    return replace(state, patient=replace(state.patient, status=moved, **changes))


def _read_only_copy[K, V](mapping: Mapping[K, V]) -> Mapping[K, V]:
    return MappingProxyType(deepcopy(dict(mapping)))


def _purpose_of(record: ActivityRecord) -> CallPurpose | None:
    if record.kind is not ActivityKind.PLACE_CALL:
        return None
    purpose = record.input.get("purpose")
    return CallPurpose(purpose) if isinstance(purpose, str) else None


def _in_flight_record(state: CaseState, key: ActivityKey) -> ActivityRecord:
    record = state.activities.get(key)
    if record is None or record.status is not ActivityStatus.REQUESTED:
        raise InconsistentEvent(f"activity {key} is not in flight")
    return record


def _finish_activity(state: CaseState, key: ActivityKey, **changes: Any) -> CaseState:
    record = _in_flight_record(state, key)
    return replace(state, activities={**state.activities, key: replace(record, **changes)})


@singledispatch
def _on(payload: DomainModel, state: CaseState, at: datetime) -> CaseState:
    raise InconsistentEvent(f"no handler for {type(payload).__name__}")


def _ignore(payload: DomainModel, state: CaseState, at: datetime) -> CaseState:
    return state


for _informational in (
    ev.PhiDisclosureViolation,
    ev.OrderExtracted,
    ev.PatientReplyReceived,
    ev.BillingCodeMismatch,
):
    _on.register(_informational)(_ignore)


@_on.register
def _(payload: ev.CaseOpened, state: CaseState, at: datetime) -> CaseState:
    raise InconsistentEvent("case is already open")


@_on.register
def _(payload: ev.CaseClosed, state: CaseState, at: datetime) -> CaseState:
    return replace(state, closed_by_action=payload.action)


@_on.register
def _(payload: ev.CaseSuspended, state: CaseState, at: datetime) -> CaseState:
    return _move_patient(replace(state, suspended=True), PatientStatus.SUSPENDED)


@_on.register
def _(payload: ev.ActivityRequested, state: CaseState, at: datetime) -> CaseState:
    if state.closed_by_action is not None:
        raise InconsistentEvent("no new activity may be requested after CaseClosed")
    if payload.activity_key in state.activities:
        raise InconsistentEvent(f"activity {payload.activity_key} was already requested")
    expected_prefix = f"{state.case_id}:{payload.kind.value}:{payload.target_id}:"
    if not payload.activity_key.startswith(expected_prefix):
        raise InconsistentEvent(f"activity key {payload.activity_key} must start {expected_prefix}")
    record = ActivityRecord(
        payload.kind,
        payload.target_id,
        ActivityStatus.REQUESTED,
        at,
        _read_only_copy(payload.input),
    )
    state = replace(state, activities={**state.activities, payload.activity_key: record})
    return _enter_call(state, record)


def _enter_call(state: CaseState, record: ActivityRecord) -> CaseState:
    supplier_id = SupplierId(record.target_id)
    purpose = _purpose_of(record)
    if purpose in QUALIFY_PURPOSES:
        return _move_contact(
            state, supplier_id, SupplierContactStatus.CALLING, retry_not_before=None
        )
    if purpose is CallPurpose.COMMIT:
        return _move_contact(
            state, supplier_id, SupplierContactStatus.COMMIT_CALLING, retry_not_before=None
        )
    return state


@_on.register
def _(payload: ev.ActivityCompleted, state: CaseState, at: datetime) -> CaseState:
    return _finish_activity(
        state, payload.activity_key, status=ActivityStatus.COMPLETED, finished_at=at
    )


@_on.register
def _(payload: ev.ActivityFailed, state: CaseState, at: datetime) -> CaseState:
    record = _in_flight_record(state, payload.activity_key)
    state = _finish_activity(
        state,
        payload.activity_key,
        status=ActivityStatus.FAILED,
        finished_at=at,
        retryable=payload.retryable,
    )
    # D7: a failed call retries like an abandoned one
    return _abandon_call(state, record)


@_on.register
def _(payload: ev.ActivityAbandoned, state: CaseState, at: datetime) -> CaseState:
    record = _in_flight_record(state, payload.activity_key)
    state = _finish_activity(
        state, payload.activity_key, status=ActivityStatus.ABANDONED, finished_at=at
    )
    return _abandon_call(state, record)


def _abandon_call(state: CaseState, record: ActivityRecord) -> CaseState:
    supplier_id = SupplierId(record.target_id)
    purpose = _purpose_of(record)
    if purpose in QUALIFY_PURPOSES:
        return _move_contact(state, supplier_id, SupplierContactStatus.RETRY_SCHEDULED)
    if purpose is CallPurpose.COMMIT:
        return _move_contact(
            state, supplier_id, SupplierContactStatus.COMMIT_RETRY, referral_possibly_placed=True
        )
    return state


@_on.register
def _(payload: ev.CallCompleted, state: CaseState, at: datetime) -> CaseState:
    supplier_id = SupplierId(payload.counterparty_id)
    contact = _contact(state, supplier_id)
    if payload.purpose in QUALIFY_PURPOSES:
        clarifications = contact.clarification_calls + (payload.purpose is CallPurpose.CLARIFY)
        state = _update_contact(
            state,
            supplier_id,
            qualify_attempts=max(contact.qualify_attempts, payload.attempt_no),
            clarification_calls=clarifications,
        )
        if payload.outcome is CallOutcome.CONNECTED_PARTIAL:
            # D15: a partial call is extracted first; the follow-up waits for its retry time
            return _update_contact(state, supplier_id, retry_not_before=payload.retry_not_before)
        return _schedule_retry(state, payload, SupplierContactStatus.RETRY_SCHEDULED)
    if payload.purpose is CallPurpose.COMMIT:
        state = _update_contact(
            state,
            supplier_id,
            commit_attempts=max(contact.commit_attempts, payload.attempt_no),
        )
        if commit_call_may_have_connected(payload.outcome, payload.transcript):
            # D13: a connected commit call is extracted before any retry moves the contact
            return _update_contact(state, supplier_id, retry_not_before=payload.retry_not_before)
        return _schedule_retry(state, payload, SupplierContactStatus.COMMIT_RETRY)
    return state


def _schedule_retry(
    state: CaseState, payload: ev.CallCompleted, retry_status: SupplierContactStatus
) -> CaseState:
    if payload.retry_not_before is None:
        return state
    supplier_id = SupplierId(payload.counterparty_id)
    return _move_contact(
        state, supplier_id, retry_status, retry_not_before=payload.retry_not_before
    )


@_on.register
def _(payload: ev.SupplierAnswersExtracted, state: CaseState, at: datetime) -> CaseState:
    return _update_contact(
        state, payload.supplier_id, last_answers=_read_only_copy(payload.answers)
    )


DECLINED_REASON_PREFIX = "referral declined"
STOCK_REASON_PREFIX = "stock not available at commit"
VERIFIED_DECLINE_REASON_PREFIXES = (DECLINED_REASON_PREFIX, STOCK_REASON_PREFIX)
UNCONFIRMED_REASON_PREFIX = "acceptance never verified"
STOCK_DENIED_REASON_PREFIX = "stock denied while a referral may exist"
STANDING_REFERRAL_REASON_PREFIXES = (UNCONFIRMED_REASON_PREFIX, STOCK_DENIED_REASON_PREFIX)

SIMPLE_CONTACT_MOVES: dict[type[ev.SupplierSubjectPayload], SupplierContactStatus] = {
    ev.SupplierQualified: SupplierContactStatus.QUALIFIED,
    ev.SupplierDisqualified: SupplierContactStatus.DISQUALIFIED,
    ev.SupplierNeedsClarification: SupplierContactStatus.NEEDS_CLARIFICATION,
    ev.SupplierUnreachable: SupplierContactStatus.UNREACHABLE,
    ev.SupplierSkipped: SupplierContactStatus.SKIPPED,
}


def _move_to_mapped_status(
    payload: ev.SupplierSubjectPayload, state: CaseState, at: datetime
) -> CaseState:
    return _move_contact(state, payload.supplier_id, SIMPLE_CONTACT_MOVES[type(payload)])


for _supplier_event in SIMPLE_CONTACT_MOVES:
    _on.register(_supplier_event)(_move_to_mapped_status)


@_on.register
def _(payload: ev.SupplierCommitFailed, state: CaseState, at: datetime) -> CaseState:
    declined = payload.reason.startswith(VERIFIED_DECLINE_REASON_PREFIXES)
    standing = payload.reason.startswith(STANDING_REFERRAL_REASON_PREFIXES)
    placed = _contact(state, payload.supplier_id).referral_possibly_placed
    return _move_contact(
        state,
        payload.supplier_id,
        SupplierContactStatus.COMMIT_FAILED,
        referral_possibly_placed=standing or (placed and not declined),
    )


@_on.register
def _(payload: ev.SupplierVerified, state: CaseState, at: datetime) -> CaseState:
    return _move_contact(
        state,
        payload.supplier_id,
        SupplierContactStatus.VERIFIED,
        verified_at=at,
        disputed_fields=(),
    )


@_on.register
def _(payload: ev.SupplierVerificationDisputed, state: CaseState, at: datetime) -> CaseState:
    return _move_contact(
        state,
        payload.supplier_id,
        SupplierContactStatus.DISPUTED,
        disputed_fields=payload.fields,
    )


@_on.register
def _(payload: ev.SupplierSelected, state: CaseState, at: datetime) -> CaseState:
    state = _move_contact(state, payload.supplier_id, SupplierContactStatus.SELECTED)
    sourcing = replace(
        state.sourcing,
        selected_supplier_id=payload.supplier_id,
        standby_ids=payload.standby_ids,
    )
    return replace(state, sourcing=sourcing)


@_on.register
def _(payload: ev.SupplierCommitted, state: CaseState, at: datetime) -> CaseState:
    state = _move_contact(
        state,
        payload.supplier_id,
        SupplierContactStatus.COMMITTED,
        promise=payload.promise,
        committed_at=at,
        fax_number=payload.fax_number,
        referral_possibly_placed=False,
    )
    sourcing = replace(state.sourcing, committed_supplier_id=payload.supplier_id)
    return replace(state, sourcing=sourcing)


@_on.register
def _(payload: ev.ReferralPossiblyPlaced, state: CaseState, at: datetime) -> CaseState:
    contact = _contact(state, payload.supplier_id)
    state = _update_contact(state, payload.supplier_id, referral_possibly_placed=True)
    if contact.status is not SupplierContactStatus.COMMIT_CALLING:
        return state
    return _move_contact(
        state,
        payload.supplier_id,
        SupplierContactStatus.COMMIT_RETRY,
        retry_not_before=contact.retry_not_before or at,
    )


@_on.register
def _(payload: ev.SupplierCheckpointMissed, state: CaseState, at: datetime) -> CaseState:
    missed = _contact(state, payload.supplier_id).missed_checkpoints + 1
    state = _update_contact(state, payload.supplier_id, missed_checkpoints=missed)
    fulfillment = replace(
        state.fulfillment,
        missed_checkpoints=(*state.fulfillment.missed_checkpoints, payload.checkpoint),
    )
    return replace(state, fulfillment=fulfillment)


@_on.register
def _(payload: ev.SupplierDefaulted, state: CaseState, at: datetime) -> CaseState:
    state = _move_contact(state, payload.supplier_id, SupplierContactStatus.DEFAULTED)
    sourcing = replace(
        state.sourcing,
        committed_supplier_id=None,
        selected_supplier_id=None,
        defaults_count=state.sourcing.defaults_count + 1,
    )
    state = replace(state, sourcing=sourcing)
    if state.fulfillment.status is FulfillmentStatus.BLOCKED:  # D18: fulfillment already BLOCKED
        return state
    blocked = transition(
        FULFILLMENT_TRANSITIONS, state.fulfillment.status, FulfillmentStatus.BLOCKED
    )
    return replace(state, fulfillment=FulfillmentState(status=blocked))


@_on.register
def _(payload: ev.OrderRequested, state: CaseState, at: datetime) -> CaseState:
    return _move_order(
        state,
        OrderStatus.REQUESTED,
        requested_at=at,
        follow_up_due=payload.follow_up_due,
        fax_sends=1,
    )


@_on.register
def _(payload: ev.OrderFaxResent, state: CaseState, at: datetime) -> CaseState:
    return _move_order(state, OrderStatus.REQUESTED, fax_sends=state.order.fax_sends + 1)


@_on.register
def _(payload: ev.OrderReceiptConfirmed, state: CaseState, at: datetime) -> CaseState:
    return _move_order(state, OrderStatus.AWAITING, receipt_confirmed_by=payload.confirmed_by)


@_on.register
def _(payload: ev.OrderFollowUpMade, state: CaseState, at: datetime) -> CaseState:
    return _move_order(state, OrderStatus.AWAITING, follow_ups_made=state.order.follow_ups_made + 1)


@_on.register
def _(payload: ev.OrderDocumentReceived, state: CaseState, at: datetime) -> CaseState:
    return _move_order(state, OrderStatus.RECEIVED, last_document_text=payload.document_text)


@_on.register
def _(payload: ev.OrderValidated, state: CaseState, at: datetime) -> CaseState:
    return _move_order(state, OrderStatus.VALID, defects=(), missing_criteria=())


@_on.register
def _(payload: ev.OrderDefectsFound, state: CaseState, at: datetime) -> CaseState:
    return _move_order(
        state,
        OrderStatus.DEFECTIVE,
        defects=payload.defects,
        missing_criteria=payload.missing_criteria,
    )


@_on.register
def _(payload: ev.OrderCorrectionRequested, state: CaseState, at: datetime) -> CaseState:
    return _move_order(state, OrderStatus.AWAITING, correction_rounds=payload.round)


@_on.register
def _(payload: ev.HandoffSent, state: CaseState, at: datetime) -> CaseState:
    return _move_fulfillment(
        state,
        FulfillmentStatus.HANDOFF_SENT,
        supplier_id=payload.supplier_id,
        handoff_sent_at=at,
    )


@_on.register
def _(payload: ev.HandoffConfirmed, state: CaseState, at: datetime) -> CaseState:
    return _move_fulfillment(
        state, FulfillmentStatus.HANDOFF_CONFIRMED, billing_line=payload.billing_line
    )


@_on.register
def _(payload: ev.DeliveryWindowProposed, state: CaseState, at: datetime) -> CaseState:
    return _move_fulfillment(
        state, FulfillmentStatus.WINDOW_PROPOSED, proposed_window=payload.window
    )


@_on.register
def _(payload: ev.DeliveryScheduled, state: CaseState, at: datetime) -> CaseState:
    return _move_fulfillment(
        state, FulfillmentStatus.DELIVERY_SCHEDULED, scheduled_window=payload.window
    )


@_on.register
def _(payload: ev.DeliveryConfirmedByPatient, state: CaseState, at: datetime) -> CaseState:
    return replace(state, fulfillment=replace(state.fulfillment, patient_confirmed_delivery=True))


@_on.register
def _(payload: ev.ProofOfDeliveryReceived, state: CaseState, at: datetime) -> CaseState:
    return replace(state, fulfillment=replace(state.fulfillment, proof_of_delivery=True))


@_on.register
def _(payload: ev.DeliveryCompleted, state: CaseState, at: datetime) -> CaseState:
    return _move_fulfillment(state, FulfillmentStatus.DELIVERED)


@_on.register
def _(payload: ev.IdentityConfirmed, state: CaseState, at: datetime) -> CaseState:
    confirmed = (*state.patient.identity_confirmed_call_ids, payload.call_id)
    return replace(state, patient=replace(state.patient, identity_confirmed_call_ids=confirmed))


@_on.register
def _(payload: ev.PatientMessageSent, state: CaseState, at: datetime) -> CaseState:
    sent = state.patient.messages_sent + 1
    if payload.milestone not in REPLY_MILESTONES:
        return replace(state, patient=replace(state.patient, messages_sent=sent))
    return _move_patient(
        state,
        PatientStatus.AWAITING_REPLY,
        messages_sent=sent,
        awaiting_since=at,
        awaiting_milestone=payload.milestone,
    )


@_on.register
def _(payload: ev.PatientReplyClassified, state: CaseState, at: datetime) -> CaseState:
    intents = set(payload.intents)
    if Intent.RESCHEDULE in intents and state.fulfillment.status in RESCHEDULABLE:
        state = _move_fulfillment(
            state,
            FulfillmentStatus.HANDOFF_CONFIRMED,
            proposed_window=None,
            scheduled_window=None,
        )
    if state.patient.status is PatientStatus.AWAITING_REPLY and not intents & ESCALATING_INTENTS:
        return _move_patient(
            state, PatientStatus.IDLE, awaiting_since=None, awaiting_milestone=None
        )
    return state


PATIENT_ESCALATION_TARGETS = {
    EscalationReason.PATIENT_UNREACHABLE: PatientStatus.UNREACHABLE,
    EscalationReason.PATIENT_NEEDS_HUMAN: PatientStatus.NEEDS_HUMAN,
    EscalationReason.CLINICAL_CONCERN: PatientStatus.NEEDS_HUMAN,
}


@_on.register
def _(payload: ev.EscalationRaised, state: CaseState, at: datetime) -> CaseState:
    existing = state.escalations.get(payload.escalation_id)
    if existing is not None:
        transition(ESCALATION_TRANSITIONS, existing.status, EscalationStatus.OPEN)
    record = EscalationState(
        reason=payload.reason,
        severity=payload.severity,
        blocked_workstreams=payload.blocked_workstreams,
        allowed_actions=payload.allowed_actions,
        raised_at=at,
        due_by=payload.due_by,
    )
    state = replace(state, escalations={**state.escalations, payload.escalation_id: record})
    if payload.reason in ORDER_STALLING_REASONS and state.order.status is not OrderStatus.STALLED:
        state = _move_order(state, OrderStatus.STALLED)
    patient_target = PATIENT_ESCALATION_TARGETS.get(payload.reason)
    if patient_target is None or state.patient.status is patient_target:
        return state
    return _move_patient(state, patient_target)


@_on.register
def _(payload: ev.EscalationResolved, state: CaseState, at: datetime) -> CaseState:
    escalation = state.escalations.get(payload.escalation_id)
    if escalation is None:
        raise InconsistentEvent(f"unknown escalation {payload.escalation_id}")
    resolved = replace(
        escalation,
        status=transition(ESCALATION_TRANSITIONS, escalation.status, EscalationStatus.RESOLVED),
        resolution_action=payload.action,
    )
    if payload.action not in escalation.allowed_actions:
        raise InconsistentEvent(
            f"{payload.action} is not allowed for escalation {payload.escalation_id}"
        )
    state = replace(state, escalations={**state.escalations, payload.escalation_id: resolved})
    return _apply_resolution(state, payload.action)


def _apply_resolution(state: CaseState, action: ResolutionAction) -> CaseState:
    if action is ResolutionAction.RESUME_FOLLOW_UP:
        return _move_order(state, OrderStatus.AWAITING)
    if action in {ResolutionAction.PROVIDE_ALTERNATE_CONTACT, ResolutionAction.RESUME_CONTACT}:
        return _move_patient(state, PatientStatus.AWAITING_REPLY)
    if (
        action is ResolutionAction.HUMAN_SPOKE_WITH_PATIENT
        and state.patient.status is PatientStatus.NEEDS_HUMAN
    ):
        return _move_patient(state, PatientStatus.IDLE)
    return state


def _production_cost(event: ev.Event) -> float:
    if event.llm is None or event.llm.role == SIM_COUNTERPARTY_ROLE:
        return 0.0
    return event.llm.cost_usd


ACTIVITY_PAYLOADS = (
    ev.ActivityRequested,
    ev.ActivityCompleted,
    ev.ActivityFailed,
    ev.ActivityAbandoned,
)


def _require_matching_envelope_key(event: ev.Event) -> None:
    payload = event.payload
    if not isinstance(payload, ACTIVITY_PAYLOADS) or event.activity_key is None:
        return
    if event.activity_key != payload.activity_key:
        raise InconsistentEvent(
            f"{event.event_id}: envelope key {event.activity_key} != payload key"
            f" {payload.activity_key}"
        )


def apply(state: CaseState, event: ev.Event) -> CaseState:
    if event.case_id != state.case_id or event.seq != state.version + 1:
        raise InconsistentEvent(
            f"event {event.event_id} does not follow {state.case_id}:{state.version}"
        )
    _require_matching_envelope_key(event)
    try:
        advanced = _on(event.payload, state, event.occurred_at)
    except ValueError as error:
        raise InconsistentEvent(f"{event.event_id}: {error}") from error
    return replace(
        advanced,
        version=event.seq,
        production_llm_cost_usd=advanced.production_llm_cost_usd + _production_cost(event),
    )


def _open_case(first: ev.Event) -> CaseState:
    payload = first.payload
    if not isinstance(payload, ev.CaseOpened) or first.seq != 1:
        raise InconsistentEvent("a case log must start with CaseOpened at seq 1")
    if payload.case_ref != case_ref(first.case_id):
        raise InconsistentEvent(f"case_ref {payload.case_ref} does not match the case id")
    return CaseState(
        case_id=first.case_id,
        case_ref=payload.case_ref,
        intake=payload.intake,
        version=first.seq,
        production_llm_cost_usd=_production_cost(first),
    )


def fold(events: Iterable[ev.Event]) -> CaseState:
    iterator = iter(events)
    first = next(iterator, None)
    if first is None:
        raise InconsistentEvent("cannot fold an empty event log")
    return reduce(apply, iterator, _open_case(first))
