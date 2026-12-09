from collections.abc import Callable
from dataclasses import dataclass, replace

import pytest

from dme.domain import events as ev
from dme.domain.ids import ActivityKey, EscalationId, SupplierId
from dme.domain.models import (
    ActivityKind,
    DomainModel,
    EscalationReason,
    EscalationStatus,
    FulfillmentStatus,
    Milestone,
    OrderStatus,
    PatientStatus,
    ResolutionAction,
    Severity,
    SupplierContactStatus,
    Workstream,
)
from dme.domain.state import (
    CaseState,
    EscalationState,
    FulfillmentState,
    OrderState,
    PatientState,
    SupplierContactState,
    apply,
    fold,
)
from dme.domain.transitions import IllegalTransition
from tests.unit.domain import full_gauntlet_trace as trace
from tests.unit.domain.event_samples import LATER, NOON, WINDOW

SUPPLIER = SupplierId("s1")
ESCALATION = EscalationId("esc-1")
C = SupplierContactStatus
O = OrderStatus  # noqa: E741
F = FulfillmentStatus
P = PatientStatus
Modifier = Callable[[CaseState], CaseState]


def contact(status: SupplierContactStatus) -> Modifier:
    return lambda s: replace(s, suppliers={SUPPLIER: SupplierContactState(status=status)})


def order(status: OrderStatus) -> Modifier:
    return lambda s: replace(s, order=OrderState(status=status))


def fulfillment(status: FulfillmentStatus) -> Modifier:
    return lambda s: replace(s, fulfillment=FulfillmentState(status=status))


def patient(status: PatientStatus) -> Modifier:
    return lambda s: replace(s, patient=PatientState(status=status))


def escalation(status: EscalationStatus) -> Modifier:
    record = EscalationState(
        reason=EscalationReason.ORDER_STALLED,
        severity=Severity.HIGH,
        blocked_workstreams=(),
        allowed_actions=tuple(ResolutionAction),
        raised_at=NOON,
        due_by=LATER,
        status=status,
    )
    return lambda s: replace(s, escalations={ESCALATION: record})


def both(first: Modifier, second: Modifier) -> Modifier:
    return lambda s: second(first(s))


def raised(reason: EscalationReason) -> ev.EscalationRaised:
    return ev.EscalationRaised(
        escalation_id=EscalationId("esc-new"),
        reason=reason,
        severity=Severity.HIGH,
        blocked_workstreams=(Workstream.ORDER,),
        summary="s",
        cited_event_ids=(),
        allowed_actions=(),
        due_by=LATER,
    )


def requested(purpose: str) -> ev.ActivityRequested:
    return ev.ActivityRequested(
        activity_key=ActivityKey(f"{trace.CASE_ID}:place_call:{SUPPLIER}:0"),
        kind=ActivityKind.PLACE_CALL,
        target_id=SUPPLIER,
        input={"purpose": purpose},
    )


@dataclass(frozen=True)
class IllegalCase:
    payload: DomainModel
    prepare: Modifier


S = SUPPLIER
ILLEGAL_CASES = {
    "SupplierQualified": IllegalCase(ev.SupplierQualified(supplier_id=S), contact(C.UNTRIED)),
    "SupplierDisqualified": IllegalCase(
        ev.SupplierDisqualified(supplier_id=S, reason="r", quote="q"), contact(C.UNTRIED)
    ),
    "SupplierNeedsClarification": IllegalCase(
        ev.SupplierNeedsClarification(supplier_id=S, fields=()), contact(C.UNTRIED)
    ),
    "SupplierUnreachable": IllegalCase(ev.SupplierUnreachable(supplier_id=S), contact(C.UNTRIED)),
    "SupplierSkipped": IllegalCase(
        ev.SupplierSkipped(supplier_id=S, reason="SOURCING_COMPLETE"),  # type: ignore[arg-type]
        contact(C.QUALIFIED),
    ),
    "SupplierCommitFailed": IllegalCase(
        ev.SupplierCommitFailed(supplier_id=S, reason="r"), contact(C.UNTRIED)
    ),
    "SupplierVerified": IllegalCase(ev.SupplierVerified(supplier_id=S), contact(C.UNTRIED)),
    "SupplierVerificationDisputed": IllegalCase(
        ev.SupplierVerificationDisputed(supplier_id=S, fields=()), contact(C.UNTRIED)
    ),
    "SupplierSelected": IllegalCase(
        ev.SupplierSelected(supplier_id=S, rank_explanation="r", standby_ids=()), contact(C.UNTRIED)
    ),
    "SupplierCommitted": IllegalCase(
        ev.SupplierCommitted(
            supplier_id=S,
            confirmation_ref="R",
            promise=trace.SupplierPromise(text="t", within_business_days=1),
            required_docs=(),
            fax_number="f",
        ),
        contact(C.UNTRIED),
    ),
    "SupplierDefaulted": IllegalCase(
        ev.SupplierDefaulted(supplier_id=S, reason="r"), contact(C.UNTRIED)
    ),
    "ActivityRequested-qualify": IllegalCase(requested("QUALIFY"), contact(C.QUALIFIED)),
    "ActivityRequested-commit": IllegalCase(requested("COMMIT"), contact(C.UNTRIED)),
    "OrderRequested": IllegalCase(ev.OrderRequested(follow_up_due=()), order(O.AWAITING)),
    "OrderFaxResent": IllegalCase(ev.OrderFaxResent(reason="r"), order(O.AWAITING)),
    "OrderReceiptConfirmed": IllegalCase(
        ev.OrderReceiptConfirmed(confirmed_by="m"), order(O.NOT_STARTED)
    ),
    "OrderFollowUpMade": IllegalCase(
        ev.OrderFollowUpMade(attempt=1, office_response="r"), order(O.NOT_STARTED)
    ),
    "OrderDocumentReceived": IllegalCase(
        ev.OrderDocumentReceived(provider_event_id="p", document_text="d"), order(O.NOT_STARTED)
    ),
    "OrderValidated": IllegalCase(
        ev.OrderValidated(documentation=trace.DocumentationDecision(verified_criteria=())),
        order(O.NOT_STARTED),
    ),
    "OrderDefectsFound": IllegalCase(
        ev.OrderDefectsFound(defects=(), missing_criteria=()), order(O.NOT_STARTED)
    ),
    "OrderCorrectionRequested": IllegalCase(
        ev.OrderCorrectionRequested(round=1, kind=trace.CorrectionKind.CORRECTION),
        order(O.NOT_STARTED),
    ),
    "EscalationRaised-order": IllegalCase(
        raised(EscalationReason.ORDER_STALLED), order(O.NOT_STARTED)
    ),
    "EscalationResolved-resume-follow-up": IllegalCase(
        ev.EscalationResolved(
            escalation_id=ESCALATION,
            action=ResolutionAction.RESUME_FOLLOW_UP,
            data={},
            note="",
            actor=trace.ENGINE,
        ),
        both(escalation(EscalationStatus.OPEN), order(O.VALID)),
    ),
    "EscalationResolved-twice": IllegalCase(
        ev.EscalationResolved(
            escalation_id=ESCALATION,
            action=ResolutionAction.CLOSE_CASE,
            data={},
            note="",
            actor=trace.ENGINE,
        ),
        escalation(EscalationStatus.RESOLVED),
    ),
    "HandoffSent": IllegalCase(ev.HandoffSent(supplier_id=S), fulfillment(F.DELIVERED)),
    "HandoffConfirmed": IllegalCase(ev.HandoffConfirmed(billing_line="b"), fulfillment(F.BLOCKED)),
    "DeliveryWindowProposed": IllegalCase(
        ev.DeliveryWindowProposed(window=WINDOW), fulfillment(F.BLOCKED)
    ),
    "DeliveryScheduled": IllegalCase(ev.DeliveryScheduled(window=WINDOW), fulfillment(F.BLOCKED)),
    "DeliveryCompleted": IllegalCase(ev.DeliveryCompleted(), fulfillment(F.BLOCKED)),
    "PatientMessageSent": IllegalCase(
        ev.PatientMessageSent(
            milestone=Milestone.DELIVERED, slots_hash="h", text="t", template_fallback=False
        ),
        patient(P.AWAITING_REPLY),
    ),
    "EscalationRaised-unreachable": IllegalCase(
        raised(EscalationReason.PATIENT_UNREACHABLE), patient(P.IDLE)
    ),
    "EscalationRaised-needs-human": IllegalCase(
        raised(EscalationReason.PATIENT_NEEDS_HUMAN), patient(P.IDLE)
    ),
}


@pytest.mark.parametrize("name", list(ILLEGAL_CASES))
def test_event_from_a_status_with_no_listed_edge_raises_illegal_transition(name: str) -> None:
    case = ILLEGAL_CASES[name]
    story = trace.Trace()
    story.decide(NOON, trace.opened_payload())
    story.decide(NOON, case.payload)  # type: ignore[arg-type]
    prepared = case.prepare(fold(story.events[:1]))

    with pytest.raises(IllegalTransition):
        apply(prepared, story.events[1])
