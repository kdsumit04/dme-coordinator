from datetime import UTC, datetime

from dme.domain import events as ev
from dme.domain.ids import ActivityKey, CallId, EscalationId, SupplierId
from dme.domain.models import (
    ActivityKind,
    Actor,
    ActorKind,
    Answer,
    AnswerDowngrade,
    AnswerValue,
    CallOutcome,
    CallPurpose,
    Checkpoint,
    CorrectionKind,
    DeliveryWindow,
    DocumentationDecision,
    EscalationReason,
    Intake,
    Intent,
    Milestone,
    OrderDefect,
    ResolutionAction,
    Severity,
    SkipReason,
    Speaker,
    SupplierField,
    SupplierPromise,
    Turn,
    Workstream,
)
from tests.unit.domain.full_gauntlet_trace import INTAKE

NOON = datetime(2026, 12, 14, 18, 0, tzinfo=UTC)
LATER = datetime(2026, 12, 15, 18, 0, tzinfo=UTC)
SUPPLIER = SupplierId("northside-careplus")
CALL = CallId("call-1")
KEY = ActivityKey("case-1:place_call:northside-careplus:0")
ESCALATION = EscalationId("esc-1")
ANSWER = Answer(
    value=AnswerValue.YES, detail="in stock", evidence_quote="we have it", evidence_turn=1
)
WINDOW = DeliveryWindow(start=NOON, end=LATER)
SUPPLIER_ID_ONLY: dict[str, SupplierId] = {"supplier_id": SUPPLIER}


def sample_payloads() -> list[ev.EventPayload]:
    return [
        ev.CaseOpened(intake=Intake.model_validate(INTAKE), case_ref="MM-ABC123"),
        ev.CaseClosed(action=ResolutionAction.CLOSE_CASE),
        ev.CaseSuspended(),
        ev.ActivityRequested(
            activity_key=KEY,
            kind=ActivityKind.PLACE_CALL,
            target_id=SUPPLIER,
            input={"purpose": "QUALIFY", "nested": {"n": 1}},
        ),
        ev.ActivityCompleted(activity_key=KEY),
        ev.ActivityFailed(activity_key=KEY, error_kind="TIMEOUT", retryable=True),
        ev.ActivityAbandoned(activity_key=KEY, reason="process_restart"),
        ev.CallCompleted(
            call_id=CALL,
            purpose=CallPurpose.QUALIFY,
            counterparty_id=SUPPLIER,
            attempt_no=1,
            outcome=CallOutcome.NO_ANSWER,
            transcript=(
                Turn(
                    index=0,
                    speaker=Speaker.AGENT,
                    text="Hello",
                    asks=(SupplierField.K0001_IN_STOCK,),
                ),
            ),
            retry_not_before=LATER,
        ),
        ev.PhiDisclosureViolation(call_id=CALL, kinds=("dob",)),
        ev.IdentityConfirmed(call_id=CALL),
        ev.SupplierAnswersExtracted(
            supplier_id=SUPPLIER,
            call_id=CALL,
            answers={SupplierField.K0001_IN_STOCK: ANSWER},
            downgrades=(AnswerDowngrade(field=SupplierField.DIRECT_LINE, reason="negated"),),
        ),
        ev.SupplierQualified(**SUPPLIER_ID_ONLY),
        ev.SupplierDisqualified(supplier_id=SUPPLIER, reason="no stock", quote="out of stock"),
        ev.SupplierNeedsClarification(
            supplier_id=SUPPLIER, fields=(SupplierField.DELIVERS_TO_PATIENT_ZIP,)
        ),
        ev.SupplierUnreachable(**SUPPLIER_ID_ONLY),
        ev.SupplierSkipped(supplier_id=SUPPLIER, reason=SkipReason.SOURCING_COMPLETE),
        ev.SupplierVerified(**SUPPLIER_ID_ONLY),
        ev.SupplierVerificationDisputed(
            supplier_id=SUPPLIER, fields=(SupplierField.K0001_IN_STOCK,)
        ),
        ev.SupplierSelected(
            supplier_id=SUPPLIER, rank_explanation="earliest", standby_ids=(SupplierId("b"),)
        ),
        ev.SupplierCommitted(
            supplier_id=SUPPLIER,
            confirmation_ref="REF-1",
            promise=SupplierPromise(text="within 1 business day", within_business_days=1),
            required_docs=("SWO",),
            fax_number="312-555-0111",
        ),
        ev.SupplierCommitFailed(supplier_id=SUPPLIER, reason="declined"),
        ev.ReferralPossiblyPlaced(**SUPPLIER_ID_ONLY),
        ev.SupplierCheckpointMissed(supplier_id=SUPPLIER, checkpoint=Checkpoint.DELIVERED_BY),
        ev.SupplierDefaulted(supplier_id=SUPPLIER, reason="missed 2"),
        ev.BillingCodeMismatch(supplier_id=SUPPLIER, stated="K0003"),
        ev.OrderRequested(follow_up_due=(NOON, LATER)),
        ev.OrderFaxResent(reason="not received"),
        ev.OrderReceiptConfirmed(confirmed_by="Maria"),
        ev.OrderFollowUpMade(attempt=1, office_response="soon"),
        ev.OrderDocumentReceived(provider_event_id="fax-1", document_text="SWO"),
        ev.OrderExtracted(
            fields={"hcpcs": "K0001"}, criteria_evidence={"A": ANSWER}, downgrades=("B",)
        ),
        ev.OrderValidated(documentation=DocumentationDecision(verified_criteria=("A", "B"))),
        ev.OrderDefectsFound(defects=(OrderDefect.HCPCS_MISMATCH,), missing_criteria=("B",)),
        ev.OrderCorrectionRequested(round=1, kind=CorrectionKind.CLARIFICATION),
        ev.HandoffSent(**SUPPLIER_ID_ONLY),
        ev.HandoffConfirmed(billing_line="K0001 RR KH"),
        ev.DeliveryWindowProposed(window=WINDOW),
        ev.DeliveryScheduled(window=WINDOW),
        ev.DeliveryConfirmedByPatient(),
        ev.ProofOfDeliveryReceived(),
        ev.DeliveryCompleted(),
        ev.PatientMessageSent(
            milestone=Milestone.WINDOW_PROPOSED,
            slots_hash="abc",
            text="hi {x}",
            template_fallback=False,
        ),
        ev.PatientReplyReceived(text="ok"),
        ev.PatientReplyClassified(
            intents=(Intent.CONFIRMS, Intent.QUESTION_COST), confidence=0.75, keyword_override=True
        ),
        ev.EscalationRaised(
            escalation_id=ESCALATION,
            reason=EscalationReason.ORDER_STALLED,
            severity=Severity.HIGH,
            blocked_workstreams=(Workstream.ORDER, Workstream.FULFILLMENT),
            summary="stalled",
            cited_event_ids=("case-1:3",),
            allowed_actions=(ResolutionAction.RESUME_FOLLOW_UP, ResolutionAction.CLOSE_CASE),
            due_by=LATER,
        ),
        ev.EscalationResolved(
            escalation_id=ESCALATION,
            action=ResolutionAction.RESUME_FOLLOW_UP,
            data={"k": ["v", 1]},
            note="ok",
            actor=Actor(kind=ActorKind.OPERATOR),
        ),
    ]
