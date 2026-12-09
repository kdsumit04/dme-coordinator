from typing import Annotated, Literal, Self, get_args

from pydantic import Field, JsonValue, model_validator

from dme.domain.ids import ActivityKey, CallId, CaseId, EscalationId, SupplierId
from dme.domain.models import (
    ActivityKind,
    Actor,
    Answer,
    AnswerDowngrade,
    CallOutcome,
    CallPurpose,
    Checkpoint,
    CorrectionKind,
    DeliveryWindow,
    DocumentationDecision,
    DomainModel,
    EscalationReason,
    Intake,
    Intent,
    LlmProvenance,
    Milestone,
    OrderDefect,
    ResolutionAction,
    Severity,
    SkipReason,
    SupplierField,
    SupplierPromise,
    Turn,
    UtcDatetime,
    Workstream,
)


class CaseOpened(DomainModel):
    type: Literal["CaseOpened"] = "CaseOpened"
    intake: Intake
    case_ref: str


class CaseClosed(DomainModel):
    type: Literal["CaseClosed"] = "CaseClosed"
    action: ResolutionAction


class CaseSuspended(DomainModel):
    type: Literal["CaseSuspended"] = "CaseSuspended"


class ActivityRequested(DomainModel):
    type: Literal["ActivityRequested"] = "ActivityRequested"
    activity_key: ActivityKey
    kind: ActivityKind
    target_id: str
    input: dict[str, JsonValue]


class ActivityCompleted(DomainModel):
    type: Literal["ActivityCompleted"] = "ActivityCompleted"
    activity_key: ActivityKey


class ActivityFailed(DomainModel):
    type: Literal["ActivityFailed"] = "ActivityFailed"
    activity_key: ActivityKey
    error_kind: str
    retryable: bool


class ActivityAbandoned(DomainModel):
    type: Literal["ActivityAbandoned"] = "ActivityAbandoned"
    activity_key: ActivityKey
    reason: str


class CallCompleted(DomainModel):
    type: Literal["CallCompleted"] = "CallCompleted"
    call_id: CallId
    purpose: CallPurpose
    counterparty_id: str
    attempt_no: int
    outcome: CallOutcome
    transcript: tuple[Turn, ...]
    retry_not_before: UtcDatetime | None = None


class PhiDisclosureViolation(DomainModel):
    type: Literal["PhiDisclosureViolation"] = "PhiDisclosureViolation"
    call_id: CallId
    kinds: tuple[str, ...]


class IdentityConfirmed(DomainModel):
    type: Literal["IdentityConfirmed"] = "IdentityConfirmed"
    call_id: CallId


class SupplierAnswersExtracted(DomainModel):
    type: Literal["SupplierAnswersExtracted"] = "SupplierAnswersExtracted"
    supplier_id: SupplierId
    call_id: CallId
    answers: dict[SupplierField, Answer]
    downgrades: tuple[AnswerDowngrade, ...]


class SupplierQualified(DomainModel):
    type: Literal["SupplierQualified"] = "SupplierQualified"
    supplier_id: SupplierId


class SupplierDisqualified(DomainModel):
    type: Literal["SupplierDisqualified"] = "SupplierDisqualified"
    supplier_id: SupplierId
    reason: str
    quote: str


class SupplierNeedsClarification(DomainModel):
    type: Literal["SupplierNeedsClarification"] = "SupplierNeedsClarification"
    supplier_id: SupplierId
    fields: tuple[SupplierField, ...]


class SupplierUnreachable(DomainModel):
    type: Literal["SupplierUnreachable"] = "SupplierUnreachable"
    supplier_id: SupplierId


class SupplierSkipped(DomainModel):
    type: Literal["SupplierSkipped"] = "SupplierSkipped"
    supplier_id: SupplierId
    reason: SkipReason


class SupplierVerified(DomainModel):
    type: Literal["SupplierVerified"] = "SupplierVerified"
    supplier_id: SupplierId


class SupplierVerificationDisputed(DomainModel):
    type: Literal["SupplierVerificationDisputed"] = "SupplierVerificationDisputed"
    supplier_id: SupplierId
    fields: tuple[SupplierField, ...]


class SupplierSelected(DomainModel):
    type: Literal["SupplierSelected"] = "SupplierSelected"
    supplier_id: SupplierId
    rank_explanation: str
    standby_ids: tuple[SupplierId, ...]


class SupplierCommitted(DomainModel):
    type: Literal["SupplierCommitted"] = "SupplierCommitted"
    supplier_id: SupplierId
    confirmation_ref: str
    promise: SupplierPromise
    required_docs: tuple[str, ...]
    fax_number: str = Field(min_length=1)


class SupplierCommitFailed(DomainModel):
    type: Literal["SupplierCommitFailed"] = "SupplierCommitFailed"
    supplier_id: SupplierId
    reason: str


class ReferralPossiblyPlaced(DomainModel):
    type: Literal["ReferralPossiblyPlaced"] = "ReferralPossiblyPlaced"
    supplier_id: SupplierId


class SupplierCheckpointMissed(DomainModel):
    type: Literal["SupplierCheckpointMissed"] = "SupplierCheckpointMissed"
    supplier_id: SupplierId
    checkpoint: Checkpoint


class SupplierDefaulted(DomainModel):
    type: Literal["SupplierDefaulted"] = "SupplierDefaulted"
    supplier_id: SupplierId
    reason: str


class BillingCodeMismatch(DomainModel):
    type: Literal["BillingCodeMismatch"] = "BillingCodeMismatch"
    supplier_id: SupplierId
    stated: str


class OrderRequested(DomainModel):
    type: Literal["OrderRequested"] = "OrderRequested"
    follow_up_due: tuple[UtcDatetime, ...]


class OrderFaxResent(DomainModel):
    type: Literal["OrderFaxResent"] = "OrderFaxResent"
    reason: str


class OrderReceiptConfirmed(DomainModel):
    type: Literal["OrderReceiptConfirmed"] = "OrderReceiptConfirmed"
    confirmed_by: str


class OrderFollowUpMade(DomainModel):
    type: Literal["OrderFollowUpMade"] = "OrderFollowUpMade"
    attempt: int
    office_response: str


class OrderDocumentReceived(DomainModel):
    type: Literal["OrderDocumentReceived"] = "OrderDocumentReceived"
    provider_event_id: str
    document_text: str


class OrderExtracted(DomainModel):
    type: Literal["OrderExtracted"] = "OrderExtracted"
    fields: dict[str, str]
    criteria_evidence: dict[str, Answer]
    downgrades: tuple[str, ...]


class OrderValidated(DomainModel):
    type: Literal["OrderValidated"] = "OrderValidated"
    documentation: DocumentationDecision


class OrderDefectsFound(DomainModel):
    type: Literal["OrderDefectsFound"] = "OrderDefectsFound"
    defects: tuple[OrderDefect, ...]
    missing_criteria: tuple[str, ...]


class OrderCorrectionRequested(DomainModel):
    type: Literal["OrderCorrectionRequested"] = "OrderCorrectionRequested"
    round: int
    kind: CorrectionKind


class HandoffSent(DomainModel):
    type: Literal["HandoffSent"] = "HandoffSent"
    supplier_id: SupplierId


class HandoffConfirmed(DomainModel):
    type: Literal["HandoffConfirmed"] = "HandoffConfirmed"
    billing_line: str


class DeliveryWindowProposed(DomainModel):
    type: Literal["DeliveryWindowProposed"] = "DeliveryWindowProposed"
    window: DeliveryWindow


class DeliveryScheduled(DomainModel):
    type: Literal["DeliveryScheduled"] = "DeliveryScheduled"
    window: DeliveryWindow


class DeliveryConfirmedByPatient(DomainModel):
    type: Literal["DeliveryConfirmedByPatient"] = "DeliveryConfirmedByPatient"


class ProofOfDeliveryReceived(DomainModel):
    type: Literal["ProofOfDeliveryReceived"] = "ProofOfDeliveryReceived"


class DeliveryCompleted(DomainModel):
    type: Literal["DeliveryCompleted"] = "DeliveryCompleted"


class PatientMessageSent(DomainModel):
    type: Literal["PatientMessageSent"] = "PatientMessageSent"
    milestone: Milestone
    slots_hash: str
    text: str
    template_fallback: bool


class PatientReplyReceived(DomainModel):
    type: Literal["PatientReplyReceived"] = "PatientReplyReceived"
    text: str


class PatientReplyClassified(DomainModel):
    type: Literal["PatientReplyClassified"] = "PatientReplyClassified"
    intents: tuple[Intent, ...]
    confidence: float
    keyword_override: bool


class EscalationRaised(DomainModel):
    type: Literal["EscalationRaised"] = "EscalationRaised"
    escalation_id: EscalationId
    reason: EscalationReason
    severity: Severity
    blocked_workstreams: tuple[Workstream, ...]
    summary: str
    cited_event_ids: tuple[str, ...]
    allowed_actions: tuple[ResolutionAction, ...]
    due_by: UtcDatetime


class EscalationResolved(DomainModel):
    type: Literal["EscalationResolved"] = "EscalationResolved"
    escalation_id: EscalationId
    action: ResolutionAction
    data: dict[str, JsonValue]
    note: str
    actor: Actor


SupplierSubjectPayload = (
    SupplierQualified
    | SupplierDisqualified
    | SupplierNeedsClarification
    | SupplierUnreachable
    | SupplierSkipped
    | SupplierCommitFailed
)

EventPayload = Annotated[
    CaseOpened
    | CaseClosed
    | CaseSuspended
    | ActivityRequested
    | ActivityCompleted
    | ActivityFailed
    | ActivityAbandoned
    | CallCompleted
    | PhiDisclosureViolation
    | IdentityConfirmed
    | SupplierAnswersExtracted
    | SupplierQualified
    | SupplierDisqualified
    | SupplierNeedsClarification
    | SupplierUnreachable
    | SupplierSkipped
    | SupplierVerified
    | SupplierVerificationDisputed
    | SupplierSelected
    | SupplierCommitted
    | SupplierCommitFailed
    | ReferralPossiblyPlaced
    | SupplierCheckpointMissed
    | SupplierDefaulted
    | BillingCodeMismatch
    | OrderRequested
    | OrderFaxResent
    | OrderReceiptConfirmed
    | OrderFollowUpMade
    | OrderDocumentReceived
    | OrderExtracted
    | OrderValidated
    | OrderDefectsFound
    | OrderCorrectionRequested
    | HandoffSent
    | HandoffConfirmed
    | DeliveryWindowProposed
    | DeliveryScheduled
    | DeliveryConfirmedByPatient
    | ProofOfDeliveryReceived
    | DeliveryCompleted
    | PatientMessageSent
    | PatientReplyReceived
    | PatientReplyClassified
    | EscalationRaised
    | EscalationResolved,
    Field(discriminator="type"),
]


class NewEvent(DomainModel):
    payload: EventPayload
    occurred_at: UtcDatetime
    actor: Actor
    causation_id: str | None = None
    activity_key: ActivityKey | None = None
    llm: LlmProvenance | None = None


class Event(NewEvent):
    event_id: str
    case_id: CaseId
    seq: int = Field(ge=1)
    type: str
    schema_version: Literal[1] = 1
    recorded_at: UtcDatetime

    @model_validator(mode="after")
    def _envelope_matches_payload(self) -> Self:
        if self.type != self.payload.type:
            raise ValueError(f"envelope type {self.type!r} != payload type {self.payload.type!r}")
        if self.event_id != event_id_for(self.case_id, self.seq):
            raise ValueError(f"event_id {self.event_id!r} is not {self.case_id}:{self.seq}")
        return self


def event_id_for(case_id: CaseId, seq: int) -> str:
    return f"{case_id}:{seq}"


def payload_types() -> tuple[type[DomainModel], ...]:
    union = get_args(EventPayload)[0]
    return get_args(union)


class StartActivity(DomainModel):
    command: Literal["StartActivity"] = "StartActivity"
    workstream: Workstream
    key: ActivityKey
    kind: ActivityKind
    target_id: str
    input: dict[str, JsonValue]


class RecordDecision(DomainModel):
    command: Literal["RecordDecision"] = "RecordDecision"
    workstream: Workstream
    payloads: tuple[EventPayload, ...]


Command = Annotated[StartActivity | RecordDecision, Field(discriminator="command")]
