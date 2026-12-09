from datetime import UTC, date, datetime
from enum import StrEnum
from typing import Annotated, Self

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    NonNegativeFloat,
    NonNegativeInt,
    model_validator,
)

SIM_COUNTERPARTY_ROLE = "SIM_COUNTERPARTY"


def _to_utc(value: datetime) -> datetime:
    return value.astimezone(UTC)


UtcDatetime = Annotated[AwareDatetime, AfterValidator(_to_utc)]


class DomainModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class SupplierContactStatus(StrEnum):
    UNTRIED = "UNTRIED"
    CALLING = "CALLING"
    RETRY_SCHEDULED = "RETRY_SCHEDULED"
    UNREACHABLE = "UNREACHABLE"
    QUALIFIED = "QUALIFIED"
    DISQUALIFIED = "DISQUALIFIED"
    NEEDS_CLARIFICATION = "NEEDS_CLARIFICATION"
    VERIFIED = "VERIFIED"
    DISPUTED = "DISPUTED"
    SKIPPED = "SKIPPED"
    SELECTED = "SELECTED"
    COMMIT_CALLING = "COMMIT_CALLING"
    COMMIT_RETRY = "COMMIT_RETRY"
    COMMITTED = "COMMITTED"
    COMMIT_FAILED = "COMMIT_FAILED"
    DEFAULTED = "DEFAULTED"


class OrderStatus(StrEnum):
    NOT_STARTED = "NOT_STARTED"
    REQUESTED = "REQUESTED"
    AWAITING = "AWAITING"
    RECEIVED = "RECEIVED"
    VALID = "VALID"
    DEFECTIVE = "DEFECTIVE"
    STALLED = "STALLED"


class FulfillmentStatus(StrEnum):
    BLOCKED = "BLOCKED"
    HANDOFF_SENT = "HANDOFF_SENT"
    HANDOFF_CONFIRMED = "HANDOFF_CONFIRMED"
    WINDOW_PROPOSED = "WINDOW_PROPOSED"
    DELIVERY_SCHEDULED = "DELIVERY_SCHEDULED"
    DELIVERED = "DELIVERED"


class PatientStatus(StrEnum):
    IDLE = "IDLE"
    AWAITING_REPLY = "AWAITING_REPLY"
    UNREACHABLE = "UNREACHABLE"
    NEEDS_HUMAN = "NEEDS_HUMAN"
    SUSPENDED = "SUSPENDED"


class EscalationStatus(StrEnum):
    OPEN = "OPEN"
    RESOLVED = "RESOLVED"


class CaseStatus(StrEnum):
    ACTIVE = "ACTIVE"
    WAITING = "WAITING"
    ESCALATED = "ESCALATED"
    CLOSED = "CLOSED"
    COMPLETED = "COMPLETED"


class ActivityKind(StrEnum):
    PLACE_CALL = "place_call"
    SEND_FAX = "send_fax"
    SEND_SMS = "send_sms"
    EXTRACT_CALL = "extract_call"
    VERIFY_SUPPLIER = "verify_supplier"
    EXTRACT_ORDER = "extract_order"
    CLASSIFY_REPLY = "classify_reply"
    WRITE_PATIENT_MESSAGE = "write_patient_message"


class ActivityStatus(StrEnum):
    REQUESTED = "REQUESTED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    ABANDONED = "ABANDONED"


TERMINAL_ACTIVITY_STATUSES = frozenset(
    {ActivityStatus.COMPLETED, ActivityStatus.FAILED, ActivityStatus.ABANDONED}
)


class ActivitySubject(DomainModel):
    kind: ActivityKind
    target_id: str


class CallPurpose(StrEnum):
    QUALIFY = "QUALIFY"
    CLARIFY = "CLARIFY"
    REQUALIFY = "REQUALIFY"
    COMMIT = "COMMIT"
    HANDOFF_CONFIRM = "HANDOFF_CONFIRM"
    CHECK_IN = "CHECK_IN"
    PCP_ORDER = "PCP_ORDER"
    PCP_CONFIRM = "PCP_CONFIRM"
    PCP_FOLLOW_UP = "PCP_FOLLOW_UP"
    PCP_CLARIFY = "PCP_CLARIFY"
    PATIENT_UPDATE = "PATIENT_UPDATE"


QUALIFY_PURPOSES = frozenset({CallPurpose.QUALIFY, CallPurpose.CLARIFY, CallPurpose.REQUALIFY})


class CallOutcome(StrEnum):
    CONNECTED_COMPLETE = "CONNECTED_COMPLETE"
    CONNECTED_PARTIAL = "CONNECTED_PARTIAL"
    NO_ANSWER = "NO_ANSWER"
    BUSY = "BUSY"
    VOICEMAIL = "VOICEMAIL"
    IVR_DEAD_END = "IVR_DEAD_END"
    DISCONNECTED = "DISCONNECTED"
    CAP_REACHED = "CAP_REACHED"
    COUNTERPARTY_REQUESTED_HUMAN = "COUNTERPARTY_REQUESTED_HUMAN"


class Speaker(StrEnum):
    AGENT = "AGENT"
    COUNTERPARTY = "COUNTERPARTY"
    DOCUMENT = "DOCUMENT"


class SupplierField(StrEnum):
    ACCEPTS_MEDICARE_ASSIGNMENT = "accepts_medicare_assignment"
    TAKING_NEW_MEDICARE_PATIENTS = "taking_new_medicare_patients"
    K0001_IN_STOCK = "k0001_in_stock"
    DELIVERS_TO_PATIENT_ZIP = "delivers_to_patient_zip"
    PARTICIPATING_SUPPLIER = "participating_supplier"
    EARLIEST_DELIVERY_BUSINESS_DAYS = "earliest_delivery_business_days"
    CONTACT_NAME = "contact_name"
    DIRECT_LINE = "direct_line"


class CommitFact(StrEnum):
    ACCEPTED = "accepted"
    EXISTING_REFERRAL = "existing_referral"
    CONFIRMATION_REF = "confirmation_ref"
    PROMISE = "promise"
    FAX_NUMBER = "fax_number"


HARD_FIELDS = frozenset(
    {
        SupplierField.ACCEPTS_MEDICARE_ASSIGNMENT,
        SupplierField.TAKING_NEW_MEDICARE_PATIENTS,
        SupplierField.K0001_IN_STOCK,
        SupplierField.DELIVERS_TO_PATIENT_ZIP,
    }
)


class AnswerValue(StrEnum):
    YES = "YES"
    NO = "NO"
    UNKNOWN = "UNKNOWN"


class Answer(DomainModel):
    value: AnswerValue
    detail: str | None = None
    evidence_quote: str | None = None
    evidence_turn: int | None = None


class AnswerDowngrade(DomainModel):
    field: SupplierField
    reason: str


class Turn(DomainModel):
    index: int
    speaker: Speaker
    text: str
    asks: tuple[SupplierField, ...] = ()


class Workstream(StrEnum):
    SOURCING = "SOURCING"
    ORDER = "ORDER"
    FULFILLMENT = "FULFILLMENT"
    PATIENT = "PATIENT"


class EscalationReason(StrEnum):
    NO_QUALIFIED_SUPPLIER = "NO_QUALIFIED_SUPPLIER"
    ORDER_STALLED = "ORDER_STALLED"
    ORDER_INVALID_UNRESOLVED = "ORDER_INVALID_UNRESOLVED"
    MEDICAL_NECESSITY_UNDOCUMENTED = "MEDICAL_NECESSITY_UNDOCUMENTED"
    ORDER_NEEDS_CLINICAL_REVIEW = "ORDER_NEEDS_CLINICAL_REVIEW"
    PRACTITIONER_NOT_ELIGIBLE = "PRACTITIONER_NOT_ELIGIBLE"
    PATIENT_UNREACHABLE = "PATIENT_UNREACHABLE"
    PATIENT_NEEDS_HUMAN = "PATIENT_NEEDS_HUMAN"
    CLINICAL_CONCERN = "CLINICAL_CONCERN"
    SUPPLIER_DEFAULTED_REPEATEDLY = "SUPPLIER_DEFAULTED_REPEATEDLY"
    COUNTERPARTY_REQUESTED_HUMAN = "COUNTERPARTY_REQUESTED_HUMAN"
    GUARDRAIL_VIOLATION = "GUARDRAIL_VIOLATION"
    DELIVERY_CONFLICT = "DELIVERY_CONFLICT"
    LLM_UNAVAILABLE = "LLM_UNAVAILABLE"
    BUDGET_EXCEEDED = "BUDGET_EXCEEDED"
    ENGINE_STUCK = "ENGINE_STUCK"


ORDER_STALLING_REASONS = frozenset(
    {
        EscalationReason.ORDER_STALLED,
        EscalationReason.ORDER_INVALID_UNRESOLVED,
        EscalationReason.MEDICAL_NECESSITY_UNDOCUMENTED,
        EscalationReason.ORDER_NEEDS_CLINICAL_REVIEW,
        EscalationReason.PRACTITIONER_NOT_ELIGIBLE,
    }
)


class Severity(StrEnum):
    URGENT = "URGENT"
    HIGH = "HIGH"
    NORMAL = "NORMAL"


class ResolutionAction(StrEnum):
    ADD_SUPPLIER_CONTACT = "ADD_SUPPLIER_CONTACT"
    WIDEN_RADIUS = "WIDEN_RADIUS"
    CLOSE_CASE = "CLOSE_CASE"
    MARK_ORDER_RECEIVED = "MARK_ORDER_RECEIVED"
    RESUME_FOLLOW_UP = "RESUME_FOLLOW_UP"
    ACCEPT_ORDERED_CODE_AND_RESOURCE = "ACCEPT_ORDERED_CODE_AND_RESOURCE"
    PROVIDE_ALTERNATE_CONTACT = "PROVIDE_ALTERNATE_CONTACT"
    RESUME_CONTACT = "RESUME_CONTACT"
    HUMAN_SPOKE_WITH_PATIENT = "HUMAN_SPOKE_WITH_PATIENT"
    SUSPEND_CASE = "SUSPEND_CASE"
    APPROVE_NEXT_STANDBY = "APPROVE_NEXT_STANDBY"
    RESUME = "RESUME"
    SKIP_CONTACT = "SKIP_CONTACT"
    ACKNOWLEDGE_AND_RESUME = "ACKNOWLEDGE_AND_RESUME"
    CONFIRM_DELIVERED = "CONFIRM_DELIVERED"
    CONFIRM_NOT_DELIVERED = "CONFIRM_NOT_DELIVERED"
    RETRY_NOW = "RETRY_NOW"
    RAISE_BUDGET_ONCE = "RAISE_BUDGET_ONCE"


class Intent(StrEnum):
    CONFIRMS = "CONFIRMS"
    QUESTION_COST = "QUESTION_COST"
    QUESTION_TIMING = "QUESTION_TIMING"
    RESCHEDULE = "RESCHEDULE"
    CONFUSED = "CONFUSED"
    WANTS_HUMAN = "WANTS_HUMAN"
    CLINICAL_CONCERN = "CLINICAL_CONCERN"
    NOT_RECEIVED = "NOT_RECEIVED"
    OTHER = "OTHER"


ESCALATING_INTENTS = frozenset({Intent.CONFUSED, Intent.WANTS_HUMAN, Intent.CLINICAL_CONCERN})


class OrderDefect(StrEnum):
    MISSING_BENEFICIARY = "MISSING_BENEFICIARY"
    BENEFICIARY_MISMATCH = "BENEFICIARY_MISMATCH"
    MISSING_ORDER_DATE = "MISSING_ORDER_DATE"
    ORDER_DATE_IN_FUTURE = "ORDER_DATE_IN_FUTURE"
    MISSING_ITEM_DESCRIPTION = "MISSING_ITEM_DESCRIPTION"
    MISSING_QUANTITY = "MISSING_QUANTITY"
    MISSING_PRACTITIONER = "MISSING_PRACTITIONER"
    SIGNATURE_MISSING = "SIGNATURE_MISSING"
    SIGNATURE_STAMPED = "SIGNATURE_STAMPED"
    HCPCS_MISMATCH = "HCPCS_MISMATCH"
    PRACTITIONER_NOT_PECOS_ELIGIBLE = "PRACTITIONER_NOT_PECOS_ELIGIBLE"


class CorrectionKind(StrEnum):
    CORRECTION = "CORRECTION"
    CLARIFICATION = "CLARIFICATION"


class Milestone(StrEnum):
    CASE_STARTED = "CASE_STARTED"
    ORDER_REQUESTED = "ORDER_REQUESTED"
    SUPPLIER_FOUND = "SUPPLIER_FOUND"
    WINDOW_PROPOSED = "WINDOW_PROPOSED"
    DELIVERY_SCHEDULED = "DELIVERY_SCHEDULED"
    DELAY = "DELAY"
    DELIVERED = "DELIVERED"


REPLY_MILESTONES = frozenset({Milestone.WINDOW_PROPOSED, Milestone.DELIVERED})


class Checkpoint(StrEnum):
    HANDOFF_ACK_BY = "handoff_ack_by"
    WINDOW_PROPOSED_BY = "window_proposed_by"
    DELIVERED_BY = "delivered_by"


class SkipReason(StrEnum):
    DISPUTED = "DISPUTED"
    SOURCING_COMPLETE = "SOURCING_COMPLETE"
    CLARIFICATIONS_EXHAUSTED = "CLARIFICATIONS_EXHAUSTED"


class SignatureStatus(StrEnum):
    SIGNED = "SIGNED"
    STAMPED = "STAMPED"
    MISSING = "MISSING"


class ActorKind(StrEnum):
    ENGINE = "engine"
    OPERATOR = "operator"
    SYSTEM = "system"


class Actor(DomainModel):
    kind: ActorKind


class LlmProvenance(DomainModel):
    role: str
    model: str
    prompt_version: str
    input_tokens: NonNegativeInt
    output_tokens: NonNegativeInt
    cost_usd: NonNegativeFloat


class DeliveryWindow(DomainModel):
    start: UtcDatetime
    end: UtcDatetime

    @model_validator(mode="after")
    def _start_before_end(self) -> Self:
        if self.start >= self.end:
            raise ValueError("delivery window start must be before end")
        return self


class SupplierPromise(DomainModel):
    text: str
    within_business_days: int


class DocumentationDecision(DomainModel):
    verified_criteria: tuple[str, ...]


class IntakePatient(DomainModel):
    name: str
    age: int
    address: str


class IntakePcp(DomainModel):
    name: str
    practice: str
    phone: str


class IntakeSynthetic(DomainModel):
    label: str
    dob: date
    mbi: str
    pcp_npi: str


class Intake(DomainModel):
    patient: IntakePatient
    medicare: str
    equipment: str
    pcp: IntakePcp
    status: str
    suppliers: str
    synthetic: IntakeSynthetic
