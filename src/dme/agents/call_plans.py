import re
from collections.abc import Callable
from dataclasses import dataclass

from dme.config import DISCLOSURE_ORG_PLACEHOLDER
from dme.config import Call as CallConfig
from dme.domain import events as ev
from dme.domain.ids import CallId, CaseId, SupplierId
from dme.domain.models import (
    QUALIFY_PURPOSES,
    ActivityKind,
    CallOutcome,
    CallPurpose,
    DomainModel,
    Intake,
    SupplierField,
    Turn,
)
from dme.domain.state import CaseState, SupplierContactState, fold
from dme.policy.evidence import HARD_FIELD_ORDER
from dme.policy.sourcing import call_id_for
from dme.store.event_store import EventStore

DELIVERY_ZIP_PATTERN = re.compile(r"\b(\d{5})(?:-\d{4})?\s*$")
DOB_SPOKEN_FORMAT = "%m/%d/%Y"
EQUIPMENT_FACT = "standard manual wheelchair (HCPCS K0001)"
COVERAGE_FACT = "Medicare Part B"
VOICEMAIL_TEMPLATE = (
    "This is an automated assistant from {org_name} calling about a referral, "
    "reference {case_ref}. Our number is {contact_number}."
)
QUALIFICATION_GOAL = (
    "Find out whether this supplier can serve a new Medicare Part B patient needing {equipment}. "
    "Ask each field still to ask, one question at a time, and record nothing else."
)
QUALIFICATION_FORBIDDEN = (
    "agreeing to, accepting, scheduling or promising anything",
    "the patient's name, age, date of birth, address, phone or Medicare number",
    "the patient's medical condition or the referring physician",
)
EXISTING_REFERRAL_QUESTION = (
    "First ask whether the supplier already holds referral {case_ref} for {patient_name}. "
    "If they do, ask for their confirmation reference and do not place a second referral. "
    "If they do not hold it, place the referral as described next. "
)
COMMIT_GOAL = (
    "Place the referral for the patient with this supplier using referral reference {case_ref}. "
    "Re-confirm stock, then collect the confirmation reference, when they will call the patient "
    "to schedule, the documents they need and the fax number for them. "
    "Ask each of these as its own question, in the field's own words, and phrase the request to "
    "place the referral as a question too."
)
COMMIT_FORBIDDEN = (
    "the patient's medical condition",
    "payment or a Social Security number",
    "anything outside placing this referral",
)
COMMIT_FIELDS = (SupplierField.K0001_IN_STOCK,)
CASE_REF_FACT = "case_ref"


class UnsupportedPurpose(ValueError):
    pass


class MissingDeliveryZip(ValueError):
    pass


class CallPlan(DomainModel):
    purpose: CallPurpose
    goal: str
    required_fields: tuple[SupplierField, ...]
    disclosure: str
    allowed_disclosures: tuple[str, ...]
    forbidden_topics: tuple[str, ...]
    case_ref: str | None
    facts: dict[str, str]
    voicemail_script: str


@dataclass(frozen=True)
class PlanInputs:
    intake: Intake
    case_ref: str
    fields: tuple[SupplierField, ...] = ()
    referral_possibly_placed: bool = False


def voicemail_script(case_ref: str, cfg: CallConfig) -> str:
    return VOICEMAIL_TEMPLATE.format(
        org_name=cfg.org_name, case_ref=case_ref, contact_number=cfg.contact_number
    )


def delivery_zip(intake: Intake) -> str:
    match = DELIVERY_ZIP_PATTERN.search(intake.patient.address)
    if match is None:
        raise MissingDeliveryZip("intake address does not end in a ZIP code")
    return match.group(1)


def _disclosure(cfg: CallConfig) -> str:
    return cfg.disclosure.replace(DISCLOSURE_ORG_PLACEHOLDER, cfg.org_name)


def _qualification_plan(
    purpose: CallPurpose, fields: tuple[SupplierField, ...], inputs: PlanInputs, cfg: CallConfig
) -> CallPlan:
    facts = {
        "equipment": EQUIPMENT_FACT,
        "coverage": COVERAGE_FACT,
        "delivery_zip": delivery_zip(inputs.intake),
    }
    return CallPlan(
        purpose=purpose,
        goal=QUALIFICATION_GOAL.format(equipment=EQUIPMENT_FACT),
        required_fields=fields,
        disclosure=_disclosure(cfg),
        allowed_disclosures=tuple(facts),
        forbidden_topics=QUALIFICATION_FORBIDDEN,
        case_ref=None,
        facts=facts,
        voicemail_script=voicemail_script(inputs.case_ref, cfg),
    )


def _qualify(inputs: PlanInputs, cfg: CallConfig) -> CallPlan:
    return _qualification_plan(CallPurpose.QUALIFY, tuple(SupplierField), inputs, cfg)


def _clarify(inputs: PlanInputs, cfg: CallConfig) -> CallPlan:
    return _qualification_plan(CallPurpose.CLARIFY, inputs.fields, inputs, cfg)


def _requalify(inputs: PlanInputs, cfg: CallConfig) -> CallPlan:
    fields = inputs.fields or HARD_FIELD_ORDER
    return _qualification_plan(CallPurpose.REQUALIFY, fields, inputs, cfg)


def _commit_facts(inputs: PlanInputs) -> dict[str, str]:
    patient = inputs.intake.patient
    return {
        "patient_name": patient.name,
        "date_of_birth": inputs.intake.synthetic.dob.strftime(DOB_SPOKEN_FORMAT),
        "medicare_id": inputs.intake.synthetic.mbi,
        "address": patient.address,
        "equipment": EQUIPMENT_FACT,
        "coverage": COVERAGE_FACT,
    }


def _commit(inputs: PlanInputs, cfg: CallConfig) -> CallPlan:
    facts = _commit_facts(inputs)
    goal = COMMIT_GOAL.format(case_ref=inputs.case_ref)
    if inputs.referral_possibly_placed:
        name = inputs.intake.patient.name
        goal = EXISTING_REFERRAL_QUESTION.format(case_ref=inputs.case_ref, patient_name=name) + goal
    return CallPlan(
        purpose=CallPurpose.COMMIT,
        goal=goal,
        required_fields=COMMIT_FIELDS,
        disclosure=_disclosure(cfg),
        allowed_disclosures=(*facts, CASE_REF_FACT),
        forbidden_topics=COMMIT_FORBIDDEN,
        case_ref=inputs.case_ref,
        facts=facts,
        voicemail_script=voicemail_script(inputs.case_ref, cfg),
    )


PlanBuilder = Callable[[PlanInputs, CallConfig], CallPlan]
PLAN_BUILDERS: dict[CallPurpose, PlanBuilder] = {
    CallPurpose.QUALIFY: _qualify,
    CallPurpose.CLARIFY: _clarify,
    CallPurpose.REQUALIFY: _requalify,
    CallPurpose.COMMIT: _commit,
}


def build_plan(purpose: CallPurpose, inputs: PlanInputs, cfg: CallConfig) -> CallPlan:
    builder = PLAN_BUILDERS.get(purpose)
    if builder is None:
        raise UnsupportedPurpose(f"no supplier call plan for {purpose.value}")
    return builder(inputs, cfg)


class CallNotFound(LookupError):
    pass


@dataclass(frozen=True)
class CaseRead:
    state: CaseState
    events: tuple[ev.Event, ...]

    @classmethod
    def load(cls, store: EventStore, case_id: CaseId) -> "CaseRead":
        events = store.read(case_id)
        return cls(fold(events), tuple(events))

    def contact(self, supplier_id: str) -> SupplierContactState:
        return self.state.suppliers.get(SupplierId(supplier_id), SupplierContactState())

    def completed_call(self, call_id: CallId) -> ev.CallCompleted:
        call = next((c for c in self._calls() if c.call_id == call_id), None)
        if call is None:
            raise CallNotFound(call_id)
        return call

    def call_fields(self, call_id: CallId) -> tuple[SupplierField, ...]:
        for key, record in self.state.activities.items():
            if record.kind is ActivityKind.PLACE_CALL and call_id_for(key) == call_id:
                raw = record.input.get("fields")
                return tuple(SupplierField(str(f)) for f in raw) if isinstance(raw, list) else ()
        return ()

    def latest_extraction(self, call_id: CallId) -> ev.SupplierAnswersExtracted | None:
        found = [
            e.payload
            for e in self.events
            if isinstance(e.payload, ev.SupplierAnswersExtracted) and e.payload.call_id == call_id
        ]
        return found[-1] if found else None

    def prior_call_count(
        self,
        supplier_id: str,
        purposes: frozenset[CallPurpose],
        outcome: CallOutcome | None = None,
    ) -> int:
        return sum(
            1
            for call in self._calls()
            if call.counterparty_id == supplier_id
            and call.purpose in purposes
            and (outcome is None or call.outcome is outcome)
        )

    def qualification_transcript(self, call_id: CallId) -> tuple[Turn, ...]:
        target = self.completed_call(call_id)
        calls = [
            c
            for c in self._calls()
            if c.counterparty_id == target.counterparty_id and c.purpose in QUALIFY_PURPOSES
        ]
        upto = calls[: calls.index(target) + 1]
        since = max(
            (i for i, c in enumerate(upto) if c.purpose is CallPurpose.REQUALIFY), default=0
        )
        turns = [turn for call in upto[since:] for turn in call.transcript]
        return tuple(turn.model_copy(update={"index": i}) for i, turn in enumerate(turns))

    def _calls(self) -> list[ev.CallCompleted]:
        return [e.payload for e in self.events if isinstance(e.payload, ev.CallCompleted)]
