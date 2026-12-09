import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict

from dme.agents.call_plans import CaseRead
from dme.config import Evidence, PolicyConfig
from dme.domain import events as ev
from dme.domain.ids import ActivityKey, CallId, CaseId, SupplierId
from dme.domain.models import (
    HARD_FIELDS,
    Answer,
    AnswerDowngrade,
    AnswerValue,
    CallPurpose,
    CommitFact,
    Speaker,
    SupplierField,
    SupplierPromise,
    Turn,
)
from dme.domain.state import (
    DECLINED_REASON_PREFIX,
    STOCK_DENIED_REASON_PREFIX,
    STOCK_REASON_PREFIX,
    UNCONFIRMED_REASON_PREFIX,
)
from dme.engine.activities import ActivityOutput, ActivityRequest
from dme.llm.client import ChatMessage, LlmClient, LlmContext, ParseResult
from dme.llm.roles import LlmRole
from dme.policy.evidence import HARD_FIELD_ORDER, normalise, numbers_in, verify, verify_commit_fact
from dme.policy.phi import digits_of
from dme.policy.sourcing import classify
from dme.store.event_store import EventStore

EXTRACTION_TURN = 0
KIND_QUALIFICATION = "QUALIFICATION"
KIND_COMMIT = "COMMIT"
STOCK_FIELD = SupplierField.K0001_IN_STOCK
NO_PROMISE = SupplierPromise(text="", within_business_days=0)
DECLINED_REASON = DECLINED_REASON_PREFIX + ": {quote}"
STOCK_REASON = STOCK_REASON_PREFIX + ": {quote}"
STOCK_DENIED_REASON = STOCK_DENIED_REASON_PREFIX + ": {quote}"
EXISTING_REFERENCE = "existing:{case_ref}"
PHONE_SPAN = re.compile(r"\+?\d[\d\s().\-]{5,}\d")
LINE_SEPARATORS = re.compile(r"[\r\n\v\f\x1c-\x1e\x85\u2028\u2029]+")
UNCONFIRMED_REASON = UNCONFIRMED_REASON_PREFIX + " within the commit attempts allowed"


class FieldAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    value: AnswerValue
    detail: str | None
    evidence_quote: str | None
    evidence_turn: int | None

    def to_answer(self) -> Answer:
        return Answer(
            value=self.value,
            detail=self.detail,
            evidence_quote=self.evidence_quote,
            evidence_turn=self.evidence_turn,
        )


class SupplierAnswers(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    accepts_medicare_assignment: FieldAnswer
    taking_new_medicare_patients: FieldAnswer
    k0001_in_stock: FieldAnswer
    delivers_to_patient_zip: FieldAnswer
    participating_supplier: FieldAnswer
    earliest_delivery_business_days: FieldAnswer
    contact_name: FieldAnswer
    direct_line: FieldAnswer

    def as_mapping(self) -> dict[SupplierField, Answer]:
        return {field: getattr(self, field.value).to_answer() for field in SupplierField}


class CommitResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    accepted: FieldAnswer
    existing_referral_confirmed: FieldAnswer
    stock_reconfirmed: FieldAnswer
    confirmation_ref: FieldAnswer
    promise: FieldAnswer
    promise_business_days: int | None
    fax_number: FieldAnswer
    required_docs: list[str]


@dataclass(frozen=True)
class ParseDeps:
    llm: LlmClient
    case_id: CaseId
    subject_key: ActivityKey


@dataclass(frozen=True)
class AnalysisDeps:
    llm: LlmClient
    cfg: PolicyConfig
    store: EventStore


class CallRef(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    call_id: CallId


def single_line(text: str) -> str:
    return LINE_SEPARATORS.sub(" ", text)


def _render_turn(turn: Turn, annotation: str) -> str:
    return f"[{turn.index}] {turn.speaker.value}{annotation}: {single_line(turn.text)}"


def render_transcript(transcript: Sequence[Turn]) -> str:
    def annotation(turn: Turn) -> str:
        return f" (asks: {', '.join(a.value for a in turn.asks)})" if turn.asks else ""

    return "\n".join(_render_turn(turn, annotation(turn)) for turn in transcript)


def render_blind_transcript(transcript: Sequence[Turn]) -> str:
    return "\n".join(_render_turn(turn, "") for turn in transcript)


def has_counterparty_speech(transcript: Sequence[Turn]) -> bool:
    return any(turn.speaker is Speaker.COUNTERPARTY for turn in transcript)


def _context(deps: ParseDeps, role: LlmRole) -> LlmContext:
    return LlmContext(deps.case_id, role, deps.subject_key, EXTRACTION_TURN)


async def extract_supplier_answers(
    transcript: Sequence[Turn], deps: ParseDeps
) -> ParseResult[SupplierAnswers]:
    body = f"CALL KIND: {KIND_QUALIFICATION}\nTRANSCRIPT:\n{render_transcript(transcript)}"
    message = ChatMessage("user", body)
    return await deps.llm.parse(_context(deps, LlmRole.EXTRACTOR), (message,), SupplierAnswers)


async def extract_commit_result(
    transcript: Sequence[Turn], deps: ParseDeps
) -> ParseResult[CommitResult]:
    body = f"CALL KIND: {KIND_COMMIT}\nTRANSCRIPT:\n{render_transcript(transcript)}"
    message = ChatMessage("user", body)
    return await deps.llm.parse(_context(deps, LlmRole.EXTRACTOR), (message,), CommitResult)


def verify_answers(
    answers: Mapping[SupplierField, Answer], transcript: Sequence[Turn], rules: Evidence
) -> tuple[dict[SupplierField, Answer], tuple[AnswerDowngrade, ...]]:
    verified: dict[SupplierField, Answer] = {}
    downgrades: list[AnswerDowngrade] = []
    for field, answer in answers.items():
        checked, downgrade = verify(answer, transcript, field, rules)
        verified[field] = checked
        if downgrade is not None:
            downgrades.append(downgrade)
    return verified, tuple(downgrades)


def _unknown_answers() -> dict[SupplierField, Answer]:
    return {field: Answer(value=AnswerValue.UNKNOWN) for field in SupplierField}


@dataclass(frozen=True)
class _MergeRule:
    targeted: frozenset[SupplierField]
    requalify: bool

    def answer(self, field: SupplierField, old: Answer | None, fresh: Answer) -> Answer:
        targeted = field in self.targeted
        if old is None or (self.requalify and targeted):
            return fresh
        if field in HARD_FIELDS and fresh.value is AnswerValue.NO:
            return fresh
        fresh_is_known = fresh.value is not AnswerValue.UNKNOWN
        old_is_unknown = old.value is AnswerValue.UNKNOWN
        return fresh if fresh_is_known and (targeted or old_is_unknown) else old


def merge_answers(
    purpose: CallPurpose,
    asked: Sequence[SupplierField],
    prior: Mapping[SupplierField, Answer],
    new: Mapping[SupplierField, Answer],
) -> dict[SupplierField, Answer]:
    rule = _MergeRule(frozenset(asked or HARD_FIELD_ORDER), purpose is CallPurpose.REQUALIFY)
    return {field: rule.answer(field, prior.get(field), new[field]) for field in SupplierField}


@dataclass(frozen=True)
class VerifiedCommit:
    accepted: Answer
    existing_referral: Answer
    stock: Answer
    confirmation: Answer
    promise: Answer
    promise_days: int | None
    fax: Answer
    required_docs: tuple[str, ...]


def _detail_in_quote(answer: Answer) -> Answer:
    quote = normalise(answer.evidence_quote or "")
    detail = normalise(answer.detail or "")
    if answer.value is AnswerValue.YES and (not detail or detail not in quote):
        return Answer(value=AnswerValue.UNKNOWN)
    return answer


def _phone_in_quote(answer: Answer) -> Answer:
    wanted = digits_of(answer.detail or "")
    spoken = (digits_of(span) for span in PHONE_SPAN.findall(answer.evidence_quote or ""))
    if answer.value is AnswerValue.YES and (not wanted or wanted not in spoken):
        return Answer(value=AnswerValue.UNKNOWN)
    return answer


def _quoted_by_counterparty(doc: str, transcript: Sequence[Turn]) -> bool:
    needle = doc.casefold()
    return any(
        needle in turn.text.casefold()
        for turn in transcript
        if turn.speaker is Speaker.COUNTERPARTY
    )


def verify_commit(
    result: CommitResult, transcript: Sequence[Turn], rules: Evidence
) -> VerifiedCommit:
    def checked(fact: FieldAnswer, topic: CommitFact) -> Answer:
        return verify_commit_fact(fact.to_answer(), transcript, topic, rules)

    stock = verify(result.stock_reconfirmed.to_answer(), transcript, STOCK_FIELD, rules)[0]
    return VerifiedCommit(
        accepted=checked(result.accepted, CommitFact.ACCEPTED),
        existing_referral=checked(result.existing_referral_confirmed, CommitFact.EXISTING_REFERRAL),
        stock=stock,
        confirmation=_detail_in_quote(
            checked(result.confirmation_ref, CommitFact.CONFIRMATION_REF)
        ),
        promise=checked(result.promise, CommitFact.PROMISE),
        promise_days=result.promise_business_days,
        fax=_phone_in_quote(checked(result.fax_number, CommitFact.FAX_NUMBER)),
        required_docs=tuple(
            doc for doc in result.required_docs if _quoted_by_counterparty(doc, transcript)
        ),
    )


def _yes(answer: Answer) -> bool:
    return answer.value is AnswerValue.YES


def _promise_of(commit: VerifiedCommit) -> SupplierPromise:
    promise, days = commit.promise, commit.promise_days
    stated = numbers_in(promise.evidence_quote or "")
    if _yes(promise) and promise.detail and days is not None and days in stated:
        return SupplierPromise(text=promise.detail, within_business_days=days)
    return NO_PROMISE


def _failed(supplier_id: SupplierId, reason: str) -> ev.SupplierCommitFailed:
    return ev.SupplierCommitFailed(supplier_id=supplier_id, reason=reason)


@dataclass(frozen=True)
class HeldReferral:
    possibly_placed: bool
    case_ref: str
    patient_name: str


def _existing_verified(commit: VerifiedCommit, held: HeldReferral) -> bool:
    quote = (commit.existing_referral.evidence_quote or "").casefold()
    names_ours = any(name.casefold() in quote for name in (held.case_ref, held.patient_name))
    return held.possibly_placed and _yes(commit.existing_referral) and names_ours


def _stock_denied(
    supplier_id: SupplierId, commit: VerifiedCommit, held: HeldReferral
) -> ev.SupplierCommitFailed:
    reason = STOCK_DENIED_REASON if held.possibly_placed else STOCK_REASON
    return _failed(supplier_id, reason.format(quote=commit.stock.evidence_quote))


def _confirmation_reference(
    commit: VerifiedCommit, held: HeldReferral, existing: bool
) -> str | None:
    if _yes(commit.confirmation):
        return commit.confirmation.detail
    return EXISTING_REFERENCE.format(case_ref=held.case_ref) if existing else None


# D13: only a verified decline fails a connected commit call; anything else is undecided
def commit_decision(
    supplier_id: SupplierId, commit: VerifiedCommit, held: HeldReferral
) -> ev.SupplierCommitted | ev.SupplierCommitFailed | None:
    if commit.accepted.value is AnswerValue.NO:
        return _failed(supplier_id, DECLINED_REASON.format(quote=commit.accepted.evidence_quote))
    if commit.stock.value is AnswerValue.NO:
        return _stock_denied(supplier_id, commit, held)
    existing = _existing_verified(commit, held)
    reference = _confirmation_reference(commit, held, existing)
    fax_number = commit.fax.detail if _yes(commit.fax) else None
    if reference is None or not fax_number or not (_yes(commit.accepted) or existing):
        return None
    return ev.SupplierCommitted(
        supplier_id=supplier_id,
        confirmation_ref=reference,
        promise=_promise_of(commit),
        required_docs=commit.required_docs,
        fax_number=fax_number,
    )


class ExtractCallExecutor:
    def __init__(self, deps: AnalysisDeps) -> None:
        self._deps = deps

    async def __call__(self, request: ActivityRequest) -> ActivityOutput:
        call_id = CallRef.model_validate(dict(request.input)).call_id
        read = CaseRead.load(self._deps.store, request.case_id)
        call = read.completed_call(call_id)
        parse = ParseDeps(self._deps.llm, request.case_id, request.key)
        if call.purpose is CallPurpose.COMMIT:
            return await self._commit(request, read, call, parse)
        return await self._qualification(request, read, call, parse)

    async def _qualification(
        self, request: ActivityRequest, read: CaseRead, call: ev.CallCompleted, parse: ParseDeps
    ) -> ActivityOutput:
        supplier_id = SupplierId(request.target_id)
        new = _unknown_answers()
        record = None
        if has_counterparty_speech(call.transcript):
            parsed = await extract_supplier_answers(call.transcript, parse)
            new, record = parsed.output.as_mapping(), parsed.record
        verified, downgrades = verify_answers(new, call.transcript, self._deps.cfg.evidence)
        prior = read.contact(supplier_id).last_answers
        asked = read.call_fields(call.call_id)
        merged = merge_answers(call.purpose, asked, prior, verified)
        payloads = (
            ev.SupplierAnswersExtracted(
                supplier_id=supplier_id,
                call_id=call.call_id,
                answers=merged,
                downgrades=downgrades,
            ),
            classify(supplier_id, merged),
        )
        return ActivityOutput(payloads, record.to_provenance() if record else None)

    async def _commit(
        self, request: ActivityRequest, read: CaseRead, call: ev.CallCompleted, parse: ParseDeps
    ) -> ActivityOutput:
        supplier_id = SupplierId(request.target_id)
        placed = read.contact(supplier_id).referral_possibly_placed
        held = HeldReferral(placed, request.case_ref, read.state.intake.patient.name)
        if not has_counterparty_speech(call.transcript):
            return ActivityOutput(self._undecided(supplier_id, call))
        parsed = await extract_commit_result(call.transcript, parse)
        commit = verify_commit(parsed.output, call.transcript, self._deps.cfg.evidence)
        decision = commit_decision(supplier_id, commit, held)
        payloads = (decision,) if decision is not None else self._undecided(supplier_id, call)
        return ActivityOutput(payloads, parsed.record.to_provenance())

    @staticmethod
    def _undecided(supplier_id: SupplierId, call: ev.CallCompleted) -> tuple[ev.EventPayload, ...]:
        if call.retry_not_before is None:
            return (_failed(supplier_id, UNCONFIRMED_REASON),)
        return (ev.ReferralPossiblyPlaced(supplier_id=supplier_id),)
