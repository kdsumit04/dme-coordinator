from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict

from dme.agents.call_plans import CaseRead
from dme.agents.extraction import (
    AnalysisDeps,
    CallRef,
    FieldAnswer,
    ParseDeps,
    render_blind_transcript,
    verify_answers,
)
from dme.domain import events as ev
from dme.domain.ids import SupplierId
from dme.domain.models import Answer, SupplierField, Turn
from dme.engine.activities import ActivityOutput, ActivityRequest
from dme.llm.client import ChatMessage, LlmContext, ParseResult
from dme.llm.roles import LlmRole
from dme.policy.evidence import HARD_FIELD_ORDER, compare_hard

VERIFICATION_TURN = 0
TRANSCRIPT_HEADER = "TRANSCRIPT:"


class MissingExtraction(LookupError):
    pass


class HardAnswers(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    accepts_medicare_assignment: FieldAnswer
    taking_new_medicare_patients: FieldAnswer
    k0001_in_stock: FieldAnswer
    delivers_to_patient_zip: FieldAnswer

    def as_mapping(self) -> dict[SupplierField, Answer]:
        return {field: getattr(self, field.value).to_answer() for field in HARD_FIELD_ORDER}


async def answer_blind(transcript: Sequence[Turn], deps: ParseDeps) -> ParseResult[HardAnswers]:
    message = ChatMessage("user", f"{TRANSCRIPT_HEADER}\n{render_blind_transcript(transcript)}")
    ctx = LlmContext(deps.case_id, LlmRole.VERIFIER, deps.subject_key, VERIFICATION_TURN)
    return await deps.llm.parse(ctx, (message,), HardAnswers)


class VerifySupplierExecutor:
    def __init__(self, deps: AnalysisDeps) -> None:
        self._deps = deps

    async def __call__(self, request: ActivityRequest) -> ActivityOutput:
        call_id = CallRef.model_validate(dict(request.input)).call_id
        read = CaseRead.load(self._deps.store, request.case_id)
        extraction = read.latest_extraction(call_id)
        if extraction is None:
            raise MissingExtraction(call_id)
        transcript = read.qualification_transcript(call_id)
        parse = ParseDeps(self._deps.llm, request.case_id, request.key)
        blind = await answer_blind(transcript, parse)
        checked, _ = verify_answers(blind.output.as_mapping(), transcript, self._deps.cfg.evidence)
        disputed = compare_hard(extraction.answers, checked)
        supplier_id = SupplierId(request.target_id)
        decision: ev.SupplierVerified | ev.SupplierVerificationDisputed = (
            ev.SupplierVerificationDisputed(supplier_id=supplier_id, fields=disputed)
            if disputed
            else ev.SupplierVerified(supplier_id=supplier_id)
        )
        return ActivityOutput((decision,), blind.record.to_provenance())
