import anthropic

from dme.agents.extraction import AnalysisDeps, FieldAnswer, render_blind_transcript
from dme.agents.verifier import HardAnswers, VerifySupplierExecutor
from dme.config import PolicyConfig
from dme.domain import events as ev
from dme.domain.ids import SupplierId
from dme.domain.models import HARD_FIELDS, ActivityKind, Answer, AnswerValue, SupplierField
from dme.llm.roles import LlmRole
from dme.llm.scripted import ScriptedLlm, ScriptKey
from tests.unit.agents.support import (
    SUPPLIER,
    activity_request,
    completed_call,
    request_key,
    seeded_store,
)
from tests.unit.agents.test_extraction import (
    QUALIFY_TRANSCRIPT,
    QUOTES,
    STOCK,
    UNSURE,
    ZIP_FIELD,
    yes,
)

SUPPLIER_ID = SupplierId(SUPPLIER)
EXTRACTOR_MARK = "EXTRACTOR-MARK-7731"


def blind_answers(**given: FieldAnswer) -> HardAnswers:
    fields = {f.value: given.get(f.value, UNSURE) for f in SupplierField if f in HARD_FIELDS}
    return HardAnswers(**fields)


def true_blind() -> dict[str, FieldAnswer]:
    return {f.value: yes(quote, turn) for f, (turn, quote) in QUOTES.items()}


def extracted_event(call_id: str) -> ev.SupplierAnswersExtracted:
    answers = {
        f: Answer(
            value=AnswerValue.YES,
            detail=EXTRACTOR_MARK,
            evidence_quote=QUOTES[f][1],
            evidence_turn=QUOTES[f][0],
        )
        for f in QUOTES
    }
    return ev.SupplierAnswersExtracted(
        supplier_id=SUPPLIER_ID, call_id=call_id, answers=answers, downgrades=()
    )


async def run_verifier(cfg: PolicyConfig, scripted: HardAnswers):
    call = completed_call(QUALIFY_TRANSCRIPT)
    key = ScriptKey(request_key(1, ActivityKind.VERIFY_SUPPLIER), LlmRole.VERIFIER, 0)
    llm = ScriptedLlm({key: scripted})
    store = seeded_store(call, extracted_event(call.call_id))
    request = activity_request(ActivityKind.VERIFY_SUPPLIER, call_id=call.call_id)
    output = await VerifySupplierExecutor(AnalysisDeps(llm, cfg, store))(request)
    return output, llm


def test_hard_answers_schema_exposes_exactly_the_hard_fields() -> None:
    schema = anthropic.transform_schema(HardAnswers)
    assert set(schema["properties"]) == {f.value for f in HARD_FIELDS}


async def test_t5_6_the_blind_request_holds_only_the_transcript(cfg: PolicyConfig) -> None:
    output, llm = await run_verifier(cfg, blind_answers(**true_blind()))
    (request,) = llm.requests
    assert request.ctx.role is LlmRole.VERIFIER
    assert request.tools == ()
    assert len(request.messages) == 1
    assert request.messages[0].content == (
        f"TRANSCRIPT:\n{render_blind_transcript(QUALIFY_TRANSCRIPT)}"
    )
    assert "asks:" not in request.messages[0].content
    assert EXTRACTOR_MARK not in request.messages[0].content
    assert output.payloads == (ev.SupplierVerified(supplier_id=SUPPLIER_ID),)
    assert output.llm is not None and output.llm.role == "VERIFIER"


async def test_t5_6_a_disagreement_disputes_exactly_the_differing_fields(
    cfg: PolicyConfig,
) -> None:
    given = true_blind()
    del given[STOCK.value], given[ZIP_FIELD.value]
    output, _ = await run_verifier(cfg, blind_answers(**given))
    assert output.payloads == (
        ev.SupplierVerificationDisputed(supplier_id=SUPPLIER_ID, fields=(STOCK, ZIP_FIELD)),
    )


async def test_a_blind_yes_with_a_fabricated_quote_counts_as_a_disagreement(
    cfg: PolicyConfig,
) -> None:
    given = true_blind() | {STOCK.value: yes("it is on the shelf right now", 7)}
    output, _ = await run_verifier(cfg, blind_answers(**given))
    assert output.payloads == (
        ev.SupplierVerificationDisputed(supplier_id=SUPPLIER_ID, fields=(STOCK,)),
    )
