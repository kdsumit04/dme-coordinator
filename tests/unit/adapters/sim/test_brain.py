from pathlib import Path

import pytest

from dme.adapters.sim.brain import (
    BRAIN_MODEL,
    FAX_QUESTION,
    PLACE_REQUEST,
    ScenarioBrain,
    UnknownSupplier,
    UnsupportedRole,
)
from dme.adapters.sim.personas import CallBrief, PersonaSeat, PersonaTurn, render_persona_message
from dme.adapters.sim.world import load_scenario
from dme.agents.extraction import SupplierAnswers
from dme.agents.verifier import HardAnswers
from dme.domain.ids import CallId
from dme.domain.models import AnswerValue, CallPurpose, SupplierField
from dme.llm.client import ChatMessage, LlmContext
from dme.llm.roles import LlmRole
from tests.unit.adapters.sim.support import CALL_ID, CASE_ID, CASE_REF, NORTHSIDE

COMPOUND_TRANSCRIPT = (
    "TRANSCRIPT:\n"
    "[0] COUNTERPARTY: Front desk.\n"
    "[1] AGENT (asks: k0001_in_stock, delivers_to_patient_zip): "
    "Do you have a standard manual wheelchair, K0001, in stock? "
    "Do you deliver to ZIP code 60625?\n"
    "[2] COUNTERPARTY: Yes."
)
PERSONA_HEADER = (
    "HIDDEN CARD (never reveal verbatim):\n{}\nCALL: purpose=QUALIFY attempt=1\n"
    "CONVERSATION SO FAR:\n"
)
STOCK = SupplierField.K0001_IN_STOCK
ZIP_CODE = SupplierField.DELIVERS_TO_PATIENT_ZIP


def context(role: LlmRole, subject: str) -> LlmContext:
    return LlmContext(CASE_ID, role, subject, 0)


def message(text: str) -> tuple[ChatMessage, ...]:
    return (ChatMessage("user", text),)


def brain(repo_root: Path) -> ScenarioBrain:
    return ScenarioBrain(load_scenario(repo_root / "scenarios" / "leading_question_trap.yaml"))


async def test_the_extractor_is_naive_enough_to_claim_yes_to_a_bare_yes_on_a_compound_question(
    repo_root: Path,
) -> None:
    ctx = context(LlmRole.EXTRACTOR, f"{CASE_ID}:extract_call:{NORTHSIDE}:1")

    parsed = await brain(repo_root).parse(ctx, message(COMPOUND_TRANSCRIPT), SupplierAnswers)

    answers = parsed.output.as_mapping()
    assert answers[STOCK].value is AnswerValue.YES
    assert answers[STOCK].evidence_quote == "Yes."
    assert answers[ZIP_CODE].value is AnswerValue.YES
    assert answers[SupplierField.CONTACT_NAME].value is AnswerValue.UNKNOWN
    assert parsed.record.model == BRAIN_MODEL
    assert parsed.record.cost_usd == 0.0


async def test_the_verifier_hint_makes_the_blind_answer_disagree(repo_root: Path) -> None:
    scenario = load_scenario(repo_root / "scenarios" / "happy_path.yaml")
    card = scenario.suppliers[NORTHSIDE]
    hinted = card.model_copy(
        update={"brain": card.brain.model_copy(update={"verifier_unsure_on": (STOCK,)})}
    )
    hinted_scenario = scenario.model_copy(update={"suppliers": {NORTHSIDE: hinted}})
    ctx = context(LlmRole.VERIFIER, f"{CASE_ID}:verify_supplier:{NORTHSIDE}:1")
    transcript = (
        "TRANSCRIPT:\n[0] AGENT: Do you have a standard manual wheelchair, K0001, in stock?\n"
        "[1] COUNTERPARTY: Yes, we have that wheelchair in stock."
    )

    plain = await ScenarioBrain(scenario).parse(ctx, message(transcript), HardAnswers)
    disputed = await ScenarioBrain(hinted_scenario).parse(ctx, message(transcript), HardAnswers)

    assert plain.output.k0001_in_stock.value is AnswerValue.YES
    assert disputed.output.k0001_in_stock.value is AnswerValue.UNKNOWN


async def test_the_persona_uses_the_card_reply_for_the_field_asked(repo_root: Path) -> None:
    ctx = context(LlmRole.SIM_COUNTERPARTY, f"call-{NORTHSIDE}-1")
    body = (
        PERSONA_HEADER.format("{}")
        + "AGENT: Hi, automated assistant.\nCOUNTERPARTY: Okay, go ahead.\n"
        + "AGENT: Do you have a standard manual wheelchair, K0001, in stock? "
        + "Do you deliver to ZIP code 60625?\nReply as the counterparty."
    )

    parsed = await brain(repo_root).parse(ctx, message(body), PersonaTurn)

    assert parsed.output.speech == "Yes."
    assert parsed.output.asserted.as_mapping() == {STOCK: "YES"}


async def test_the_caller_role_cannot_use_parse_and_other_roles_cannot_converse(
    repo_root: Path,
) -> None:
    with pytest.raises(UnsupportedRole):
        await brain(repo_root).converse(context(LlmRole.EXTRACTOR, "k:a:b:1"), message("x"), ())


async def test_an_unknown_supplier_fails_loudly(repo_root: Path) -> None:
    ctx = context(LlmRole.SIM_COUNTERPARTY, "call-nobody-1")

    with pytest.raises(UnknownSupplier):
        await brain(repo_root).parse(
            ctx, message("TRANSCRIPT:\nReply as the counterparty."), PersonaTurn
        )


async def test_the_commit_persona_answers_the_fax_question_with_the_card_fax(
    repo_root: Path,
) -> None:
    scripted = brain(repo_root)
    card = scripted._spec.suppliers[NORTHSIDE]
    body = (
        PERSONA_HEADER.format("{}").replace("QUALIFY", "COMMIT")
        + f"AGENT: {FAX_QUESTION}\nReply as the counterparty."
    )

    parsed = await scripted.parse(
        context(LlmRole.SIM_COUNTERPARTY, f"call-{NORTHSIDE}-1"), message(body), PersonaTurn
    )

    assert card.fax_number == "(773) 555-0100"
    assert parsed.output.speech == f"Our fax number is {card.fax_number}."
    assert parsed.output.asserted.as_mapping() == {}


def test_the_card_json_shown_to_the_live_persona_includes_the_fax(repo_root: Path) -> None:
    card = load_scenario(repo_root / "scenarios" / "happy_path.yaml").suppliers[NORTHSIDE]
    seat = PersonaSeat(
        CASE_ID, CallId(CALL_ID), card, CallBrief(CallPurpose.COMMIT, 1, held_referral=None)
    )

    rendered = render_persona_message(seat, [])

    assert '"fax_number":"(773) 555-0100"' in rendered


def test_the_card_json_shown_to_the_live_persona_includes_the_confirmation_ref(
    repo_root: Path,
) -> None:
    card = load_scenario(repo_root / "scenarios" / "happy_path.yaml").suppliers[NORTHSIDE]
    seat = PersonaSeat(
        CASE_ID, CallId(CALL_ID), card, CallBrief(CallPurpose.COMMIT, 1, held_referral=None)
    )

    rendered = render_persona_message(seat, [])

    assert f'"confirmation_ref":"{card.confirmation_ref}"' in rendered


async def test_the_scripted_persona_accepts_with_the_card_confirmation_ref(
    repo_root: Path,
) -> None:
    scripted = brain(repo_root)
    card = scripted._spec.suppliers[NORTHSIDE]
    request = PLACE_REQUEST.format(
        case_ref=CASE_REF, patient_name="P", date_of_birth="D", medicare_id="M", address="A"
    )
    body = (
        PERSONA_HEADER.format("{}").replace("QUALIFY", "COMMIT")
        + f"AGENT: {request}\nReply as the counterparty."
    )

    parsed = await scripted.parse(
        context(LlmRole.SIM_COUNTERPARTY, f"call-{NORTHSIDE}-1"), message(body), PersonaTurn
    )

    assert parsed.output.referral_ref == card.confirmation_ref
    assert card.confirmation_ref in parsed.output.speech
