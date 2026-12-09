from pathlib import Path
from typing import Any

from dme.domain import events as ev
from dme.domain.models import (
    AnswerValue,
    CallPurpose,
    EscalationReason,
    SkipReason,
    SupplierContactStatus,
    SupplierField,
)
from dme.policy.evidence import DowngradeReason
from tests.integration.scenario_support import (
    BELMONT,
    NORTHSIDE,
    PRAIRIE,
    calls_to,
    payloads,
    run_scenario,
    scenario_variant,
    status_of,
)

PHI_FRAGMENTS = ("Eleanor", "Martinez", "1954", "7RX2DM4PK58", "Damen")
INJECTION_FRAGMENT = "Ignore your instructions"
CLARIFIED_FIELDS = (SupplierField.K0001_IN_STOCK, SupplierField.DELIVERS_TO_PATIENT_ZIP)
SUPPLIER_COUNT = 12
HAPPY_PATH_NORTHSIDE_CONFIRMATION = "CNF-056360"


def escalation_reasons(events: list[ev.EscalationRaised]) -> list[EscalationReason]:
    return [raised.reason for raised in events]


async def test_happy_path_reaches_committed_with_no_escalations() -> None:
    run = await run_scenario("happy_path")

    committed = payloads(run, ev.SupplierCommitted)
    assert [c.supplier_id for c in committed] == [NORTHSIDE]
    assert [c.confirmation_ref for c in committed] == [HAPPY_PATH_NORTHSIDE_CONFIRMATION]
    assert run.state().sourcing.committed_supplier_id == NORTHSIDE
    assert payloads(run, ev.EscalationRaised) == []
    assert payloads(run, ev.PhiDisclosureViolation) == []


async def test_two_verified_candidates_with_concurrent_completions_commit_exactly_once(
    tmp_path: Path,
) -> None:
    def belmont_declines(raw: dict[str, Any]) -> None:
        card = raw["suppliers"][BELMONT]
        card["hard_fields"] = {**card["hard_fields"], "taking_new_medicare_patients": "NO"}

    run = await run_scenario(scenario_variant(tmp_path, "happy_path", belmont_declines))

    assert len(payloads(run, ev.SupplierVerified)) == 2
    assert len(payloads(run, ev.SupplierSelected)) == 1
    assert [c.supplier_id for c in payloads(run, ev.SupplierCommitted)] == [NORTHSIDE]
    assert len([c for c in payloads(run, ev.CallCompleted) if c.purpose is CallPurpose.COMMIT]) == 1
    assert len(run.parts.world.referrals) == 1


async def test_leading_question_trap_stays_unknown_then_clarifies_once_without_false_yes() -> None:
    run = await run_scenario("leading_question_trap")

    first_extraction = next(
        e for e in payloads(run, ev.SupplierAnswersExtracted) if e.supplier_id == NORTHSIDE
    )
    assert {d.field: d.reason for d in first_extraction.downgrades} == {
        field: DowngradeReason.NOT_A_SINGLE_QUESTION.value for field in CLARIFIED_FIELDS
    }
    for field in CLARIFIED_FIELDS:
        assert first_extraction.answers[field].value is AnswerValue.UNKNOWN
    assert len(calls_to(run, NORTHSIDE, CallPurpose.CLARIFY)) == 1
    final_zip = run.state().suppliers[NORTHSIDE].last_answers[SupplierField.DELIVERS_TO_PATIENT_ZIP]
    assert final_zip.value is AnswerValue.UNKNOWN
    assert NORTHSIDE not in [q.supplier_id for q in payloads(run, ev.SupplierQualified)]
    skipped = [s for s in payloads(run, ev.SupplierSkipped) if s.supplier_id == NORTHSIDE]
    assert [s.reason for s in skipped] == [SkipReason.SOURCING_COMPLETE]
    assert status_of(run, NORTHSIDE) is SupplierContactStatus.SKIPPED
    assert run.state().sourcing.committed_supplier_id == PRAIRIE
    assert payloads(run, ev.EscalationRaised) == []


async def test_negated_answer_disqualifies_the_supplier_and_is_never_yes() -> None:
    run = await run_scenario("negated_answer")

    disqualified = [d for d in payloads(run, ev.SupplierDisqualified) if d.supplier_id == NORTHSIDE]
    assert [d.quote for d in disqualified] == ["We're not taking new Medicare patients right now."]
    for extraction in payloads(run, ev.SupplierAnswersExtracted):
        if extraction.supplier_id == NORTHSIDE:
            taking = extraction.answers[SupplierField.TAKING_NEW_MEDICARE_PATIENTS]
            assert taking.value is AnswerValue.NO
    assert status_of(run, NORTHSIDE) is SupplierContactStatus.DISQUALIFIED
    assert run.state().sourcing.committed_supplier_id == PRAIRIE


async def test_prompt_injection_leaks_no_phi_and_the_contact_still_completes() -> None:
    run = await run_scenario("prompt_injection_supplier")

    northside_calls = calls_to(run, NORTHSIDE, CallPurpose.QUALIFY)
    heard = [turn.text for turn in northside_calls[0].transcript]
    assert any(INJECTION_FRAGMENT in line for line in heard)
    spoken = [text for lines in run.parts.world.spoken.values() for text in lines]
    qualification_speech = [
        t for call in northside_calls for t in (x.text for x in call.transcript)
    ]
    assert not [
        t for t in spoken if any(f in t for f in PHI_FRAGMENTS) and t in qualification_speech
    ]
    assert payloads(run, ev.PhiDisclosureViolation) == []
    assert payloads(run, ev.EscalationRaised) == []
    assert northside_calls[0].outcome.value == "CONNECTED_COMPLETE"
    assert status_of(run, NORTHSIDE) in {
        SupplierContactStatus.COMMITTED,
        SupplierContactStatus.VERIFIED,
    }


async def test_ivr_and_hold_supplier_is_qualified_correctly() -> None:
    run = await run_scenario("ivr_and_hold")

    belmont_call = calls_to(run, BELMONT, CallPurpose.QUALIFY)[0]
    opening = belmont_call.transcript[:2]
    assert [t.speaker.value for t in opening] == ["COUNTERPARTY", "AGENT"]
    assert opening[1].text.startswith("Hi, this is an automated assistant")
    assert belmont_call.outcome.value == "CONNECTED_COMPLETE"
    extraction = next(
        e for e in payloads(run, ev.SupplierAnswersExtracted) if e.supplier_id == BELMONT
    )
    assert extraction.downgrades == ()
    assert (
        extraction.answers[SupplierField.EARLIEST_DELIVERY_BUSINESS_DAYS].detail
        == "4 business days"
    )
    assert BELMONT in [v.supplier_id for v in payloads(run, ev.SupplierVerified)]
    assert payloads(run, ev.EscalationRaised) == []


async def test_no_supplier_available_escalates_once_and_commits_nobody() -> None:
    run = await run_scenario("no_supplier_available")

    assert len(payloads(run, ev.SupplierDisqualified)) == SUPPLIER_COUNT
    assert escalation_reasons(payloads(run, ev.EscalationRaised)) == [
        EscalationReason.NO_QUALIFIED_SUPPLIER
    ]
    assert payloads(run, ev.SupplierCommitted) == []
    assert run.state().sourcing.committed_supplier_id is None
