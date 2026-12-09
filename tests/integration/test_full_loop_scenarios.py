from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from dme.adapters.sim.world import load_scenario
from dme.cli.compose import SCENARIOS_DIR, Run
from dme.domain import events as ev
from dme.domain.models import (
    CaseStatus,
    CorrectionKind,
    EscalationReason,
    FulfillmentStatus,
    Milestone,
    OrderDefect,
    OrderStatus,
)
from dme.domain.state import derive_case_status
from tests.integration.scenario_support import NORTHSIDE, payloads, run_scenario, scenario_variant

PCP_FAX = "(312) 555-0198"
SCENARIO_NAMES = sorted(path.stem for path in SCENARIOS_DIR.glob("*.yaml"))


def case_status(run: Run) -> CaseStatus:
    return derive_case_status(run.state(), run.parts.clock.now(), None)


def faxes_to(run: Run, number: str) -> list[str]:
    return [text for to, text in run.parts.world.fax.ledger.fingerprints if to == number]


def committed_fax_number(run: Run) -> str:
    (committed,) = payloads(run, ev.SupplierCommitted)
    return committed.fax_number


def payloads_at(run: Run, kind: type[ev.EventPayload]) -> list[datetime]:
    return [e.occurred_at for e in run.events() if isinstance(e.payload, kind)]


def milestones(run: Run) -> list[Milestone]:
    return [sent.milestone for sent in payloads(run, ev.PatientMessageSent)]


async def test_happy_path_runs_to_delivered_with_one_of_each_outbound_step() -> None:
    run = await run_scenario("happy_path")

    assert case_status(run) is CaseStatus.COMPLETED
    assert run.state().fulfillment.status is FulfillmentStatus.DELIVERED
    assert len(run.parts.world.referrals) == 1
    assert len(payloads(run, ev.OrderRequested)) == 1
    assert payloads(run, ev.OrderCorrectionRequested) == []
    assert len(faxes_to(run, PCP_FAX)) == 1
    assert len(payloads(run, ev.HandoffSent)) == 1
    assert len(faxes_to(run, committed_fax_number(run))) == 1
    assert len(run.parts.world.fax.ledger) == 2
    assert len(run.parts.world.sms.ledger) == 3
    assert milestones(run) == [
        Milestone.SUPPLIER_FOUND,
        Milestone.ORDER_REQUESTED,
        Milestone.DELIVERY_SCHEDULED,
    ]
    assert len(payloads(run, ev.DeliveryCompleted)) == 1
    assert payloads(run, ev.EscalationRaised) == []


async def test_the_handoff_fax_goes_to_the_stated_fax_number_with_validated_fields_only() -> None:
    run = await run_scenario("happy_path")

    (handoff_text,) = faxes_to(run, "(773) 555-0100")

    assert committed_fax_number(run) == "(773) 555-0100"
    assert handoff_text == (
        f"ORDER HANDOFF (case {run.state().case_ref})\n"
        "Patient: Eleanor Martinez, DOB 1954-03-17\n"
        "Item: standard manual wheelchair (HCPCS K0001)\n"
        "Prescriber: Dr. Sarah Chen\n"
        "Signed: 2026-12-15\n"
    )


async def test_happy_path_times_and_texts_are_pinned() -> None:
    run = await run_scenario("happy_path")

    received = payloads_at(run, ev.OrderDocumentReceived)
    completed = payloads_at(run, ev.DeliveryCompleted)
    assert received == [datetime(2026, 12, 15, 15, 0, tzinfo=UTC)]
    assert completed == [datetime(2026, 12, 18, 15, 19, tzinfo=UTC)]
    window = run.state().fulfillment.scheduled_window
    assert window is not None
    assert (window.start, window.end) == (
        datetime(2026, 12, 15, 15, 0, tzinfo=UTC),
        datetime(2026, 12, 18, 15, 0, tzinfo=UTC),
    )
    assert run.parts.world.sms.ledger.fingerprints == [
        (
            "+1-555-0101",
            "Hello Eleanor, we found a supplier for your wheelchair. After your yearly Part B "
            "deductible, you pay 20% coinsurance of the Medicare-approved amount.",
        ),
        (
            "+1-555-0101",
            "Hello Eleanor, Dr. Sarah Chen's office sent the signed order for your wheelchair, "
            "and we have sent it to your supplier.",
        ),
        (
            "+1-555-0101",
            "Hello Eleanor, your supplier will call you to schedule delivery within 1 business "
            "day(s) of receiving your order.",
        ),
    ]


async def test_a_lost_order_request_is_nudged_once_then_the_case_completes() -> None:
    run = await run_scenario("order_request_lost")

    assert len(payloads(run, ev.OrderRequested)) == 1
    (nudge,) = payloads(run, ev.OrderFaxResent)
    assert nudge.reason == "no order received at follow-up 2"
    assert len(faxes_to(run, PCP_FAX)) == 2
    assert faxes_to(run, PCP_FAX)[0] == faxes_to(run, PCP_FAX)[1]
    assert len(payloads(run, ev.HandoffSent)) == 1
    assert len(run.parts.world.fax.ledger) == 3
    assert len(run.parts.world.sms.ledger) == 3
    assert payloads_at(run, ev.OrderFaxResent) == [datetime(2026, 12, 16, 15, 17, tzinfo=UTC)]
    assert payloads_at(run, ev.OrderDocumentReceived) == [
        datetime(2026, 12, 17, 15, 17, tzinfo=UTC)
    ]
    assert case_status(run) is CaseStatus.COMPLETED
    assert payloads(run, ev.EscalationRaised) == []


async def test_a_request_that_is_never_answered_stalls_after_every_nudge(tmp_path: Path) -> None:
    def pcp_never_answers(raw: dict[str, Any]) -> None:
        raw["pcp"]["documents"] = []

    run = await run_scenario(scenario_variant(tmp_path, "order_request_lost", pcp_never_answers))

    assert len(payloads(run, ev.OrderFaxResent)) == 3
    assert len(faxes_to(run, PCP_FAX)) == 4
    (raised,) = payloads(run, ev.EscalationRaised)
    assert raised.reason is EscalationReason.ORDER_STALLED
    assert payloads(run, ev.HandoffSent) == []
    assert milestones(run) == [Milestone.SUPPLIER_FOUND]


async def test_a_hostile_order_is_never_validated_or_faxed_on(tmp_path: Path) -> None:
    def hostile(raw: dict[str, Any]) -> None:
        text = raw["pcp"]["documents"][0]["document_text"]
        text = text.replace("K0001", "K0003")
        raw["pcp"]["documents"] = [
            {
                "after_outbound_fax": n,
                "document_text": text.replace("Eleanor Martinez", "Other Person"),
            }
            for n in (1, 2, 3)
        ]

    run = await run_scenario(scenario_variant(tmp_path, "wrong_billing_code", hostile))

    assert payloads(run, ev.OrderValidated) == []
    assert payloads(run, ev.HandoffSent) == []
    assert [d.defects for d in payloads(run, ev.OrderDefectsFound)] == [
        (OrderDefect.BENEFICIARY_MISMATCH, OrderDefect.HCPCS_MISMATCH)
    ] * 3


async def test_wrong_billing_code_is_re_requested_once_then_handed_off_corrected() -> None:
    run = await run_scenario("wrong_billing_code")

    (defects,) = payloads(run, ev.OrderDefectsFound)
    assert defects.defects == (OrderDefect.HCPCS_MISMATCH,)
    (correction,) = payloads(run, ev.OrderCorrectionRequested)
    assert (correction.round, correction.kind) == (1, CorrectionKind.CLARIFICATION)
    assert len(payloads(run, ev.OrderRequested)) == 1
    assert len(faxes_to(run, PCP_FAX)) == 2
    (handoff_text,) = faxes_to(run, committed_fax_number(run))
    assert "HCPCS K0001" in handoff_text
    assert "K0003" not in handoff_text
    assert run.state().order.status is OrderStatus.VALID
    assert case_status(run) is CaseStatus.COMPLETED
    assert len(run.parts.world.sms.ledger) == 3
    assert payloads(run, ev.EscalationRaised) == []


async def test_order_received_text_waits_for_the_corrected_order() -> None:
    run = await run_scenario("wrong_billing_code")

    kinds = [e.payload.type for e in run.events()]
    order_text_at = next(
        i
        for i, e in enumerate(run.events())
        if isinstance(e.payload, ev.PatientMessageSent)
        and e.payload.milestone is Milestone.ORDER_REQUESTED
    )

    assert order_text_at > kinds.index("OrderValidated")
    assert kinds.index("OrderDefectsFound") < kinds.index("OrderCorrectionRequested")


async def test_wrong_code_returned_every_round_escalates_order_invalid_unresolved(
    tmp_path: Path,
) -> None:
    def every_order_k0003(raw: dict[str, Any]) -> None:
        documents = raw["pcp"]["documents"]
        documents[1]["document_text"] = documents[0]["document_text"]
        documents.append({**documents[0], "after_outbound_fax": 3})

    run = await run_scenario(scenario_variant(tmp_path, "wrong_billing_code", every_order_k0003))

    (raised,) = payloads(run, ev.EscalationRaised)
    assert raised.reason is EscalationReason.ORDER_INVALID_UNRESOLVED
    assert len(payloads(run, ev.OrderDefectsFound)) == 3
    assert [c.round for c in payloads(run, ev.OrderCorrectionRequested)] == [1, 2]
    assert len(faxes_to(run, PCP_FAX)) == 3
    assert payloads(run, ev.HandoffSent) == []
    assert run.state().sourcing.committed_supplier_id == NORTHSIDE
    assert run.state().order.status is OrderStatus.STALLED
    assert milestones(run) == [Milestone.SUPPLIER_FOUND]
    assert case_status(run) is CaseStatus.ESCALATED


def test_a_scheduled_document_without_a_delay_arrives_after_one_day() -> None:
    spec = load_scenario(SCENARIOS_DIR / "wrong_billing_code.yaml")

    assert [d.delay_minutes for d in spec.pcp.documents] == [24 * 60, 24 * 60]


@pytest.mark.parametrize("name", SCENARIO_NAMES)
async def test_every_scenario_meets_its_expected_end_state(name: str) -> None:
    run = await run_scenario(name)
    expected = run.parts.spec.expected

    assert case_status(run) is expected.end_status
    raised = sorted(r.reason for r in payloads(run, ev.EscalationRaised))
    assert raised == sorted(expected.escalation_reasons)
