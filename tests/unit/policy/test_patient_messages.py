from dataclasses import replace

import pytest

from dme.config import PolicyConfig
from dme.domain import events as ev
from dme.domain.ids import SupplierId
from dme.domain.models import DeliveryWindow, EscalationReason, Milestone, SupplierPromise
from dme.domain.state import CaseState, SupplierContactState
from dme.policy import patient
from dme.policy.escalation import EscalationContext, build_escalation
from dme.policy.outbound import SmsJob
from tests.unit.engine.support import OPENED_AT, StateBuilder, ct

PATIENT_HOURS_AT = ct(12, 15, 11)
DOB = "1954-03-17"
MBI = "7RX2DM4PK58"
SUPPLIER = SupplierId("s1")
SMS_NUMBER = "+1-555-0101"
EXPECTED_COST_LINE = (
    "After your yearly Part B deductible, you pay 20% coinsurance of the Medicare-approved amount."
)
SUPPLIER_FOUND_TEXT = (
    f"Hello Eleanor, we found a supplier for your wheelchair. {EXPECTED_COST_LINE}"
)
ORDER_SENT_TEXT = (
    "Hello Eleanor, Dr. Sarah Chen's office sent the signed order for your wheelchair, "
    "and we have sent it to your supplier."
)
PROMISE_TEXT = (
    "Hello Eleanor, your supplier will call you to schedule delivery within 1 business day(s) "
    "of receiving your order."
)


def _handed_off_state() -> CaseState:
    builder = StateBuilder()
    window = DeliveryWindow(start=ct(12, 15, 9), end=ct(12, 18, 9))
    builder.add(ev.HandoffSent(supplier_id=SUPPLIER), ct(12, 15, 9))
    builder.add(ev.HandoffConfirmed(billing_line="K0001"), ct(12, 15, 9))
    builder.add(ev.DeliveryWindowProposed(window=window), ct(12, 15, 9))
    builder.add(ev.DeliveryScheduled(window=window), ct(12, 15, 9))
    state = builder.state()
    contact = SupplierContactState(
        promise=SupplierPromise(text="we will call", within_business_days=1)
    )
    return replace(state, suppliers={SUPPLIER: contact})


def _jobs(state: CaseState, cfg: PolicyConfig) -> list[SmsJob]:
    commands = patient.reconcile(state, PATIENT_HOURS_AT, cfg)
    return [SmsJob.model_validate(c.input) for c in commands if isinstance(c, ev.StartActivity)]


def test_cost_line_states_20_percent_coinsurance_after_the_part_b_deductible_m2_m3(
    cfg: PolicyConfig,
) -> None:
    assert patient.cost_line(cfg) == EXPECTED_COST_LINE


@pytest.mark.parametrize(
    ("template_name", "expected"),
    [
        ("supplier_found", SUPPLIER_FOUND_TEXT),
        ("order_sent_to_supplier", ORDER_SENT_TEXT),
        ("delivery_promise", PROMISE_TEXT),
    ],
)
def test_every_sms_is_exactly_its_template_and_carries_no_dob_or_mbi(
    template_name: str, expected: str, cfg: PolicyConfig
) -> None:
    text, _ = patient.render_message(_handed_off_state(), cfg, template_name)

    assert text == expected
    assert DOB not in text
    assert MBI not in text


def test_nothing_is_texted_before_a_milestone_is_reached(cfg: PolicyConfig) -> None:
    assert patient.reconcile(StateBuilder().state(), OPENED_AT, cfg) == []


def test_the_order_text_goes_out_first_on_handoff_to_the_configured_number(
    cfg: PolicyConfig,
) -> None:
    jobs = _jobs(_handed_off_state(), cfg)

    assert [(job.on_sent.milestone, job.on_sent.text) for job in jobs] == [
        (Milestone.ORDER_REQUESTED, ORDER_SENT_TEXT),
    ]
    assert {job.to_number for job in jobs} == {SMS_NUMBER}
    assert cfg.patient.sms_number == SMS_NUMBER


def test_no_patient_message_goes_out_while_the_case_is_escalated(cfg: PolicyConfig) -> None:
    state = _handed_off_state()
    raised = build_escalation(
        EscalationReason.NO_QUALIFIED_SUPPLIER, EscalationContext(state, OPENED_AT, cfg)
    )
    builder = StateBuilder()
    builder.add(raised, OPENED_AT)
    builder.add(ev.HandoffSent(supplier_id=SUPPLIER), OPENED_AT)
    escalated = replace(builder.state(), suppliers=state.suppliers)

    assert patient.reconcile(escalated, OPENED_AT, cfg) == []


def test_a_text_due_before_the_patient_window_opens_waits_for_ten_am_the_same_day(
    cfg: PolicyConfig,
) -> None:
    state = _handed_off_state()
    before_opening = ct(12, 17, 9, 17)

    assert patient.reconcile(state, before_opening, cfg) == []
    [wake] = patient.pending_wakes_after(state, cfg, before_opening)
    assert wake.at == ct(12, 17, 10)
    assert len(patient.reconcile(state, wake.at, cfg)) == 1


def test_a_text_due_after_the_patient_window_closes_waits_for_the_next_business_day(
    cfg: PolicyConfig,
) -> None:
    state = _handed_off_state()
    after_closing = ct(12, 17, 19, 30)

    assert patient.reconcile(state, after_closing, cfg) == []
    [wake] = patient.pending_wakes_after(state, cfg, after_closing)
    assert wake.at == ct(12, 18, 10)


def test_nothing_is_deferred_when_no_text_is_due(cfg: PolicyConfig) -> None:
    assert patient.pending_wakes_after(StateBuilder().state(), cfg, ct(12, 17, 9)) == []
