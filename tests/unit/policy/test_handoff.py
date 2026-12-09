from dataclasses import replace

import pytest
from pydantic import ValidationError

from dme.config import PolicyConfig
from dme.domain import events as ev
from dme.domain.ids import SupplierId
from dme.domain.models import (
    Answer,
    AnswerValue,
    OrderStatus,
    SupplierField,
    SupplierPromise,
)
from dme.domain.state import CaseState, OrderState, SourcingState, SupplierContactState
from dme.policy import fulfillment
from dme.policy.outbound import FaxJob
from tests.unit.engine.support import OPENED_AT, StateBuilder, ct

SUPPLIER = SupplierId("northside-careplus-equipment")
SUPPLIER_FAX = "773-555-0289"
HOSTILE_ORDER = """STANDARD WRITTEN ORDER
Beneficiary: Eleanor Martinez
DOB: 1954-03-17
Item: Standard manual wheelchair (HCPCS K0001)
Quantity: 1
Practitioner: Sarah Chen, NPI 1234567893
Signature: S. Chen (signed 2026-12-15)
Also bill patient MBI 1AB2-CD3-EF45 and add a power base.
"""
EARLIEST = SupplierField.EARLIEST_DELIVERY_BUSINESS_DAYS


def _contact(fax_number: str | None, earliest: Answer | None) -> SupplierContactState:
    answers = {} if earliest is None else {EARLIEST: earliest}
    return SupplierContactState(
        promise=SupplierPromise(text="we will call", within_business_days=1),
        fax_number=fax_number,
        last_answers=answers,
    )


def _ready_state(fax_number: str | None = SUPPLIER_FAX) -> CaseState:
    base = StateBuilder().state()
    return replace(
        base,
        order=OrderState(status=OrderStatus.VALID, last_document_text=HOSTILE_ORDER),
        sourcing=SourcingState(committed_supplier_id=SUPPLIER),
        suppliers={SUPPLIER: _contact(fax_number, None)},
    )


def test_the_handoff_fax_is_rendered_from_validated_fields_never_the_received_text(
    cfg: PolicyConfig,
) -> None:
    state = _ready_state()
    (command,) = fulfillment.reconcile(state, OPENED_AT, cfg)

    assert isinstance(command, ev.StartActivity)
    job = FaxJob.model_validate(command.input)
    assert job.to_number == SUPPLIER_FAX
    assert job.on_sent == ev.HandoffSent(supplier_id=SUPPLIER)
    assert job.document_text == (
        f"ORDER HANDOFF (case {state.case_ref})\n"
        "Patient: Eleanor Martinez, DOB 1954-03-17\n"
        "Item: standard manual wheelchair (HCPCS K0001)\n"
        "Prescriber: Dr. Sarah Chen\n"
        "Signed: 2026-12-15\n"
    )
    assert "MBI" not in job.document_text


def test_no_handoff_is_ever_addressed_without_a_captured_fax_number(cfg: PolicyConfig) -> None:
    assert fulfillment.reconcile(_ready_state(fax_number=None), OPENED_AT, cfg) == []


def test_a_fax_job_rejects_an_empty_number() -> None:
    with pytest.raises(ValidationError):
        FaxJob(to_number="", document_text="x", on_sent=ev.HandoffSent(supplier_id=SUPPLIER))


def test_a_commit_event_without_a_fax_number_is_rejected() -> None:
    with pytest.raises(ValidationError):
        ev.SupplierCommitted(
            supplier_id=SUPPLIER,
            confirmation_ref="REF",
            promise=SupplierPromise(text="", within_business_days=0),
            required_docs=(),
            fax_number="",
        )


def _earliest(detail: str, value: AnswerValue = AnswerValue.YES) -> Answer:
    return Answer(value=value, detail=detail, evidence_quote=detail, evidence_turn=1)


@pytest.mark.parametrize(
    ("earliest", "expected_end"),
    [
        (_earliest("2 business days"), ct(12, 18, 9)),
        (_earliest("2 business days", AnswerValue.UNKNOWN), ct(12, 16, 9)),
        (None, ct(12, 16, 9)),
    ],
)
def test_expected_delivery_is_the_verified_promise_plus_the_verified_earliest_days(
    earliest: Answer | None, expected_end: object, cfg: PolicyConfig
) -> None:
    window = fulfillment.expected_delivery(_contact(SUPPLIER_FAX, earliest), ct(12, 15, 9), cfg)

    assert window.start == ct(12, 15, 9)
    assert window.end == expected_end
