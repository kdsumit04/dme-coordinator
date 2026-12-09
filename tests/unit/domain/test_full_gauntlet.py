import pytest

from dme.domain import events as ev
from dme.domain.ids import case_ref
from dme.domain.models import (
    ActivitySubject,
    CaseStatus,
    Checkpoint,
    FulfillmentStatus,
    OrderStatus,
    PatientStatus,
    SupplierContactStatus,
)
from dme.domain.state import CaseState, derive_case_status, fold, in_flight, next_activity_key
from tests.unit.domain import full_gauntlet_trace as trace

S = SupplierContactStatus
LAST_EVENT_TIME = trace.ct(12, 28, 14, 5)


@pytest.fixture(scope="module")
def events() -> list[ev.Event]:
    return trace.full_gauntlet_events()


@pytest.fixture(scope="module")
def final(events: list[ev.Event]) -> CaseState:
    return fold(events)


def test_trace_completes_the_case_with_no_escalations(final: CaseState) -> None:
    assert derive_case_status(final, LAST_EVENT_TIME, None) is CaseStatus.COMPLETED
    assert final.escalations == {}
    assert final.case_ref == case_ref(trace.CASE_ID)
    assert in_flight(final) == ()


def test_trace_version_equals_event_count(events: list[ev.Event], final: CaseState) -> None:
    assert final.version == len(events)
    assert [e.seq for e in events] == list(range(1, len(events) + 1))


def test_every_supplier_ends_in_the_story_state(final: CaseState) -> None:
    statuses = {supplier: contact.status for supplier, contact in final.suppliers.items()}

    assert statuses == {
        trace.NORTHSIDE: S.DEFAULTED,
        trace.PRAIRIE: S.DISQUALIFIED,
        trace.BELMONT: S.COMMITTED,
        trace.HALSTED: S.SKIPPED,
        trace.LINCOLN: S.DISQUALIFIED,
        trace.LAKESHORE: S.DISQUALIFIED,
    }


def test_supplier_counters_follow_attempt_semantics(final: CaseState) -> None:
    northside = final.suppliers[trace.NORTHSIDE]
    belmont = final.suppliers[trace.BELMONT]
    lakeshore = final.suppliers[trace.LAKESHORE]

    assert (northside.qualify_attempts, northside.commit_attempts) == (2, 1)
    assert northside.missed_checkpoints == 2
    assert (belmont.qualify_attempts, belmont.commit_attempts) == (2, 1)
    assert belmont.verified_at == trace.ct(12, 23, 9, 18)
    assert (lakeshore.qualify_attempts, lakeshore.clarification_calls) == (2, 1)
    assert final.suppliers[trace.HALSTED].retry_not_before == trace.ct(12, 15, 9)


def test_sourcing_reflects_fallback_to_belmont(final: CaseState) -> None:
    assert final.sourcing.selected_supplier_id == trace.BELMONT
    assert final.sourcing.committed_supplier_id == trace.BELMONT
    assert final.sourcing.standby_ids == ()
    assert final.sourcing.defaults_count == 1


def test_order_ends_valid_after_one_clarification(final: CaseState) -> None:
    assert final.order.status is OrderStatus.VALID
    assert final.order.fax_sends == 2
    assert final.order.receipt_confirmed_by == "Maria at the front desk"
    assert final.order.correction_rounds == 1
    assert final.order.defects == ()
    assert final.order.last_document_text == "SWO HCPCS K0001"


def test_fulfillment_ends_delivered_through_belmont(final: CaseState) -> None:
    fulfillment = final.fulfillment

    assert fulfillment.status is FulfillmentStatus.DELIVERED
    assert fulfillment.supplier_id == trace.BELMONT
    assert fulfillment.billing_line == "K0001 RR KH"
    assert fulfillment.scheduled_window == trace.window(28, 9, 13)
    assert fulfillment.patient_confirmed_delivery
    assert fulfillment.proof_of_delivery
    assert fulfillment.missed_checkpoints == ()


def test_patient_ends_idle_after_two_handled_replies(final: CaseState) -> None:
    assert final.patient.status is PatientStatus.IDLE
    assert final.patient.messages_sent == 3
    assert final.patient.identity_confirmed_call_ids == ("call-patient-1",)


def test_production_spend_excludes_simulated_counterparty(events: list[ev.Event]) -> None:
    production = [e.llm.cost_usd for e in events if e.llm and e.llm.role != "SIM_COUNTERPARTY"]

    assert fold(events).production_llm_cost_usd == sum(production)
    assert sum(production) > 0


def test_northside_checkpoint_misses_are_window_proposed_by(events: list[ev.Event]) -> None:
    missed = [e.payload for e in events if isinstance(e.payload, ev.SupplierCheckpointMissed)]

    assert [m.checkpoint for m in missed] == [Checkpoint.WINDOW_PROPOSED_BY] * 2


def test_requested_keys_match_next_activity_key_at_that_point(events: list[ev.Event]) -> None:
    for index, event in enumerate(events):
        payload = event.payload
        if not isinstance(payload, ev.ActivityRequested):
            continue
        before = fold(events[:index])
        subject = ActivitySubject(kind=payload.kind, target_id=payload.target_id)

        assert next_activity_key(before, subject) == payload.activity_key


def test_every_activity_request_is_completed_in_the_trace(events: list[ev.Event]) -> None:
    requested = [
        e.payload.activity_key for e in events if isinstance(e.payload, ev.ActivityRequested)
    ]
    completed = [
        e.payload.activity_key for e in events if isinstance(e.payload, ev.ActivityCompleted)
    ]

    assert sorted(requested) == sorted(completed)
    assert requested[0] == f"{trace.CASE_ID}:place_call:{trace.NORTHSIDE}:0"


def _fold_before(
    events: list[ev.Event], payload_type: type[ev.DomainModel], nth: int = 0
) -> CaseState:
    seqs = [e.seq for e in events if isinstance(e.payload, payload_type)]
    return fold(events[: seqs[nth] - 1])


def test_order_facts_carry_their_timestamps_and_counters(final: CaseState) -> None:
    assert final.order.requested_at == trace.ct(12, 14, 9, 15)
    assert final.order.follow_up_due == (
        trace.ct(12, 16, 9),
        trace.ct(12, 18, 9),
        trace.ct(12, 23, 9),
    )
    assert final.order.follow_ups_made == 0
    assert final.order.missing_criteria == ()


def test_supplier_facts_survive_into_the_final_state(final: CaseState) -> None:
    northside = final.suppliers[trace.NORTHSIDE]
    belmont = final.suppliers[trace.BELMONT]

    assert northside.retry_not_before is None
    assert northside.committed_at == trace.ct(12, 14, 11, 22)
    assert northside.promise == trace.SupplierPromise(
        text="will call the patient to schedule within 1 business day of the order",
        within_business_days=1,
    )
    assert belmont.committed_at == trace.ct(12, 23, 9, 32)
    assert belmont.last_answers == trace.answers()
    assert belmont.disputed_fields == ()
    assert not belmont.referral_possibly_placed
    assert final.fulfillment.proposed_window == trace.window(28, 9, 13)


def test_retry_not_before_is_set_by_the_no_answer_call_and_cleared_by_the_recall(
    events: list[ev.Event],
) -> None:
    before_recall = _fold_before(events, ev.SupplierAnswersExtracted, 3)
    first_recall = next(
        e.seq
        for e in events
        if isinstance(e.payload, ev.ActivityRequested)
        and e.payload.target_id == trace.NORTHSIDE
        and e.payload.activity_key.endswith(":1")
        and e.payload.kind.value == "place_call"
    )

    waiting = fold(events[: first_recall - 1]).suppliers[trace.NORTHSIDE]
    calling = fold(events[:first_recall]).suppliers[trace.NORTHSIDE]

    assert before_recall.suppliers[trace.NORTHSIDE].retry_not_before == trace.ct(12, 14, 11)
    assert (waiting.status, waiting.retry_not_before) == (S.RETRY_SCHEDULED, trace.ct(12, 14, 11))
    assert (calling.status, calling.retry_not_before) == (S.CALLING, None)


def test_fulfillment_counts_both_missed_checkpoints_just_before_the_default(
    events: list[ev.Event],
) -> None:
    state = _fold_before(events, ev.SupplierDefaulted)

    assert state.fulfillment.missed_checkpoints == (Checkpoint.WINDOW_PROPOSED_BY,) * 2
    assert state.fulfillment.status is FulfillmentStatus.HANDOFF_CONFIRMED
    assert state.suppliers[trace.NORTHSIDE].missed_checkpoints == 2
