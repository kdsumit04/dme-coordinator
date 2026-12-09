from enum import StrEnum
from itertools import product

import pytest

from dme.domain import transitions as tr
from dme.domain.models import (
    EscalationStatus,
    FulfillmentStatus,
    OrderStatus,
    PatientStatus,
    SupplierContactStatus,
)

TABLES: list[tuple[type[StrEnum], frozenset[tuple[StrEnum, StrEnum]]]] = [
    (SupplierContactStatus, tr.SUPPLIER_CONTACT_TRANSITIONS),
    (OrderStatus, tr.ORDER_TRANSITIONS),
    (FulfillmentStatus, tr.FULFILLMENT_TRANSITIONS),
    (PatientStatus, tr.PATIENT_TRANSITIONS),
    (EscalationStatus, tr.ESCALATION_TRANSITIONS),
]
EXPECTED_EDGE_COUNTS = {
    "SupplierContactStatus": 26,
    "OrderStatus": 14,
    "FulfillmentStatus": 11,
    "PatientStatus": 11,
    "EscalationStatus": 1,
}
IDS = [statuses.__name__ for statuses, _ in TABLES]


@pytest.mark.parametrize(("statuses", "table"), TABLES, ids=IDS)
def test_every_listed_pair_succeeds(
    statuses: type[StrEnum], table: frozenset[tuple[StrEnum, StrEnum]]
) -> None:
    assert len(table) == EXPECTED_EDGE_COUNTS[statuses.__name__]
    for current, target in table:
        assert tr.transition(table, current, target) is target


@pytest.mark.parametrize(("statuses", "table"), TABLES, ids=IDS)
def test_every_unlisted_pair_raises(
    statuses: type[StrEnum], table: frozenset[tuple[StrEnum, StrEnum]]
) -> None:
    complement = set(product(statuses, statuses)) - table

    assert len(complement) == len(statuses) ** 2 - len(table)
    for current, target in complement:
        with pytest.raises(tr.IllegalTransition) as raised:
            tr.transition(table, current, target)
        assert str(raised.value) == (
            f"illegal {statuses.__name__} transition {current.value} -> {target.value}"
        )


def test_terminal_statuses_have_no_outgoing_edges() -> None:
    supplier_sources = {source for source, _ in tr.SUPPLIER_CONTACT_TRANSITIONS}

    assert SupplierContactStatus.COMMIT_FAILED not in supplier_sources
    assert SupplierContactStatus.DEFAULTED not in supplier_sources
    assert OrderStatus.VALID not in {source for source, _ in tr.ORDER_TRANSITIONS}
    assert FulfillmentStatus.DELIVERED not in {source for source, _ in tr.FULFILLMENT_TRANSITIONS}


def test_reopen_edges_and_self_loops_are_expanded() -> None:
    assert (SupplierContactStatus.SKIPPED, SupplierContactStatus.CALLING) in (
        tr.SUPPLIER_CONTACT_TRANSITIONS
    )
    assert (OrderStatus.REQUESTED, OrderStatus.REQUESTED) in tr.ORDER_TRANSITIONS
    assert (PatientStatus.SUSPENDED, PatientStatus.SUSPENDED) in tr.PATIENT_TRANSITIONS


SPEC_SUPPLIER_EDGES = {
    ("UNTRIED", "CALLING"),
    ("UNTRIED", "SKIPPED"),
    ("CALLING", "RETRY_SCHEDULED"),
    ("CALLING", "UNREACHABLE"),
    ("CALLING", "QUALIFIED"),
    ("CALLING", "DISQUALIFIED"),
    ("CALLING", "NEEDS_CLARIFICATION"),
    ("RETRY_SCHEDULED", "CALLING"),
    ("RETRY_SCHEDULED", "SKIPPED"),
    ("NEEDS_CLARIFICATION", "CALLING"),
    ("NEEDS_CLARIFICATION", "SKIPPED"),
    ("QUALIFIED", "VERIFIED"),
    ("QUALIFIED", "DISPUTED"),
    ("DISPUTED", "CALLING"),
    ("DISPUTED", "SKIPPED"),
    ("VERIFIED", "CALLING"),
    ("VERIFIED", "SELECTED"),
    ("SELECTED", "COMMIT_CALLING"),
    ("COMMIT_CALLING", "COMMITTED"),
    ("COMMIT_CALLING", "COMMIT_RETRY"),
    ("COMMIT_CALLING", "COMMIT_FAILED"),
    ("COMMIT_RETRY", "COMMIT_CALLING"),
    ("COMMITTED", "DEFAULTED"),
    ("UNREACHABLE", "CALLING"),
    ("DISQUALIFIED", "CALLING"),
    ("SKIPPED", "CALLING"),
}
SPEC_ORDER_EDGES = {
    ("NOT_STARTED", "REQUESTED"),
    ("REQUESTED", "REQUESTED"),
    ("REQUESTED", "AWAITING"),
    ("REQUESTED", "RECEIVED"),
    ("REQUESTED", "STALLED"),
    ("AWAITING", "AWAITING"),
    ("AWAITING", "RECEIVED"),
    ("AWAITING", "STALLED"),
    ("RECEIVED", "VALID"),
    ("RECEIVED", "DEFECTIVE"),
    ("DEFECTIVE", "AWAITING"),
    ("DEFECTIVE", "STALLED"),
    ("STALLED", "RECEIVED"),
    ("STALLED", "AWAITING"),
}
SPEC_FULFILLMENT_EDGES = {
    ("BLOCKED", "HANDOFF_SENT"),
    ("HANDOFF_SENT", "HANDOFF_CONFIRMED"),
    ("HANDOFF_SENT", "BLOCKED"),
    ("HANDOFF_CONFIRMED", "WINDOW_PROPOSED"),
    ("HANDOFF_CONFIRMED", "BLOCKED"),
    ("WINDOW_PROPOSED", "DELIVERY_SCHEDULED"),
    ("WINDOW_PROPOSED", "HANDOFF_CONFIRMED"),
    ("WINDOW_PROPOSED", "BLOCKED"),
    ("DELIVERY_SCHEDULED", "DELIVERED"),
    ("DELIVERY_SCHEDULED", "HANDOFF_CONFIRMED"),
    ("DELIVERY_SCHEDULED", "BLOCKED"),
}
SPEC_PATIENT_EDGES = {
    ("IDLE", "AWAITING_REPLY"),
    ("AWAITING_REPLY", "IDLE"),
    ("AWAITING_REPLY", "UNREACHABLE"),
    ("AWAITING_REPLY", "NEEDS_HUMAN"),
    ("UNREACHABLE", "AWAITING_REPLY"),
    ("NEEDS_HUMAN", "IDLE"),
    ("IDLE", "SUSPENDED"),
    ("AWAITING_REPLY", "SUSPENDED"),
    ("UNREACHABLE", "SUSPENDED"),
    ("NEEDS_HUMAN", "SUSPENDED"),
    ("SUSPENDED", "SUSPENDED"),
}
SPEC_ESCALATION_EDGES = {("OPEN", "RESOLVED")}
SPEC_EDGES = [
    SPEC_SUPPLIER_EDGES,
    SPEC_ORDER_EDGES,
    SPEC_FULFILLMENT_EDGES,
    SPEC_PATIENT_EDGES,
    SPEC_ESCALATION_EDGES,
]


@pytest.mark.parametrize(
    ("spec_edges", "table"), list(zip(SPEC_EDGES, [t for _, t in TABLES], strict=True)), ids=IDS
)
def test_table_equals_the_hand_copied_spec_edge_list(
    spec_edges: set[tuple[str, str]], table: frozenset[tuple[StrEnum, StrEnum]]
) -> None:
    assert {(source.value, target.value) for source, target in table} == spec_edges
