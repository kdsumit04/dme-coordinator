from enum import StrEnum

from dme.domain.models import (
    EscalationStatus,
    FulfillmentStatus,
    OrderStatus,
    PatientStatus,
    SupplierContactStatus,
)

type Edges[S: StrEnum] = frozenset[tuple[S, S]]

_S = SupplierContactStatus
_O = OrderStatus
_F = FulfillmentStatus
_P = PatientStatus

SUPPLIER_REOPENABLE = (_S.UNREACHABLE, _S.DISQUALIFIED, _S.SKIPPED)

SUPPLIER_CONTACT_TRANSITIONS: Edges[SupplierContactStatus] = frozenset(
    {
        (_S.UNTRIED, _S.CALLING),
        (_S.UNTRIED, _S.SKIPPED),
        (_S.CALLING, _S.RETRY_SCHEDULED),
        (_S.CALLING, _S.UNREACHABLE),
        (_S.CALLING, _S.QUALIFIED),
        (_S.CALLING, _S.DISQUALIFIED),
        (_S.CALLING, _S.NEEDS_CLARIFICATION),
        (_S.RETRY_SCHEDULED, _S.CALLING),
        (_S.RETRY_SCHEDULED, _S.SKIPPED),
        (_S.NEEDS_CLARIFICATION, _S.CALLING),
        (_S.NEEDS_CLARIFICATION, _S.SKIPPED),
        (_S.QUALIFIED, _S.VERIFIED),
        (_S.QUALIFIED, _S.DISPUTED),
        (_S.DISPUTED, _S.CALLING),
        (_S.DISPUTED, _S.SKIPPED),
        (_S.VERIFIED, _S.CALLING),
        (_S.VERIFIED, _S.SELECTED),
        (_S.SELECTED, _S.COMMIT_CALLING),
        (_S.COMMIT_CALLING, _S.COMMITTED),
        (_S.COMMIT_CALLING, _S.COMMIT_RETRY),
        (_S.COMMIT_CALLING, _S.COMMIT_FAILED),
        (_S.COMMIT_RETRY, _S.COMMIT_CALLING),
        (_S.COMMITTED, _S.DEFAULTED),
        *((status, _S.CALLING) for status in SUPPLIER_REOPENABLE),
    }
)

ORDER_TRANSITIONS: Edges[OrderStatus] = frozenset(
    {
        (_O.NOT_STARTED, _O.REQUESTED),
        (_O.REQUESTED, _O.REQUESTED),
        (_O.REQUESTED, _O.AWAITING),
        (_O.REQUESTED, _O.RECEIVED),
        (_O.REQUESTED, _O.STALLED),
        (_O.AWAITING, _O.AWAITING),
        (_O.AWAITING, _O.RECEIVED),
        (_O.AWAITING, _O.STALLED),
        (_O.RECEIVED, _O.VALID),
        (_O.RECEIVED, _O.DEFECTIVE),
        (_O.DEFECTIVE, _O.AWAITING),
        (_O.DEFECTIVE, _O.STALLED),
        (_O.STALLED, _O.RECEIVED),
        (_O.STALLED, _O.AWAITING),
    }
)

FULFILLMENT_TRANSITIONS: Edges[FulfillmentStatus] = frozenset(
    {
        (_F.BLOCKED, _F.HANDOFF_SENT),
        (_F.HANDOFF_SENT, _F.HANDOFF_CONFIRMED),
        (_F.HANDOFF_SENT, _F.BLOCKED),
        (_F.HANDOFF_CONFIRMED, _F.WINDOW_PROPOSED),
        (_F.HANDOFF_CONFIRMED, _F.BLOCKED),
        (_F.WINDOW_PROPOSED, _F.DELIVERY_SCHEDULED),
        (_F.WINDOW_PROPOSED, _F.HANDOFF_CONFIRMED),
        (_F.WINDOW_PROPOSED, _F.BLOCKED),
        (_F.DELIVERY_SCHEDULED, _F.DELIVERED),
        (_F.DELIVERY_SCHEDULED, _F.HANDOFF_CONFIRMED),
        (_F.DELIVERY_SCHEDULED, _F.BLOCKED),
    }
)

PATIENT_TRANSITIONS: Edges[PatientStatus] = frozenset(
    {
        (_P.IDLE, _P.AWAITING_REPLY),
        (_P.AWAITING_REPLY, _P.IDLE),
        (_P.AWAITING_REPLY, _P.UNREACHABLE),
        (_P.AWAITING_REPLY, _P.NEEDS_HUMAN),
        (_P.UNREACHABLE, _P.AWAITING_REPLY),
        (_P.NEEDS_HUMAN, _P.IDLE),
        *((status, _P.SUSPENDED) for status in PatientStatus),
    }
)

ESCALATION_TRANSITIONS: Edges[EscalationStatus] = frozenset(
    {(EscalationStatus.OPEN, EscalationStatus.RESOLVED)}
)


class IllegalTransition(Exception):
    def __init__(self, entity: str, current: StrEnum, target: StrEnum) -> None:
        super().__init__(f"illegal {entity} transition {current.value} -> {target.value}")
        self.entity = entity
        self.current = current
        self.target = target


def transition[S: StrEnum](table: Edges[S], current: S, target: S) -> S:
    if (current, target) not in table:
        raise IllegalTransition(type(current).__name__, current, target)
    return target
