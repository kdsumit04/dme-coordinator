import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from dme.domain import events as ev
from dme.domain.ids import SupplierId
from dme.domain.models import Answer, AnswerValue, SupplierField

DIGITS = re.compile(r"\d+")
ONLY_VERIFIED_EXPLANATION = "only verified supplier"
DELIVERY_EXPLANATION = "earliest delivery: {days} business {unit}"
PARTICIPATING_EXPLANATION = "participating supplier, tied on delivery time"
DISTANCE_EXPLANATION = "closest: {miles:.1f} miles, tied on delivery time and participation"
TIE_BREAK_EXPLANATION = "tied on every key; lowest supplier id"
NEXT_STANDBY_EXPLANATION = "next standby"


@dataclass(frozen=True)
class RankedSupplier:
    supplier_id: SupplierId
    answers: Mapping[SupplierField, Answer]
    distance_miles: float


class NothingToRank(ValueError):
    pass


def delivery_business_days(answers: Mapping[SupplierField, Answer]) -> int | None:
    answer = answers.get(SupplierField.EARLIEST_DELIVERY_BUSINESS_DAYS)
    if answer is None or answer.value is not AnswerValue.YES or answer.detail is None:
        return None
    found = DIGITS.search(answer.detail)
    return None if found is None else int(found.group(0))


def _participates(supplier: RankedSupplier) -> bool:
    answer = supplier.answers.get(SupplierField.PARTICIPATING_SUPPLIER)
    return answer is not None and answer.value is AnswerValue.YES


def _delivery_key(supplier: RankedSupplier) -> tuple[int, int]:
    days = delivery_business_days(supplier.answers)
    return (1, 0) if days is None else (0, days)


def _participation_key(supplier: RankedSupplier) -> int:
    return 0 if _participates(supplier) else 1


# D13 step 3: delivery, participation, distance, supplier id
def _order_key(supplier: RankedSupplier) -> tuple[tuple[int, int], int, float, str]:
    return (
        _delivery_key(supplier),
        _participation_key(supplier),
        supplier.distance_miles,
        supplier.supplier_id,
    )


def _delivery_text(winner: RankedSupplier) -> str:
    days = delivery_business_days(winner.answers) or 0
    unit = "day" if days == 1 else "days"
    return DELIVERY_EXPLANATION.format(days=days, unit=unit)


def _explain(winner: RankedSupplier, runner_up: RankedSupplier) -> str:
    if _delivery_key(winner) != _delivery_key(runner_up):
        return _delivery_text(winner)
    if _participation_key(winner) != _participation_key(runner_up):
        return PARTICIPATING_EXPLANATION
    if winner.distance_miles != runner_up.distance_miles:
        return DISTANCE_EXPLANATION.format(miles=winner.distance_miles)
    return TIE_BREAK_EXPLANATION


def rank(suppliers: Sequence[RankedSupplier]) -> ev.SupplierSelected:
    if not suppliers:
        raise NothingToRank("selection needs at least one verified supplier")
    ordered = sorted(suppliers, key=_order_key)
    explanation = ONLY_VERIFIED_EXPLANATION if len(ordered) == 1 else _explain(*ordered[:2])
    return ev.SupplierSelected(
        supplier_id=ordered[0].supplier_id,
        rank_explanation=explanation,
        standby_ids=tuple(supplier.supplier_id for supplier in ordered[1:]),
    )
