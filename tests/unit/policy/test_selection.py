import pytest

from dme.domain import events as ev
from dme.domain.ids import SupplierId
from dme.domain.models import Answer, AnswerValue, SupplierField
from dme.policy.selection import NothingToRank, RankedSupplier, delivery_business_days, rank

DELIVERY = SupplierField.EARLIEST_DELIVERY_BUSINESS_DAYS
PARTICIPATING = SupplierField.PARTICIPATING_SUPPLIER


def _supplier(
    name: str, distance: float, days: int | None = None, participating: bool = False
) -> RankedSupplier:
    found: dict[SupplierField, Answer] = {}
    if days is not None:
        found[DELIVERY] = Answer(value=AnswerValue.YES, detail=f"{days} business days")
    value = AnswerValue.YES if participating else AnswerValue.NO
    found[PARTICIPATING] = Answer(value=value)
    return RankedSupplier(SupplierId(name), found, distance)


def _selected(supplier: str, explanation: str, *standbys: str) -> ev.SupplierSelected:
    return ev.SupplierSelected(
        supplier_id=SupplierId(supplier),
        rank_explanation=explanation,
        standby_ids=tuple(SupplierId(s) for s in standbys),
    )


def test_t5_3_earliest_delivery_beats_participation_and_distance() -> None:
    suppliers = [
        _supplier("near", 0.5, days=4, participating=True),
        _supplier("fast", 9.0, days=2),
        _supplier("unknown", 0.1, participating=True),
    ]

    assert rank(suppliers) == _selected(
        "fast", "earliest delivery: 2 business days", "near", "unknown"
    )


def test_t5_3_unknown_delivery_ranks_after_any_known_delivery() -> None:
    suppliers = [_supplier("unknown", 0.1, participating=True), _supplier("slow", 9.0, days=30)]

    assert rank(suppliers) == _selected("slow", "earliest delivery: 30 business days", "unknown")


def test_t5_3_participation_breaks_a_delivery_tie() -> None:
    suppliers = [
        _supplier("alpha", 1.0, days=3),
        _supplier("beta", 5.0, days=3, participating=True),
    ]

    assert rank(suppliers) == _selected(
        "beta", "participating supplier, tied on delivery time", "alpha"
    )


def test_t5_3_distance_breaks_a_delivery_and_participation_tie() -> None:
    suppliers = [_supplier("far", 6.25, days=3), _supplier("near", 2.04, days=3)]

    assert rank(suppliers) == _selected(
        "near", "closest: 2.0 miles, tied on delivery time and participation", "far"
    )


def test_t5_3_supplier_id_breaks_every_other_tie() -> None:
    suppliers = [_supplier("beta", 2.0, days=3), _supplier("alpha", 2.0, days=3)]

    assert rank(suppliers) == _selected("alpha", "tied on every key; lowest supplier id", "beta")


def test_t5_3_both_unknown_delivery_falls_through_to_the_next_key() -> None:
    suppliers = [_supplier("alpha", 1.0), _supplier("beta", 5.0, participating=True)]

    assert rank(suppliers).supplier_id == "beta"


def test_t5_3_one_business_day_is_singular() -> None:
    suppliers = [_supplier("a", 1.0, days=1), _supplier("b", 1.0, days=2)]

    assert rank(suppliers).rank_explanation == "earliest delivery: 1 business day"


def test_t5_3_standbys_follow_in_rank_order() -> None:
    suppliers = [
        _supplier("c", 1.0, days=5),
        _supplier("a", 1.0, days=3),
        _supplier("b", 1.0, days=4),
    ]

    assert rank(suppliers).standby_ids == ("b", "c")


def test_t5_3_a_lone_verified_supplier_is_selected_with_no_standbys() -> None:
    assert rank([_supplier("only", 1.0)]) == _selected("only", "only verified supplier")


def test_ranking_nothing_fails_fast() -> None:
    with pytest.raises(NothingToRank):
        rank([])


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        (Answer(value=AnswerValue.YES, detail="about 2 business days"), 2),
        (Answer(value=AnswerValue.YES, detail="next day"), None),
        (Answer(value=AnswerValue.YES), None),
        (Answer(value=AnswerValue.UNKNOWN, detail="3 days"), None),
        (Answer(value=AnswerValue.NO, detail="3 days"), None),
    ],
)
def test_delivery_business_days_reads_the_number_from_a_yes_answer(
    answer: Answer, expected: int | None
) -> None:
    assert delivery_business_days({DELIVERY: answer}) == expected


def test_delivery_business_days_is_none_without_the_field() -> None:
    assert delivery_business_days({}) is None
