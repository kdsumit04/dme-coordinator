from datetime import UTC, datetime

import pytest

from dme.policy.business_calendar import BusinessCalendar, CounterpartyKind
from tests.unit.engine.support import ct

SUPPLIER = CounterpartyKind.SUPPLIER
PCP = CounterpartyKind.PCP
PATIENT = CounterpartyKind.PATIENT


def test_t2_1_friday_afternoon_two_business_hours_lands_monday_morning(
    calendar: BusinessCalendar,
) -> None:
    assert calendar.add_business_hours(ct(12, 11, 16, 59), 2, SUPPLIER) == ct(12, 14, 10, 59)


def test_t2_2_christmas_is_skipped_by_business_hours(calendar: BusinessCalendar) -> None:
    assert calendar.add_business_hours(ct(12, 24, 16, 0), 2, SUPPLIER) == ct(12, 28, 10, 0)


def test_christmas_is_skipped_by_business_days(calendar: BusinessCalendar) -> None:
    assert calendar.add_business_days(ct(12, 24, 10, 0), 1, SUPPLIER) == ct(12, 28, 10, 0)
    assert calendar.business_day_open(ct(12, 24, 10, 0), 1, SUPPLIER) == ct(12, 28, 9, 0)


def test_new_years_day_is_skipped(calendar: BusinessCalendar) -> None:
    assert calendar.business_day_open(ct(12, 31, 12, 0), 1, SUPPLIER) == ct(1, 4, 9, 0, 2027)


def test_t2_6_business_hours_across_the_autumn_dst_weekend_land_on_the_right_utc_instant(
    calendar: BusinessCalendar,
) -> None:
    result = calendar.add_business_hours(ct(10, 30, 16, 0), 2, SUPPLIER)

    assert result == datetime(2026, 11, 2, 16, 0, tzinfo=UTC)
    assert result == ct(11, 2, 10, 0)


def test_t2_6_business_hours_across_the_spring_dst_weekend(calendar: BusinessCalendar) -> None:
    result = calendar.add_business_hours(ct(3, 12, 16, 0, 2027), 2, SUPPLIER)

    assert result == datetime(2027, 3, 15, 15, 0, tzinfo=UTC)


def test_t2_6_business_days_keep_the_local_wall_clock_across_dst(
    calendar: BusinessCalendar,
) -> None:
    result = calendar.add_business_days(ct(10, 30, 10, 0), 1, SUPPLIER)

    assert result == datetime(2026, 11, 2, 16, 0, tzinfo=UTC)


@pytest.mark.parametrize(
    ("kind", "just_before_open", "open_", "last_minute", "close"),
    [
        (SUPPLIER, ct(12, 14, 8, 59), ct(12, 14, 9, 0), ct(12, 14, 16, 59), ct(12, 14, 17, 0)),
        (PCP, ct(12, 14, 8, 29), ct(12, 14, 8, 30), ct(12, 14, 16, 29), ct(12, 14, 16, 30)),
        (PATIENT, ct(12, 14, 9, 59), ct(12, 14, 10, 0), ct(12, 14, 18, 59), ct(12, 14, 19, 0)),
    ],
)
def test_window_is_open_at_start_and_closed_at_end(
    calendar: BusinessCalendar,
    kind: CounterpartyKind,
    just_before_open: datetime,
    open_: datetime,
    last_minute: datetime,
    close: datetime,
) -> None:
    assert [calendar.is_open(m, kind) for m in (just_before_open, open_, last_minute, close)] == [
        False,
        True,
        True,
        False,
    ]


def test_weekend_and_holiday_are_closed_all_day(calendar: BusinessCalendar) -> None:
    assert not calendar.is_open(ct(12, 12, 11, 0), SUPPLIER)
    assert not calendar.is_open(ct(12, 25, 11, 0), SUPPLIER)


@pytest.mark.parametrize(
    ("moment", "expected"),
    [
        (ct(12, 14, 7, 0), ct(12, 14, 9, 0)),
        (ct(12, 14, 11, 0), ct(12, 14, 11, 0)),
        (ct(12, 14, 17, 0), ct(12, 15, 9, 0)),
        (ct(12, 11, 18, 0), ct(12, 14, 9, 0)),
        (ct(12, 12, 11, 0), ct(12, 14, 9, 0)),
        (ct(12, 24, 17, 30), ct(12, 28, 9, 0)),
        (ct(12, 25, 11, 0), ct(12, 28, 9, 0)),
    ],
)
def test_next_open_rolls_forward_to_the_next_open_instant(
    calendar: BusinessCalendar, moment: datetime, expected: datetime
) -> None:
    assert calendar.next_open(moment, SUPPLIER) == expected


def test_next_open_uses_each_counterparty_window(calendar: BusinessCalendar) -> None:
    moment = ct(12, 14, 8, 0)

    assert calendar.next_open(moment, PCP) == ct(12, 14, 8, 30)
    assert calendar.next_open(moment, PATIENT) == ct(12, 14, 10, 0)


def test_business_hours_span_several_days(calendar: BusinessCalendar) -> None:
    assert calendar.add_business_hours(ct(12, 14, 10, 0), 8, SUPPLIER) == ct(12, 15, 10, 0)
    assert calendar.add_business_hours(ct(12, 14, 10, 0), 24, SUPPLIER) == ct(12, 17, 10, 0)


def test_business_hours_ending_exactly_at_close_roll_to_the_next_open(
    calendar: BusinessCalendar,
) -> None:
    assert calendar.add_business_hours(ct(12, 14, 15, 0), 2, SUPPLIER) == ct(12, 15, 9, 0)
    assert calendar.add_business_hours(ct(12, 14, 15, 0), 1, SUPPLIER) == ct(12, 14, 16, 0)


def test_t2_1_pcp_window_friday_close_plus_two_hours_lands_monday_morning(
    calendar: BusinessCalendar,
) -> None:
    assert calendar.add_business_hours(ct(12, 11, 16, 30), 2, PCP) == ct(12, 14, 10, 30)
    assert calendar.add_business_hours(ct(12, 11, 16, 29), 2, PCP) == ct(12, 14, 10, 29)


def test_t2_1_patient_window_friday_evening_plus_two_hours_lands_monday_morning(
    calendar: BusinessCalendar,
) -> None:
    assert calendar.add_business_hours(ct(12, 11, 18, 59), 2, PATIENT) == ct(12, 14, 11, 59)


def test_results_are_never_at_or_after_close(calendar: BusinessCalendar) -> None:
    for kind in CounterpartyKind:
        for hour in range(6, 21):
            moment = ct(12, 14, hour, 0)
            for result in (
                calendar.add_business_hours(moment, 1, kind),
                calendar.add_business_hours(moment, 3, kind),
                calendar.add_business_days(moment, 1, kind),
            ):
                assert calendar.is_open(result, kind)


def test_business_hours_started_after_hours_count_from_the_next_open(
    calendar: BusinessCalendar,
) -> None:
    assert calendar.add_business_hours(ct(12, 14, 20, 0), 2, SUPPLIER) == ct(12, 15, 11, 0)


@pytest.mark.parametrize(
    ("moment", "expected"),
    [
        (ct(12, 14, 10, 30), ct(12, 15, 10, 30)),
        (ct(12, 18, 10, 30), ct(12, 21, 10, 30)),
        (ct(12, 14, 7, 0), ct(12, 15, 9, 0)),
        (ct(12, 14, 18, 0), ct(12, 15, 9, 0)),
        (ct(12, 12, 10, 30), ct(12, 14, 10, 30)),
    ],
)
def test_add_business_days_keeps_local_time_or_clamps_to_the_window_open(
    calendar: BusinessCalendar, moment: datetime, expected: datetime
) -> None:
    assert calendar.add_business_days(moment, 1, SUPPLIER) == expected


def test_add_business_days_counts_each_business_day(calendar: BusinessCalendar) -> None:
    assert calendar.add_business_days(ct(12, 14, 10, 0), 4, SUPPLIER) == ct(12, 18, 10, 0)
    assert calendar.add_business_days(ct(12, 14, 10, 0), 5, SUPPLIER) == ct(12, 21, 10, 0)


def test_results_are_utc_aware(calendar: BusinessCalendar) -> None:
    result = calendar.next_open(ct(12, 12, 11, 0), SUPPLIER)

    assert result.utcoffset() is not None
    assert result.tzinfo is UTC


def test_opens_a_window_only_on_business_day_opens(calendar: BusinessCalendar) -> None:
    assert calendar.opens_a_window(ct(12, 14, 9, 0))
    assert calendar.opens_a_window(ct(12, 14, 8, 30))
    assert calendar.opens_a_window(ct(12, 14, 10, 0))
    assert not calendar.opens_a_window(ct(12, 14, 9, 1))
    assert not calendar.opens_a_window(ct(12, 12, 9, 0))
    assert not calendar.opens_a_window(ct(12, 25, 9, 0))
