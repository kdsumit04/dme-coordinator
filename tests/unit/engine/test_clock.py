from datetime import UTC, datetime, timedelta, timezone

import pytest
from hypothesis import given
from hypothesis import strategies as st

from dme.engine.clock import (
    ClockWentBackwards,
    NaiveDatetimeError,
    SimulatedClock,
    SystemClock,
)

START = datetime(2026, 12, 14, 15, 0, tzinfo=UTC)


def test_advance_to_earlier_time_raises_and_keeps_time() -> None:
    clock = SimulatedClock(START)

    with pytest.raises(ClockWentBackwards):
        clock.advance_to(START - timedelta(seconds=1))

    assert clock.now() == START


def test_negative_advance_raises() -> None:
    clock = SimulatedClock(START)

    with pytest.raises(ClockWentBackwards):
        clock.advance(timedelta(seconds=-1))


def test_advance_and_advance_to_move_forward_exactly() -> None:
    clock = SimulatedClock(START)
    clock.advance(timedelta(hours=2))
    clock.advance_to(START + timedelta(hours=5))
    clock.advance_to(START + timedelta(hours=5))

    assert clock.now() == START + timedelta(hours=5)


@given(steps=st.lists(st.integers(min_value=-5, max_value=50), max_size=30))
def test_clock_never_moves_backward(steps: list[int]) -> None:
    clock = SimulatedClock(START)
    previous = clock.now()
    for step in steps:
        try:
            clock.advance(timedelta(minutes=step))
        except ClockWentBackwards:
            assert step < 0
        assert clock.now() >= previous
        previous = clock.now()


def test_naive_datetimes_are_rejected() -> None:
    naive = datetime(2026, 12, 14, 9, 0)

    with pytest.raises(NaiveDatetimeError):
        SimulatedClock(naive)
    with pytest.raises(NaiveDatetimeError):
        SimulatedClock(START).advance_to(naive)


def test_start_is_normalised_to_utc() -> None:
    chicago = timezone(timedelta(hours=-6))

    clock = SimulatedClock(datetime(2026, 12, 14, 9, 0, tzinfo=chicago))

    assert clock.now() == START
    assert clock.now().utcoffset() == timedelta(0)


def test_system_clock_is_timezone_aware_utc() -> None:
    assert SystemClock().now().utcoffset() == timedelta(0)
