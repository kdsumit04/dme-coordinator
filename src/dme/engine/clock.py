from datetime import UTC, datetime, timedelta
from typing import Protocol


class ClockWentBackwards(Exception):
    pass


class NaiveDatetimeError(ValueError):
    pass


class Clock(Protocol):
    def now(self) -> datetime: ...


def require_aware(moment: datetime) -> datetime:
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise NaiveDatetimeError(f"naive datetime {moment.isoformat()} rejected; use tz-aware UTC")
    return moment.astimezone(UTC)


class SystemClock:
    def now(self) -> datetime:
        return datetime.now(UTC)


class SimulatedClock:
    def __init__(self, start: datetime) -> None:
        self._now = require_aware(start)

    def now(self) -> datetime:
        return self._now

    def advance_to(self, moment: datetime) -> None:
        target = require_aware(moment)
        if target < self._now:
            raise ClockWentBackwards(
                f"cannot move from {self._now.isoformat()} to {target.isoformat()}"
            )
        self._now = target

    def advance(self, delta: timedelta) -> None:
        if delta < timedelta(0):
            raise ClockWentBackwards(f"cannot advance by negative {delta}")
        self._now += delta
