from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from enum import StrEnum
from typing import Self
from zoneinfo import ZoneInfo

from dme.config import PolicyConfig

ONE_DAY = timedelta(days=1)
WEEKDAYS_OPEN = range(5)


class CounterpartyKind(StrEnum):
    SUPPLIER = "supplier"
    PCP = "pcp"
    PATIENT = "patient"


@dataclass(frozen=True)
class BusinessCalendar:
    zone: ZoneInfo
    holidays: frozenset[date]
    windows: Mapping[CounterpartyKind, tuple[time, time]]

    @classmethod
    def from_policy(cls, cfg: PolicyConfig) -> Self:
        return cls(
            zone=cfg.timezone,
            holidays=frozenset(cfg.holidays),
            windows={kind: getattr(cfg.business_hours, kind.value) for kind in CounterpartyKind},
        )

    def is_open(self, moment: datetime, kind: CounterpartyKind) -> bool:
        local = moment.astimezone(self.zone)
        start, end = self.windows[kind]
        return self._is_business_day(local.date()) and start <= local.time() < end

    def opens_a_window(self, moment: datetime) -> bool:
        local = moment.astimezone(self.zone)
        starts = {start for start, _ in self.windows.values()}
        return self._is_business_day(local.date()) and local.time() in starts

    def next_open(self, moment: datetime, kind: CounterpartyKind) -> datetime:
        local = moment.astimezone(self.zone)
        start, end = self.windows[kind]
        if self._is_business_day(local.date()) and local.time() < end:
            return max(moment, self._at(local.date(), start)).astimezone(UTC)
        return self._at(self._business_day_after(local.date(), 1), start)

    def add_business_hours(self, moment: datetime, hours: int, kind: CounterpartyKind) -> datetime:
        cursor = self.next_open(moment, kind)
        remaining = timedelta(hours=hours)
        while True:
            closes = self._at(cursor.astimezone(self.zone).date(), self.windows[kind][1])
            if remaining < closes - cursor:
                return cursor + remaining
            remaining -= closes - cursor
            cursor = self.next_open(closes, kind)

    def add_business_days(self, moment: datetime, days: int, kind: CounterpartyKind) -> datetime:
        local = moment.astimezone(self.zone)
        start, end = self.windows[kind]
        target = self._business_day_after(local.date(), days)
        within_window = start <= local.time() < end
        return self._at(target, local.time() if within_window else start)

    def business_day_open(self, moment: datetime, days: int, kind: CounterpartyKind) -> datetime:
        local = moment.astimezone(self.zone)
        return self._at(self._business_day_after(local.date(), days), self.windows[kind][0])

    def _is_business_day(self, day: date) -> bool:
        return day.weekday() in WEEKDAYS_OPEN and day not in self.holidays

    def _business_day_after(self, day: date, count: int) -> date:
        remaining = count
        while remaining > 0:
            day += ONE_DAY
            remaining -= self._is_business_day(day)
        return day

    def _at(self, day: date, wall_time: time) -> datetime:
        return datetime.combine(day, wall_time, tzinfo=self.zone).astimezone(UTC)
