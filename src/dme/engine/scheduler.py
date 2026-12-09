import asyncio
from dataclasses import dataclass
from datetime import datetime

import structlog

from dme.domain.ids import CaseId
from dme.engine.case_engine import CaseEngine, TickResult
from dme.engine.clock import Clock, SimulatedClock
from dme.store.event_store import EventStore

log = structlog.get_logger()


class SimulatedClockRequired(Exception):
    pass


@dataclass(frozen=True)
class SchedulerReport:
    ticks: int
    clock_advances: int
    ended_at: datetime


class Scheduler:
    def __init__(self, engine: CaseEngine, store: EventStore, clock: Clock) -> None:
        self._engine = engine
        self._store = store
        self._clock = clock

    async def run_until(self, until: datetime | None = None) -> SchedulerReport:
        if not isinstance(self._clock, SimulatedClock):
            raise SimulatedClockRequired(type(self._clock).__name__)
        ticks = advances = 0
        while True:
            passes = await self._tick_until_idle()
            ticks += sum(len(results) for results in passes)
            wake = self._earliest_wake(passes[-1])
            if wake is None or (until is not None and wake > until):
                return SchedulerReport(ticks, advances, self._clock.now())
            self._clock.advance_to(wake)
            advances += 1

    async def _tick_until_idle(self) -> list[list[TickResult]]:
        passes: list[list[TickResult]] = []
        while not passes or any(result.appended for result in passes[-1]):
            passes.append(await self._tick_all_cases())
        return passes

    async def _tick_all_cases(self) -> list[TickResult]:
        case_ids = self._store.list_case_ids()
        return list(await asyncio.gather(*(self._guarded_tick(case_id) for case_id in case_ids)))

    async def _guarded_tick(self, case_id: CaseId) -> TickResult:
        try:
            return await self._engine.tick(case_id)
        except Exception as error:
            log.error(
                "tick_failed",
                case_id=case_id,
                error_type=type(error).__name__,
            )
            return await self._engine.raise_engine_stuck(case_id)

    def _earliest_wake(self, results: list[TickResult]) -> datetime | None:
        return min((r.next_wake_at for r in results if r.next_wake_at is not None), default=None)
