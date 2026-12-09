import multiprocessing.synchronize as mp_sync
import time
from datetime import UTC, datetime
from multiprocessing.queues import Queue
from pathlib import Path

from dme.domain import events as ev
from dme.domain.ids import CaseId
from dme.domain.models import Actor, ActorKind
from dme.engine.clock import SimulatedClock
from dme.store.event_store import ConcurrencyConflict
from dme.store.jsonl import JsonlEventStore, Marker

RACE_WIDENING_SECONDS = 0.5
WON = "won"
LOST = "lost"
START = datetime(2026, 12, 14, 15, 0, tzinfo=UTC)


class SlowVersionReadStore(JsonlEventStore):
    def _current_version(self, marker: Marker) -> int:
        version = super()._current_version(marker)
        time.sleep(RACE_WIDENING_SECONDS)
        return version


def append_after_barrier(
    root: Path, case_id: str, marker: str, barrier: mp_sync.Barrier, results: "Queue[str]"
) -> None:
    store = SlowVersionReadStore(root, SimulatedClock(START))
    event = ev.NewEvent(
        payload=ev.OrderFaxResent(reason=marker),
        occurred_at=START,
        actor=Actor(kind=ActorKind.ENGINE),
    )
    barrier.wait()
    try:
        store.append(CaseId(case_id), [event, event], expected_version=0)
    except ConcurrencyConflict:
        results.put(f"{LOST}:{marker}")
    else:
        results.put(f"{WON}:{marker}")
