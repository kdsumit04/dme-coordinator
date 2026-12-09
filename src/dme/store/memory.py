import threading
from collections.abc import Sequence

from dme.domain.events import Event, NewEvent
from dme.domain.ids import CaseId, parse_case_id
from dme.engine.clock import Clock
from dme.store.event_store import ConcurrencyConflict, Stamp, stamp_events


class InMemoryEventStore:
    def __init__(self, clock: Clock) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._logs: dict[CaseId, list[Event]] = {}

    def append(
        self, case_id: CaseId, events: Sequence[NewEvent], expected_version: int
    ) -> list[Event]:
        parse_case_id(case_id)
        with self._lock:
            log = self._logs.setdefault(case_id, [])
            if len(log) != expected_version:
                raise ConcurrencyConflict(case_id, expected_version, len(log))
            stamped = stamp_events(case_id, events, Stamp(len(log), self._clock.now()))
            log.extend(stamped)
            return stamped

    def read(self, case_id: CaseId, after_seq: int = 0, limit: int | None = None) -> list[Event]:
        with self._lock:
            tail = self._logs.get(case_id, [])[after_seq:]
        return tail if limit is None else tail[:limit]

    def list_case_ids(self) -> list[CaseId]:
        with self._lock:
            return sorted(case_id for case_id, log in self._logs.items() if log)
