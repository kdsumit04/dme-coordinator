from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from dme.domain.events import Event, NewEvent, event_id_for
from dme.domain.ids import CaseId


class ConcurrencyConflict(Exception):
    def __init__(self, case_id: CaseId, expected: int, actual: int) -> None:
        super().__init__(f"case {case_id}: expected version {expected}, actual {actual}")
        self.case_id = case_id
        self.expected = expected
        self.actual = actual


class EventStore(Protocol):
    def append(
        self, case_id: CaseId, events: Sequence[NewEvent], expected_version: int
    ) -> list[Event]: ...

    def read(
        self, case_id: CaseId, after_seq: int = 0, limit: int | None = None
    ) -> list[Event]: ...

    def list_case_ids(self) -> list[CaseId]: ...


@dataclass(frozen=True)
class Stamp:
    version: int
    recorded_at: datetime


def stamp_events(case_id: CaseId, events: Sequence[NewEvent], stamp: Stamp) -> list[Event]:
    return [
        Event(
            **dict(new_event),
            event_id=event_id_for(case_id, seq),
            case_id=case_id,
            seq=seq,
            type=new_event.payload.type,
            recorded_at=stamp.recorded_at,
        )
        for seq, new_event in enumerate(events, start=stamp.version + 1)
    ]
