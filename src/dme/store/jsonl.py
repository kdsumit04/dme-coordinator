import fcntl
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import structlog

from dme.domain.events import Event, NewEvent
from dme.domain.ids import CaseId, parse_case_id
from dme.engine.clock import Clock
from dme.store.event_store import ConcurrencyConflict, Stamp, stamp_events

EVENTS_DIRECTORY = "events"
LOG_SUFFIX = ".jsonl"
LINE_END = b"\n"
FILE_MODE = 0o600
MARKER_PREFIX = b'{"batch_end":'
INITIAL_TAIL_WINDOW = 4096
MARKER_PATTERN = re.compile(rb'\{"batch_end":(\d+)\}(?:\n|\Z)')
INNER_MARKER_PATTERN = re.compile(rb'\n\{"batch_end":(\d+)\}(?:\n|\Z)')

log = structlog.get_logger()


@dataclass(frozen=True)
class Marker:
    end: int
    seq: int
    complete_line: bool


NO_MARKER = Marker(end=0, seq=0, complete_line=True)


def _marker_line(seq: int) -> bytes:
    return MARKER_PREFIX + str(seq).encode() + b"}" + LINE_END


def _last_marker_in(window: bytes, window_start: int) -> Marker | None:
    pattern = MARKER_PATTERN if window_start == 0 else INNER_MARKER_PATTERN
    matches = list(pattern.finditer(window))
    if not matches:
        return None
    match = matches[-1]
    return Marker(
        end=window_start + match.end(),
        seq=int(match.group(1)),
        complete_line=match.group(0).endswith(LINE_END),
    )


def _committed_end(content: bytes) -> int:
    marker = _last_marker_in(content, 0)
    return NO_MARKER.end if marker is None else marker.end


def _open_log(path: Path) -> BinaryIO:
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT | os.O_APPEND, FILE_MODE)
    return os.fdopen(descriptor, "ab+")


class JsonlEventStore:
    def __init__(self, root_dir: Path, clock: Clock) -> None:
        self._events_dir = root_dir / EVENTS_DIRECTORY
        self._clock = clock

    def _path(self, case_id: CaseId) -> Path:
        return self._events_dir / f"{parse_case_id(case_id)}{LOG_SUFFIX}"

    def append(
        self, case_id: CaseId, events: Sequence[NewEvent], expected_version: int
    ) -> list[Event]:
        path = self._path(case_id)
        if not events:
            return []
        if not path.exists() and expected_version != 0:
            raise ConcurrencyConflict(case_id, expected_version, 0)
        self._events_dir.mkdir(parents=True, exist_ok=True)
        with _open_log(path) as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            marker = self._repair_tail(handle, case_id)
            actual = self._current_version(marker)
            if actual != expected_version:
                raise ConcurrencyConflict(case_id, expected_version, actual)
            stamped = stamp_events(case_id, events, Stamp(actual, self._clock.now()))
            lines = [event.model_dump_json().encode() + LINE_END for event in stamped]
            handle.write(b"".join(lines) + _marker_line(stamped[-1].seq))
            handle.flush()
            os.fsync(handle.fileno())
        return stamped

    def _repair_tail(self, handle: BinaryIO, case_id: CaseId) -> Marker:
        size = os.fstat(handle.fileno()).st_size
        marker = self._find_last_marker(handle, size)
        if marker.end < size:
            os.ftruncate(handle.fileno(), marker.end)
            log.warning("event_log_tail_repaired", case_id=case_id, bytes_dropped=size - marker.end)
        elif not marker.complete_line:
            handle.write(LINE_END)
        return marker

    def _find_last_marker(self, handle: BinaryIO, size: int) -> Marker:
        window = INITIAL_TAIL_WINDOW
        while True:
            start = max(0, size - window)
            found = _last_marker_in(os.pread(handle.fileno(), size - start, start), start)
            if found is not None:
                return found
            if start == 0:
                return NO_MARKER
            window *= 2

    def _current_version(self, marker: Marker) -> int:
        return marker.seq

    def read(self, case_id: CaseId, after_seq: int = 0, limit: int | None = None) -> list[Event]:
        path = self._path(case_id)
        if not path.exists():
            return []
        raw = path.read_bytes()
        content = raw[: _committed_end(raw)]
        lines = [line for line in content.splitlines() if not line.startswith(MARKER_PREFIX)]
        events = [Event.model_validate_json(line) for line in lines]
        tail = [event for event in events if event.seq > after_seq]
        return tail if limit is None else tail[:limit]

    def list_case_ids(self) -> list[CaseId]:
        if not self._events_dir.exists():
            return []
        return sorted(CaseId(path.stem) for path in self._events_dir.glob(f"*{LOG_SUFFIX}"))
