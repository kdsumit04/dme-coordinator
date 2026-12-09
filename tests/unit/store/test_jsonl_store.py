import json
import os
from pathlib import Path

import pytest
from structlog.testing import capture_logs

from dme.domain.ids import CaseId
from dme.engine.clock import SimulatedClock
from dme.store.event_store import ConcurrencyConflict
from dme.store.jsonl import JsonlEventStore
from tests.unit.store.conftest import suspended_event

CASE = CaseId("case-1")
HALF_LINE = b'{"event_id": "case-1:2", "case_id": "case-1", "seq": 2, "pay'


def _log_path(root: Path) -> Path:
    return root / "events" / "case-1.jsonl"


def test_file_holds_one_json_object_per_line(tmp_path: Path, clock: SimulatedClock) -> None:
    store = JsonlEventStore(tmp_path, clock)
    store.append(CASE, [suspended_event(), suspended_event()], expected_version=0)

    lines = _log_path(tmp_path).read_text(encoding="utf-8").splitlines()

    assert [json.loads(line).get("seq") for line in lines] == [1, 2, None]
    assert json.loads(lines[0])["event_id"] == "case-1:1"
    assert lines[2] == '{"batch_end":2}'


def test_torn_tail_is_repaired_before_the_next_append(
    tmp_path: Path, clock: SimulatedClock
) -> None:
    store = JsonlEventStore(tmp_path, clock)
    store.append(CASE, [suspended_event()], expected_version=0)
    with _log_path(tmp_path).open("ab") as handle:
        handle.write(HALF_LINE)

    with capture_logs() as logs:
        store.append(CASE, [suspended_event()], expected_version=1)

    assert [e.seq for e in store.read(CASE)] == [1, 2]
    assert logs == [
        {
            "event": "event_log_tail_repaired",
            "log_level": "warning",
            "case_id": "case-1",
            "bytes_dropped": len(HALF_LINE),
        }
    ]
    assert _log_path(tmp_path).read_bytes().endswith(b"\n")


def test_reading_a_torn_log_ignores_the_partial_line_without_repairing(
    tmp_path: Path, clock: SimulatedClock
) -> None:
    store = JsonlEventStore(tmp_path, clock)
    store.append(CASE, [suspended_event()], expected_version=0)
    with _log_path(tmp_path).open("ab") as handle:
        handle.write(HALF_LINE)

    assert [e.seq for e in store.read(CASE)] == [1]
    assert _log_path(tmp_path).read_bytes().endswith(HALF_LINE)


def test_clean_append_logs_no_repair(tmp_path: Path, clock: SimulatedClock) -> None:
    store = JsonlEventStore(tmp_path, clock)

    with capture_logs() as logs:
        store.append(CASE, [suspended_event()], expected_version=0)
        store.append(CASE, [suspended_event()], expected_version=1)

    assert logs == []


def test_a_second_store_instance_sees_the_same_version(
    tmp_path: Path, clock: SimulatedClock
) -> None:
    JsonlEventStore(tmp_path, clock).append(CASE, [suspended_event()], expected_version=0)

    reopened = JsonlEventStore(tmp_path, clock)

    assert reopened.read(CASE)[0].event_id == "case-1:1"
    assert reopened.list_case_ids() == [CASE]


def _three_event_batch_cut_inside_third_line(root: Path, clock: SimulatedClock) -> JsonlEventStore:
    store = JsonlEventStore(root, clock)
    store.append(CASE, [suspended_event()], expected_version=0)
    store.append(CASE, [suspended_event() for _ in range(3)], expected_version=1)
    lines = _log_path(root).read_bytes().splitlines(keepends=True)
    third_event_of_batch = lines[4]
    cut_at = sum(len(line) for line in lines[:4]) + len(third_event_of_batch) // 2
    os.truncate(_log_path(root), cut_at)
    return store


def test_batch_cut_inside_its_third_line_is_invisible_and_the_old_version_still_appends(
    tmp_path: Path, clock: SimulatedClock
) -> None:
    store = _three_event_batch_cut_inside_third_line(tmp_path, clock)

    assert [e.seq for e in store.read(CASE)] == [1]
    with capture_logs() as logs:
        stored = store.append(CASE, [suspended_event()], expected_version=1)

    assert [e.seq for e in stored] == [2]
    assert [e.seq for e in store.read(CASE)] == [1, 2]
    assert [entry["event"] for entry in logs] == ["event_log_tail_repaired"]
    assert logs[0]["bytes_dropped"] > 0


def test_stale_version_after_a_cut_batch_conflicts(tmp_path: Path, clock: SimulatedClock) -> None:
    store = _three_event_batch_cut_inside_third_line(tmp_path, clock)

    with pytest.raises(ConcurrencyConflict) as conflict:
        store.append(CASE, [suspended_event()], expected_version=4)

    assert (conflict.value.expected, conflict.value.actual) == (4, 1)


def test_final_marker_missing_only_its_newline_counts_as_committed(
    tmp_path: Path, clock: SimulatedClock
) -> None:
    store = JsonlEventStore(tmp_path, clock)
    store.append(CASE, [suspended_event()], expected_version=0)
    os.truncate(_log_path(tmp_path), _log_path(tmp_path).stat().st_size - 1)
    assert [e.seq for e in store.read(CASE)] == [1]

    with capture_logs() as logs:
        store.append(CASE, [suspended_event()], expected_version=1)

    assert logs == []
    assert [e.seq for e in store.read(CASE)] == [1, 2]
    assert b'}{"payload"' not in _log_path(tmp_path).read_bytes()


def test_events_without_any_marker_are_dropped_on_repair(
    tmp_path: Path, clock: SimulatedClock
) -> None:
    store = JsonlEventStore(tmp_path, clock)
    store.append(CASE, [suspended_event()], expected_version=0)
    first_line = _log_path(tmp_path).read_bytes().splitlines(keepends=True)[0]
    _log_path(tmp_path).write_bytes(first_line)

    assert store.read(CASE) == []
    store.append(CASE, [suspended_event()], expected_version=0)

    assert [e.seq for e in store.read(CASE)] == [1]


def test_failed_append_on_a_new_case_leaves_no_file(tmp_path: Path, clock: SimulatedClock) -> None:
    store = JsonlEventStore(tmp_path, clock)

    with pytest.raises(ConcurrencyConflict):
        store.append(CASE, [suspended_event()], expected_version=3)

    assert store.list_case_ids() == []
    assert not _log_path(tmp_path).exists()


def test_log_file_is_created_owner_only(tmp_path: Path, clock: SimulatedClock) -> None:
    JsonlEventStore(tmp_path, clock).append(CASE, [suspended_event()], expected_version=0)

    assert _log_path(tmp_path).stat().st_mode & 0o777 == 0o600


def test_append_fsyncs_the_log_file_after_writing(
    tmp_path: Path, clock: SimulatedClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced_sizes: list[int] = []
    real_fsync = os.fsync

    def spy(descriptor: int) -> None:
        synced_sizes.append(os.fstat(descriptor).st_size)
        real_fsync(descriptor)

    monkeypatch.setattr(os, "fsync", spy)
    JsonlEventStore(tmp_path, clock).append(CASE, [suspended_event()], expected_version=0)

    assert synced_sizes == [_log_path(tmp_path).stat().st_size]
