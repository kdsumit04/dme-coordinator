from datetime import timedelta

import pytest

from dme.domain.ids import CaseId, InvalidCaseId
from dme.engine.clock import SimulatedClock
from dme.store.event_store import ConcurrencyConflict, EventStore
from tests.unit.store.conftest import START, suspended_event

CASE = CaseId("case-1")


def test_append_assigns_sequential_seq_ids_and_recorded_at(
    store: EventStore, clock: SimulatedClock
) -> None:
    clock.advance(timedelta(minutes=5))

    stored = store.append(CASE, [suspended_event(), suspended_event()], expected_version=0)

    assert [e.seq for e in stored] == [1, 2]
    assert [e.event_id for e in stored] == ["case-1:1", "case-1:2"]
    assert {e.recorded_at for e in stored} == {START + timedelta(minutes=5)}
    assert store.read(CASE) == stored


def test_stale_expected_version_raises_conflict_and_appends_nothing(store: EventStore) -> None:
    store.append(CASE, [suspended_event()], expected_version=0)

    with pytest.raises(ConcurrencyConflict) as conflict:
        store.append(CASE, [suspended_event(), suspended_event()], expected_version=0)

    assert (conflict.value.expected, conflict.value.actual) == (0, 1)
    assert [e.seq for e in store.read(CASE)] == [1]


def test_expected_version_ahead_of_log_also_conflicts(store: EventStore) -> None:
    with pytest.raises(ConcurrencyConflict) as conflict:
        store.append(CASE, [suspended_event()], expected_version=3)

    assert (conflict.value.expected, conflict.value.actual) == (3, 0)


def test_read_honours_after_seq_and_limit(store: EventStore) -> None:
    store.append(CASE, [suspended_event() for _ in range(5)], expected_version=0)

    assert [e.seq for e in store.read(CASE, after_seq=2)] == [3, 4, 5]
    assert [e.seq for e in store.read(CASE, after_seq=1, limit=2)] == [2, 3]
    assert store.read(CASE, after_seq=5) == []
    assert store.read(CaseId("never-written")) == []


def test_list_case_ids_is_sorted(store: EventStore) -> None:
    store.append(CaseId("b-case"), [suspended_event()], expected_version=0)
    store.append(CaseId("a-case"), [suspended_event()], expected_version=0)

    assert store.list_case_ids() == ["a-case", "b-case"]


def test_cases_have_independent_versions(store: EventStore) -> None:
    store.append(CaseId("one"), [suspended_event()], expected_version=0)

    stored = store.append(CaseId("two"), [suspended_event()], expected_version=0)

    assert stored[0].event_id == "two:1"


@pytest.mark.parametrize("case_id", ["../escape", "a/b", ""])
def test_unsafe_case_ids_are_rejected_at_the_boundary(store: EventStore, case_id: str) -> None:
    with pytest.raises(InvalidCaseId):
        store.append(CaseId(case_id), [suspended_event()], expected_version=0)
