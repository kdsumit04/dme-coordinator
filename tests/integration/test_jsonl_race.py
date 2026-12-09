import multiprocessing
from pathlib import Path

from dme.domain import events as ev
from dme.domain.ids import CaseId
from dme.engine.clock import SimulatedClock
from dme.store.jsonl import JsonlEventStore
from tests.integration.race_workers import LOST, WON, append_after_barrier
from tests.unit.store.conftest import START

CASE = "raced-case"
RACE_TIMEOUT_SECONDS = 60


def test_two_processes_with_the_same_expected_version_one_wins(tmp_path: Path) -> None:
    context = multiprocessing.get_context("spawn")
    barrier = context.Barrier(2)
    results = context.Queue()
    workers = [
        context.Process(
            target=append_after_barrier, args=(tmp_path, CASE, marker, barrier, results)
        )
        for marker in ("alpha", "beta")
    ]

    for worker in workers:
        worker.start()
    outcomes = sorted(results.get(timeout=RACE_TIMEOUT_SECONDS) for _ in workers)
    for worker in workers:
        worker.join(timeout=RACE_TIMEOUT_SECONDS)

    assert [o.split(":")[0] for o in outcomes] == [LOST, WON]
    winner = next(o.split(":")[1] for o in outcomes if o.startswith(WON))
    loser = next(o.split(":")[1] for o in outcomes if o.startswith(LOST))
    stored = JsonlEventStore(tmp_path, SimulatedClock(START)).read(CaseId(CASE))
    assert [worker.exitcode for worker in workers] == [0, 0]
    assert winner != loser
    assert [e.seq for e in stored] == [1, 2]
    assert [e.payload.reason for e in stored if isinstance(e.payload, ev.OrderFaxResent)] == [
        winner,
        winner,
    ]
