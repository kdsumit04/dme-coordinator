from datetime import datetime

import pytest

from dme.config import DelayedRetry, PolicyConfig, Retry
from dme.domain.models import CallOutcome
from dme.policy.business_calendar import BusinessCalendar, CounterpartyKind
from dme.policy.retry import (
    RetryContext,
    llm_retry_at,
    next_attempt,
    next_commit_attempt,
)
from tests.unit.engine.support import ct

NOW = ct(12, 14, 10, 0)
SUPPLIER = CounterpartyKind.SUPPLIER


def _context(
    cfg: PolicyConfig,
    calendar: BusinessCalendar,
    outcome_count: int,
    now: datetime = NOW,
    callback_at: datetime | None = None,
    policy: Retry | None = None,
) -> RetryContext:
    return RetryContext(
        now=now,
        outcome_count=outcome_count,
        kind=SUPPLIER,
        calendar=calendar,
        policy=policy or cfg.retry,
        callback_at=callback_at,
    )


NEXT_MORNING = ct(12, 15, 9, 0)
EXPECTED_RETRIES: dict[CallOutcome, list[datetime | None]] = {
    CallOutcome.NO_ANSWER: [ct(12, 14, 12, 0), ct(12, 15, 10, 0), None, None],
    CallOutcome.BUSY: [ct(12, 14, 10, 15), ct(12, 14, 10, 15), None, None],
    CallOutcome.VOICEMAIL: [NEXT_MORNING, NEXT_MORNING, None, None],
    CallOutcome.CAP_REACHED: [NEXT_MORNING, None, None, None],
    CallOutcome.IVR_DEAD_END: [NOW, None, None, None],
    CallOutcome.DISCONNECTED: [None, None, None, None],
    CallOutcome.CONNECTED_COMPLETE: [None, None, None, None],
    CallOutcome.COUNTERPARTY_REQUESTED_HUMAN: [None, None, None, None],
    CallOutcome.CONNECTED_PARTIAL: [ct(12, 15, 10, 0)] * 4,
}
RETRY_CASES = [
    (outcome, outcome_count, expected)
    for outcome, schedule in EXPECTED_RETRIES.items()
    for outcome_count, expected in enumerate(schedule, start=1)
]


def test_t2_3_retry_table_covers_every_outcome() -> None:
    assert set(EXPECTED_RETRIES) == set(CallOutcome)


@pytest.mark.parametrize(("outcome", "outcome_count", "expected"), RETRY_CASES)
def test_t2_3_each_outcome_and_attempt_gives_the_configured_time_or_none(
    cfg: PolicyConfig,
    calendar: BusinessCalendar,
    outcome: CallOutcome,
    outcome_count: int,
    expected: datetime | None,
) -> None:
    assert next_attempt(outcome, _context(cfg, calendar, outcome_count)) == expected


def test_t2_3_attempt_caps_come_from_config(cfg: PolicyConfig, calendar: BusinessCalendar) -> None:
    stretched = cfg.retry.model_copy(
        update={"no_answer": DelayedRetry(delays_business_hours=(1, 3, 5), max_attempts=4)}
    )

    results = [
        next_attempt(CallOutcome.NO_ANSWER, _context(cfg, calendar, n, policy=stretched))
        for n in (1, 2, 3, 4)
    ]

    assert results == [ct(12, 14, 11, 0), ct(12, 14, 13, 0), ct(12, 14, 15, 0), None]


def test_busy_retry_that_lands_after_close_waits_for_the_next_open(
    cfg: PolicyConfig, calendar: BusinessCalendar
) -> None:
    context = _context(cfg, calendar, 1, now=ct(12, 14, 16, 50))

    assert next_attempt(CallOutcome.BUSY, context) == ct(12, 15, 9, 0)


def test_ivr_dead_end_retry_outside_hours_waits_for_the_open(
    cfg: PolicyConfig, calendar: BusinessCalendar
) -> None:
    context = _context(cfg, calendar, 1, now=ct(12, 12, 11, 0))

    assert next_attempt(CallOutcome.IVR_DEAD_END, context) == ct(12, 14, 9, 0)


def test_voicemail_on_friday_retries_monday_morning(
    cfg: PolicyConfig, calendar: BusinessCalendar
) -> None:
    context = _context(cfg, calendar, 1, now=ct(12, 18, 15, 0))

    assert next_attempt(CallOutcome.VOICEMAIL, context) == ct(12, 21, 9, 0)


def test_connected_partial_honours_a_callback_inside_the_window(
    cfg: PolicyConfig, calendar: BusinessCalendar
) -> None:
    context = _context(cfg, calendar, 1, callback_at=ct(12, 16, 14, 30))

    assert next_attempt(CallOutcome.CONNECTED_PARTIAL, context) == ct(12, 16, 14, 30)


def test_connected_partial_clamps_a_callback_outside_the_window(
    cfg: PolicyConfig, calendar: BusinessCalendar
) -> None:
    context = _context(cfg, calendar, 1, callback_at=ct(12, 19, 11, 0))

    assert next_attempt(CallOutcome.CONNECTED_PARTIAL, context) == ct(12, 21, 9, 0)


def test_connected_partial_ignores_a_callback_in_the_past(
    cfg: PolicyConfig, calendar: BusinessCalendar
) -> None:
    context = _context(cfg, calendar, 1, callback_at=ct(12, 14, 8, 0))

    assert next_attempt(CallOutcome.CONNECTED_PARTIAL, context) == NOW


COMMIT_RETRIES = [
    (CallOutcome.NO_ANSWER, 1, ct(12, 14, 12, 0)),
    (CallOutcome.NO_ANSWER, 2, ct(12, 14, 12, 0)),
    (CallOutcome.NO_ANSWER, 3, None),
    (CallOutcome.NO_ANSWER, 4, None),
    (CallOutcome.BUSY, 1, ct(12, 14, 12, 0)),
    (CallOutcome.VOICEMAIL, 2, ct(12, 14, 12, 0)),
    (CallOutcome.DISCONNECTED, 1, None),
    (CallOutcome.CONNECTED_COMPLETE, 1, ct(12, 14, 12, 0)),
    (CallOutcome.CONNECTED_COMPLETE, 3, None),
]


@pytest.mark.parametrize(("outcome", "outcome_count", "expected"), COMMIT_RETRIES)
def test_commit_calls_retry_on_the_commit_schedule(
    cfg: PolicyConfig,
    calendar: BusinessCalendar,
    outcome: CallOutcome,
    outcome_count: int,
    expected: datetime | None,
) -> None:
    assert next_commit_attempt(outcome, _context(cfg, calendar, outcome_count)) == expected


@pytest.mark.parametrize(
    ("failures", "expected_minutes"),
    [(1, 1), (2, 5), (3, 30)],
)
def test_llm_retry_follows_the_configured_schedule(
    cfg: PolicyConfig, failures: int, expected_minutes: int
) -> None:
    failed_at = ct(12, 14, 10, 0)
    schedule = cfg.llm.retry_schedule_minutes

    result = llm_retry_at(failures, failed_at, schedule)

    assert result == ct(12, 14, 10, expected_minutes)


def test_llm_retry_is_exhausted_after_the_schedule(cfg: PolicyConfig) -> None:
    assert llm_retry_at(4, NOW, cfg.llm.retry_schedule_minutes) is None
