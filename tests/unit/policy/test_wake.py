import hashlib
from datetime import timedelta

from hypothesis import given, settings
from hypothesis import strategies as st

from dme.config import PolicyConfig
from dme.domain.ids import CaseId
from dme.policy.wake import (
    Wake,
    earliest_wake_after,
    earliest_wake_at,
    jitter_minutes,
    jittered_at,
)
from tests.unit.engine.support import CASE, ct, load_test_policy


def _expected_jitter(case_id: str, subject_key: str, maximum: int) -> int:
    digest = hashlib.sha256(f"{case_id}:{subject_key}".encode()).hexdigest()
    return int(digest, 16) % (maximum + 1)


def test_t2_4_earliest_wake_is_the_minimum_pending_wait(cfg: PolicyConfig) -> None:
    wakes = [
        Wake(ct(12, 16, 14, 0), "later"),
        Wake(ct(12, 15, 13, 30), "earliest"),
        Wake(ct(12, 15, 15, 0), "middle"),
    ]

    assert earliest_wake_at(wakes, CASE, cfg) == ct(12, 15, 13, 30)


def test_no_wakes_means_no_wake_time(cfg: PolicyConfig) -> None:
    assert earliest_wake_at([], CASE, cfg) is None


def test_t2_4_jitter_is_added_only_at_a_business_window_open(cfg: PolicyConfig) -> None:
    at_open = Wake(ct(12, 15, 9, 0), "supplier:alpha")
    mid_morning = Wake(ct(12, 15, 9, 1), "supplier:alpha")

    offset = jitter_minutes(CASE, "supplier:alpha", cfg)

    assert offset == _expected_jitter(CASE, "supplier:alpha", cfg.scheduler.open_jitter_minutes)
    assert jittered_at(at_open, CASE, cfg) == ct(12, 15, 9, 0) + timedelta(minutes=offset)
    assert jittered_at(mid_morning, CASE, cfg) == ct(12, 15, 9, 1)


def test_t2_4_jitter_applies_to_each_counterparty_open(cfg: PolicyConfig) -> None:
    opens = [ct(12, 15, 8, 30), ct(12, 15, 9, 0), ct(12, 15, 10, 0)]

    shifted = [jittered_at(Wake(at, "k"), CASE, cfg) - at for at in opens]

    expected = timedelta(minutes=_expected_jitter(CASE, "k", cfg.scheduler.open_jitter_minutes))
    assert shifted == [expected] * 3


def test_t2_4_no_jitter_on_weekends_or_holidays(cfg: PolicyConfig) -> None:
    for closed_day_open in (ct(12, 12, 9, 0), ct(12, 25, 9, 0)):
        assert jittered_at(Wake(closed_day_open, "k"), CASE, cfg) == closed_day_open


def test_t2_4_jitter_is_deterministic_and_spreads_cases(cfg: PolicyConfig) -> None:
    cases = [CaseId(f"case-{n}") for n in range(60)]

    first = [jitter_minutes(case, "k", cfg) for case in cases]

    assert first == [jitter_minutes(case, "k", cfg) for case in cases]
    assert max(first) <= cfg.scheduler.open_jitter_minutes
    assert len(set(first)) > cfg.scheduler.open_jitter_minutes // 2


@settings(derandomize=True)
@given(
    case_id=st.from_regex(r"[a-z0-9_-]{1,64}", fullmatch=True),
    subject_key=st.text(min_size=1, max_size=40),
)
def test_t2_4_jitter_stays_within_bounds(case_id: str, subject_key: str) -> None:
    cfg = load_test_policy()
    offset = jitter_minutes(CaseId(case_id), subject_key, cfg)

    assert 0 <= offset <= cfg.scheduler.open_jitter_minutes


def test_the_chosen_wake_is_the_one_that_is_jittered(cfg: PolicyConfig) -> None:
    open_wake = Wake(ct(12, 15, 9, 0), "supplier:alpha")
    later_wake = Wake(ct(12, 15, 15, 0), "supplier:beta")

    result = earliest_wake_at([later_wake, open_wake], CASE, cfg)

    assert result == jittered_at(open_wake, CASE, cfg)


def test_equal_wake_times_give_the_same_result_in_either_order(cfg: PolicyConfig) -> None:
    at = ct(12, 15, 9, 0)
    forward = earliest_wake_at([Wake(at, "a"), Wake(at, "b")], CASE, cfg)
    backward = earliest_wake_at([Wake(at, "b"), Wake(at, "a")], CASE, cfg)

    assert forward == backward == min(jittered_at(Wake(at, k), CASE, cfg) for k in "ab")


def test_jitter_never_delays_an_earlier_non_open_wake(cfg: PolicyConfig) -> None:
    case_id = next(
        CaseId(f"case-{n}")
        for n in range(200)
        if jitter_minutes(CaseId(f"case-{n}"), "open", cfg) >= 5
    )
    open_wake = Wake(ct(12, 15, 9, 0), "open")
    early_non_open = Wake(ct(12, 15, 9, 3), "other")

    result = earliest_wake_at([open_wake, early_non_open], case_id, cfg)

    assert result == ct(12, 15, 9, 3)


def test_wakes_not_after_now_are_ignored_and_do_not_hide_future_ones(cfg: PolicyConfig) -> None:
    now = ct(12, 15, 12, 0)
    wakes = [Wake(ct(12, 15, 11, 0), "past"), Wake(now, "now"), Wake(ct(12, 15, 14, 0), "future")]

    assert earliest_wake_at(wakes, CASE, cfg) == ct(12, 15, 11, 0)
    assert earliest_wake_after(wakes, CASE, cfg, now) == ct(12, 15, 14, 0)
    assert earliest_wake_after(wakes[:2], CASE, cfg, now) is None
