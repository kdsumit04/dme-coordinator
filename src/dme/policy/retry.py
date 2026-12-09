from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta

from dme.config import Retry
from dme.domain.models import CallOutcome
from dme.policy.business_calendar import BusinessCalendar, CounterpartyKind

IVR_DEAD_END_MAX_OCCURRENCES = 2  # D15: one retry on the alternate DTMF path, then UNREACHABLE


@dataclass(frozen=True)
class RetryContext:
    now: datetime
    outcome_count: int
    kind: CounterpartyKind
    calendar: BusinessCalendar
    policy: Retry
    callback_at: datetime | None = None


def _no_answer(ctx: RetryContext) -> datetime | None:
    rule = ctx.policy.no_answer
    if ctx.outcome_count >= rule.max_attempts:
        return None
    delays = rule.delays_business_hours
    delay = delays[min(ctx.outcome_count, len(delays)) - 1]
    return ctx.calendar.add_business_hours(ctx.now, delay, ctx.kind)


def _busy(ctx: RetryContext) -> datetime | None:
    rule = ctx.policy.busy
    if ctx.outcome_count >= rule.max_attempts:
        return None
    return ctx.calendar.next_open(ctx.now + timedelta(minutes=rule.delay_minutes), ctx.kind)


def _voicemail(ctx: RetryContext) -> datetime | None:
    rule = ctx.policy.voicemail
    if ctx.outcome_count >= rule.max_attempts:
        return None
    return ctx.calendar.business_day_open(ctx.now, rule.delay_business_days, ctx.kind)


def _cap_reached(ctx: RetryContext) -> datetime | None:
    rule = ctx.policy.cap_reached
    if ctx.outcome_count >= rule.max_attempts:
        return None
    return ctx.calendar.business_day_open(ctx.now, rule.delay_business_days, ctx.kind)


def _ivr_dead_end(ctx: RetryContext) -> datetime | None:
    if ctx.outcome_count >= IVR_DEAD_END_MAX_OCCURRENCES:
        return None
    return ctx.calendar.next_open(ctx.now, ctx.kind)


def _connected_partial(ctx: RetryContext) -> datetime | None:
    if ctx.callback_at is not None:
        return ctx.calendar.next_open(max(ctx.callback_at, ctx.now), ctx.kind)
    days = ctx.policy.connected_partial.default_delay_business_days
    return ctx.calendar.add_business_days(ctx.now, days, ctx.kind)


QUALIFY_RETRY_RULES: dict[CallOutcome, Callable[[RetryContext], datetime | None]] = {
    CallOutcome.NO_ANSWER: _no_answer,
    CallOutcome.BUSY: _busy,
    CallOutcome.VOICEMAIL: _voicemail,
    CallOutcome.CAP_REACHED: _cap_reached,
    CallOutcome.IVR_DEAD_END: _ivr_dead_end,
    CallOutcome.CONNECTED_PARTIAL: _connected_partial,
}
COMMIT_RETRYABLE_OUTCOMES = frozenset(QUALIFY_RETRY_RULES) | {CallOutcome.CONNECTED_COMPLETE}


def next_attempt(outcome: CallOutcome, ctx: RetryContext) -> datetime | None:
    rule = QUALIFY_RETRY_RULES.get(outcome)
    return None if rule is None else rule(ctx)


def next_commit_attempt(outcome: CallOutcome, ctx: RetryContext) -> datetime | None:
    rule = ctx.policy.commit
    if outcome not in COMMIT_RETRYABLE_OUTCOMES or ctx.outcome_count >= rule.max_attempts:
        return None
    return ctx.calendar.add_business_hours(ctx.now, rule.delay_business_hours, ctx.kind)


def llm_retry_at(
    failure_count: int, failed_at: datetime, schedule_minutes: tuple[int, ...]
) -> datetime | None:
    if failure_count > len(schedule_minutes):
        return None
    return failed_at + timedelta(minutes=schedule_minutes[failure_count - 1])
