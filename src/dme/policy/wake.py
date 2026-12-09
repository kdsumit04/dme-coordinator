import hashlib
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta

from dme.config import PolicyConfig
from dme.domain.ids import CaseId
from dme.policy.business_calendar import BusinessCalendar


@dataclass(frozen=True)
class Wake:
    at: datetime
    subject_key: str


def jitter_minutes(case_id: CaseId, subject_key: str, cfg: PolicyConfig) -> int:
    digest = int(hashlib.sha256(f"{case_id}:{subject_key}".encode()).hexdigest(), 16)
    return digest % (cfg.scheduler.open_jitter_minutes + 1)


def jittered_at(wake: Wake, case_id: CaseId, cfg: PolicyConfig) -> datetime:
    if not BusinessCalendar.from_policy(cfg).opens_a_window(wake.at):
        return wake.at
    return wake.at + timedelta(minutes=jitter_minutes(case_id, wake.subject_key, cfg))


def earliest_wake_at(wakes: Iterable[Wake], case_id: CaseId, cfg: PolicyConfig) -> datetime | None:
    return min((jittered_at(wake, case_id, cfg) for wake in wakes), default=None)


def earliest_wake_after(
    wakes: Iterable[Wake], case_id: CaseId, cfg: PolicyConfig, now: datetime
) -> datetime | None:
    return earliest_wake_at((wake for wake in wakes if wake.at > now), case_id, cfg)
