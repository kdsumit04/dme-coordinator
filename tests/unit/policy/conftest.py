import pytest

from dme.config import PolicyConfig
from dme.policy.business_calendar import BusinessCalendar


@pytest.fixture(scope="session")
def calendar(cfg: PolicyConfig) -> BusinessCalendar:
    return BusinessCalendar.from_policy(cfg)
