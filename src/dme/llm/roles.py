from enum import StrEnum
from typing import cast

from dme.config import LlmConfig, Role, RoleConfig
from dme.domain.models import SIM_COUNTERPARTY_ROLE


class LlmRole(StrEnum):
    CALLER = "CALLER"
    EXTRACTOR = "EXTRACTOR"
    VERIFIER = "VERIFIER"
    SIM_COUNTERPARTY = SIM_COUNTERPARTY_ROLE


PRODUCTION_ROLES = frozenset(role for role in LlmRole if role != SIM_COUNTERPARTY_ROLE)


def role_config(cfg: LlmConfig, role: LlmRole) -> RoleConfig:
    return cfg.roles[cast(Role, role.value)]
