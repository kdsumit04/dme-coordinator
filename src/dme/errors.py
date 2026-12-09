from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

import structlog

log = structlog.get_logger()


class ProviderErrorKind(StrEnum):
    RATE_LIMITED = "RATE_LIMITED"
    TIMEOUT = "TIMEOUT"
    UPSTREAM_5XX = "UPSTREAM_5XX"
    BAD_REQUEST = "BAD_REQUEST"
    REFUSAL = "REFUSAL"
    INVALID_OUTPUT = "INVALID_OUTPUT"
    BUDGET_EXCEEDED = "BUDGET_EXCEEDED"


RETRYABLE_KINDS = frozenset(
    {
        ProviderErrorKind.RATE_LIMITED,
        ProviderErrorKind.TIMEOUT,
        ProviderErrorKind.UPSTREAM_5XX,
    }
)


@dataclass(frozen=True)
class ProviderFailure:
    provider: str
    operation: str
    kind: ProviderErrorKind


class ProviderError(Exception):
    def __init__(self, failure: ProviderFailure) -> None:
        super().__init__(f"{failure.provider}.{failure.operation}: {failure.kind}")
        self.failure = failure

    @property
    def kind(self) -> ProviderErrorKind:
        return self.failure.kind

    @property
    def provider(self) -> str:
        return self.failure.provider

    @property
    def operation(self) -> str:
        return self.failure.operation

    @property
    def retryable(self) -> bool:
        return self.failure.kind in RETRYABLE_KINDS


def report_provider_failure(
    failure: ProviderFailure, context: Mapping[str, str] | None = None
) -> ProviderError:
    log.error(
        "external_provider_failure",
        provider=failure.provider,
        operation=failure.operation,
        kind=failure.kind.value,
        **(context or {}),
    )
    return ProviderError(failure)
