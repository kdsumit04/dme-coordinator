import pytest
from structlog.testing import capture_logs

from dme.errors import (
    RETRYABLE_KINDS,
    ProviderError,
    ProviderErrorKind,
    ProviderFailure,
    report_provider_failure,
)


def test_retryable_kinds_are_the_transient_ones() -> None:
    assert {
        ProviderErrorKind.RATE_LIMITED,
        ProviderErrorKind.TIMEOUT,
        ProviderErrorKind.UPSTREAM_5XX,
    } == RETRYABLE_KINDS


@pytest.mark.parametrize("kind", list(ProviderErrorKind))
def test_provider_error_exposes_its_failure(kind: ProviderErrorKind) -> None:
    error = ProviderError(ProviderFailure("llm", "extract", kind))

    assert (error.provider, error.operation, error.kind) == ("llm", "extract", kind)
    assert error.retryable is (kind in RETRYABLE_KINDS)
    assert str(error) == f"llm.extract: {kind}"


def test_the_kind_set_is_exactly_the_d21_taxonomy() -> None:
    assert {kind.value for kind in ProviderErrorKind} == {
        "RATE_LIMITED",
        "TIMEOUT",
        "UPSTREAM_5XX",
        "BAD_REQUEST",
        "REFUSAL",
        "INVALID_OUTPUT",
        "BUDGET_EXCEEDED",
    }


def test_report_provider_failure_logs_exactly_one_event_and_returns_the_error() -> None:
    failure = ProviderFailure("anthropic", "parse", ProviderErrorKind.REFUSAL)

    with capture_logs() as logs:
        error = report_provider_failure(failure, {"case_id": "case-1", "role": "CALLER"})

    assert logs == [
        {
            "event": "external_provider_failure",
            "log_level": "error",
            "provider": "anthropic",
            "operation": "parse",
            "kind": "REFUSAL",
            "case_id": "case-1",
            "role": "CALLER",
        }
    ]
    assert error.failure == failure


def test_report_provider_failure_without_context_logs_only_the_failure_fields() -> None:
    with capture_logs() as logs:
        report_provider_failure(ProviderFailure("replay", "converse", ProviderErrorKind.TIMEOUT))

    assert logs == [
        {
            "event": "external_provider_failure",
            "log_level": "error",
            "provider": "replay",
            "operation": "converse",
            "kind": "TIMEOUT",
        }
    ]
