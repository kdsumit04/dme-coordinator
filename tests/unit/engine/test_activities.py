import pytest

from dme.domain import events as ev
from dme.domain.ids import ActivityKey, CaseId
from dme.domain.models import ActivityKind, LlmProvenance
from dme.engine.activities import (
    ActivityOutput,
    ActivityRequest,
    ActivityRunner,
    UnregisteredActivityKind,
)
from dme.errors import RETRYABLE_KINDS, ProviderError, ProviderErrorKind, ProviderFailure
from tests.unit.engine.support import sms_sent

KEY = ActivityKey("case-1:send_sms:p1:0")
REQUEST = ActivityRequest(CaseId("case-1"), KEY, ActivityKind.SEND_SMS, "p1", {}, "MM-X")
PROVENANCE = LlmProvenance(
    role="CALLER", model="m", prompt_version="v", input_tokens=1, output_tokens=1, cost_usd=0.1
)


async def test_success_returns_the_payloads_then_activity_completed() -> None:
    async def sms(request: ActivityRequest) -> ActivityOutput:
        return ActivityOutput((sms_sent(),), PROVENANCE)

    result = await ActivityRunner({ActivityKind.SEND_SMS: sms}).run(REQUEST)

    assert result.payloads == (sms_sent(), ev.ActivityCompleted(activity_key=KEY))
    assert result.llm == PROVENANCE


@pytest.mark.parametrize("kind", list(ProviderErrorKind))
async def test_a_provider_error_becomes_activity_failed_with_the_kinds_retryability(
    kind: ProviderErrorKind,
) -> None:
    async def failing(request: ActivityRequest) -> ActivityOutput:
        raise ProviderError(ProviderFailure("sms", "send", kind))

    result = await ActivityRunner({ActivityKind.SEND_SMS: failing}).run(REQUEST)

    assert result.payloads == (
        ev.ActivityFailed(
            activity_key=KEY, error_kind=kind.value, retryable=kind in RETRYABLE_KINDS
        ),
    )
    assert result.llm is None


async def test_any_other_exception_propagates() -> None:
    async def buggy(request: ActivityRequest) -> ActivityOutput:
        raise KeyError("bug")

    with pytest.raises(KeyError):
        await ActivityRunner({ActivityKind.SEND_SMS: buggy}).run(REQUEST)


async def test_an_unregistered_kind_is_a_programming_error() -> None:
    with pytest.raises(UnregisteredActivityKind):
        await ActivityRunner({}).run(REQUEST)
