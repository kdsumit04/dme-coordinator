from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

from pydantic import JsonValue

from dme.domain import events as ev
from dme.domain.ids import ActivityKey, CaseId
from dme.domain.models import ActivityKind, LlmProvenance
from dme.errors import ProviderError


class UnregisteredActivityKind(Exception):
    pass


@dataclass(frozen=True)
class ActivityRequest:
    case_id: CaseId
    key: ActivityKey
    kind: ActivityKind
    target_id: str
    input: Mapping[str, JsonValue]
    case_ref: str


@dataclass(frozen=True)
class ActivityOutput:
    payloads: tuple[ev.EventPayload, ...]
    llm: LlmProvenance | None = None


class ActivityExecutor(Protocol):
    async def __call__(self, request: ActivityRequest) -> ActivityOutput: ...


class ActivityRunner:
    def __init__(self, executors: Mapping[ActivityKind, ActivityExecutor]) -> None:
        self._executors = executors

    async def run(self, request: ActivityRequest) -> ActivityOutput:
        executor = self._executors.get(request.kind)
        if executor is None:
            raise UnregisteredActivityKind(request.kind)
        try:
            output = await executor(request)
        except ProviderError as error:
            failure = ev.ActivityFailed(
                activity_key=request.key, error_kind=error.kind, retryable=error.retryable
            )
            return ActivityOutput((failure,))
        completed = ev.ActivityCompleted(activity_key=request.key)
        return ActivityOutput((*output.payloads, completed), output.llm)
