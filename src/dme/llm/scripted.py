import asyncio
from collections.abc import Mapping
from dataclasses import dataclass
from typing import NamedTuple

from pydantic import BaseModel, ValidationError

from dme.errors import ProviderError, ProviderErrorKind, ProviderFailure, report_provider_failure
from dme.llm.client import (
    SCRIPTED_MODEL,
    SCRIPTED_PROMPT_VERSION,
    ChatMessage,
    ConverseResult,
    LlmCallRecord,
    LlmContext,
    ParseResult,
    ToolCall,
    ToolSpec,
)
from dme.llm.registry import PromptRegistry
from dme.llm.roles import LlmRole


class ScriptKey(NamedTuple):
    subject_key: str
    role: LlmRole
    turn: int

    def describe(self) -> str:
        return f"(subject_key={self.subject_key!r}, role={self.role.value}, turn={self.turn})"


def script_key(ctx: LlmContext) -> ScriptKey:
    return ScriptKey(ctx.subject_key, ctx.role, ctx.turn)


class UnscriptedCall(Exception):
    def __init__(self, key: ScriptKey) -> None:
        super().__init__(f"no scripted response for {key.describe()}")
        self.key = key


class ScriptedResponseMismatch(TypeError):
    pass


@dataclass(frozen=True)
class ScriptedConverse:
    text_blocks: tuple[str, ...] = ()
    tool_calls: tuple[ToolCall, ...] = ()
    stop_reason: str = "end_turn"


@dataclass(frozen=True)
class ScriptedFailure:
    kind: ProviderErrorKind


ScriptedResponse = BaseModel | ScriptedConverse | ScriptedFailure

PROVIDER = "scripted"


@dataclass(frozen=True)
class ScriptedRequest:
    ctx: LlmContext
    messages: tuple[ChatMessage, ...]
    tools: tuple[ToolSpec, ...]


def _failure(ctx: LlmContext, operation: str, kind: ProviderErrorKind) -> ProviderError:
    context = {"case_id": ctx.case_id, "role": ctx.role.value}
    return report_provider_failure(ProviderFailure(PROVIDER, operation, kind), context)


def _require_valid_tool_calls(
    ctx: LlmContext, tool_calls: tuple[ToolCall, ...], tools: tuple[ToolSpec, ...]
) -> None:
    specs = {tool.name: tool for tool in tools}
    for call in tool_calls:
        spec = specs.get(call.name)
        if spec is None:
            raise _failure(ctx, "converse", ProviderErrorKind.INVALID_OUTPUT)
        try:
            spec.input_model.model_validate(call.input)
        except ValidationError as invalid:
            raise _failure(ctx, "converse", ProviderErrorKind.INVALID_OUTPUT) from invalid


class ScriptedLlm:
    def __init__(
        self,
        script: Mapping[ScriptKey, ScriptedResponse],
        registry: PromptRegistry | None = None,
    ) -> None:
        self._script = dict(script)
        self._registry = registry
        self._requests: list[ScriptedRequest] = []

    @property
    def requests(self) -> tuple[ScriptedRequest, ...]:
        return tuple(self._requests)

    async def parse[T: BaseModel](
        self, ctx: LlmContext, messages: tuple[ChatMessage, ...], output_model: type[T]
    ) -> ParseResult[T]:
        scripted = await self._lookup(ScriptedRequest(ctx, messages, ()), "parse")
        if not isinstance(scripted, BaseModel):
            raise ScriptedResponseMismatch(f"{script_key(ctx).describe()} scripted for converse")
        try:
            output = output_model.model_validate(scripted.model_dump())
        except ValidationError as invalid:
            raise _failure(ctx, "parse", ProviderErrorKind.INVALID_OUTPUT) from invalid
        return ParseResult(output=output, record=self._record(ctx))

    async def converse(
        self, ctx: LlmContext, messages: tuple[ChatMessage, ...], tools: tuple[ToolSpec, ...]
    ) -> ConverseResult:
        scripted = await self._lookup(ScriptedRequest(ctx, messages, tools), "converse")
        if not isinstance(scripted, ScriptedConverse):
            raise ScriptedResponseMismatch(f"{script_key(ctx).describe()} scripted for parse")
        _require_valid_tool_calls(ctx, scripted.tool_calls, tools)
        return ConverseResult(
            text_blocks=scripted.text_blocks,
            tool_calls=scripted.tool_calls,
            stop_reason=scripted.stop_reason,
            record=self._record(ctx),
        )

    async def _lookup(self, request: ScriptedRequest, operation: str) -> ScriptedResponse:
        await asyncio.sleep(0)
        self._requests.append(request)
        key = script_key(request.ctx)
        if key not in self._script:
            raise UnscriptedCall(key)
        scripted = self._script[key]
        if isinstance(scripted, ScriptedFailure):
            raise _failure(request.ctx, operation, scripted.kind)
        return scripted

    def _record(self, ctx: LlmContext) -> LlmCallRecord:
        version = (
            self._registry.template(ctx.role).version
            if self._registry is not None
            else SCRIPTED_PROMPT_VERSION
        )
        return LlmCallRecord(
            role=ctx.role.value,
            model=SCRIPTED_MODEL,
            prompt_version=version,
            input_tokens=0,
            output_tokens=0,
            cache_read_tokens=0,
            latency_ms=0,
            cost_usd=0.0,
        )
