import hashlib
import json
from dataclasses import dataclass, replace
from typing import Any, Literal, Protocol

import anthropic
from pydantic import BaseModel, Field, NonNegativeFloat, NonNegativeInt

from dme.config import LlmConfig
from dme.domain.ids import CaseId
from dme.domain.models import DomainModel, LlmProvenance
from dme.llm.registry import PromptRegistry
from dme.llm.roles import LlmRole, role_config

SCRIPTED_MODEL = "scripted"
SCRIPTED_PROMPT_VERSION = "scripted"


@dataclass(frozen=True)
class LlmContext:
    case_id: CaseId
    role: LlmRole
    subject_key: str
    turn: int


@dataclass(frozen=True)
class ChatMessage:
    role: Literal["user", "assistant"]
    content: str


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_model: type[BaseModel]


class ToolCall(DomainModel):
    name: str
    input: dict[str, Any]


class LlmCallRecord(DomainModel):
    role: str
    model: str
    prompt_version: str
    input_tokens: NonNegativeInt
    output_tokens: NonNegativeInt
    cache_read_tokens: NonNegativeInt
    latency_ms: NonNegativeInt
    cost_usd: NonNegativeFloat

    def to_provenance(self) -> LlmProvenance:
        return LlmProvenance(
            role=self.role,
            model=self.model,
            prompt_version=self.prompt_version,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            cost_usd=self.cost_usd,
        )


@dataclass(frozen=True)
class ParseResult[T: BaseModel]:
    output: T
    record: LlmCallRecord


class ConverseResult(DomainModel):
    text_blocks: tuple[str, ...]
    tool_calls: tuple[ToolCall, ...] = Field(default=())
    stop_reason: str
    record: LlmCallRecord


class LlmClient(Protocol):
    async def parse[T: BaseModel](
        self, ctx: LlmContext, messages: tuple[ChatMessage, ...], output_model: type[T]
    ) -> ParseResult[T]: ...

    async def converse(
        self, ctx: LlmContext, messages: tuple[ChatMessage, ...], tools: tuple[ToolSpec, ...]
    ) -> ConverseResult: ...


@dataclass(frozen=True)
class RequestDescription:
    model: str
    system: str
    prompt_version: str
    messages: tuple[ChatMessage, ...]
    tools: tuple[dict[str, Any], ...] = ()
    output_schema: dict[str, Any] | None = None

    @property
    def canonical_json(self) -> str:
        canonical = {
            "model": self.model,
            "system": self.system,
            "messages": [{"role": m.role, "content": m.content} for m in self.messages],
            "tools": list(self.tools),
            "output_schema": self.output_schema,
        }
        return json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(self.canonical_json.encode("utf-8")).hexdigest()

    @property
    def size_bytes(self) -> int:
        return len(self.canonical_json.encode("utf-8"))


class RequestDescriber:
    def __init__(self, cfg: LlmConfig, registry: PromptRegistry) -> None:
        self._cfg = cfg
        self._registry = registry

    def for_parse(
        self, ctx: LlmContext, messages: tuple[ChatMessage, ...], output_model: type[BaseModel]
    ) -> RequestDescription:
        base = self._describe(ctx, messages)
        return replace(base, output_schema=anthropic.transform_schema(output_model))

    def for_converse(
        self, ctx: LlmContext, messages: tuple[ChatMessage, ...], tools: tuple[ToolSpec, ...]
    ) -> RequestDescription:
        rendered = tuple(
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": anthropic.transform_schema(tool.input_model),
            }
            for tool in tools
        )
        return replace(self._describe(ctx, messages), tools=rendered)

    def _describe(self, ctx: LlmContext, messages: tuple[ChatMessage, ...]) -> RequestDescription:
        template = self._registry.template(ctx.role)
        return RequestDescription(
            model=role_config(self._cfg, ctx.role).model,
            system=template.text,
            prompt_version=template.version,
            messages=messages,
        )
