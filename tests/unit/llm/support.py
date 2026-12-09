import asyncio
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import anthropic
import httpx2
from pydantic import BaseModel

from dme.config import LlmConfig, load_policy
from dme.domain.ids import CaseId
from dme.llm.client import ChatMessage, LlmContext, RequestDescriber
from dme.llm.gateway import GatewayDeps, InMemorySpendLedger, LlmGateway
from dme.llm.pricing import worst_case_cost_usd
from dme.llm.registry import PromptRegistry
from dme.llm.roles import LlmRole

REPO_ROOT = Path(__file__).resolve().parents[3]
OPUS = "claude-opus-5-5"
DEFAULT_USAGE = {
    "input_tokens": 100,
    "output_tokens": 50,
    "cache_read_input_tokens": 10,
    "cache_creation_input_tokens": 20,
}
Handler = Callable[[httpx2.Request], httpx2.Response]


class Extraction(BaseModel):
    answer: str


class LookupArgs(BaseModel):
    query: str


def llm_config() -> LlmConfig:
    return load_policy(REPO_ROOT / "config" / "policy.yaml").llm


def write_templates(directory: Path, suffix: str = "") -> PromptRegistry:
    directory.mkdir(parents=True, exist_ok=True)
    for role in LlmRole:
        (directory / f"{role.value.lower()}.md").write_text(
            f"You are the {role.value}.{suffix}", encoding="utf-8"
        )
    return PromptRegistry(directory)


def make_ctx(
    role: LlmRole = LlmRole.EXTRACTOR,
    case_id: str = "case-1",
    subject_key: str = "doc-1",
    turn: int = 1,
) -> LlmContext:
    return LlmContext(CaseId(case_id), role, subject_key, turn)


def user_message(content: str) -> tuple[ChatMessage, ...]:
    return (ChatMessage("user", content),)


def message_body(
    content: list[dict[str, Any]],
    stop_reason: str = "end_turn",
    usage: dict[str, int] | None = None,
    model: str = OPUS,
) -> dict[str, Any]:
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": usage or DEFAULT_USAGE,
    }


def text_body(text: str) -> dict[str, Any]:
    return message_body([{"type": "text", "text": text}])


def refusal_body() -> dict[str, Any]:
    body = message_body([], stop_reason="refusal")
    body["stop_details"] = {"type": "refusal", "category": None, "explanation": None}
    return body


def error_response(status: int, error_type: str) -> httpx2.Response:
    body = {"type": "error", "error": {"type": error_type, "message": "test"}}
    return httpx2.Response(status, json=body)


def ok(body: dict[str, Any]) -> httpx2.Response:
    return httpx2.Response(200, json=body)


@dataclass
class Wire:
    respond: Handler
    requests: list[httpx2.Request] = field(default_factory=list)
    gate: asyncio.Event | None = None

    async def handler(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        if self.gate is not None:
            await self.gate.wait()
        return self.respond(request)

    def sdk(self) -> anthropic.AsyncAnthropic:
        transport = httpx2.MockTransport(self.handler)
        return anthropic.AsyncAnthropic(
            api_key="test-key", http_client=httpx2.AsyncClient(transport=transport), max_retries=0
        )

    def request_json(self, index: int = 0) -> dict[str, Any]:
        body: dict[str, Any] = json.loads(self.requests[index].content)
        return body


def new_ledger() -> InMemorySpendLedger:
    return InMemorySpendLedger.for_config(llm_config())


def seed_spend(ledger: InMemorySpendLedger, ctx: LlmContext, amount: float) -> None:
    ledger.settle(ledger.reserve(ctx, amount), amount)


def build_gateway(
    wire: Wire, registry: PromptRegistry, ledger: InMemorySpendLedger | None = None
) -> LlmGateway:
    deps = GatewayDeps(
        sdk=wire.sdk(),
        cfg=llm_config(),
        registry=registry,
        ledger=ledger if ledger is not None else new_ledger(),
    )
    return LlmGateway(deps)


def worst_case_usd(
    registry: PromptRegistry, ctx: LlmContext, messages: tuple[ChatMessage, ...]
) -> float:
    cfg = llm_config()
    request = RequestDescriber(cfg, registry).for_parse(ctx, messages, Extraction)
    price = cfg.pricing_usd_per_mtok[request.model]
    max_tokens = cfg.roles[ctx.role.value].max_tokens  # type: ignore[index]
    return worst_case_cost_usd(request.size_bytes, max_tokens, price)


def build_describer(registry: PromptRegistry) -> RequestDescriber:
    return RequestDescriber(llm_config(), registry)
