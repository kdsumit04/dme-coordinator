import math
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Protocol

import anthropic
import structlog
from anthropic.types.beta import (
    BetaMessage,
    BetaMessageParam,
    BetaTextBlockParam,
    BetaToolParam,
)
from anthropic.types.beta.beta_assistant_message_param import BetaAssistantMessageParam
from anthropic.types.beta.beta_user_message_param import BetaUserMessageParam
from pydantic import BaseModel

from dme.config import LlmConfig, Price, Settings
from dme.errors import ProviderError, ProviderErrorKind, ProviderFailure, report_provider_failure
from dme.llm.client import (
    ChatMessage,
    ConverseResult,
    LlmCallRecord,
    LlmContext,
    ParseResult,
    RequestDescriber,
    RequestDescription,
    ToolCall,
    ToolSpec,
)
from dme.llm.pricing import TokenUsage, cost_usd, highest_price, worst_case_cost_usd
from dme.llm.registry import PromptRegistry
from dme.llm.roles import PRODUCTION_ROLES, role_config

PROVIDER = "anthropic"
SERVER_SIDE_FALLBACK_BETA = "server-side-fallback-2026-07-01"
REFUSAL_STOP_REASON = "refusal"
TRUNCATED_STOP_REASON = "max_tokens"

log = structlog.get_logger()


class BudgetExceeded(Exception):
    pass


class ReservationMisuse(Exception):
    pass


@dataclass(eq=False)
class Reservation:
    ctx: LlmContext
    amount: float
    consumed: bool = False


class SpendLedger(Protocol):
    def case_spend(self, case_id: str) -> float: ...

    def run_spend(self) -> float: ...

    def reserve(self, ctx: LlmContext, worst_case_cost: float) -> Reservation: ...

    def settle(self, reservation: Reservation, actual_cost: float) -> None: ...

    def release(self, reservation: Reservation) -> None: ...


def _require_amount(amount: float) -> None:
    if not math.isfinite(amount) or amount < 0:
        raise ReservationMisuse(f"amount must be a finite non-negative number, got {amount}")


def _consume(reservation: Reservation) -> None:
    if reservation.consumed:
        raise ReservationMisuse("reservation was already settled or released")
    reservation.consumed = True


class InMemorySpendLedger:
    def __init__(self, case_cap_usd: float, run_cap_usd: float) -> None:
        self._case_cap = case_cap_usd
        self._run_cap = run_cap_usd
        self._case_spend: dict[str, float] = {}
        self._run_spend = 0.0

    @classmethod
    def for_config(cls, cfg: LlmConfig) -> "InMemorySpendLedger":
        return cls(cfg.budget_usd_per_case, cfg.budget_usd_per_run)

    def case_spend(self, case_id: str) -> float:
        return self._case_spend.get(case_id, 0.0)

    def run_spend(self) -> float:
        return self._run_spend

    def reserve(self, ctx: LlmContext, worst_case_cost: float) -> Reservation:
        _require_amount(worst_case_cost)
        over_case_cap = (
            ctx.role in PRODUCTION_ROLES
            and self.case_spend(ctx.case_id) + worst_case_cost > self._case_cap
        )
        if over_case_cap or self._run_spend + worst_case_cost > self._run_cap:
            raise BudgetExceeded
        self._apply(ctx, worst_case_cost)
        return Reservation(ctx, worst_case_cost)

    def settle(self, reservation: Reservation, actual_cost: float) -> None:
        _require_amount(actual_cost)
        _consume(reservation)
        self._apply(reservation.ctx, actual_cost - reservation.amount)

    def release(self, reservation: Reservation) -> None:
        _consume(reservation)
        self._apply(reservation.ctx, -reservation.amount)

    def _apply(self, ctx: LlmContext, delta: float) -> None:
        self._run_spend += delta
        if ctx.role in PRODUCTION_ROLES:
            self._case_spend[ctx.case_id] = self.case_spend(ctx.case_id) + delta


@dataclass(frozen=True)
class GatewayDeps:
    sdk: anthropic.AsyncAnthropic
    cfg: LlmConfig
    registry: PromptRegistry
    ledger: SpendLedger
    timer: Callable[[], float] = time.perf_counter


@dataclass(frozen=True)
class _Call:
    ctx: LlmContext
    operation: str
    request: RequestDescription


@dataclass(frozen=True)
class _Held:
    call: _Call
    reservation: Reservation
    started: float


class _Failed(Exception):
    def __init__(self, kind: ProviderErrorKind) -> None:
        super().__init__(kind)
        self.kind = kind


def build_sdk_client(settings: Settings) -> anthropic.AsyncAnthropic:
    if settings.anthropic_api_key is None:
        return anthropic.AsyncAnthropic()
    return anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key.get_secret_value())


def kind_of(error: Exception) -> ProviderErrorKind:
    if isinstance(error, anthropic.RateLimitError):
        return ProviderErrorKind.RATE_LIMITED
    if isinstance(error, anthropic.APITimeoutError | anthropic.RequestTimeoutError):
        return ProviderErrorKind.TIMEOUT
    if isinstance(error, anthropic.APIStatusError):
        if error.status_code >= 500:
            return ProviderErrorKind.UPSTREAM_5XX
        return ProviderErrorKind.BAD_REQUEST
    if isinstance(error, anthropic.APIConnectionError):
        return ProviderErrorKind.UPSTREAM_5XX
    if isinstance(error, anthropic.AnthropicError) and not isinstance(
        error, anthropic.APIResponseValidationError
    ):
        return ProviderErrorKind.BAD_REQUEST
    return ProviderErrorKind.INVALID_OUTPUT


def _system_blocks(system: str) -> list[BetaTextBlockParam]:
    return [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]


def _message_param(message: ChatMessage) -> BetaMessageParam:
    if message.role == "user":
        return BetaUserMessageParam(role="user", content=message.content)
    return BetaAssistantMessageParam(role="assistant", content=message.content)


def _message_params(messages: tuple[ChatMessage, ...]) -> list[BetaMessageParam]:
    return [_message_param(message) for message in messages]


def _tool_params(request: RequestDescription) -> list[BetaToolParam]:
    return [
        {
            "name": tool["name"],
            "description": tool["description"],
            "input_schema": tool["input_schema"],
            "strict": True,
        }
        for tool in request.tools
    ]


def _usage_of(response: BetaMessage) -> TokenUsage:
    usage = response.usage
    return TokenUsage(
        input_tokens=usage.input_tokens + (usage.cache_creation_input_tokens or 0),
        output_tokens=usage.output_tokens,
        cache_read_tokens=usage.cache_read_input_tokens or 0,
    )


def _reject_prefill(messages: tuple[ChatMessage, ...]) -> None:
    if not messages or messages[-1].role != "user":
        raise _Failed(ProviderErrorKind.BAD_REQUEST)


def _check_stop(response: BetaMessage) -> None:
    if response.stop_reason == REFUSAL_STOP_REASON:
        raise _Failed(ProviderErrorKind.REFUSAL)
    if response.stop_reason == TRUNCATED_STOP_REASON:
        raise _Failed(ProviderErrorKind.INVALID_OUTPUT)


def _parsed_output[T: BaseModel](response: BetaMessage, output_model: type[T]) -> T:
    _check_stop(response)
    text = "".join(block.text for block in response.content if block.type == "text")
    return output_model.model_validate_json(text)


def _validated_tool_call(
    name: str, raw_input: dict[str, object], tools: dict[str, ToolSpec]
) -> ToolCall:
    spec = tools.get(name)
    if spec is None:
        raise _Failed(ProviderErrorKind.INVALID_OUTPUT)
    spec.input_model.model_validate(raw_input)
    return ToolCall(name=name, input=dict(raw_input))


def _converse_result(
    response: BetaMessage, tools: tuple[ToolSpec, ...], record: LlmCallRecord
) -> ConverseResult:
    _check_stop(response)
    specs = {tool.name: tool for tool in tools}
    return ConverseResult(
        text_blocks=tuple(block.text for block in response.content if block.type == "text"),
        tool_calls=tuple(
            _validated_tool_call(block.name, block.input, specs)
            for block in response.content
            if block.type == "tool_use"
        ),
        stop_reason=response.stop_reason or "",
        record=record,
    )


class LlmGateway:
    def __init__(self, deps: GatewayDeps) -> None:
        self._deps = deps
        self._describer = RequestDescriber(deps.cfg, deps.registry)

    async def parse[T: BaseModel](
        self, ctx: LlmContext, messages: tuple[ChatMessage, ...], output_model: type[T]
    ) -> ParseResult[T]:
        call = _Call(ctx, "parse", self._describer.for_parse(ctx, messages, output_model))
        return await self._call(
            call,
            lambda: self._send_parse(call),
            lambda response, record: ParseResult(_parsed_output(response, output_model), record),
        )

    async def converse(
        self, ctx: LlmContext, messages: tuple[ChatMessage, ...], tools: tuple[ToolSpec, ...]
    ) -> ConverseResult:
        call = _Call(ctx, "converse", self._describer.for_converse(ctx, messages, tools))
        return await self._call(
            call,
            lambda: self._send_converse(call),
            lambda response, record: _converse_result(response, tools, record),
        )

    async def _call[Result](
        self,
        call: _Call,
        send: Callable[[], Awaitable[BetaMessage]],
        build: Callable[[BetaMessage, LlmCallRecord], Result],
    ) -> Result:
        try:
            _reject_prefill(call.request.messages)
            held = self._hold(call)
            response = await self._send_or_release(held, send)
            return build(response, self._settle(held, response))
        except BudgetExceeded as exceeded:
            raise self._fail(call, ProviderErrorKind.BUDGET_EXCEEDED) from exceeded
        except _Failed as failed:
            raise self._fail(call, failed.kind) from failed
        except Exception as error:
            raise self._fail(call, kind_of(error)) from error

    def _hold(self, call: _Call) -> _Held:
        cfg = self._deps.cfg
        worst_case = worst_case_cost_usd(
            call.request.size_bytes,
            role_config(cfg, call.ctx.role).max_tokens,
            cfg.pricing_usd_per_mtok[call.request.model],
        )
        reservation = self._deps.ledger.reserve(call.ctx, worst_case)
        return _Held(call, reservation, self._deps.timer())

    async def _send_or_release(
        self, held: _Held, send: Callable[[], Awaitable[BetaMessage]]
    ) -> BetaMessage:
        try:
            return await send()
        except BaseException:
            self._deps.ledger.release(held.reservation)
            raise

    def _settle(self, held: _Held, response: BetaMessage) -> LlmCallRecord:
        try:
            usage = _usage_of(response)
            cost = cost_usd(usage, self._price_of(response.model))
            record = LlmCallRecord(
                role=held.call.ctx.role.value,
                model=response.model,
                prompt_version=held.call.request.prompt_version,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cache_read_tokens=usage.cache_read_tokens,
                latency_ms=round((self._deps.timer() - held.started) * 1000),
                cost_usd=cost,
            )
            self._deps.ledger.settle(held.reservation, cost)
        except Exception:
            self._deps.ledger.release(held.reservation)
            raise
        return record

    def _price_of(self, model: str) -> Price:
        prices = self._deps.cfg.pricing_usd_per_mtok
        if model in prices:
            return prices[model]
        log.warning("llm_unpriced_model", model=model)
        return highest_price(list(prices.values()))

    def _fail(self, call: _Call, kind: ProviderErrorKind) -> ProviderError:
        context = {"case_id": call.ctx.case_id, "role": call.ctx.role.value}
        return report_provider_failure(ProviderFailure(PROVIDER, call.operation, kind), context)

    async def _send_parse(self, call: _Call) -> BetaMessage:
        role = role_config(self._deps.cfg, call.ctx.role)
        schema = call.request.output_schema
        assert schema is not None
        return await self._deps.sdk.beta.messages.create(
            model=call.request.model,
            max_tokens=role.max_tokens,
            system=_system_blocks(call.request.system),
            messages=_message_params(call.request.messages),
            output_config={
                "effort": role.effort,
                "format": {"type": "json_schema", "schema": schema},
            },
            betas=[SERVER_SIDE_FALLBACK_BETA],
            fallbacks="default",
        )

    async def _send_converse(self, call: _Call) -> BetaMessage:
        role = role_config(self._deps.cfg, call.ctx.role)
        return await self._deps.sdk.beta.messages.create(
            model=call.request.model,
            max_tokens=role.max_tokens,
            system=_system_blocks(call.request.system),
            messages=_message_params(call.request.messages),
            output_config={"effort": role.effort},
            tools=_tool_params(call.request),
            tool_choice={"type": "auto"},
            betas=[SERVER_SIDE_FALLBACK_BETA],
            fallbacks="default",
        )
