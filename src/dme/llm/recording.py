import json
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import structlog
from pydantic import BaseModel, ValidationError

from dme.errors import ProviderError, ProviderErrorKind, ProviderFailure, report_provider_failure
from dme.llm.client import (
    ChatMessage,
    ConverseResult,
    LlmCallRecord,
    LlmClient,
    LlmContext,
    ParseResult,
    RequestDescriber,
    RequestDescription,
    ToolSpec,
)
from dme.llm.roles import LlmRole
from dme.llm.scripted import ScriptKey, script_key

log = structlog.get_logger()

PARSE_KIND = "parse"
CONVERSE_KIND = "converse"
FAILURE_KIND = "failure"
REPLAY_PROVIDER = "replay"
HEADER_KIND = "header"


def _utc_now() -> datetime:
    return datetime.now(UTC)


class ReplayMismatch(Exception):
    def __init__(self, key: ScriptKey, reason: str) -> None:
        super().__init__(f"replay mismatch for {key.describe()}: {reason}")
        self.key = key


class DuplicateRecordingKey(Exception):
    def __init__(self, key: ScriptKey) -> None:
        super().__init__(f"recording holds more than one exchange for {key.describe()}")
        self.key = key


class RecordedExchange(BaseModel):
    subject_key: str
    role: LlmRole
    turn: int
    model: str
    prompt_version: str
    request_fingerprint: str
    response: dict[str, Any]

    @property
    def key(self) -> ScriptKey:
        return ScriptKey(self.subject_key, self.role, self.turn)


def _exchange(
    ctx: LlmContext, request: RequestDescription, response: dict[str, Any]
) -> RecordedExchange:
    provenance = response.get(
        "record", {"model": request.model, "prompt_version": request.prompt_version}
    )
    return RecordedExchange(
        subject_key=ctx.subject_key,
        role=ctx.role,
        turn=ctx.turn,
        model=provenance["model"],
        prompt_version=provenance["prompt_version"],
        request_fingerprint=request.fingerprint,
        response=response,
    )


def _failure_response(error: ProviderError) -> dict[str, Any]:
    return {"kind": FAILURE_KIND, "error_kind": error.kind.value}


def _header_line(recorded_at: datetime) -> str:
    return json.dumps({"kind": HEADER_KIND, "recorded_at": recorded_at.isoformat()})


def _header_recorded_at(line: str) -> datetime | None:
    try:
        record = json.loads(line)
    except json.JSONDecodeError:
        return None
    if not isinstance(record, dict) or record.get("kind") != HEADER_KIND:
        return None
    return datetime.fromisoformat(record["recorded_at"])


def recorded_on(recording: Path) -> date | None:
    with recording.open(encoding="utf-8") as source:
        recorded_at = _header_recorded_at(source.readline())
    return None if recorded_at is None else recorded_at.astimezone(UTC).date()


class RecordingLlm:
    def __init__(
        self,
        inner: LlmClient,
        sink: Path,
        describer: RequestDescriber,
        now: Callable[[], datetime] = _utc_now,
    ) -> None:
        self._inner = inner
        self._sink = sink
        self._describer = describer
        self._now = now

    async def parse[T: BaseModel](
        self, ctx: LlmContext, messages: tuple[ChatMessage, ...], output_model: type[T]
    ) -> ParseResult[T]:
        request = self._describer.for_parse(ctx, messages, output_model)
        try:
            result = await self._inner.parse(ctx, messages, output_model)
        except ProviderError as error:
            self._append(_exchange(ctx, request, _failure_response(error)))
            raise
        response = {
            "kind": PARSE_KIND,
            "output": result.output.model_dump(mode="json"),
            "record": result.record.model_dump(mode="json"),
        }
        self._append(_exchange(ctx, request, response))
        return result

    async def converse(
        self, ctx: LlmContext, messages: tuple[ChatMessage, ...], tools: tuple[ToolSpec, ...]
    ) -> ConverseResult:
        request = self._describer.for_converse(ctx, messages, tools)
        try:
            result = await self._inner.converse(ctx, messages, tools)
        except ProviderError as error:
            self._append(_exchange(ctx, request, _failure_response(error)))
            raise
        response = {"kind": CONVERSE_KIND, **result.model_dump(mode="json")}
        self._append(_exchange(ctx, request, response))
        return result

    def _append(self, exchange: RecordedExchange) -> None:
        self._sink.parent.mkdir(parents=True, exist_ok=True)
        is_new = not self._sink.exists() or self._sink.stat().st_size == 0
        with self._sink.open("a", encoding="utf-8") as sink:
            if is_new:
                sink.write(_header_line(self._now()) + "\n")
            sink.write(exchange.model_dump_json() + "\n")


def _load_exchanges(recording: Path) -> dict[ScriptKey, RecordedExchange]:
    lines = [line for line in recording.read_text(encoding="utf-8").splitlines() if line.strip()]
    exchanges: dict[ScriptKey, RecordedExchange] = {}
    for number, line in enumerate(lines, start=1):
        if number == 1 and _header_recorded_at(line) is not None:
            continue
        try:
            exchange = RecordedExchange.model_validate_json(line)
        except ValidationError:
            if number < len(lines):
                raise
            log.warning("replay_torn_final_line", recording=recording.name, line=number)
            break
        earlier = exchanges.get(exchange.key)
        if earlier is not None and earlier.request_fingerprint != exchange.request_fingerprint:
            raise DuplicateRecordingKey(exchange.key)
        exchanges[exchange.key] = exchange
    return exchanges


def _replayed_failure(ctx: LlmContext, operation: str, exchange: RecordedExchange) -> ProviderError:
    kind = ProviderErrorKind(exchange.response["error_kind"])
    context = {"case_id": ctx.case_id, "role": ctx.role.value}
    return report_provider_failure(ProviderFailure(REPLAY_PROVIDER, operation, kind), context)


class ReplayLlm:
    def __init__(self, recording: Path, describer: RequestDescriber) -> None:
        self._exchanges = _load_exchanges(recording)
        self._describer = describer

    async def parse[T: BaseModel](
        self, ctx: LlmContext, messages: tuple[ChatMessage, ...], output_model: type[T]
    ) -> ParseResult[T]:
        request = self._describer.for_parse(ctx, messages, output_model)
        response = self._recorded_response(ctx, request, PARSE_KIND)
        return ParseResult(
            output=output_model.model_validate(response["output"]),
            record=LlmCallRecord.model_validate(response["record"]),
        )

    async def converse(
        self, ctx: LlmContext, messages: tuple[ChatMessage, ...], tools: tuple[ToolSpec, ...]
    ) -> ConverseResult:
        request = self._describer.for_converse(ctx, messages, tools)
        response = self._recorded_response(ctx, request, CONVERSE_KIND)
        return ConverseResult.model_validate(
            {name: value for name, value in response.items() if name != "kind"}
        )

    def _recorded_response(
        self, ctx: LlmContext, request: RequestDescription, kind: str
    ) -> dict[str, Any]:
        key = script_key(ctx)
        exchange = self._exchanges.get(key)
        if exchange is None:
            raise ReplayMismatch(key, "no recorded exchange for this key")
        if exchange.request_fingerprint != request.fingerprint:
            raise ReplayMismatch(key, "request fingerprint differs from the recording; re-record")
        if exchange.response["kind"] == FAILURE_KIND:
            raise _replayed_failure(ctx, kind, exchange)
        if exchange.response["kind"] != kind:
            raise ReplayMismatch(key, f"recorded as {exchange.response['kind']}, called as {kind}")
        return exchange.response
