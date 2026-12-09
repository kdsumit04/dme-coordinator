from pathlib import Path

import anthropic
import httpx2
import pytest
from pydantic import BaseModel
from structlog.testing import capture_logs

from dme.errors import ProviderError, ProviderErrorKind
from dme.llm.client import ToolSpec
from dme.llm.roles import LlmRole
from tests.unit.llm.support import (
    Extraction,
    Handler,
    LookupArgs,
    Wire,
    build_gateway,
    error_response,
    make_ctx,
    message_body,
    ok,
    refusal_body,
    text_body,
    user_message,
    write_templates,
)

LOOKUP_TOOL = ToolSpec("lookup", "Look a thing up.", LookupArgs)
FAILURES = [
    pytest.param(
        lambda _: error_response(429, "rate_limit_error"), ProviderErrorKind.RATE_LIMITED, id="429"
    ),
    pytest.param(
        lambda _: error_response(500, "api_error"), ProviderErrorKind.UPSTREAM_5XX, id="500"
    ),
    pytest.param(
        lambda _: error_response(529, "overloaded_error"), ProviderErrorKind.UPSTREAM_5XX, id="529"
    ),
    pytest.param(
        lambda _: error_response(400, "invalid_request_error"),
        ProviderErrorKind.BAD_REQUEST,
        id="400",
    ),
    pytest.param(
        lambda _: error_response(404, "not_found_error"), ProviderErrorKind.BAD_REQUEST, id="404"
    ),
    pytest.param(lambda _: ok(refusal_body()), ProviderErrorKind.REFUSAL, id="refusal"),
    pytest.param(
        lambda _: ok(text_body('{"wrong": 1}')), ProviderErrorKind.INVALID_OUTPUT, id="shape"
    ),
    pytest.param(lambda _: ok(text_body("not json")), ProviderErrorKind.INVALID_OUTPUT, id="text"),
    pytest.param(lambda _: ok(message_body([])), ProviderErrorKind.INVALID_OUTPUT, id="empty"),
]


def _raise_timeout(request: httpx2.Request) -> httpx2.Response:
    raise httpx2.ReadTimeout("slow", request=request)


async def test_t3_3_parse_success_returns_output_and_accounts_tokens(tmp_path: Path) -> None:
    wire = Wire(lambda _: ok(text_body('{"answer": "yes"}')))
    gateway = build_gateway(wire, write_templates(tmp_path))

    result = await gateway.parse(make_ctx(), user_message("hello"), Extraction)

    assert result.output == Extraction(answer="yes")
    assert result.record.model == "claude-opus-5-5"
    assert result.record.input_tokens == 120
    assert result.record.output_tokens == 50
    assert result.record.cache_read_tokens == 10
    assert result.record.cost_usd == pytest.approx((120 * 4.0 + 50 * 20.0 + 10 * 0.20) / 1e6)


@pytest.mark.parametrize(("respond", "expected"), FAILURES)
async def test_t3_3_parse_failures_map_to_their_kind(
    respond: Handler, expected: ProviderErrorKind, tmp_path: Path
) -> None:
    gateway = build_gateway(Wire(respond), write_templates(tmp_path))

    with pytest.raises(ProviderError) as raised:
        await gateway.parse(make_ctx(), user_message("hello"), Extraction)

    assert raised.value.kind is expected
    assert raised.value.provider == "anthropic"
    assert raised.value.operation == "parse"


async def test_t3_3_timeout_maps_to_timeout(tmp_path: Path) -> None:
    gateway = build_gateway(Wire(_raise_timeout), write_templates(tmp_path))

    with pytest.raises(ProviderError) as raised:
        await gateway.converse(make_ctx(LlmRole.CALLER), user_message("hi"), (LOOKUP_TOOL,))

    assert raised.value.kind is ProviderErrorKind.TIMEOUT
    assert raised.value.retryable


async def test_t3_3_converse_refusal_and_rate_limit(tmp_path: Path) -> None:
    registry = write_templates(tmp_path)
    refusing = build_gateway(Wire(lambda _: ok(refusal_body())), registry)
    limited = build_gateway(Wire(lambda _: error_response(429, "rate_limit_error")), registry)

    with pytest.raises(ProviderError) as refused:
        await refusing.converse(make_ctx(LlmRole.CALLER), user_message("hi"), (LOOKUP_TOOL,))
    with pytest.raises(ProviderError) as throttled:
        await limited.converse(make_ctx(LlmRole.CALLER), user_message("hi"), (LOOKUP_TOOL,))

    assert refused.value.kind is ProviderErrorKind.REFUSAL
    assert throttled.value.kind is ProviderErrorKind.RATE_LIMITED
    assert throttled.value.operation == "converse"


@pytest.mark.parametrize(("respond", "expected"), FAILURES)
async def test_t3_4_each_failure_logs_exactly_once(
    respond: Handler, expected: ProviderErrorKind, tmp_path: Path
) -> None:
    gateway = build_gateway(Wire(respond), write_templates(tmp_path))

    with capture_logs() as logs, pytest.raises(ProviderError):
        await gateway.parse(make_ctx(case_id="case-9"), user_message("hello"), Extraction)

    assert logs == [
        {
            "event": "external_provider_failure",
            "log_level": "error",
            "provider": "anthropic",
            "operation": "parse",
            "kind": expected.value,
            "case_id": "case-9",
            "role": "EXTRACTOR",
        }
    ]


async def test_t3_4_success_logs_no_failure(tmp_path: Path) -> None:
    gateway = build_gateway(
        Wire(lambda _: ok(text_body('{"answer": "a"}'))), write_templates(tmp_path)
    )

    with capture_logs() as logs:
        await gateway.parse(make_ctx(), user_message("hello"), Extraction)

    assert logs == []


async def test_converse_returns_text_and_tool_calls(tmp_path: Path) -> None:
    body = message_body(
        [
            {"type": "text", "text": "Looking."},
            {"type": "tool_use", "id": "tu_1", "name": "lookup", "input": {"query": "mbi"}},
        ],
        stop_reason="tool_use",
    )
    gateway = build_gateway(Wire(lambda _: ok(body)), write_templates(tmp_path))

    result = await gateway.converse(make_ctx(LlmRole.CALLER), user_message("hi"), (LOOKUP_TOOL,))

    assert result.text_blocks == ("Looking.",)
    assert [(call.name, call.input) for call in result.tool_calls] == [("lookup", {"query": "mbi"})]
    assert result.stop_reason == "tool_use"


async def test_parse_request_follows_the_api_contract(tmp_path: Path) -> None:
    wire = Wire(lambda _: ok(text_body('{"answer": "a"}')))
    gateway = build_gateway(wire, write_templates(tmp_path))

    await gateway.parse(make_ctx(), user_message("hello"), Extraction)

    body = wire.request_json()
    assert body["model"] == "claude-opus-5-5"
    assert body["max_tokens"] == 4000
    assert body["system"] == [
        {"type": "text", "text": "You are the EXTRACTOR.", "cache_control": {"type": "ephemeral"}}
    ]
    assert body["messages"] == [{"role": "user", "content": "hello"}]
    assert body["output_config"]["effort"] == "medium"
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert body["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in wire.requests[0].headers["anthropic-beta"]
    assert not {"thinking", "budget_tokens", "tool_choice"} & set(body)


async def test_converse_request_uses_strict_tools_and_auto_choice(tmp_path: Path) -> None:
    wire = Wire(lambda _: ok(text_body("ok")))
    gateway = build_gateway(wire, write_templates(tmp_path))

    await gateway.converse(make_ctx(LlmRole.CALLER), user_message("hi"), (LOOKUP_TOOL,))

    body = wire.request_json()
    (tool,) = body["tools"]
    assert tool["name"] == "lookup"
    assert tool["strict"] is True
    assert tool["input_schema"]["additionalProperties"] is False
    assert tool["input_schema"]["required"] == ["query"]
    assert body["tool_choice"] == {"type": "auto"}
    assert body["output_config"] == {"effort": "low"}
    assert "thinking" not in body


class Address(BaseModel):
    city: str
    unit: str = "none"


class NestedArgs(BaseModel):
    query: str
    limit: int = 5
    address: Address


async def test_tool_with_nested_object_and_defaulted_field_is_sent_as_transform_schema(
    tmp_path: Path,
) -> None:
    wire = Wire(lambda _: ok(text_body("ok")))
    gateway = build_gateway(wire, write_templates(tmp_path))
    tool = ToolSpec("lookup", "Look a thing up.", NestedArgs)

    await gateway.converse(make_ctx(LlmRole.CALLER), user_message("hi"), (tool,))

    (sent,) = wire.request_json()["tools"]
    schema = sent["input_schema"]
    assert sent["strict"] is True
    assert schema == anthropic.transform_schema(NestedArgs)
    assert schema["additionalProperties"] is False
    assert schema["$defs"]["Address"]["additionalProperties"] is False
