from pathlib import Path
from typing import Any

import httpx2
import pytest
from structlog.testing import capture_logs

from dme.errors import ProviderError, ProviderErrorKind
from dme.llm.client import ChatMessage, ToolSpec
from dme.llm.gateway import (
    GatewayDeps,
    InMemorySpendLedger,
    LlmGateway,
    Reservation,
    ReservationMisuse,
)
from dme.llm.roles import LlmRole
from tests.unit.llm.support import (
    OPUS,
    Extraction,
    LookupArgs,
    Wire,
    build_describer,
    build_gateway,
    error_response,
    llm_config,
    make_ctx,
    message_body,
    new_ledger,
    ok,
    refusal_body,
    text_body,
    user_message,
    write_templates,
)

HAIKU = "claude-haiku-5-5"
DEFAULT_USAGE_COST = (120 * 4.0 + 50 * 20.0 + 10 * 0.20) / 1e6
LOOKUP_TOOL = ToolSpec("lookup", "Look a thing up.", LookupArgs)
BETA = "server-side-fallback-2026-07-01"


def _tool_body(
    tool_input: dict[str, Any], name: str = "lookup", model: str = OPUS
) -> dict[str, Any]:
    block = {"type": "tool_use", "id": "tu_1", "name": name, "input": tool_input}
    return message_body([block], stop_reason="tool_use", model=model)


async def _parse_error(wire: Wire, tmp_path: Path, ledger: InMemorySpendLedger) -> ProviderError:
    gateway = build_gateway(wire, write_templates(tmp_path), ledger)
    with pytest.raises(ProviderError) as raised:
        await gateway.parse(make_ctx(), user_message("hello"), Extraction)
    return raised.value


@pytest.mark.parametrize(
    "body",
    [refusal_body(), text_body("not json"), text_body('{"wrong": 1}')],
    ids=["refusal", "unparseable", "wrong-shape"],
)
async def test_billed_failures_settle_at_the_real_cost(
    body: dict[str, Any], tmp_path: Path
) -> None:
    ledger = new_ledger()

    await _parse_error(Wire(lambda _: ok(body)), tmp_path, ledger)

    assert ledger.case_spend("case-1") == pytest.approx(DEFAULT_USAGE_COST)
    assert ledger.run_spend() == pytest.approx(DEFAULT_USAGE_COST)


async def test_truncated_output_is_invalid_and_billed(tmp_path: Path) -> None:
    body = message_body([{"type": "text", "text": '{"answer": "cut'}], stop_reason="max_tokens")
    ledger = new_ledger()

    error = await _parse_error(Wire(lambda _: ok(body)), tmp_path, ledger)

    assert error.kind is ProviderErrorKind.INVALID_OUTPUT
    assert ledger.case_spend("case-1") == pytest.approx(DEFAULT_USAGE_COST)


BAD_CONVERSE_BODIES = [
    pytest.param(_tool_body({"wrong": 1}), id="missing-field"),
    pytest.param(_tool_body({"query": 5}), id="wrong-type"),
    pytest.param(_tool_body({"query": "x"}, name="unknown_tool"), id="unknown-tool"),
    pytest.param(
        message_body([{"type": "text", "text": "hi"}], stop_reason="max_tokens"), id="truncated"
    ),
]


@pytest.mark.parametrize("body", BAD_CONVERSE_BODIES)
async def test_converse_truncation_and_bad_tool_calls_are_invalid_output(
    body: dict[str, Any], tmp_path: Path
) -> None:
    gateway = build_gateway(Wire(lambda _: ok(body)), write_templates(tmp_path))

    with pytest.raises(ProviderError) as raised:
        await gateway.converse(make_ctx(LlmRole.CALLER), user_message("hi"), (LOOKUP_TOOL,))

    assert raised.value.kind is ProviderErrorKind.INVALID_OUTPUT


async def test_valid_tool_call_passes_validation(tmp_path: Path) -> None:
    gateway = build_gateway(
        Wire(lambda _: ok(_tool_body({"query": "x"}))), write_templates(tmp_path)
    )

    result = await gateway.converse(make_ctx(LlmRole.CALLER), user_message("hi"), (LOOKUP_TOOL,))

    assert [(call.name, call.input) for call in result.tool_calls] == [("lookup", {"query": "x"})]


async def test_reservation_is_input_bytes_plus_max_tokens_at_their_prices(tmp_path: Path) -> None:
    held: list[float] = []

    class SpyLedger(InMemorySpendLedger):
        def reserve(self, ctx: Any, worst_case_cost: float) -> Reservation:
            held.append(worst_case_cost)
            return super().reserve(ctx, worst_case_cost)

    registry = write_templates(tmp_path)
    ledger = SpyLedger(10.0, 150.0)
    gateway = build_gateway(Wire(lambda _: ok(text_body('{"answer": "a"}'))), registry, ledger)
    messages = user_message("café " * 50)

    await gateway.parse(make_ctx(), messages, Extraction)

    request = build_describer(registry).for_parse(make_ctx(), messages, Extraction)
    assert request.size_bytes == len(request.canonical_json.encode("utf-8"))
    assert request.size_bytes > len(request.canonical_json)
    assert held == [pytest.approx((request.size_bytes * 4.0 + 4000 * 20.0) / 1e6)]


def test_settle_records_the_actual_cost_even_above_the_hold() -> None:
    ledger = new_ledger()
    reservation = ledger.reserve(make_ctx(), 0.01)

    ledger.settle(reservation, 0.05)

    assert ledger.case_spend("case-1") == pytest.approx(0.05)
    assert ledger.run_spend() == pytest.approx(0.05)


@pytest.mark.parametrize("first", ["settle", "release"])
@pytest.mark.parametrize("second", ["settle", "release"])
def test_a_reservation_is_single_use(first: str, second: str) -> None:
    ledger = new_ledger()
    reservation = ledger.reserve(make_ctx(), 0.01)
    use = {"settle": lambda r: ledger.settle(r, 0.0), "release": ledger.release}
    use[first](reservation)

    with pytest.raises(ReservationMisuse):
        use[second](reservation)

    assert ledger.run_spend() == pytest.approx(0.0)


@pytest.mark.parametrize("amount", [-0.01, float("nan"), float("inf")])
def test_ledger_rejects_invalid_amounts(amount: float) -> None:
    ledger = new_ledger()
    reservation = ledger.reserve(make_ctx(), 0.01)

    with pytest.raises(ReservationMisuse):
        ledger.reserve(make_ctx(), amount)
    with pytest.raises(ReservationMisuse):
        ledger.settle(reservation, amount)

    ledger.release(reservation)
    assert ledger.run_spend() == pytest.approx(0.0)


async def test_non_anthropic_exception_is_invalid_output_logged_once_and_released(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = new_ledger()
    sdk = Wire(lambda _: ok(text_body("{}"))).sdk()
    deps = GatewayDeps(sdk, llm_config(), write_templates(tmp_path), ledger)
    gateway = LlmGateway(deps)

    async def explode(**_: object) -> None:
        raise AttributeError("sdk shape changed")

    monkeypatch.setattr(sdk.beta.messages, "create", explode)

    with capture_logs() as logs, pytest.raises(ProviderError) as raised:
        await gateway.parse(make_ctx(), user_message("hello"), Extraction)

    assert raised.value.kind is ProviderErrorKind.INVALID_OUTPUT
    assert [(log["event"], log["kind"]) for log in logs] == [
        ("external_provider_failure", "INVALID_OUTPUT")
    ]
    assert ledger.run_spend() == pytest.approx(0.0)


async def test_a_failing_settle_releases_the_reservation_and_is_typed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = new_ledger()

    def broken_settle(reservation: Reservation, actual_cost: float) -> None:
        raise RuntimeError("ledger down")

    monkeypatch.setattr(ledger, "settle", broken_settle)

    with capture_logs() as logs:
        error = await _parse_error(
            Wire(lambda _: ok(text_body('{"answer": "a"}'))), tmp_path, ledger
        )

    assert error.kind is ProviderErrorKind.INVALID_OUTPUT
    assert len(logs) == 1
    assert ledger.run_spend() == pytest.approx(0.0)


@pytest.mark.parametrize(
    "messages",
    [
        (),
    ],
)
async def test_empty_conversation_is_bad_request_before_sending(
    messages: tuple[()], tmp_path: Path
) -> None:
    wire = Wire(lambda _: ok(text_body('{"answer": "a"}')))
    gateway = build_gateway(wire, write_templates(tmp_path))

    with pytest.raises(ProviderError) as raised:
        await gateway.parse(make_ctx(), (), Extraction)

    assert raised.value.kind is ProviderErrorKind.BAD_REQUEST
    assert wire.requests == []


async def test_trailing_assistant_message_is_rejected_before_sending(tmp_path: Path) -> None:
    wire = Wire(lambda _: ok(text_body('{"answer": "a"}')))
    ledger = new_ledger()
    gateway = build_gateway(wire, write_templates(tmp_path), ledger)
    messages = (ChatMessage("user", "q"), ChatMessage("assistant", "prefill"))

    with capture_logs() as logs, pytest.raises(ProviderError) as raised:
        await gateway.parse(make_ctx(), messages, Extraction)

    assert raised.value.kind is ProviderErrorKind.BAD_REQUEST
    assert wire.requests == []
    assert ledger.run_spend() == 0.0
    assert [log["kind"] for log in logs] == ["BAD_REQUEST"]


async def test_fallback_model_is_recorded_and_priced_at_its_own_rate(tmp_path: Path) -> None:
    body = message_body([{"type": "text", "text": '{"answer": "a"}'}], model=HAIKU)
    gateway = build_gateway(Wire(lambda _: ok(body)), write_templates(tmp_path))

    result = await gateway.parse(make_ctx(), user_message("hello"), Extraction)

    assert result.record.model == HAIKU
    assert result.record.cost_usd == pytest.approx((120 * 0.10 + 50 * 0.50 + 10 * 0.10) / 1e6)


async def test_unpriced_model_is_billed_at_the_highest_rates_and_logged(tmp_path: Path) -> None:
    body = message_body([{"type": "text", "text": '{"answer": "a"}'}], model="claude-mystery-9")
    gateway = build_gateway(Wire(lambda _: ok(body)), write_templates(tmp_path))
    ctx = make_ctx(LlmRole.SIM_COUNTERPARTY)

    with capture_logs() as logs:
        result = await gateway.parse(ctx, user_message("hello"), Extraction)

    assert result.record.model == "claude-mystery-9"
    assert result.record.cost_usd == pytest.approx(DEFAULT_USAGE_COST)
    assert logs == [
        {"event": "llm_unpriced_model", "log_level": "warning", "model": "claude-mystery-9"}
    ]


async def test_request_timeout_408_maps_to_timeout(tmp_path: Path) -> None:
    wire = Wire(lambda _: error_response(408, "request_timeout"))

    error = await _parse_error(wire, tmp_path, new_ledger())

    assert error.kind is ProviderErrorKind.TIMEOUT


async def test_connection_error_maps_to_upstream_5xx(tmp_path: Path) -> None:
    def refuse(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("refused", request=request)

    error = await _parse_error(Wire(refuse), tmp_path, new_ledger())

    assert error.kind is ProviderErrorKind.UPSTREAM_5XX
    assert error.retryable


ROLE_WIRING = [
    pytest.param(LlmRole.EXTRACTOR, "parse", OPUS, "medium", 4000, id="extractor-parse"),
    pytest.param(LlmRole.VERIFIER, "parse", OPUS, "high", 4000, id="verifier-parse"),
    pytest.param(LlmRole.SIM_COUNTERPARTY, "parse", HAIKU, "low", 1000, id="sim-parse"),
    pytest.param(LlmRole.CALLER, "converse", OPUS, "low", 2000, id="caller-converse"),
    pytest.param(LlmRole.SIM_COUNTERPARTY, "converse", HAIKU, "low", 1000, id="sim-converse"),
]


@pytest.mark.parametrize(("role", "operation", "model", "effort", "max_tokens"), ROLE_WIRING)
async def test_each_role_sends_its_configured_request(
    role: LlmRole, operation: str, model: str, effort: str, max_tokens: int, tmp_path: Path
) -> None:
    body = message_body([{"type": "text", "text": '{"answer": "a"}'}], model=model)
    wire = Wire(lambda _: ok(body))
    gateway = build_gateway(wire, write_templates(tmp_path))
    ctx = make_ctx(role)

    if operation == "parse":
        await gateway.parse(ctx, user_message("hello"), Extraction)
    else:
        await gateway.converse(ctx, user_message("hello"), (LOOKUP_TOOL,))

    sent = wire.request_json()
    assert sent["model"] == model
    assert sent["max_tokens"] == max_tokens
    assert sent["output_config"]["effort"] == effort
    assert wire.requests[0].headers["anthropic-beta"] == BETA
    assert sent["fallbacks"] == "default"
    assert sent["system"] == [
        {
            "type": "text",
            "text": f"You are the {role.value}.",
            "cache_control": {"type": "ephemeral"},
        }
    ]
    assert not {"thinking", "budget_tokens"} & set(sent)


async def test_record_carries_the_injected_latency_the_role_and_a_full_provenance(
    tmp_path: Path,
) -> None:
    ticks = iter([10.0, 10.25])
    deps = GatewayDeps(
        Wire(lambda _: ok(text_body('{"answer": "a"}'))).sdk(),
        llm_config(),
        write_templates(tmp_path),
        new_ledger(),
        timer=lambda: next(ticks),
    )

    result = await LlmGateway(deps).parse(
        make_ctx(LlmRole.VERIFIER), user_message("hi"), Extraction
    )

    record = result.record
    assert (record.role, record.latency_ms) == ("VERIFIER", 250)
    provenance = record.to_provenance()
    assert provenance.role == "VERIFIER"
    assert provenance.model == OPUS
    assert provenance.prompt_version == record.prompt_version
    assert (provenance.input_tokens, provenance.output_tokens) == (120, 50)
    assert (
        provenance.cost_usd
        == record.cost_usd
        == pytest.approx((120 * 4.0 + 50 * 20.0 + 10 * 0.20) / 1e6)
    )
