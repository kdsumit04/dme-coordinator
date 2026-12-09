import asyncio
from pathlib import Path

import pytest
from structlog.testing import capture_logs

from dme.errors import ProviderError, ProviderErrorKind
from dme.llm.client import ToolSpec
from dme.llm.roles import LlmRole
from tests.unit.llm.support import (
    Extraction,
    LookupArgs,
    Wire,
    build_gateway,
    error_response,
    make_ctx,
    new_ledger,
    ok,
    seed_spend,
    text_body,
    user_message,
    worst_case_usd,
    write_templates,
)

CASE_BUDGET = 10.0
RUN_BUDGET = 25.0
RUN_HEADROOM = 0.0001
LOOKUP_TOOL = ToolSpec("lookup", "Look a thing up.", LookupArgs)


def _extraction_wire() -> Wire:
    return Wire(lambda _: ok(text_body('{"answer": "a"}')))


async def test_t3_5_production_role_over_case_cap_is_refused_before_any_request(
    tmp_path: Path,
) -> None:
    wire = _extraction_wire()
    registry = write_templates(tmp_path)
    extractor_worst_case = worst_case_usd(registry, make_ctx(), user_message("hello"))
    ledger = new_ledger()
    seed_spend(ledger, make_ctx(LlmRole.CALLER), CASE_BUDGET - extractor_worst_case / 2)
    gateway = build_gateway(wire, registry, ledger)

    with pytest.raises(ProviderError) as raised:
        await gateway.parse(make_ctx(), user_message("hello"), Extraction)

    assert raised.value.kind is ProviderErrorKind.BUDGET_EXCEEDED
    assert wire.requests == []


async def test_t3_5_simulator_spend_is_excluded_from_the_case_cap(tmp_path: Path) -> None:
    wire = _extraction_wire()
    registry = write_templates(tmp_path)
    extractor_worst_case = worst_case_usd(registry, make_ctx(), user_message("hello"))
    ledger = new_ledger()
    seed_spend(ledger, make_ctx(LlmRole.SIM_COUNTERPARTY), CASE_BUDGET - extractor_worst_case / 2)
    gateway = build_gateway(wire, registry, ledger)

    result = await gateway.parse(make_ctx(), user_message("hello"), Extraction)

    assert result.output == Extraction(answer="a")
    assert len(wire.requests) == 1
    assert ledger.case_spend("case-1") == pytest.approx(result.record.cost_usd)


async def test_t3_5_simulator_calls_are_not_bound_by_the_case_cap(tmp_path: Path) -> None:
    wire = _extraction_wire()
    registry = write_templates(tmp_path)
    ledger = new_ledger()
    seed_spend(ledger, make_ctx(LlmRole.CALLER), CASE_BUDGET)
    gateway = build_gateway(wire, registry, ledger)

    sim_ctx = make_ctx(LlmRole.SIM_COUNTERPARTY)
    result = await gateway.parse(sim_ctx, user_message("hello"), Extraction)

    assert len(wire.requests) == 1
    assert ledger.case_spend("case-1") == CASE_BUDGET
    assert ledger.run_spend() == pytest.approx(CASE_BUDGET + result.record.cost_usd)


@pytest.mark.parametrize("role", [LlmRole.CALLER, LlmRole.SIM_COUNTERPARTY])
async def test_t3_5_every_role_counts_toward_the_run_cap(role: LlmRole, tmp_path: Path) -> None:
    wire = _extraction_wire()
    registry = write_templates(tmp_path)
    ledger = new_ledger()
    seed_spend(
        ledger, make_ctx(LlmRole.SIM_COUNTERPARTY, case_id="other-case"), RUN_BUDGET - RUN_HEADROOM
    )
    gateway = build_gateway(wire, registry, ledger)

    with pytest.raises(ProviderError) as raised:
        await gateway.converse(make_ctx(role), user_message("hi"), (LOOKUP_TOOL,))

    assert raised.value.kind is ProviderErrorKind.BUDGET_EXCEEDED
    assert wire.requests == []


async def test_budget_refusal_logs_one_failure_event(tmp_path: Path) -> None:
    ledger = new_ledger()
    seed_spend(ledger, make_ctx(LlmRole.CALLER), CASE_BUDGET)
    gateway = build_gateway(_extraction_wire(), write_templates(tmp_path), ledger)

    with capture_logs() as logs, pytest.raises(ProviderError):
        await gateway.parse(make_ctx(), user_message("hello"), Extraction)

    assert [(log["event"], log["kind"]) for log in logs] == [
        ("external_provider_failure", "BUDGET_EXCEEDED")
    ]


async def test_concurrent_production_calls_reserve_atomically_against_the_case_cap(
    tmp_path: Path,
) -> None:
    affordable = 3
    concurrent_calls = 8
    wire = _extraction_wire()
    registry = write_templates(tmp_path)
    extractor_worst_case = worst_case_usd(registry, make_ctx(), user_message("hello"))
    wire.gate = asyncio.Event()
    ledger = new_ledger()
    seed_spend(
        ledger, make_ctx(LlmRole.CALLER), CASE_BUDGET - (affordable + 0.5) * extractor_worst_case
    )
    gateway = build_gateway(wire, registry, ledger)
    calls = [
        asyncio.ensure_future(
            gateway.parse(make_ctx(subject_key=f"doc-{n}"), user_message("hello"), Extraction)
        )
        for n in range(concurrent_calls)
    ]
    for _ in range(concurrent_calls):
        await asyncio.sleep(0)
    wire.gate.set()

    outcomes = await asyncio.gather(*calls, return_exceptions=True)

    refused = [o for o in outcomes if isinstance(o, ProviderError)]
    assert len(wire.requests) == affordable
    assert len(refused) == concurrent_calls - affordable
    assert {error.kind for error in refused} == {ProviderErrorKind.BUDGET_EXCEEDED}


async def test_a_failed_call_releases_its_reservation(tmp_path: Path) -> None:
    wire = Wire(lambda _: error_response(500, "api_error"))
    ledger = new_ledger()
    gateway = build_gateway(wire, write_templates(tmp_path), ledger)

    with pytest.raises(ProviderError):
        await gateway.parse(make_ctx(), user_message("hello"), Extraction)

    assert ledger.case_spend("case-1") == pytest.approx(0.0)
    assert ledger.run_spend() == pytest.approx(0.0)
