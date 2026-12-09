import hashlib
from pathlib import Path
from typing import get_args

import pytest

from dme.config import Price, Role
from dme.domain.models import SIM_COUNTERPARTY_ROLE
from dme.llm.pricing import TokenUsage, cost_usd, worst_case_cost_usd
from dme.llm.registry import PROMPT_VERSION_HEX_LENGTH, PromptRegistry, PromptTemplateError
from dme.llm.roles import PRODUCTION_ROLES, LlmRole
from tests.unit.llm.support import OPUS, llm_config

HAIKU = "claude-haiku-5-5"


def test_t3_1_one_byte_template_change_gives_a_new_prompt_version(tmp_path: Path) -> None:
    template = tmp_path / "extractor.md"
    template.write_bytes(b"Extract the fields.")
    before = PromptRegistry(tmp_path).template(LlmRole.EXTRACTOR)

    template.write_bytes(b"Extract the fields!")
    after = PromptRegistry(tmp_path).template(LlmRole.EXTRACTOR)

    assert len(before.version) == PROMPT_VERSION_HEX_LENGTH
    assert before.version == hashlib.sha256(b"Extract the fields.").hexdigest()[:12]
    assert before.version != after.version
    assert after.text == "Extract the fields!"


def test_prompt_version_is_stable_for_identical_bytes(tmp_path: Path) -> None:
    (tmp_path / "caller.md").write_bytes(b"same")
    registry = PromptRegistry(tmp_path)

    assert registry.template(LlmRole.CALLER).version == registry.template(LlmRole.CALLER).version


def test_missing_template_names_the_role_and_path(tmp_path: Path) -> None:
    with pytest.raises(PromptTemplateError, match=r"CALLER.*caller\.md"):
        PromptRegistry(tmp_path).template(LlmRole.CALLER)


@pytest.mark.parametrize(
    "raw", [b"line one\r\nline two\r\n", b"trailing space \n\n", b"\xef\xbb\xbfbom"]
)
def test_prompt_version_hashes_the_raw_bytes_without_normalisation(
    tmp_path: Path, raw: bytes
) -> None:
    (tmp_path / "verifier.md").write_bytes(raw)

    template = PromptRegistry(tmp_path).template(LlmRole.VERIFIER)

    assert template.version == hashlib.sha256(raw).hexdigest()[:12]


def test_line_ending_and_trailing_whitespace_changes_alter_the_version(tmp_path: Path) -> None:
    versions = set()
    for raw in (b"a\nb\n", b"a\r\nb\r\n", b"a\nb\n ", b"a\nb"):
        (tmp_path / "caller.md").write_bytes(raw)
        versions.add(PromptRegistry(tmp_path).template(LlmRole.CALLER).version)

    assert len(versions) == 4


def test_t3_2_opus_cost_matches_hand_calculation() -> None:
    price = llm_config().pricing_usd_per_mtok[OPUS]
    usage = TokenUsage(input_tokens=1000, output_tokens=500, cache_read_tokens=2000)

    assert cost_usd(usage, price) == pytest.approx((1000 * 4.0 + 500 * 20.0 + 2000 * 0.20) / 1e6)
    assert cost_usd(usage, price) == pytest.approx(0.0144)


def test_t3_2_haiku_cost_matches_hand_calculation() -> None:
    price = llm_config().pricing_usd_per_mtok[HAIKU]
    usage = TokenUsage(input_tokens=10_000, output_tokens=2000, cache_read_tokens=5000)

    assert cost_usd(usage, price) == pytest.approx(0.0025)


def test_worst_case_adds_request_bytes_at_the_input_price_to_max_tokens_at_the_output_price() -> (
    None
):
    price = Price(input=1.0, output=20.0, cache_read=0.1)

    assert worst_case_cost_usd(3000, 2000, price) == pytest.approx((3000 * 1.0 + 2000 * 20.0) / 1e6)


def test_llm_role_values_equal_the_config_role_literal() -> None:
    assert {role.value for role in LlmRole} == set(get_args(Role))


def test_production_roles_are_all_but_the_simulator() -> None:
    assert set(LlmRole) - {LlmRole(SIM_COUNTERPARTY_ROLE)} == PRODUCTION_ROLES
    assert LlmRole.SIM_COUNTERPARTY not in PRODUCTION_ROLES
