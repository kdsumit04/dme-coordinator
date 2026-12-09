import re
from pathlib import Path

import pytest

from dme.agents.call_plans import (
    MissingDeliveryZip,
    UnsupportedPurpose,
    delivery_zip,
    voicemail_script,
)
from dme.config import PolicyConfig
from dme.domain.models import CallPurpose, Intake, SupplierField
from dme.llm.registry import PromptRegistry
from dme.llm.roles import LlmRole
from tests.unit.adapters.sim.support import CASE_REF
from tests.unit.agents.support import IDENTIFIERS, INTAKE_MODEL, STOCK, ZIP_FIELD, plan_for

PROMPTS_DIR = Path("src/dme/llm/prompts")
QUALIFICATION_PURPOSES = (CallPurpose.QUALIFY, CallPurpose.CLARIFY, CallPurpose.REQUALIFY)
DATE_SHAPE = re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b|\b\d{4}-\d{2}-\d{2}\b")
MBI_SHAPE = re.compile(r"\b[1-9][A-Z0-9]{10}\b")


@pytest.mark.parametrize("purpose", QUALIFICATION_PURPOSES)
def test_t5_1_qualification_plans_carry_no_identifier(
    cfg: PolicyConfig, purpose: CallPurpose
) -> None:
    plan = plan_for(purpose, cfg.call, fields=(STOCK, ZIP_FIELD))
    serialized = plan.model_dump_json()
    assert [text for text in IDENTIFIERS if text in serialized] == []
    assert plan.facts == {
        "equipment": "standard manual wheelchair (HCPCS K0001)",
        "coverage": "Medicare Part B",
        "delivery_zip": "60625",
    }
    assert plan.case_ref is None


def test_qualify_asks_every_field_and_clarify_asks_only_the_subset(cfg: PolicyConfig) -> None:
    assert plan_for(CallPurpose.QUALIFY, cfg.call).required_fields == tuple(SupplierField)
    clarify = plan_for(CallPurpose.CLARIFY, cfg.call, fields=(STOCK,))
    assert clarify.required_fields == (STOCK,)


def test_disclosure_is_the_config_text_with_the_org_named(cfg: PolicyConfig) -> None:
    plan = plan_for(CallPurpose.QUALIFY, cfg.call)
    assert plan.disclosure == (
        "Hi, this is an automated assistant calling on behalf of Mira Care Team (demo). "
        "This call may be recorded."
    )


def test_t5_10_voicemail_script_has_only_org_case_ref_and_contact_number(
    cfg: PolicyConfig,
) -> None:
    script = voicemail_script(CASE_REF, cfg.call)
    assert script == (
        "This is an automated assistant from Mira Care Team (demo) calling about a referral, "
        f"reference {CASE_REF}. Our number is +1-555-0100."
    )
    assert [text for text in IDENTIFIERS if text in script] == []
    for purpose in (*QUALIFICATION_PURPOSES, CallPurpose.COMMIT):
        assert plan_for(purpose, cfg.call).voicemail_script == script


def test_commit_plan_carries_patient_facts_and_the_case_ref(cfg: PolicyConfig) -> None:
    plan = plan_for(CallPurpose.COMMIT, cfg.call)
    assert plan.case_ref == CASE_REF
    assert plan.facts["patient_name"] == "Eleanor Martinez"
    assert plan.facts["date_of_birth"] == "03/17/1954"
    assert plan.facts["medicare_id"] == "7RX2DM4PK58"
    assert plan.goal.startswith("Place the referral")
    assert plan.required_fields == (STOCK,)


def test_commit_plan_after_a_possibly_placed_referral_opens_with_the_existing_referral_question(
    cfg: PolicyConfig,
) -> None:
    plan = plan_for(CallPurpose.COMMIT, cfg.call, referral_possibly_placed=True)
    assert plan.goal.startswith(
        f"First ask whether the supplier already holds referral {CASE_REF} for Eleanor Martinez."
    )
    assert "Place the referral" in plan.goal


def test_purposes_without_a_supplier_plan_are_rejected(cfg: PolicyConfig) -> None:
    with pytest.raises(UnsupportedPurpose):
        plan_for(CallPurpose.PATIENT_UPDATE, cfg.call)


def test_delivery_zip_is_read_from_the_end_of_the_address_or_fails_fast() -> None:
    assert delivery_zip(INTAKE_MODEL) == "60625"
    patient = INTAKE_MODEL.patient.model_copy(update={"address": "4821 N Damen Ave, Chicago"})
    without_zip: Intake = INTAKE_MODEL.model_copy(update={"patient": patient})
    with pytest.raises(MissingDeliveryZip):
        delivery_zip(without_zip)


@pytest.mark.parametrize("role", [LlmRole.CALLER, LlmRole.SIM_COUNTERPARTY])
def test_prompt_templates_load_and_hold_no_dob_or_mbi_shaped_text(
    repo_root: Path, role: LlmRole
) -> None:
    template = PromptRegistry(repo_root / PROMPTS_DIR).template(role)
    assert len(template.version) == 12
    assert DATE_SHAPE.findall(template.text) == []
    assert MBI_SHAPE.findall(template.text) == []
    assert [text for text in IDENTIFIERS if text in template.text] == []
