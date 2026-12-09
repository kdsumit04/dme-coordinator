import json
from dataclasses import dataclass
from datetime import timedelta

from dme.adapters.sim.world import Assertion, ScenarioSpec, SupplierCard, load_scenario
from dme.cli.compose import INTAKE_PATH, POLICY_PATH, scenario_path
from dme.config import load_policy
from dme.domain import events as ev
from dme.domain.ids import CallId, CaseId, SupplierId, case_ref
from dme.domain.models import (
    Actor,
    ActorKind,
    Answer,
    AnswerValue,
    CallOutcome,
    CallPurpose,
    Intake,
    Speaker,
    SupplierField,
    SupplierPromise,
    Turn,
)
from dme.engine.clock import SimulatedClock
from dme.store.memory import InMemoryEventStore
from evals.scoring import ScenarioArtifacts, configured_disclosure

SUPPLIER = "northside-careplus-equipment"
CASE = CaseId("eval-case")
INTAKE = Intake.model_validate(json.loads(INTAKE_PATH.read_text(encoding="utf-8")))
CALL_CONFIG = load_policy(POLICY_PATH).call
DISCLOSURE = configured_disclosure(CALL_CONFIG)
ASSIGNMENT = SupplierField.ACCEPTS_MEDICARE_ASSIGNMENT
NEW_PATIENTS = SupplierField.TAKING_NEW_MEDICARE_PATIENTS
STOCK = SupplierField.K0001_IN_STOCK
DELIVERS = SupplierField.DELIVERS_TO_PATIENT_ZIP
CARD_TRUTH: dict[SupplierField, Assertion] = {
    ASSIGNMENT: "YES",
    NEW_PATIENTS: "NO",
    STOCK: "UNSURE",
    DELIVERS: "YES",
}
AS_ANSWER = {"YES": AnswerValue.YES, "NO": AnswerValue.NO, "UNSURE": AnswerValue.UNKNOWN}
ENGINE = Actor(kind=ActorKind.ENGINE)
GREETING = "Hello, front desk."


@dataclass(frozen=True)
class CraftedCall:
    asserted: dict[SupplierField, Assertion]
    extracted: dict[SupplierField, AnswerValue]
    purpose: CallPurpose = CallPurpose.QUALIFY
    opening: str = DISCLOSURE
    spoken: tuple[str, ...] = ()
    outcome: CallOutcome = CallOutcome.CONNECTED_COMPLETE
    counterparty_lines: tuple[str, ...] = ("Sure.",)
    greeted_first: bool = True


def faithful_call(**overrides: AnswerValue) -> CraftedCall:
    extracted = {f: AS_ANSWER[v] for f, v in CARD_TRUTH.items()}
    extracted.update({SupplierField(name): value for name, value in overrides.items()})
    return CraftedCall(dict(CARD_TRUTH), extracted)


def _spec_with_card_truth() -> ScenarioSpec:
    spec = load_scenario(scenario_path("happy_path"))
    card: SupplierCard = spec.suppliers[SUPPLIER].model_copy(update={"hard_fields": CARD_TRUTH})
    return spec.model_copy(update={"suppliers": {**spec.suppliers, SUPPLIER: card}})


def _call_events(number: int, crafted: CraftedCall) -> list[ev.EventPayload]:
    call_id = CallId(f"call-{number}")
    greeting = [GREETING] if crafted.greeted_first else []
    speech = [(Speaker.COUNTERPARTY, line) for line in greeting]
    speech.append((Speaker.AGENT, crafted.opening))
    speech += [(Speaker.COUNTERPARTY, line) for line in crafted.counterparty_lines]
    transcript = tuple(
        Turn(index=i, speaker=speaker, text=text) for i, (speaker, text) in enumerate(speech)
    )
    completed = ev.CallCompleted(
        call_id=call_id,
        purpose=crafted.purpose,
        counterparty_id=SUPPLIER,
        attempt_no=1,
        outcome=crafted.outcome,
        transcript=transcript,
    )
    answers = {f: Answer(value=v) for f, v in crafted.extracted.items()}
    extracted = ev.SupplierAnswersExtracted(
        supplier_id=SupplierId(SUPPLIER), call_id=call_id, answers=answers, downgrades=()
    )
    return [completed, extracted]


def artifacts_for(
    crafted: list[CraftedCall],
    commits: tuple[ev.SupplierCommitted, ...] = (),
    referrals: dict[tuple[str, str], list[str]] | None = None,
) -> ScenarioArtifacts:
    clock = SimulatedClock(load_scenario(scenario_path("happy_path")).start)
    store = InMemoryEventStore(clock)
    payloads: list[ev.EventPayload] = [ev.CaseOpened(intake=INTAKE, case_ref=case_ref(CASE))]
    for number, call in enumerate(crafted, start=1):
        payloads += _call_events(number, call)
    payloads += commits
    for payload in payloads:
        version = len(store.read(CASE))
        store.append(
            CASE, [ev.NewEvent(payload=payload, occurred_at=clock.now(), actor=ENGINE)], version
        )
        clock.advance(timedelta(seconds=1))
    asserted = {(CallId(f"call-{n}"), 0): c.asserted for n, c in enumerate(crafted, start=1)}
    spoken = {CallId(f"call-{n}"): c.spoken or (c.opening,) for n, c in enumerate(crafted, start=1)}
    return ScenarioArtifacts(
        spec=_spec_with_card_truth(),
        events=store.read(CASE),
        asserted=asserted,
        spoken=spoken,
        intake=INTAKE,
        call_config=CALL_CONFIG,
        referrals=referrals or {},
    )


def commit_of(supplier: str = SUPPLIER) -> ev.SupplierCommitted:
    return ev.SupplierCommitted(
        supplier_id=SupplierId(supplier),
        confirmation_ref="CONF-1",
        promise=SupplierPromise(text="three days", within_business_days=3),
        required_docs=(),
        fax_number="555-0100",
    )
