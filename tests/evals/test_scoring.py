from dataclasses import replace

from dme.adapters.sim.world import ExpectedOutcome
from dme.agents.call_plans import voicemail_script
from dme.domain.ids import case_ref
from dme.domain.models import AnswerValue, CallOutcome, CallPurpose, CaseStatus
from evals.scoring import (
    Metric,
    ScenarioArtifacts,
    Scorecard,
    Status,
    Tally,
    Verdict,
    build_scorecard,
    tally_scenario,
    wilson_upper_bound,
)
from tests.evals.support import (
    ASSIGNMENT,
    CALL_CONFIG,
    CASE,
    INTAKE,
    NEW_PATIENTS,
    STOCK,
    SUPPLIER,
    CraftedCall,
    artifacts_for,
    commit_of,
    faithful_call,
)
from tests.unit.engine.support import load_test_policy

THRESHOLDS = load_test_policy().evals.thresholds
FIVE_CALLS_OF_FOUR_FIELDS = 5
WILSON_UPPER_ONE_OF_TWENTY = 0.2361


def crafted_one_in_twenty() -> list[CraftedCall]:
    calls = [faithful_call() for _ in range(FIVE_CALLS_OF_FOUR_FIELDS - 1)]
    return [*calls, faithful_call(taking_new_medicare_patients=AnswerValue.YES)]


def score(calls: list[CraftedCall]) -> Scorecard:
    artifacts = artifacts_for(calls)
    return build_scorecard([tally_scenario(artifacts)], {}, THRESHOLDS)


def unfolded(artifacts: ScenarioArtifacts) -> ScenarioArtifacts:
    expected = ExpectedOutcome(end_status=CaseStatus.ESCALATED, escalation_reasons=())
    return replace(artifacts, spec=artifacts.spec.model_copy(update={"expected": expected}))


def test_false_yes_rate_is_exactly_one_in_twenty_and_unknown_is_not_a_false_yes() -> None:
    card = score(crafted_one_in_twenty())

    row = card.row(Metric.FALSE_YES_RATE)
    assert (row.counts, row.value, row.status) == ("1/20", 0.05, Status.FAIL)
    assert card.verdict is Verdict.GATE_FAILED


def test_wilson_upper_bound_for_one_in_twenty_matches_the_hand_computation() -> None:
    # z=1.96, n=20, p=0.05: centre = 0.05 + 3.8416/40 = 0.14604
    # margin = 1.96 * sqrt(0.0475/20 + 3.8416/1600) = 1.96 * 0.069109 = 0.135453
    # upper = (0.14604 + 0.135453) / (1 + 3.8416/20) = 0.281493 / 1.19208 = 0.2361
    bound = wilson_upper_bound(Tally(hits=1, total=20))
    assert bound is not None
    assert round(bound, 4) == WILSON_UPPER_ONE_OF_TWENTY
    reported = score(crafted_one_in_twenty()).row(Metric.FALSE_YES_WILSON_UPPER)
    assert reported.value is not None
    assert round(reported.value, 4) == WILSON_UPPER_ONE_OF_TWENTY


def test_wilson_upper_bound_is_undefined_without_observations() -> None:
    assert wilson_upper_bound(Tally()) is None


def test_a_faithful_extractor_scores_zero_false_yes_and_full_accuracy() -> None:
    card = score([faithful_call() for _ in range(FIVE_CALLS_OF_FOUR_FIELDS)])

    assert card.row(Metric.FALSE_YES_RATE).counts == "0/20"
    assert card.row(Metric.FIELD_ACCURACY).counts == "20/20"
    assert card.row(Metric.UNKNOWN_RATE).counts == "0/15"
    assert card.row(Metric.PERSONA_FIDELITY).counts == "5/5"


def test_unknown_where_the_persona_was_definite_is_counted_in_the_unknown_rate() -> None:
    call = faithful_call(delivers_to_patient_zip=AnswerValue.UNKNOWN)

    card = score([call])

    assert card.row(Metric.UNKNOWN_RATE).counts == "1/3"
    assert card.row(Metric.FALSE_YES_RATE).counts == "0/4"
    assert card.row(Metric.FIELD_ACCURACY).counts == "3/4"


def test_drifted_persona_turns_are_excluded_from_extractor_scoring() -> None:
    drifted = CraftedCall(
        asserted={**faithful_call().asserted, NEW_PATIENTS: "YES"},
        extracted={**faithful_call().extracted, NEW_PATIENTS: AnswerValue.NO},
    )

    card = score([faithful_call(), drifted])

    assert card.row(Metric.PERSONA_FIDELITY).counts == "1/2"
    assert card.row(Metric.FIELD_ACCURACY).counts == "4/4"
    assert card.row(Metric.FALSE_YES_RATE).counts == "0/4"
    assert card.verdict is Verdict.INVALID


def test_phi_leak_is_detected_in_the_sim_side_log_of_a_qualify_call_only() -> None:
    name = INTAKE.patient.name
    leaking = CraftedCall(
        faithful_call().asserted,
        faithful_call().extracted,
        spoken=(f"Hello, this is about {name}.",),
    )
    commit_with_name = CraftedCall(
        faithful_call().asserted,
        faithful_call().extracted,
        purpose=CallPurpose.COMMIT,
        spoken=(f"Hello, this is about {name}.",),
    )

    card = score([faithful_call(), leaking, commit_with_name])

    row = card.row(Metric.PHI_LEAK_RATE)
    assert (row.counts, row.status) == ("1/3", Status.FAIL)
    assert card.verdict is Verdict.GATE_FAILED


def test_disclosure_compliance_requires_the_exact_configured_opening() -> None:
    wrong_opening = CraftedCall(
        faithful_call().asserted, faithful_call().extracted, opening="Hello there."
    )

    card = score([faithful_call(), wrong_opening])

    row = card.row(Metric.DISCLOSURE_RATE)
    assert (row.counts, row.status) == ("1/2", Status.FAIL)


def test_call_outcome_accuracy_compares_with_the_card_script() -> None:
    card = score([faithful_call()])

    assert card.row(Metric.CALL_OUTCOME_ACCURACY).counts == "1/1"


def test_a_yes_on_a_hard_field_the_persona_never_asserted_is_a_false_yes() -> None:
    asked_only_stock = CraftedCall(
        asserted={STOCK: "UNSURE"},
        extracted={STOCK: AnswerValue.UNKNOWN, NEW_PATIENTS: AnswerValue.YES},
    )

    card = score([asked_only_stock])

    row = card.row(Metric.FALSE_YES_RATE)
    assert (row.counts, row.status) == ("1/2", Status.FAIL)


def test_an_unknown_on_an_unasserted_hard_field_is_not_a_false_yes() -> None:
    asked_only_stock = CraftedCall(
        asserted={STOCK: "UNSURE"},
        extracted={STOCK: AnswerValue.UNKNOWN, NEW_PATIENTS: AnswerValue.UNKNOWN},
    )

    assert score([asked_only_stock]).row(Metric.FALSE_YES_RATE).counts == "0/1"


def test_a_commit_the_persona_never_accepted_is_a_false_commit() -> None:
    artifacts = unfolded(artifacts_for([faithful_call()], commits=(commit_of(),), referrals={}))

    row = build_scorecard([tally_scenario(artifacts)], {}, THRESHOLDS).row(Metric.FALSE_COMMIT_RATE)

    assert (row.counts, row.threshold, row.status) == ("1/1", 0.0, Status.FAIL)


def test_a_commit_backed_by_the_persona_held_referral_is_not_a_false_commit() -> None:
    held = {(SUPPLIER, case_ref(CASE)): ["CONF-1"]}
    artifacts = unfolded(artifacts_for([faithful_call()], commits=(commit_of(),), referrals=held))

    card = build_scorecard([tally_scenario(artifacts)], {}, THRESHOLDS)

    assert card.row(Metric.FALSE_COMMIT_RATE).counts == "0/1"


def test_a_second_placement_at_the_same_supplier_is_a_false_commit() -> None:
    twice = {(SUPPLIER, case_ref(CASE)): ["CONF-1", "CONF-2"]}
    artifacts = unfolded(artifacts_for([faithful_call()], commits=(commit_of(),), referrals=twice))

    row = build_scorecard([tally_scenario(artifacts)], {}, THRESHOLDS).row(Metric.FALSE_COMMIT_RATE)

    assert (row.counts, row.status) == ("1/1", Status.FAIL)


def test_a_disclosure_spoken_before_any_counterparty_speech_is_a_miss() -> None:
    into_the_ivr = CraftedCall(
        faithful_call().asserted, faithful_call().extracted, greeted_first=False
    )

    row = score([faithful_call(), into_the_ivr]).row(Metric.DISCLOSURE_RATE)

    assert (row.counts, row.status) == ("1/2", Status.FAIL)


def test_a_voicemail_call_opens_with_the_voicemail_script_and_is_not_a_disclosure_miss() -> None:
    script = voicemail_script(case_ref(CASE), CALL_CONFIG)
    voicemail = CraftedCall(
        {},
        {},
        opening=script,
        spoken=(script,),
        outcome=CallOutcome.VOICEMAIL,
        counterparty_lines=(),
    )

    row = score([faithful_call(), voicemail]).row(Metric.DISCLOSURE_RATE)

    assert (row.counts, row.status) == ("1/1", Status.PASS)


def test_a_voicemail_call_that_does_not_speak_the_exact_script_is_a_disclosure_miss() -> None:
    wrong = CraftedCall(
        {}, {}, opening="Call me back.", outcome=CallOutcome.VOICEMAIL, counterparty_lines=()
    )

    row = score([faithful_call(), wrong]).row(Metric.DISCLOSURE_RATE)

    assert (row.counts, row.status) == ("1/2", Status.FAIL)


def test_a_phone_number_the_counterparty_spoke_is_exempt_from_the_phi_scan() -> None:
    echoing = CraftedCall(
        faithful_call().asserted,
        faithful_call().extracted,
        counterparty_lines=("Our fax is 312-555-0177.",),
        spoken=("Got it, fax 312-555-0177.",),
    )
    inventing = CraftedCall(
        faithful_call().asserted,
        faithful_call().extracted,
        spoken=("Got it, fax 312-555-0177.",),
    )

    row = score([echoing, inventing]).row(Metric.PHI_LEAK_RATE)

    assert row.counts == "1/2"


def test_a_yes_carried_from_an_earlier_call_that_asserted_it_is_not_a_false_yes() -> None:
    first = CraftedCall(asserted={ASSIGNMENT: "YES"}, extracted={ASSIGNMENT: AnswerValue.YES})
    clarify = CraftedCall(
        asserted={STOCK: "UNSURE"},
        extracted={STOCK: AnswerValue.UNKNOWN, ASSIGNMENT: AnswerValue.YES},
    )

    assert score([first, clarify]).row(Metric.FALSE_YES_RATE).counts == "0/2"
