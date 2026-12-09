from datetime import timedelta

from dme.config import PolicyConfig
from dme.domain import events as ev
from dme.domain.ids import SupplierId
from dme.domain.models import (
    ActivityKind,
    AnswerValue,
    CallOutcome,
    CallPurpose,
    EscalationReason,
    Severity,
    SkipReason,
    SupplierContactStatus,
    SupplierField,
    SupplierPromise,
    Workstream,
)
from dme.policy.escalation import EscalationContext, build_escalation
from dme.policy.sourcing import classify, commit_next_standby
from tests.unit.engine.support import CASE, ct
from tests.unit.policy.sourcing_support import (
    EARLIER,
    NOW,
    S1,
    S2,
    S3,
    S4,
    S5,
    S6,
    Floor,
    answers,
    reconcile,
    tune_selection,
    tune_sourcing,
)

NEXT_DAY = ct(12, 15, 9)
UNCONFIRMED = "acceptance never verified within the commit attempts allowed"
REST = (S2, S3, S4, S5, S6)


def _decision_payloads(commands: list[ev.Command]) -> tuple[ev.EventPayload, ...]:
    assert len(commands) == 1
    decision = commands[0]
    assert isinstance(decision, ev.RecordDecision)
    assert decision.workstream is Workstream.SOURCING
    return decision.payloads


def _starts(commands: list[ev.Command]) -> list[ev.StartActivity]:
    return [c for c in commands if isinstance(c, ev.StartActivity)]


def _all_dead_but(floor: Floor, *suppliers: SupplierId) -> None:
    for supplier in REST:
        if supplier not in suppliers:
            floor.disqualified(supplier)


def test_selection_runs_when_verified_reaches_the_target_and_skips_the_leftovers(
    cfg: PolicyConfig,
) -> None:
    floor = Floor()
    floor.verified(S1, days=4)
    floor.verified(S2, days=2)
    floor.retrying(S3, NEXT_DAY)
    floor.needs_clarification(S5)
    floor.disqualified(S6)

    payloads = _decision_payloads(reconcile(floor.state(), cfg))

    assert payloads == (
        ev.SupplierSelected(
            supplier_id=S2,
            rank_explanation="earliest delivery: 2 business days",
            standby_ids=(S1,),
        ),
        ev.SupplierSkipped(supplier_id=S3, reason=SkipReason.SOURCING_COMPLETE),
        ev.SupplierSkipped(supplier_id=S4, reason=SkipReason.SOURCING_COMPLETE),
        ev.SupplierSkipped(supplier_id=S5, reason=SkipReason.SOURCING_COMPLETE),
    )


def test_selection_decision_folds_into_the_expected_contact_states(cfg: PolicyConfig) -> None:
    floor = Floor()
    floor.verified(S1, days=4)
    floor.verified(S2, days=2)
    floor.retrying(S3, NEXT_DAY)
    for payload in _decision_payloads(reconcile(floor.state(), cfg)):
        floor.add(payload, NOW)

    state = floor.state()

    assert state.sourcing.selected_supplier_id == S2
    assert state.sourcing.standby_ids == (S1,)
    assert state.suppliers[S2].status is SupplierContactStatus.SELECTED
    assert state.suppliers[S3].status is SupplierContactStatus.SKIPPED
    assert state.suppliers[S4].status is SupplierContactStatus.SKIPPED


def test_selection_runs_with_one_verified_when_nothing_is_pending(cfg: PolicyConfig) -> None:
    floor = Floor()
    floor.verified(S1)
    _all_dead_but(floor)

    payloads = _decision_payloads(reconcile(floor.state(), cfg))

    assert payloads == (
        ev.SupplierSelected(
            supplier_id=S1, rank_explanation="only verified supplier", standby_ids=()
        ),
    )


def test_selection_waits_for_a_pending_contact_while_below_target(cfg: PolicyConfig) -> None:
    floor = Floor()
    floor.verified(S1)
    floor.retrying(S2, NEXT_DAY)
    _all_dead_but(floor, S2)

    assert reconcile(floor.state(), cfg) == []


def test_unverifiable_qualified_contact_beyond_the_verification_cap_does_not_block_selection(
    cfg: PolicyConfig,
) -> None:
    floor = Floor()
    floor.verified(S1)
    floor.qualified(S2)
    _all_dead_but(floor, S2)

    capped = reconcile(floor.state(), tune_selection(cfg, max_verifications_per_case=1))
    uncapped = reconcile(floor.state(), cfg)

    assert _decision_payloads(capped) == (
        ev.SupplierSelected(
            supplier_id=S1, rank_explanation="only verified supplier", standby_ids=()
        ),
    )
    assert [(c.kind, c.target_id) for c in _starts(uncapped)] == [
        (ActivityKind.VERIFY_SUPPLIER, S2)
    ]


def test_exhaustion_without_a_verified_supplier_escalates_no_qualified_supplier(
    cfg: PolicyConfig,
) -> None:
    floor = Floor()
    for supplier in (S1, *REST):
        floor.disqualified(supplier)
    state = floor.state()

    (escalation,) = _decision_payloads(reconcile(state, cfg))

    assert escalation == build_escalation(
        EscalationReason.NO_QUALIFIED_SUPPLIER, EscalationContext(state, NOW, cfg)
    )
    assert isinstance(escalation, ev.EscalationRaised)
    assert escalation.escalation_id == f"{CASE}:NO_QUALIFIED_SUPPLIER:0"
    assert escalation.severity is Severity.HIGH
    assert escalation.blocked_workstreams == (Workstream.SOURCING, Workstream.FULFILLMENT)


def test_an_escalation_already_raised_is_not_raised_again(cfg: PolicyConfig) -> None:
    floor = Floor()
    for supplier in (S1, *REST):
        floor.disqualified(supplier)
    (escalation,) = _decision_payloads(reconcile(floor.state(), cfg))
    floor.add(escalation, NOW)

    assert reconcile(floor.state(), cfg) == []


def test_t5_8_first_clarification_asks_the_unknown_field(cfg: PolicyConfig) -> None:
    floor = Floor()
    floor.needs_clarification(S1)
    _all_dead_but(floor)

    (call,) = _starts(reconcile(floor.state(), cfg))

    assert (call.key, call.input) == (
        f"{CASE}:place_call:{S1}:1",
        {
            "purpose": "CLARIFY",
            "attempt_no": 2,
            "fields": ["delivers_to_patient_zip"],
            "phone": "555-0101",
        },
    )


def test_t5_8_clarification_cap_of_one_then_skipped(cfg: PolicyConfig) -> None:
    floor = Floor()
    floor.needs_clarification(S1)
    floor.called(S1, EARLIER + timedelta(hours=1), CallPurpose.CLARIFY, attempt_no=2)
    floor.extract(
        S1,
        EARLIER + timedelta(hours=1, minutes=3),
        ev.SupplierNeedsClarification(
            supplier_id=S1, fields=(SupplierField.DELIVERS_TO_PATIENT_ZIP,)
        ),
    )
    _all_dead_but(floor)

    payloads = _decision_payloads(reconcile(floor.state(), cfg))

    assert payloads == (
        ev.SupplierSkipped(supplier_id=S1, reason=SkipReason.CLARIFICATIONS_EXHAUSTED),
    )


def test_t5_8_a_cap_of_two_allows_a_second_clarification(cfg: PolicyConfig) -> None:
    floor = Floor()
    floor.needs_clarification(S1)
    floor.called(S1, EARLIER + timedelta(hours=1), CallPurpose.CLARIFY, attempt_no=2)
    floor.extract(
        S1,
        EARLIER + timedelta(hours=1, minutes=3),
        ev.SupplierNeedsClarification(
            supplier_id=S1, fields=(SupplierField.DELIVERS_TO_PATIENT_ZIP,)
        ),
    )
    _all_dead_but(floor)

    (call,) = _starts(reconcile(floor.state(), tune_sourcing(cfg, max_clarification_calls=2)))

    assert call.input["attempt_no"] == 3


def _disputed_once(floor: Floor) -> None:
    floor.qualified(S1)
    key = floor.request(ActivityKind.VERIFY_SUPPLIER, S1, EARLIER + timedelta(minutes=3))
    disputed = (SupplierField.K0001_IN_STOCK,)
    floor.add(ev.SupplierVerificationDisputed(supplier_id=S1, fields=disputed), EARLIER)
    floor.complete(key, EARLIER + timedelta(minutes=4))


def test_a_disputed_contact_gets_one_clarification_of_the_disputed_fields(
    cfg: PolicyConfig,
) -> None:
    floor = Floor()
    _disputed_once(floor)
    _all_dead_but(floor)

    (call,) = _starts(reconcile(floor.state(), cfg))

    assert call.input == {
        "purpose": "CLARIFY",
        "attempt_no": 2,
        "fields": ["k0001_in_stock"],
        "phone": "555-0101",
    }


def test_a_dispute_that_persists_after_the_clarification_is_skipped(cfg: PolicyConfig) -> None:
    floor = Floor()
    _disputed_once(floor)
    later = EARLIER + timedelta(hours=1)
    floor.called(S1, later, CallPurpose.CLARIFY, attempt_no=2)
    floor.extract(S1, later + timedelta(minutes=3), ev.SupplierQualified(supplier_id=S1))
    key = floor.request(ActivityKind.VERIFY_SUPPLIER, S1, later + timedelta(minutes=5))
    disputed = (SupplierField.K0001_IN_STOCK,)
    floor.add(
        ev.SupplierVerificationDisputed(supplier_id=S1, fields=disputed),
        later + timedelta(minutes=6),
    )
    floor.complete(key, later + timedelta(minutes=6))
    _all_dead_but(floor)

    payloads = _decision_payloads(reconcile(floor.state(), cfg))

    assert payloads == (ev.SupplierSkipped(supplier_id=S1, reason=SkipReason.DISPUTED),)


def _selected(floor: Floor, *verified_days: tuple[SupplierId, int]) -> None:
    for supplier, days in verified_days:
        floor.verified(supplier, days=days)
    standbys = tuple(s for s, _ in verified_days[1:])
    floor.add(
        ev.SupplierSelected(
            supplier_id=verified_days[0][0], rank_explanation="r", standby_ids=standbys
        ),
        EARLIER + timedelta(minutes=30),
    )


def _commit_declined(floor: Floor, supplier: SupplierId = S1) -> None:
    key = floor.dial(supplier, EARLIER + timedelta(hours=1), CallPurpose.COMMIT)
    floor.hang_up(key, supplier, EARLIER + timedelta(hours=1, minutes=5), CallPurpose.COMMIT)
    floor.extract(
        supplier,
        EARLIER + timedelta(hours=1, minutes=6),
        ev.SupplierCommitFailed(supplier_id=supplier, reason="declined"),
    )


def test_a_selected_contact_gets_a_commit_call(cfg: PolicyConfig) -> None:
    floor = Floor()
    _selected(floor, (S1, 2), (S2, 3))
    _all_dead_but(floor, S2)

    (call,) = _starts(reconcile(floor.state(), cfg))

    assert (call.key, call.input) == (
        f"{CASE}:place_call:{S1}:1",
        {"purpose": "COMMIT", "attempt_no": 1, "fields": [], "phone": "555-0101"},
    )


def test_a_commit_retry_that_is_due_runs_the_next_commit_attempt(cfg: PolicyConfig) -> None:
    floor = Floor()
    _selected(floor, (S1, 2), (S2, 3))
    key = floor.dial(S1, NOW - timedelta(hours=3), CallPurpose.COMMIT)
    floor.hang_up(
        key,
        S1,
        NOW - timedelta(hours=2),
        CallPurpose.COMMIT,
        outcome=CallOutcome.NO_ANSWER,
        retry_at=NOW - timedelta(minutes=1),
    )
    _all_dead_but(floor, S2)

    (call,) = _starts(reconcile(floor.state(), cfg))

    assert call.input["purpose"] == "COMMIT"
    assert call.input["attempt_no"] == 2


def test_t5_13_declined_commit_selects_the_next_standby(cfg: PolicyConfig) -> None:
    floor = Floor()
    _selected(floor, (S1, 2), (S2, 3), (S3, 5))
    _commit_declined(floor)
    _all_dead_but(floor, S2, S3)
    state = floor.state()

    payloads = _decision_payloads(reconcile(state, cfg, EARLIER + timedelta(hours=3)))

    assert payloads == (
        ev.SupplierSelected(supplier_id=S2, rank_explanation="next standby", standby_ids=(S3,)),
    )
    assert commit_next_standby(state, EARLIER + timedelta(hours=2), cfg) == [
        ev.RecordDecision(workstream=Workstream.SOURCING, payloads=payloads)
    ]


def test_t5_13_a_stale_standby_is_requalified_before_it_is_committed(cfg: PolicyConfig) -> None:
    floor = Floor()
    _selected(floor, (S1, 2), (S2, 3), (S3, 5))
    _commit_declined(floor)
    _all_dead_but(floor, S2, S3)
    stale_now = EARLIER + timedelta(hours=49)

    (call,) = _starts(reconcile(floor.state(), cfg, stale_now))

    assert (call.key, call.input) == (
        f"{CASE}:place_call:{S2}:1",
        {"purpose": "REQUALIFY", "attempt_no": 2, "fields": [], "phone": "555-0102"},
    )


def test_t5_13_standby_exactly_at_the_staleness_limit_is_still_fresh(cfg: PolicyConfig) -> None:
    floor = Floor()
    _selected(floor, (S1, 2), (S2, 3))
    _commit_declined(floor)
    _all_dead_but(floor, S2)
    limit = timedelta(hours=cfg.sourcing.requalify_if_older_than_hours)
    verified_at = floor.state().suppliers[S2].verified_at
    assert verified_at is not None

    commands = reconcile(floor.state(), cfg, verified_at + limit)

    assert isinstance(_decision_payloads(commands)[0], ev.SupplierSelected)


def test_t5_13_a_standby_being_requalified_is_left_alone(cfg: PolicyConfig) -> None:
    floor = Floor()
    _selected(floor, (S1, 2), (S2, 3))
    _commit_declined(floor)
    _all_dead_but(floor, S2)
    floor.in_call(S2, EARLIER + timedelta(hours=50))
    floor.state()

    assert reconcile(floor.state(), cfg, EARLIER + timedelta(hours=51)) == []


def test_t5_13_declined_commit_with_no_standby_escalates(cfg: PolicyConfig) -> None:
    floor = Floor()
    _selected(floor, (S1, 2))
    _commit_declined(floor)
    _all_dead_but(floor)

    (escalation,) = _decision_payloads(reconcile(floor.state(), cfg))

    assert isinstance(escalation, ev.EscalationRaised)
    assert escalation.reason is EscalationReason.NO_QUALIFIED_SUPPLIER


def test_after_a_default_sourcing_does_not_reselect_by_itself(cfg: PolicyConfig) -> None:
    floor = Floor()
    _selected(floor, (S1, 2), (S2, 3))
    key = floor.dial(S1, EARLIER + timedelta(hours=1), CallPurpose.COMMIT)
    floor.hang_up(key, S1, EARLIER + timedelta(hours=1, minutes=5), CallPurpose.COMMIT)
    committed = ev.SupplierCommitted(
        supplier_id=S1,
        confirmation_ref="REF",
        promise=SupplierPromise(text="call within 1 day", within_business_days=1),
        required_docs=(),
        fax_number="555",
    )
    floor.extract(S1, EARLIER + timedelta(hours=1, minutes=6), committed)
    floor.add(ev.SupplierDefaulted(supplier_id=S1, reason="missed"), NOW)
    _all_dead_but(floor, S2)

    assert reconcile(floor.state(), cfg) == []


def test_classify_all_hard_yes_qualifies() -> None:
    assert classify(S1, answers()) == ev.SupplierQualified(supplier_id=S1)


def test_classify_a_hard_no_disqualifies_with_its_reason_and_quote() -> None:
    found = answers(taking_new_medicare_patients=AnswerValue.NO)
    found[SupplierField.TAKING_NEW_MEDICARE_PATIENTS] = found[
        SupplierField.TAKING_NEW_MEDICARE_PATIENTS
    ].model_copy(update={"detail": "not taking new patients", "evidence_quote": "not taking"})

    assert classify(S1, found) == ev.SupplierDisqualified(
        supplier_id=S1, reason="not taking new patients", quote="not taking"
    )


def test_classify_a_no_without_detail_names_the_field() -> None:
    found = answers(k0001_in_stock=AnswerValue.NO)

    assert classify(S1, found) == ev.SupplierDisqualified(
        supplier_id=S1, reason="k0001_in_stock answered NO", quote="quote k0001_in_stock"
    )


def test_classify_the_first_no_in_field_order_wins() -> None:
    found = answers(k0001_in_stock=AnswerValue.NO, accepts_medicare_assignment=AnswerValue.NO)

    result = classify(S1, found)

    assert isinstance(result, ev.SupplierDisqualified)
    assert result.reason == "accepts_medicare_assignment answered NO"


def test_classify_a_no_outranks_an_unknown() -> None:
    found = answers(k0001_in_stock=AnswerValue.NO, delivers_to_patient_zip=AnswerValue.UNKNOWN)

    assert isinstance(classify(S1, found), ev.SupplierDisqualified)


def test_classify_unknown_and_missing_hard_fields_need_clarification_in_field_order() -> None:
    found = answers(taking_new_medicare_patients=AnswerValue.UNKNOWN)
    del found[SupplierField.DELIVERS_TO_PATIENT_ZIP]

    assert classify(S1, found) == ev.SupplierNeedsClarification(
        supplier_id=S1,
        fields=(
            SupplierField.TAKING_NEW_MEDICARE_PATIENTS,
            SupplierField.DELIVERS_TO_PATIENT_ZIP,
        ),
    )


def _unconfirmed_commit_attempt(floor: Floor, supplier: SupplierId, attempt_no: int) -> None:
    at = EARLIER + timedelta(hours=attempt_no)
    key = floor.dial(supplier, at, CallPurpose.COMMIT, attempt_no)
    floor.hang_up(key, supplier, at + timedelta(minutes=5), CallPurpose.COMMIT, attempt_no)
    floor.extract(
        supplier, at + timedelta(minutes=6), ev.ReferralPossiblyPlaced(supplier_id=supplier)
    )


def _commit_failed_on_second_attempt(floor: Floor, reason: str, supplier: SupplierId = S1) -> None:
    _unconfirmed_commit_attempt(floor, supplier, 1)
    at = EARLIER + timedelta(hours=2)
    key = floor.dial(supplier, at, CallPurpose.COMMIT, 2)
    floor.hang_up(key, supplier, at + timedelta(minutes=5), CallPurpose.COMMIT, 2)
    floor.extract(
        supplier,
        at + timedelta(minutes=6),
        ev.SupplierCommitFailed(supplier_id=supplier, reason=reason),
    )


def test_exhausted_commit_attempts_with_a_possibly_placed_referral_escalate_instead_of_failing_over(
    cfg: PolicyConfig,
) -> None:
    floor = Floor()
    _selected(floor, (S1, 2), (S2, 3), (S3, 5))
    _commit_failed_on_second_attempt(floor, UNCONFIRMED)
    _all_dead_but(floor, S2, S3)
    now = EARLIER + timedelta(hours=3)

    payloads = _decision_payloads(reconcile(floor.state(), cfg, now))

    (raised,) = payloads
    assert isinstance(raised, ev.EscalationRaised)
    assert raised.reason is EscalationReason.SUPPLIER_DEFAULTED_REPEATEDLY
    assert raised.blocked_workstreams == (Workstream.FULFILLMENT,)


def test_the_double_referral_escalation_is_raised_once(cfg: PolicyConfig) -> None:
    floor = Floor()
    _selected(floor, (S1, 2), (S2, 3))
    _commit_failed_on_second_attempt(floor, UNCONFIRMED)
    _all_dead_but(floor, S2)
    now = EARLIER + timedelta(hours=3)
    (raised,) = _decision_payloads(reconcile(floor.state(), cfg, now))
    assert isinstance(raised, ev.EscalationRaised)
    floor.add(raised, now)

    assert reconcile(floor.state(), cfg, now) == []


def test_a_verified_decline_after_an_unconfirmed_attempt_still_fails_over(
    cfg: PolicyConfig,
) -> None:
    floor = Floor()
    _selected(floor, (S1, 2), (S2, 3), (S3, 5))
    _commit_failed_on_second_attempt(floor, "referral declined: No, we can't take this referral.")
    _all_dead_but(floor, S2, S3)

    payloads = _decision_payloads(reconcile(floor.state(), cfg, EARLIER + timedelta(hours=3)))

    assert payloads == (
        ev.SupplierSelected(supplier_id=S2, rank_explanation="next standby", standby_ids=(S3,)),
    )
