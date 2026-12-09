from datetime import timedelta

import pytest

from dme.config import PolicyConfig
from dme.domain import events as ev
from dme.domain.models import (
    CallOutcome,
    CallPurpose,
    EscalationReason,
    Speaker,
    SupplierContactStatus,
    Turn,
)
from dme.domain.state import commit_call_may_have_connected
from dme.policy.sourcing import call_id_for
from tests.unit.policy.sourcing_support import EARLIER, S1, S2, Floor, reconcile
from tests.unit.policy.test_sourcing_flow import _all_dead_but, _selected

UNCONFIRMED = "acceptance never verified within the commit attempts allowed"
STOCK_DENIED = "stock denied while a referral may exist: We are out of stock"
SPOKEN = (
    Turn(index=0, speaker=Speaker.AGENT, text="Hi, this is an automated assistant."),
    Turn(index=1, speaker=Speaker.COUNTERPARTY, text="Wrong line for referrals."),
)


def _commit_dialled(floor: Floor):
    return floor.dial(S1, EARLIER + timedelta(hours=1), CallPurpose.COMMIT)


def _after(minutes: int):
    return EARLIER + timedelta(hours=1, minutes=minutes)


def _selected_floor() -> Floor:
    floor = Floor()
    _selected(floor, (S1, 2), (S2, 3))
    _all_dead_but(floor, S2)
    return floor


def test_a_commit_call_that_failed_mid_call_may_have_placed_the_referral() -> None:
    floor = _selected_floor()
    floor.fail(_commit_dialled(floor), _after(5))

    contact = floor.state().suppliers[S1]

    assert (contact.status, contact.referral_possibly_placed) == (
        SupplierContactStatus.COMMIT_RETRY,
        True,
    )


def test_a_commit_call_abandoned_by_a_restart_may_have_placed_the_referral() -> None:
    floor = _selected_floor()
    floor.abandon(_commit_dialled(floor), _after(5))

    assert floor.state().suppliers[S1].referral_possibly_placed is True


def test_a_failed_qualification_call_places_no_referral() -> None:
    floor = Floor()
    floor.fail(floor.dial(S1, EARLIER), EARLIER + timedelta(minutes=5))

    assert floor.state().suppliers[S1].referral_possibly_placed is False


@pytest.mark.parametrize(
    ("outcome", "transcript", "reached"),
    [
        (CallOutcome.NO_ANSWER, (), False),
        (CallOutcome.BUSY, (), False),
        (CallOutcome.VOICEMAIL, SPOKEN[:1], False),
        (CallOutcome.IVR_DEAD_END, (), False),
        (CallOutcome.DISCONNECTED, (), False),
        (CallOutcome.DISCONNECTED, SPOKEN, True),
        (CallOutcome.CONNECTED_COMPLETE, SPOKEN, True),
        (CallOutcome.CONNECTED_PARTIAL, SPOKEN, True),
        (CallOutcome.CAP_REACHED, SPOKEN[:1], True),
        (CallOutcome.COUNTERPARTY_REQUESTED_HUMAN, SPOKEN, True),
    ],
)
def test_only_outcomes_proven_never_connected_leave_the_referral_flag_alone(
    outcome: CallOutcome, transcript: tuple[Turn, ...], reached: bool
) -> None:
    assert commit_call_may_have_connected(outcome, transcript) is reached


def _wrong_number_commit(floor: Floor) -> None:
    key = _commit_dialled(floor)
    completed = ev.CallCompleted(
        call_id=call_id_for(key),
        purpose=CallPurpose.COMMIT,
        counterparty_id=S1,
        attempt_no=1,
        outcome=CallOutcome.DISCONNECTED,
        transcript=SPOKEN,
        retry_not_before=None,
    )
    floor.add(completed, _after(5))
    floor.complete(key, _after(5))


def test_a_wrong_number_after_speech_is_extracted_not_failed_over(cfg: PolicyConfig) -> None:
    floor = _selected_floor()
    _wrong_number_commit(floor)

    commands = reconcile(floor.state(), cfg, _after(10))

    kinds = [(c.kind.value, c.target_id) for c in commands if isinstance(c, ev.StartActivity)]
    assert kinds == [("extract_call", S1)]
    assert not [c for c in commands if isinstance(c, ev.RecordDecision)]


@pytest.mark.parametrize("reason", [UNCONFIRMED, STOCK_DENIED])
def test_an_unverified_failed_commit_keeps_the_flag_and_escalates_instead_of_a_standby(
    cfg: PolicyConfig, reason: str
) -> None:
    floor = _selected_floor()
    _wrong_number_commit(floor)
    floor.extract(S1, _after(8), ev.SupplierCommitFailed(supplier_id=S1, reason=reason))

    state = floor.state()
    (decision,) = [c for c in reconcile(state, cfg, _after(10)) if isinstance(c, ev.RecordDecision)]

    assert state.suppliers[S1].referral_possibly_placed is True
    (raised,) = decision.payloads
    assert isinstance(raised, ev.EscalationRaised)
    assert raised.reason is EscalationReason.SUPPLIER_DEFAULTED_REPEATEDLY


def test_a_verified_stock_denial_without_a_possible_referral_still_fails_over(
    cfg: PolicyConfig,
) -> None:
    floor = _selected_floor()
    _wrong_number_commit(floor)
    reason = "stock not available at commit: We are out of stock"
    floor.extract(S1, _after(8), ev.SupplierCommitFailed(supplier_id=S1, reason=reason))

    (decision,) = [
        c for c in reconcile(floor.state(), cfg, _after(10)) if isinstance(c, ev.RecordDecision)
    ]

    (selected,) = decision.payloads
    assert isinstance(selected, ev.SupplierSelected)
    assert selected.supplier_id == S2
