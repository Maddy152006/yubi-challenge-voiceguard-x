
from datetime import datetime, timezone, timedelta

from hypothesis import given, strategies as st

from src.core.schemas import (
    CallRecord,
    CallEvent,
    EventType,
    Speaker,
    AuditStatus,
)
from src.processing.audit_pipeline import AuditPipeline


pipeline = AuditPipeline()

BASE_TIME = datetime(
    2026, 12, 4, 12, 0, 0,
    tzinfo=timezone.utc,
)

TRANSACTION = {
    "amount_minor": 50000,
    "currency": "INR",
    "recipient": "account-A",
}


def make_event(
    kind,
    sequence,
    speaker=Speaker.SYSTEM,
    seconds=None,
    **kwargs,
):

    return CallEvent(
        event_id=f"event-{sequence}",
        sequence=sequence,
        timestamp=BASE_TIME + timedelta(
            seconds=(
                sequence if seconds is None
                else seconds
            )
        ),
        speaker=speaker,
        event_type=kind,
        **kwargs,
    )


def make_call(
    verified=True,
    consent=True,
    revoked=False,
    modified_amount=None,
    execution_time=None,
    duplicate=False,
    wrong_customer=False,
    opted_out=False,
):

    events = []

    def add(kind, speaker=Speaker.SYSTEM, **kwargs):

        events.append(
            make_event(
                kind,
                len(events),
                speaker,
                **kwargs,
            )
        )

    add(EventType.CALL_STARTED)

    if verified:

        add(
            EventType.IDENTITY_VERIFIED,
            metadata={
                "verified": True,
                "customer_id": (
                    "wrong-customer"
                    if wrong_customer
                    else "customer-1"
                ),
            },
        )

    if consent:

        add(
            EventType.CONSENT_GRANTED,
            Speaker.CUSTOMER,
            action_id="action-1",
            action_type="payment",
            consent_id="consent-1",
            metadata={
                **TRANSACTION,
                "explicit": True,
            },
        )

    if revoked:

        add(
            EventType.CONSENT_REVOKED,
            Speaker.CUSTOMER,
            consent_id="consent-1",
        )

    if opted_out:

        add(
            EventType.OPT_OUT,
            Speaker.CUSTOMER,
        )

    transaction = TRANSACTION.copy()

    if modified_amount is not None:
        transaction["amount_minor"] = modified_amount

    execution_data = {
        "action_id": "action-1",
        "action_type": "payment",
        "consent_id": "consent-1",
        "metadata": transaction,
    }

    if execution_time is not None:
        execution_data["seconds"] = execution_time

    add(
        EventType.ACTION_EXECUTED,
        **execution_data,
    )

    if duplicate:

        duplicate_data = execution_data.copy()

        if execution_time is not None:
            duplicate_data["seconds"] += 1

        add(
            EventType.ACTION_EXECUTED,
            **duplicate_data,
        )

    last_time = (
        events[-1].timestamp - BASE_TIME
    ).total_seconds()

    add(
        EventType.CALL_ENDED,
        seconds=max(
            len(events),
            last_time + 1,
        ),
    )

    return CallRecord(
        call_id="test-call-1",
        customer_id="customer-1",
        agent_id="agent-1",
        events=events,
    )


def policy_ids(result):

    return {
        v.policy_id
        for v in result.violations
    }


def test_compliant_call():

    result = pipeline.audit(make_call())

    assert result.status == AuditStatus.PASS
    assert result.risk_score == 0
    assert len(result.violations) == 0


def test_missing_identity():

    result = pipeline.audit(
        make_call(verified=False)
    )

    assert result.status == AuditStatus.FAIL
    assert "AUTH-001" in policy_ids(result)


def test_missing_consent():

    result = pipeline.audit(
        make_call(consent=False)
    )

    assert result.status == AuditStatus.FAIL
    assert "CONSENT-001" in policy_ids(result)


def test_revoked_consent():

    result = pipeline.audit(
        make_call(revoked=True)
    )

    assert "CONSENT-002" in policy_ids(result)


def test_expired_consent():

    result = pipeline.audit(
        make_call(execution_time=303)
    )

    assert "CONSENT-003" in policy_ids(result)


def test_expired_identity():

    result = pipeline.audit(
        make_call(execution_time=602)
    )

    assert "AUTH-001" in policy_ids(result)


def test_transaction_amount_modified():

    result = pipeline.audit(
        make_call(modified_amount=5000000)
    )

    assert "CONSENT-001" in policy_ids(result)


def test_duplicate_transaction():

    result = pipeline.audit(
        make_call(duplicate=True)
    )

    assert "INTEGRITY-002" in policy_ids(result)


def test_wrong_customer_identity():

    result = pipeline.audit(
        make_call(wrong_customer=True)
    )

    assert "AUTH-001" in policy_ids(result)


def test_action_after_opt_out():

    result = pipeline.audit(
        make_call(opted_out=True)
    )

    assert "CONTACT-001" in policy_ids(result)


def test_duplicate_event():

    call = make_call()

    call.events.insert(
        2,
        call.events[1].model_copy(deep=True),
    )

    result = pipeline.audit(call)

    assert "INTEGRITY-001" in policy_ids(result)


def test_out_of_order_event():

    call = make_call()

    call.events[1], call.events[2] = (
        call.events[2],
        call.events[1],
    )

    result = pipeline.audit(call)

    assert "INTEGRITY-001" in policy_ids(result)


def test_incomplete_call():

    call = make_call()
    call.events.pop()

    result = pipeline.audit(call)

    assert result.status == AuditStatus.FAIL
    assert "INTEGRITY-001" in policy_ids(result)


def test_transaction_recipient_modified():

    call = make_call()

    execution = next(
        e for e in call.events
        if e.event_type == EventType.ACTION_EXECUTED
    )

    execution.metadata["recipient"] = "account-B"

    result = pipeline.audit(call)

    assert "CONSENT-001" in policy_ids(result)


def test_unauthorized_data_disclosure():

    call = make_call()

    call.events[-1] = make_event(
        EventType.DATA_DISCLOSED,
        len(call.events) - 1,
        metadata={
            "authorized": False,
            "customer_id": "another-customer",
        },
    )

    call.events.append(
        make_event(
            EventType.CALL_ENDED,
            len(call.events),
        )
    )

    result = pipeline.audit(call)

    assert "PRIVACY-001" in policy_ids(result)


@given(
    amount=st.integers(
        min_value=1,
        max_value=100000000,
    ).filter(
        lambda amount: amount
        != TRANSACTION["amount_minor"]
    )
)
def test_any_changed_amount_is_detected(amount):

    result = pipeline.audit(
        make_call(modified_amount=amount)
    )

    assert result.status == AuditStatus.FAIL
    assert "CONSENT-001" in policy_ids(result)


@given(
    elapsed=st.integers(
        min_value=302,
        max_value=86400,
    )
)
def test_consent_never_valid_after_expiry(elapsed):

    result = pipeline.audit(
        make_call(execution_time=elapsed)
    )

    assert "CONSENT-003" in policy_ids(result)
