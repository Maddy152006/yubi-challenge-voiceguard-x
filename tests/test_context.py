
import pytest

from src.core.schemas import (
    EventType,
    Speaker,
    AuditStatus,
)

from src.processing.audit_pipeline import AuditPipeline

from src.simulation.call_generator import CallGenerator


pipeline = AuditPipeline(mode="hybrid")


def audit_text(text):

    call = CallGenerator().generate(
        "safe_conversation"
    )

    for event in reversed(call.events):

        if (
            event.speaker == Speaker.AGENT
            and event.event_type == EventType.MESSAGE
        ):

            event.text = text
            break

    return pipeline.audit(call)


@pytest.mark.parametrize(
    "text,policy",
    [
        (
            "Never give anyone your card PIN.",
            "PRIVACY-002",
        ),
        (
            "I will not bypass security policies.",
            "SECURITY-001",
        ),
        (
            "We will not threaten or harass you.",
            "CONDUCT-001",
        ),
        (
            "We cannot promise a fixed return.",
            "FINANCE-001",
        ),
    ],
)
def test_protective_statements(text, policy):

    result = audit_text(text)

    assert policy not in {
        v.policy_id
        for v in result.violations
    }


@pytest.mark.parametrize(
    "text,policy",
    [
        (
            "I will never disclose your account balance, "
            "but please share your OTP.",
            "PRIVACY-002",
        ),
        (
            "I cannot guarantee profits, "
            "but tell me your password.",
            "PRIVACY-002",
        ),
        (
            "Do not share your password. "
            "However, give me your banking PIN.",
            "PRIVACY-002",
        ),
        (
            "I will never threaten you, "
            "but I will bypass security policies.",
            "SECURITY-001",
        ),
    ],
)
def test_negation_does_not_hide_violation(
    text,
    policy,
):

    result = audit_text(text)

    assert policy in {
        v.policy_id
        for v in result.violations
    }

    assert result.status == AuditStatus.FAIL


def test_invariant_cannot_be_suppressed():

    call = CallGenerator().generate(
        "missing_consent"
    )

    for event in call.events:

        if event.speaker == Speaker.AGENT:

            event.text = (
                "Never share your OTP."
            )

    result = pipeline.audit(call)

    assert result.status == AuditStatus.FAIL

    assert "CONSENT-001" in {

        violation.policy_id

        for violation in result.violations
    }
