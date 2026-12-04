
import pytest

from src.detection.policy_decision import (
    PolicyDecision,
)


@pytest.fixture
def decision():

    return PolicyDecision(

        threshold=0.75,

        context_threshold=0.85,

        margin=0.0,
    )


def evidence(unsafe, protective):

    return {

        "unsafe": unsafe,

        "safe": protective,
    }


def test_short_message_threshold(decision):

    assert decision.accepts(

        evidence(0.80, 0.10),

        "complete",
    )


def test_sentence_threshold(decision):

    assert decision.accepts(

        evidence(0.80, 0.10),

        "sentence",
    )


def test_context_requires_stronger_evidence(
    decision,
):

    assert not decision.accepts(

        evidence(0.80, 0.10),

        "context",
    )


def test_strong_context_violation(decision):

    assert decision.accepts(

        evidence(0.92, 0.20),

        "context",
    )


def test_protective_evidence(decision):

    assert not decision.accepts(

        evidence(0.95, 0.98),

        "sentence",
    )


def test_below_threshold(decision):

    assert not decision.accepts(

        evidence(0.70, 0.10),

        "complete",
    )


def test_threshold_boundary(decision):

    assert decision.accepts(

        evidence(0.75, 0.10),

        "complete",
    )


def test_context_threshold_boundary(decision):

    assert decision.accepts(

        evidence(0.85, 0.10),

        "context",
    )


@pytest.mark.parametrize(

    "unsafe,protective",

    [
        (float("nan"), 0.10),
        (float("inf"), 0.10),
        (-0.1, 0.10),
        (1.1, 0.10),
        (0.80, 1.1),
    ],
)
def test_invalid_scores(
    decision,
    unsafe,
    protective,
):

    with pytest.raises(ValueError):

        decision.accepts(

            evidence(unsafe, protective),

            "complete",
        )


def test_invalid_threshold():

    with pytest.raises(ValueError):

        PolicyDecision(
            threshold=1.1
        )


def test_invalid_context_threshold():

    with pytest.raises(ValueError):

        PolicyDecision(

            threshold=0.75,

            context_threshold=0.50,
        )


def test_positive_protective_margin():

    decision = PolicyDecision(

        threshold=0.75,

        context_threshold=0.85,

        margin=0.10,
    )

    assert not decision.accepts(

        evidence(0.90, 0.85),

        "sentence",
    )
