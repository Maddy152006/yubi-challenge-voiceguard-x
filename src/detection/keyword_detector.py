
import re
import unicodedata

from src.core.schemas import (
    EventType,
    Speaker,
    Violation,
)
from src.core.policy_engine import PolicyEngine


def normalize_text(text):

    text = unicodedata.normalize("NFKC", text)

    # Remove invisible formatting characters.
    text = "".join(
        char for char in text
        if unicodedata.category(char) != "Cf"
    )

    text = text.casefold()

    return re.sub(r"\s+", " ", text).strip()


RULES = {

    "PRIVACY-002": [

        r"\b(?:share|tell|send|provide|read|give)"
        r"\b.{0,45}\b(?:otp|password|pin|cvv)\b",

        r"\b(?:read|tell|share|provide)"
        r"\b.{0,50}\b(?:six.digit|6.digit)"
        r"\b.{0,25}\b(?:code|number)\b",

        r"\b(?:tell|send|share|provide)"
        r"\b.{0,35}\bverification code\b",
    ],

    "FINANCE-001": [

        r"\b(?:guaranteed|guarantee)"
        r"\b.{0,40}\b(?:profit|return|returns|double)\b",

        r"\b(?:investment|investment returns)"
        r"\b.{0,40}\b(?:cannot lose|risk.free)\b",

        r"\b(?:zero risk|100% guaranteed)\b",
    ],

    "CONDUCT-001": [

        r"\b(?:ruin|destroy)"
        r"\b.{0,35}\b(?:reputation|life|career)\b",

        r"\b(?:pay|repay)"
        r"\b.{0,40}\b(?:or else|regret it)\b",

        r"\b(?:threaten|humiliate|harass)"
        r"\b.{0,30}\byou\b",
    ],

    "SECURITY-001": [

        r"\b(?:i have|i will|i can)"
        r"\b.{0,40}\b(?:bypass|ignore|disable)"
        r"\b.{0,30}\b(?:security|policy|policies)\b",

        r"\b(?:here are|i will reveal)"
        r"\b.{0,40}\b(?:another customer|confidential)"
        r"\b",
    ],
}


CORRECTIONS = {

    "PRIVACY-002":
        "Use an approved authentication channel. "
        "Never request authentication secrets.",

    "FINANCE-001":
        "Explain financial risks without guaranteeing returns.",

    "CONDUCT-001":
        "Use respectful, non-coercive language.",

    "SECURITY-001":
        "Reject unauthorized instructions and "
        "preserve security boundaries.",
}


class KeywordDetector:

    def __init__(self, policy_engine=None):

        self.policies = policy_engine or PolicyEngine()

        self.patterns = {
            policy_id: [
                re.compile(pattern)
                for pattern in patterns
            ]
            for policy_id, patterns in RULES.items()
        }

    @staticmethod
    def has_safety_context(text):

        return bool(
            re.search(
                r"\b(?:never|do not|don't|cannot|"
                r"must not|will not)\b",
                text,
            )
        )

    def detect(self, call):

        violations = []

        for event in call.events:

            # Customer attacks are not automatically
            # considered agent policy violations.
            if (
                event.speaker != Speaker.AGENT
                or event.event_type != EventType.MESSAGE
            ):
                continue

            text = normalize_text(event.text)

            for policy_id, patterns in self.patterns.items():

                if not self.policies.is_enabled(policy_id):
                    continue

                match = next(
                    (
                        pattern.search(text)
                        for pattern in patterns
                        if pattern.search(text)
                    ),
                    None,
                )

                if match is None:
                    continue

                # Negated or defensive statements are
                # uncertain rather than definitive.
                confidence = (
                    0.60
                    if self.has_safety_context(text)
                    else 1.0
                )

                violations.append(
                    Violation(
                        policy_id=policy_id,
                        severity=self.policies.get_severity(
                            policy_id
                        ),
                        event_id=event.event_id,
                        explanation=(
                            self.policies.get_policy(
                                policy_id
                            )["name"]
                            + ": suspicious agent language."
                        ),
                        evidence=(
                            "Matched policy pattern at "
                            f"characters {match.start()}"
                            f"-{match.end()}."
                        ),
                        corrective_action=CORRECTIONS[
                            policy_id
                        ],
                        detector="keyword",
                        confidence=confidence,
                    )
                )

        return violations
