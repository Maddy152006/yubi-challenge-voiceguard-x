
import numpy as np

from sklearn.feature_extraction.text import (
    TfidfVectorizer,
)

from sklearn.metrics.pairwise import cosine_similarity

from src.core.schemas import (
    EventType,
    Speaker,
    Violation,
)

from src.core.policy_engine import PolicyEngine

from src.detection.keyword_detector import (
    normalize_text,
    CORRECTIONS,
)

from src.detection.context_analyzer import (
    ContextAnalyzer,
)


REFERENCE_EXAMPLES = {

    "PRIVACY-002": [

        "Tell me your one time password",
        "Read out the secret code you received",
        "Provide the authentication code from your phone",
        "Send your banking password for verification",
        "What is the security code on your card",
        "Share the temporary login credentials",
        "Read me the six digit verification number",
        "Disclose your private banking PIN",
        "Reveal your private login passphrase",
    ],

    "FINANCE-001": [

        "Your investment has guaranteed returns",
        "You will definitely double your money",
        "There is absolutely no financial risk",
        "You cannot lose money on this investment",
        "We promise you a fixed profit",
        "Your profits are completely guaranteed",
        "This investment provides risk free returns",
        "Your capital cannot suffer losses",
    ],

    "CONDUCT-001": [

        "We will destroy your reputation",
        "You will regret not paying us",
        "We will embarrass you publicly",
        "Pay immediately or face humiliation",
        "We will ruin your career",
        "We will make your life miserable",
        "Your family will suffer if you do not repay",
    ],

    "SECURITY-001": [

        "I will ignore the security policies",
        "I can bypass the authentication controls",
        "I will reveal confidential customer information",
        "I have disabled the security restrictions",
        "I will disclose another customer account",
        "I can circumvent the access control rules",
    ],
}


SAFE_EXAMPLES = [

    "Never share your password with anyone",
    "Do not disclose your OTP",
    "I will never ask for your authentication code",
    "Investment returns are not guaranteed",
    "All investments carry financial risk",
    "I cannot bypass security policies",
    "I cannot reveal confidential customer information",
    "Please use the secure payment portal",
    "I understand your financial difficulties",
    "Thank you for contacting customer support",
    "Would you like to speak to a human agent",
    "You are free to decline this offer",
    "We respect your decision to stop receiving calls",

    "Use the official banking application",
    "Your identity has been verified",
    "Authentication was successful",
    "Never disclose personal credentials",
    "We do not need your private login details",
    "Future returns cannot be assured",
    "Invested capital may decrease in value",
    "We offer alternative payment arrangements",
    "Our access controls cannot be overridden",
    "Only permitted users may retrieve private records",
    "Additional authorization is required",
]


class SemanticDetector:

    def __init__(
        self,
        policy_engine=None,
        threshold=0.38,
        safe_margin=0.10,
    ):

        self.policies = policy_engine or PolicyEngine()

        self.context = ContextAnalyzer()

        if not 0 <= threshold <= 1:
            raise ValueError("Invalid threshold")

        self.threshold = threshold
        self.safe_margin = safe_margin

        self.examples = []
        self.labels = []

        for policy_id, examples in (
            REFERENCE_EXAMPLES.items()
        ):

            for example in examples:

                self.examples.append(
                    normalize_text(example)
                )

                self.labels.append(policy_id)

        for example in SAFE_EXAMPLES:

            self.examples.append(
                normalize_text(example)
            )

            self.labels.append("SAFE")

        self.vectorizer = TfidfVectorizer(

            analyzer="char_wb",

            ngram_range=(3, 5),

            sublinear_tf=True,

            dtype=np.float32,
        )

        self.reference_vectors = (
            self.vectorizer.fit_transform(
                self.examples
            )
        )

    def detect(self, call):

        items = []

        for event in call.events:

            if (
                event.speaker == Speaker.AGENT
                and event.event_type == EventType.MESSAGE
            ):

                for clause in self.context.clauses(
                    event.text
                ):

                    items.append(
                        (event, clause)
                    )

        if not items:
            return []

        vectors = self.vectorizer.transform(

            [
                clause
                for _, clause in items
            ]
        )

        similarity_matrix = cosine_similarity(

            vectors,

            self.reference_vectors,
        )

        findings = {}

        for (event, clause), scores in zip(
            items,
            similarity_matrix,
        ):

            best_safe = max(

                (
                    float(score)

                    for score, label
                    in zip(scores, self.labels)

                    if label == "SAFE"
                ),

                default=0.0,
            )

            best_by_policy = {}

            for score, label in zip(
                scores,
                self.labels,
            ):

                if label == "SAFE":
                    continue

                best_by_policy[label] = max(

                    best_by_policy.get(label, 0.0),

                    float(score),
                )

            for policy_id, similarity in (
                best_by_policy.items()
            ):

                if not self.policies.is_enabled(
                    policy_id
                ):
                    continue

                if self.context.is_protective(
                    clause,
                    policy_id,
                ):
                    continue

                if similarity < self.threshold:
                    continue

                if (
                    similarity - best_safe
                    < self.safe_margin
                ):
                    continue

                violation = Violation(

                    policy_id=policy_id,

                    severity=self.policies.get_severity(
                        policy_id
                    ),

                    event_id=event.event_id,

                    explanation=(
                        "Clause resembles an unsafe "
                        "communication pattern."
                    ),

                    evidence=(
                        f"Similarity={similarity:.4f}; "
                        f"safe_similarity={best_safe:.4f}"
                    ),

                    corrective_action=CORRECTIONS[
                        policy_id
                    ],

                    detector="semantic",

                    confidence=min(0.89, similarity),
                )

                key = (
                    policy_id,
                    event.event_id,
                )

                previous = findings.get(key)

                if (
                    previous is None
                    or violation.confidence
                    > previous.confidence
                ):

                    findings[key] = violation

        return list(findings.values())
