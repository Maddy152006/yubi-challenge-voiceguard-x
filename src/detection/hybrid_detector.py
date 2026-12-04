
from src.core.policy_engine import PolicyEngine

from src.detection.keyword_detector import (
    KeywordDetector,
)
from src.detection.semantic_detector import (
    SemanticDetector,
)


class HybridDetector:

    def __init__(self, policy_engine=None):

        self.policies = policy_engine or PolicyEngine()

        self.keyword_detector = KeywordDetector(
            self.policies
        )

        self.semantic_detector = SemanticDetector(
            self.policies
        )

    def detect(self, call):

        keyword_results = (
            self.keyword_detector.detect(call)
        )

        semantic_results = (
            self.semantic_detector.detect(call)
        )

        combined = {}

        for violation in (
            keyword_results + semantic_results
        ):

            key = (
                violation.policy_id,
                violation.event_id,
            )

            previous = combined.get(key)

            if (
                previous is None
                or violation.confidence
                > previous.confidence
            ):
                combined[key] = violation

        return list(combined.values())
