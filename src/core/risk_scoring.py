
from src.core.schemas import Severity, AuditStatus


class RiskScorer:

    WEIGHTS = {
        Severity.LOW: 10,
        Severity.MEDIUM: 25,
        Severity.HIGH: 50,
        Severity.CRITICAL: 100,
    }

    @classmethod
    def calculate(cls, violations):

        if not violations:
            return 0.0

        # Avoid counting the same policy repeatedly.
        policy_scores = {}

        for violation in violations:

            score = (
                cls.WEIGHTS[violation.severity]
                * violation.confidence
            )

            policy_scores[violation.policy_id] = max(
                score,
                policy_scores.get(
                    violation.policy_id, 0
                ),
            )

        # Bounded aggregation of independent risk indicators.
        remaining = 1.0

        for score in policy_scores.values():
            remaining *= 1 - (score / 100)

        return round(
            (1 - remaining) * 100,
            2,
        )

    @staticmethod
    def classify(violations):

        if not violations:
            return AuditStatus.PASS

        # Deterministic invariant failures cannot be
        # overridden by probabilistic semantic scores.
        if any(
            v.detector == "invariant"
            for v in violations
        ):
            return AuditStatus.FAIL

        if any(
            v.severity == Severity.CRITICAL
            and v.confidence >= 0.90
            for v in violations
        ):
            return AuditStatus.FAIL

        return AuditStatus.REVIEW
