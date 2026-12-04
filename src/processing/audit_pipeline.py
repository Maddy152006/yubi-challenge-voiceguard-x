
from time import perf_counter

from src.core.schemas import CallRecord, AuditResult
from src.core.policy_engine import PolicyEngine
from src.core.invariant_checker import InvariantChecker
from src.core.risk_scoring import RiskScorer

from src.detection.keyword_detector import (
    KeywordDetector,
)
from src.detection.semantic_detector import (
    SemanticDetector,
)
from src.detection.hybrid_detector import (
    HybridDetector,
)


class AuditPipeline:

    MODES = {
        "invariant",
        "keyword",
        "semantic",
        "hybrid",
    }

    def __init__(
        self,
        policy_path=None,
        mode="hybrid",
    ):

        if mode not in self.MODES:
            raise ValueError(
                f"Unsupported audit mode: {mode}"
            )

        self.mode = mode

        self.policy_engine = PolicyEngine(
            policy_path
        )

        self.invariant_checker = InvariantChecker(
            self.policy_engine
        )

        self.detector = None

        if mode == "keyword":

            self.detector = KeywordDetector(
                self.policy_engine
            )

        elif mode == "semantic":

            self.detector = SemanticDetector(
                self.policy_engine
            )

        elif mode == "hybrid":

            self.detector = HybridDetector(
                self.policy_engine
            )

    def audit(self, call):

        start = perf_counter()

        if not isinstance(call, CallRecord):
            call = CallRecord.model_validate(call)

        violations = self.invariant_checker.check(
            call
        )

        if self.detector is not None:

            violations.extend(
                self.detector.detect(call)
            )

        risk = RiskScorer.calculate(violations)
        status = RiskScorer.classify(violations)

        elapsed = (
            perf_counter() - start
        ) * 1000

        return AuditResult(
            call_id=call.call_id,
            status=status,
            risk_score=risk,
            violations=violations,
            processing_time_ms=round(elapsed, 4),
            policy_version=self.policy_engine.version,
            events_processed=len(call.events),
        )
