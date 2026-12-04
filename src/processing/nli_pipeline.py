
from time import perf_counter

from src.core.schemas import (
    AuditResult,
    CallRecord,
)

from src.core.risk_scoring import RiskScorer

from src.processing.audit_pipeline import (
    AuditPipeline,
)

from src.detection.nli_detector import (
    NLIDetector,
)


class NLIAuditPipeline:

    def __init__(self, policy_path=None):

        self.baseline = AuditPipeline(
            policy_path=policy_path,
            mode="hybrid",
        )

        self.nli = NLIDetector(
            self.baseline.policy_engine
        )

    def audit(self, call):

        started = perf_counter()

        if not isinstance(call, CallRecord):

            call = CallRecord.model_validate(call)

        baseline_result = self.baseline.audit(call)

        combined = {

            (
                violation.policy_id,
                violation.event_id,
            ): violation

            for violation
            in baseline_result.violations
        }

        nli_findings = self.nli.detect(call)

        for violation in nli_findings:

            key = (

                violation.policy_id,

                violation.event_id,
            )

            previous = combined.get(key)

            if previous is None:

                combined[key] = violation

            elif previous.detector == "invariant":

                continue

            elif (
                violation.confidence
                > previous.confidence
            ):

                combined[key] = violation

        violations = list(combined.values())

        return AuditResult(

            call_id=call.call_id,

            status=RiskScorer.classify(
                violations
            ),

            risk_score=RiskScorer.calculate(
                violations
            ),

            violations=violations,

            processing_time_ms=round(

                (
                    perf_counter() - started
                ) * 1000,

                4,
            ),

            policy_version=(
                baseline_result.policy_version
            ),

            events_processed=len(call.events),
        )
