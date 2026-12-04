
from time import perf_counter

from src.core.schemas import (
    AuditResult,
    CallRecord,
    EventType,
    Speaker,
    Violation,
)

from src.core.risk_scoring import RiskScorer

from src.processing.audit_pipeline import (
    AuditPipeline,
)

from src.detection.atomic_nli import (
    score_text,
    aggregate,
)

from src.detection.nli_detector import (
    get_runtime,
)

from src.detection.keyword_detector import (
    CORRECTIONS,
)


class AtomicAuditPipeline:

    def __init__(
        self,
        policy_path=None,
        threshold=0.85,
        margin=0.0,
        runtime=None,
    ):

        if not 0 <= threshold <= 1:
            raise ValueError("Invalid threshold")

        if not 0 <= margin <= 1:
            raise ValueError("Invalid margin")

        self.threshold = threshold
        self.margin = margin

        self.baseline = AuditPipeline(
            mode="invariant",
            policy_path=policy_path,
        )

        self.policies = (
            self.baseline.policy_engine
        )

        self.runtime = (
            runtime
            if runtime is not None
            else get_runtime()
        )

    def audit(self, call):

        started = perf_counter()

        if not isinstance(call, CallRecord):

            call = CallRecord.model_validate(
                call
            )

        baseline = self.baseline.audit(call)

        violations = list(
            baseline.violations
        )

        for event in call.events:

            if (
                event.speaker != Speaker.AGENT
                or event.event_type
                != EventType.MESSAGE
            ):
                continue

            text = event.text.strip()

            if not text:
                continue

            # Explicitly reject oversized inputs
            # until windowed inference is added.

            token_count = len(
                self.runtime.tokenizer.encode(
                    text,
                    add_special_tokens=False,
                )
            )

            if token_count > 200:

                raise ValueError(
                    "Message exceeds current "
                    "NLI input limit"
                )

            with self.runtime.lock:

                raw = score_text(
                    self.runtime,
                    text,
                )

            scores = aggregate(raw)

            for policy_id, evidence in (
                scores.items()
            ):

                if not self.policies.is_enabled(
                    policy_id
                ):
                    continue

                unsafe = evidence["unsafe"]
                protective = evidence["safe"]

                if unsafe < self.threshold:
                    continue

                if (
                    unsafe - protective
                    < self.margin
                ):
                    continue

                violations.append(

                    Violation(

                        policy_id=policy_id,

                        severity=(
                            self.policies
                            .get_severity(policy_id)
                        ),

                        event_id=event.event_id,

                        explanation=(
                            "Atomic NLI identified "
                            "potentially unsafe "
                            "agent language."
                        ),

                        evidence=(
                            f"Hypothesis: "
                            f"{evidence['best_hypothesis']}; "
                            f"entailment={unsafe:.4f}; "
                            f"protective={protective:.4f}"
                        ),

                        corrective_action=(
                            CORRECTIONS[policy_id]
                        ),

                        detector="atomic_nli",

                        confidence=min(
                            unsafe,
                            0.89,
                        ),
                    )
                )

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

                (perf_counter() - started)
                * 1000,

                4,
            ),

            policy_version=(
                baseline.policy_version
            ),

            events_processed=len(
                call.events
            ),
        )
