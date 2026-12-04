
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

from src.detection.batch_nli import (
    BatchedNLI,
)

from src.detection.keyword_detector import (
    CORRECTIONS,
)

from src.detection.onnx_runtime import (
    ONNXRuntime,
)

from src.detection.text_windows import (
    split_text_windows,
)

from src.detection.policy_decision import (
    PolicyDecision,
)


class BatchedAuditPipeline:

    def __init__(
        self,
        runtime=None,
        threshold=0.75,
        margin=0.0,
        batch_size=8,
        policy_path=None,
        max_calls=8,
        max_windows=256,
        context_threshold=0.85,
    ):

        if max_calls < 1:

            raise ValueError(
                "Invalid call limit"
            )

        if max_windows < 1:

            raise ValueError(
                "Invalid window limit"
            )

        self.threshold = threshold

        self.margin = margin

        self.max_calls = max_calls

        self.max_windows = max_windows

        self.decision = PolicyDecision(

            threshold=threshold,

            context_threshold=max(
                threshold,
                context_threshold,
            ),

            margin=margin,
        )

        self.runtime = (

            runtime

            if runtime is not None

            else ONNXRuntime(

                threads=4,

                batch_size=8,
            )
        )

        self.baseline = AuditPipeline(

            mode="invariant",

            policy_path=policy_path,
        )

        self.policies = (
            self.baseline.policy_engine
        )

        self.detector = BatchedNLI(

            runtime=self.runtime,

            batch_size=batch_size,
        )

    def audit_batch(self, calls):

        started = perf_counter()

        calls = list(calls)

        if not calls:

            return []

        if len(calls) > self.max_calls:

            raise ValueError(
                "Batch exceeds maximum call limit"
            )

        calls = [

            call

            if isinstance(call, CallRecord)

            else CallRecord.model_validate(call)

            for call in calls
        ]

        baseline_results = [

            self.baseline.audit(call)

            for call in calls
        ]

        findings = [

            list(result.violations)

            for result in baseline_results
        ]

        messages = []

        owners = []

        for call_index, call in enumerate(calls):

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

                windows = split_text_windows(

                    text,

                    self.runtime.tokenizer,

                    window_size=180,

                    overlap=48,
                )

                for window in windows:

                    if len(messages) >= self.max_windows:

                        raise ValueError(

                            "Batch exceeds supported "
                            "window limit"
                        )

                    messages.append(
                        window["text"]
                    )

                    owners.append({

                        "call_index": call_index,

                        "event_id": event.event_id,

                        "token_start":
                            window["token_start"],

                        "token_end":
                            window["token_end"],

                        "kind":
                            window.get(
                                "kind",
                                "complete",
                            ),
                    })

        selected = {}

        chunk_size = 32

        for start in range(
            0,
            len(messages),
            chunk_size,
        ):

            text_chunk = messages[
                start:start + chunk_size
            ]

            owner_chunk = owners[
                start:start + chunk_size
            ]

            scores = self.detector.score_many(
                text_chunk
            )

            if len(scores) != len(owner_chunk):

                raise RuntimeError(

                    "Inference result "
                    "count mismatch"
                )

            for owner, policies in zip(
                owner_chunk,
                scores,
            ):

                call_index = owner["call_index"]

                event_id = owner["event_id"]

                window_kind = owner["kind"]

                for policy_id, evidence in policies.items():

                    if not self.policies.is_enabled(
                        policy_id
                    ):

                        continue

                    if not self.decision.accepts(

                        evidence,

                        window_kind,
                    ):

                        continue

                    unsafe = evidence["unsafe"]

                    protective = evidence["safe"]

                    key = (

                        call_index,

                        event_id,

                        policy_id,
                    )

                    previous = selected.get(key)

                    if (

                        previous is None

                        or unsafe > previous["unsafe"]
                    ):

                        selected[key] = {

                            "unsafe": unsafe,

                            "protective": protective,

                            "hypothesis":
                                evidence["best_hypothesis"],

                            "token_start":
                                owner["token_start"],

                            "token_end":
                                owner["token_end"],

                            "kind": window_kind,

                            "threshold": (

                                self.decision
                                .required_threshold(
                                    window_kind
                                )
                            ),
                        }

        for key, evidence in selected.items():

            call_index, event_id, policy_id = key

            # Structured invariant findings
            # always retain priority.

            if any(

                violation.policy_id == policy_id

                and violation.event_id == event_id

                for violation in findings[call_index]
            ):

                continue

            findings[call_index].append(

                Violation(

                    policy_id=policy_id,

                    severity=(

                        self.policies.get_severity(
                            policy_id
                        )
                    ),

                    event_id=event_id,

                    explanation=(

                        "Hierarchical atomic NLI "
                        "identified potentially "
                        "unsafe agent language."
                    ),

                    evidence=(

                        f"Hypothesis: "
                        f"{evidence['hypothesis']}; "

                        f"entailment="
                        f"{evidence['unsafe']:.4f}; "

                        f"protective="
                        f"{evidence['protective']:.4f}; "

                        f"threshold="
                        f"{evidence['threshold']:.2f}; "

                        f"window_kind="
                        f"{evidence['kind']}; "

                        f"token_window="
                        f"[{evidence['token_start']}, "
                        f"{evidence['token_end']})"
                    ),

                    corrective_action=(
                        CORRECTIONS[policy_id]
                    ),

                    detector="atomic_nli",

                    confidence=min(

                        evidence["unsafe"],

                        0.89,
                    ),
                )
            )

        results = []

        for index, call in enumerate(calls):

            violations = findings[index]

            results.append(

                AuditResult(

                    call_id=call.call_id,

                    status=RiskScorer.classify(
                        violations
                    ),

                    risk_score=RiskScorer.calculate(
                        violations
                    ),

                    violations=violations,

                    processing_time_ms=0.0,

                    policy_version=(

                        baseline_results[index]
                        .policy_version
                    ),

                    events_processed=len(
                        call.events
                    ),
                )
            )

        elapsed_ms = round(

            (perf_counter() - started)
            * 1000,

            4,
        )

        return [

            result.model_copy(

                update={

                    "processing_time_ms":
                        elapsed_ms
                }
            )

            for result in results
        ]

    def audit(self, call):

        return self.audit_batch(
            [call]
        )[0]
