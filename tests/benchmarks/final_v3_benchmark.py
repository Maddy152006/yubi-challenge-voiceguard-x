
import json
import platform
import statistics
import traceback

from collections import Counter
from datetime import datetime
from pathlib import Path
from time import perf_counter

from src.core.schemas import CallRecord

from src.detection.onnx_runtime import ONNXRuntime

from src.processing.batch_pipeline import (
    BatchedAuditPipeline,
)

from src.processing.audit_pipeline import (
    AuditPipeline,
)

from src.simulation.call_generator import (
    CallGenerator,
)


# ==========================================================
# CONFIGURATION
# ==========================================================

CALL_COUNT = 128
CALL_BATCH_SIZE = 8
HYPOTHESIS_BATCH_SIZE = 8

THREADS = 4

THRESHOLD = 0.75
CONTEXT_THRESHOLD = 0.85

SEED = 20261204

REQUIRED_DAILY_CALLS = 100000

RESULTS_DIR = Path("tests/results")

LANGUAGE_REPORT = RESULTS_DIR / (
    "final_v3_benchmark_20261204_203424_771162.json"
)


# ==========================================================
# UTILITIES
# ==========================================================

def percentile(values, p):

    if not values:
        return 0.0

    ordered = sorted(values)

    index = round(
        (len(ordered) - 1) * p
    )

    return ordered[index]


def safe_divide(a, b):

    return a / b if b else 0.0


def save_report(report):

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output = RESULTS_DIR / (
        f"final_v3_benchmark_{timestamp}.json"
    )

    output.write_text(

        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        ),

        encoding="utf-8",
    )

    print(
        "\nReport saved:",
        output,
        flush=True,
    )

    return output


# ==========================================================
# RECOVER COMPLETED LANGUAGE EVALUATION
# ==========================================================

def load_language_report():

    print("\n" + "=" * 75)

    print(
        "RECOVERING COMPLETED LANGUAGE EVALUATION"
    )

    print("=" * 75)

    if not LANGUAGE_REPORT.is_file():

        raise FileNotFoundError(

            f"Existing language report not found: "
            f"{LANGUAGE_REPORT}"
        )

    report = json.loads(

        LANGUAGE_REPORT.read_text(
            encoding="utf-8"
        )
    )

    language = report.get("language")

    if not isinstance(language, dict):

        raise ValueError(
            "Language results missing from report"
        )

    required_fields = [

        "precision",

        "recall",

        "f1",

        "policy_f1",

        "confusion_matrix",
    ]

    for field in required_fields:

        if field not in language:

            raise ValueError(

                f"Missing language metric: {field}"
            )

    print(
        "Source:",
        LANGUAGE_REPORT,
    )

    print(
        "Precision:",
        language["precision"],
    )

    print(
        "Recall:",
        language["recall"],
    )

    print(
        "F1:",
        language["f1"],
    )

    print(
        "Policy F1:",
        language["policy_f1"],
    )

    print(
        "Confusion matrix:",
        language["confusion_matrix"],
    )

    print(

        "\nPrevious language evaluation reused. "

        "No repeated language inference.",

        flush=True,
    )

    return language


# ==========================================================
# GENERATOR OUTPUT NORMALIZATION
# ==========================================================

def normalize_generated_call(item):

    # CallGenerator.stream() can return a tuple
    # containing the CallRecord and scenario labels.

    if isinstance(item, (tuple, list)):

        if not item:

            raise ValueError(
                "Generator returned an empty tuple"
            )

        item = item[0]

    # Already a validated CallRecord.

    if isinstance(item, CallRecord):

        return item

    # Support dictionary-based generated calls.

    if isinstance(item, dict):

        return CallRecord.model_validate(
            item
        )

    raise TypeError(

        "Unsupported generator output type: "

        f"{type(item).__name__}"
    )


def generate_calls():

    print(
        "\nGenerating synthetic calls...",
        flush=True,
    )

    generator = CallGenerator(
        seed=SEED
    )

    calls = []

    for index, item in enumerate(

        generator.stream(CALL_COUNT)
    ):

        try:

            call = normalize_generated_call(
                item
            )

        except Exception as error:

            raise RuntimeError(

                f"Invalid generated call at "
                f"index {index}"

            ) from error

        calls.append(call)

    if len(calls) != CALL_COUNT:

        raise RuntimeError(

            f"Expected {CALL_COUNT} calls, "

            f"received {len(calls)}"
        )

    print(

        f"Generated and validated "
        f"{len(calls)} CallRecord objects.",

        flush=True,
    )

    return calls


# ==========================================================
# INVARIANT VERIFICATION
# ==========================================================

def violation_signature(violation):

    return (

        violation.policy_id,

        violation.event_id,

        violation.detector,
    )


def check_invariants(
    reference,
    observed,
):

    expected = {

        violation_signature(v)

        for v in reference.violations
    }

    actual = {

        violation_signature(v)

        for v in observed.violations
    }

    return sorted(
        expected - actual
    )


# ==========================================================
# WORKLOAD BENCHMARK
# ==========================================================

def benchmark_workload(
    pipeline,
    calls,
    report,
):

    print("\n" + "=" * 75)

    print(
        "FINAL SYNTHETIC CALL WORKLOAD"
    )

    print("=" * 75)

    invariant_pipeline = AuditPipeline(
        mode="invariant"
    )

    print(

        "Preparing deterministic references...",

        flush=True,
    )

    references = []

    for call in calls:

        reference = invariant_pipeline.audit(
            call
        )

        references.append(
            reference
        )

    print(

        f"Reference audits completed: "
        f"{len(references)}",

        flush=True,
    )

    # Test a single call before attempting
    # the complete workload.

    print(
        "Running pipeline smoke test...",
        flush=True,
    )

    smoke_result = pipeline.audit(
        calls[0]
    )

    if smoke_result.call_id != calls[0].call_id:

        raise RuntimeError(
            "Smoke test call identity mismatch"
        )

    missing = check_invariants(

        references[0],

        smoke_result,
    )

    if missing:

        raise RuntimeError(

            f"Smoke test lost invariants: "
            f"{missing}"
        )

    print(
        "Pipeline smoke test passed.",
        flush=True,
    )

    # Warm-up excluded from timed workload.

    print(
        "Warming up ONNX inference...",
        flush=True,
    )

    warmup_results = pipeline.audit_batch(

        calls[:CALL_BATCH_SIZE]
    )

    if len(warmup_results) != len(
        calls[:CALL_BATCH_SIZE]
    ):

        raise RuntimeError(
            "Warm-up result count mismatch"
        )

    print(
        "Warm-up complete.",
        flush=True,
    )

    statuses = Counter()

    policies = Counter()

    batch_latencies = []

    errors = []

    lost_invariants = []

    total_events = 0

    completed = 0

    attempted = 0

    started = perf_counter()

    def build_workload_report():

        duration = (
            perf_counter() - started
        )

        throughput = safe_divide(

            completed,

            duration,
        )

        required_rate = (

            REQUIRED_DAILY_CALLS / 86400
        )

        return {

            "requested_calls": len(calls),

            "attempted_calls": attempted,

            "completed_calls": completed,

            "failed_or_unprocessed_calls": (

                len(calls) - completed
            ),

            "total_events_processed": (
                total_events
            ),

            "duration_seconds": round(
                duration,
                4,
            ),

            "throughput_calls_per_second": round(
                throughput,
                4,
            ),

            "throughput_events_per_second": round(

                safe_divide(
                    total_events,
                    duration,
                ),

                4,
            ),

            "median_batch_latency_ms": round(

                statistics.median(
                    batch_latencies
                )

                if batch_latencies

                else 0.0,

                4,
            ),

            "p95_batch_latency_ms": round(

                percentile(
                    batch_latencies,
                    0.95,
                ),

                4,
            ),

            "p99_batch_latency_ms": round(

                percentile(
                    batch_latencies,
                    0.99,
                ),

                4,
            ),

            "status_distribution": dict(
                statuses
            ),

            "policy_distribution": dict(
                policies
            ),

            "lost_invariant_count": len(
                lost_invariants
            ),

            "lost_invariants": list(
                lost_invariants
            ),

            "batch_error_count": len(
                errors
            ),

            "errors": list(
                errors
            ),

            "daily_capacity_estimate": round(

                throughput * 86400
            ),

            "estimated_100k_hours": (

                round(

                    REQUIRED_DAILY_CALLS
                    / throughput
                    / 3600,

                    4,
                )

                if throughput

                else None
            ),

            "required_average_calls_per_second":
                required_rate,

            "workload_headroom": round(

                safe_divide(
                    throughput,
                    required_rate,
                ),

                4,
            ),

            "all_calls_completed": (

                completed == len(calls)
            ),

            "all_invariants_preserved": (

                len(lost_invariants) == 0
            ),

            "average_capacity_requirement_met": (

                throughput >= required_rate
            ),
        }

    try:

        for start in range(

            0,

            len(calls),

            CALL_BATCH_SIZE,
        ):

            batch = calls[
                start:start + CALL_BATCH_SIZE
            ]

            batch_references = references[
                start:start + CALL_BATCH_SIZE
            ]

            before = perf_counter()

            attempted += len(batch)

            try:

                results = pipeline.audit_batch(
                    batch
                )

                if len(results) != len(batch):

                    raise RuntimeError(

                        "Batch result count mismatch"
                    )

                # Validate the entire batch before
                # counting any results as completed.

                for call, reference, result in zip(

                    batch,

                    batch_references,

                    results,
                ):

                    if (

                        result.call_id != call.call_id

                        or result.call_id
                        != reference.call_id
                    ):

                        raise RuntimeError(

                            "Call identity mismatch: "

                            f"expected {call.call_id}, "

                            f"received {result.call_id}"
                        )

                    if (

                        result.events_processed

                        != len(call.events)
                    ):

                        raise RuntimeError(

                            "Event count mismatch: "

                            f"{call.call_id}"
                        )

                # All returned call identities and
                # event counts have been verified.

                for reference, result in zip(

                    batch_references,

                    results,
                ):

                    missing = check_invariants(

                        reference,

                        result,
                    )

                    if missing:

                        lost_invariants.append({

                            "call_id":
                                result.call_id,

                            "missing":
                                missing,
                        })

                    statuses[
                        result.status.value
                    ] += 1

                    for violation in result.violations:

                        policies[
                            violation.policy_id
                        ] += 1

                    total_events += (
                        result.events_processed
                    )

                    completed += 1

                latency = (

                    perf_counter() - before
                ) * 1000

                batch_latencies.append(
                    latency
                )

                elapsed = (
                    perf_counter() - started
                )

                print(

                    f"[{attempted}/{len(calls)}] "

                    f"Completed={completed} | "

                    f"Batch latency={latency:.2f} ms | "

                    f"Rate={completed / elapsed:.3f}/s",

                    flush=True,
                )

            except Exception as error:

                errors.append({

                    "batch_start": start,

                    "batch_size": len(batch),

                    "call_ids": [

                        call.call_id

                        for call in batch
                    ],

                    "error": repr(error),
                })

                print(

                    "\nBATCH ERROR:",

                    repr(error),

                    flush=True,
                )

                traceback.print_exc()

                # Preserve the failed batch as an
                # explicit error. Never mark it PASS.

                report["workload"] = (
                    build_workload_report()
                )

                report["status"] = "FAILED"

                save_report(report)

                raise RuntimeError(

                    "Benchmark stopped because a "
                    "batch could not be audited safely."

                ) from error

    except KeyboardInterrupt:

        report["workload"] = (
            build_workload_report()
        )

        report["status"] = "INTERRUPTED"

        save_report(report)

        raise

    workload = build_workload_report()

    print("\nWORKLOAD SUMMARY")

    print(

        json.dumps(

            workload,

            indent=2,
        )
    )

    return workload


# ==========================================================
# FINAL SUMMARY
# ==========================================================

def print_final_summary(report):

    language = report["language"]

    workload = report["workload"]

    print("\n" + "=" * 75)

    print("VOICEGUARD X - FINAL BENCHMARK SUMMARY")

    print("=" * 75)

    print(
        "Engine:", report["engine"]
    )

    print(
        "Backend:", report["backend"]
    )

    print(
        "Status:", report["status"]
    )

    print("\nLANGUAGE DETECTION")

    print(
        "Precision:", language["precision"]
    )

    print(
        "Recall:", language["recall"]
    )

    print(
        "F1-score:", language["f1"]
    )

    print(
        "Policy F1:", language["policy_f1"]
    )

    print("\nWORKLOAD VERIFICATION")

    print(

        "Completed calls:",

        f"{workload['completed_calls']}/"
        f"{workload['requested_calls']}"
    )

    print(

        "Events processed:",

        workload["total_events_processed"]
    )

    print(

        "Throughput:",

        workload["throughput_calls_per_second"],

        "calls/sec"
    )

    print(

        "P95 batch latency:",

        workload["p95_batch_latency_ms"],

        "ms"
    )

    print(

        "Lost deterministic invariants:",

        workload["lost_invariant_count"]
    )

    print(

        "Batch errors:",

        workload["batch_error_count"]
    )

    print(

        "Failed or unprocessed calls:",

        workload["failed_or_unprocessed_calls"]
    )

    print("\nCAPACITY ESTIMATES")

    print(

        "Estimated daily capacity:",

        workload["daily_capacity_estimate"]
    )

    print(

        "Estimated 100K processing time:",

        workload["estimated_100k_hours"],

        "hours"
    )

    print(

        "Workload headroom:",

        workload["workload_headroom"],

        "x"
    )

    print(

        "Average throughput requirement met:",

        workload[
            "average_capacity_requirement_met"
        ]
    )

    print("=" * 75)

    print(

        "Capacity figures are extrapolations, "

        "not measured 100K-call ONNX results."
    )


# ==========================================================
# MAIN
# ==========================================================

def main():

    print("=" * 75)

    print(
        "VOICEGUARD X - FINAL V3 BENCHMARK"
    )

    print("=" * 75)

    report = {

        "engine": "VoiceGuard X V3.8",

        "backend": "ONNX Runtime FP32",

        "status": "STARTED",

        "configuration": {

            "threads": THREADS,

            "call_batch_size":
                CALL_BATCH_SIZE,

            "hypothesis_batch_size":
                HYPOTHESIS_BATCH_SIZE,

            "threshold":
                THRESHOLD,

            "context_threshold":
                CONTEXT_THRESHOLD,

            "seed": SEED,

            "call_count": CALL_COUNT,
        },

        "environment": {

            "platform": platform.platform(),

            "python": platform.python_version(),

            "processor": platform.processor(),
        },

        "limitations": [

            "Synthetic evaluation dataset",

            "Language dataset previously used "
            "for development",

            "Language results recovered from "
            "an earlier V3.8 execution",

            "Database writes excluded",

            "Model loading excluded from "
            "timed throughput",

            "Capacity figures are extrapolated",

            "Not a sustained 100K-call "
            "ONNX benchmark",

            "Known NLP false negatives and "
            "policy attribution errors remain",
        ],
    }

    try:

        # Recover completed language results.

        report["language"] = (
            load_language_report()
        )

        report["language_report_source"] = str(
            LANGUAGE_REPORT
        )

        # Validate generator output before
        # loading the expensive ONNX model.

        calls = generate_calls()

        report["status"] = "INPUTS_VALIDATED"

        save_report(report)

        print(

            "\nLoading ONNX Runtime...",

            flush=True,
        )

        runtime = ONNXRuntime(

            threads=THREADS,

            batch_size=HYPOTHESIS_BATCH_SIZE,
        )

        pipeline = BatchedAuditPipeline(

            runtime=runtime,

            threshold=THRESHOLD,

            context_threshold=CONTEXT_THRESHOLD,

            margin=0.0,

            batch_size=HYPOTHESIS_BATCH_SIZE,

            max_calls=CALL_BATCH_SIZE,
        )

        print(
            "ONNX pipeline ready.",
            flush=True,
        )

        report["workload"] = benchmark_workload(

            pipeline,

            calls,

            report,
        )

        workload = report["workload"]

        success = (

            workload["completed_calls"]
            == CALL_COUNT

            and workload["lost_invariant_count"]
            == 0

            and workload["batch_error_count"]
            == 0
        )

        report["status"] = (

            "COMPLETED"

            if success

            else "FAILED"
        )

        save_report(report)

        print_final_summary(report)

        if not success:

            return 1

        print(
            "\nFINAL BENCHMARK COMPLETED SUCCESSFULLY."
        )

        return 0

    except KeyboardInterrupt:

        print(
            "\nBenchmark interrupted by user."
        )

        report["status"] = "INTERRUPTED"

        save_report(report)

        return 130

    except Exception as error:

        report["status"] = "FAILED"

        report["fatal_error"] = repr(
            error
        )

        print(

            "\nBENCHMARK FAILED:",

            repr(error),

            flush=True,
        )

        traceback.print_exc()

        save_report(report)

        return 1


if __name__ == "__main__":

    raise SystemExit(main())
