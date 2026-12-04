
import argparse
import json
import statistics
import time

from pathlib import Path
from time import perf_counter
from datetime import datetime

import torch

from src.detection.nli_detector import (
    get_runtime,
)

from src.detection.onnx_runtime import (
    ONNXRuntime,
)

from src.processing.atomic_pipeline import (
    AtomicAuditPipeline,
)

from tests.benchmarks.evaluate_nli import (
    make_call,
)


OUTPUT = Path(
    "tests/results/onnx_optimization.json"
)

THRESHOLD = 0.75

THREADS = 4

BATCH_SIZES = [8, 16, 33]


def divide(a, b):

    return a / b if b else 0.0


def percentile(values, p):

    if not values:
        return 0.0

    ordered = sorted(values)

    index = round(
        (len(ordered) - 1) * p
    )

    return ordered[index]


def save_results(results):

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    temporary = OUTPUT.with_name(
        f"onnx_optimization_{timestamp}.tmp"
    )

    payload = json.dumps(
        results,
        indent=2,
    )

    temporary.write_text(
        payload,
        encoding="utf-8",
    )

    for attempt in range(5):

        try:

            temporary.replace(OUTPUT)

            print(
                "Results saved:",
                OUTPUT,
                flush=True,
            )

            return OUTPUT

        except PermissionError:

            print(

                f"File temporarily locked. "
                f"Retry {attempt + 1}/5",

                flush=True,
            )

            time.sleep(0.5)

    fallback = OUTPUT.with_name(
        f"onnx_optimization_backup_{timestamp}.json"
    )

    try:

        temporary.replace(fallback)

        print(
            "WARNING: Main result file is locked."
        )

        print(
            "Results preserved at:",
            fallback,
            flush=True,
        )

        return fallback

    except OSError:

        print(
            "Results preserved in temporary file:",
            temporary,
            flush=True,
        )

        return temporary


def benchmark(
    runtime,
    dataset,
    backend,
    batch_size,
):

    runtime.batch_size = batch_size

    pipeline = AtomicAuditPipeline(

        runtime=runtime,

        threshold=THRESHOLD,

        margin=0.0,
    )

    calls = [

        make_call(
            example["text"],
            index,
        )

        for index, example
        in enumerate(dataset)
    ]

    print(

        f"\nBackend={backend} | "

        f"Threads={THREADS} | "

        f"Batch={batch_size}",

        flush=True,
    )

    # Warm-up outside measured workload.

    for i, call in enumerate(calls[:3]):

        started = perf_counter()

        pipeline.audit(call)

        elapsed = (
            perf_counter() - started
        ) * 1000

        print(

            f"Warm-up {i + 1}/3: "

            f"{elapsed:.2f} ms",

            flush=True,
        )

    tp = fp = tn = fn = 0

    latencies = []

    predictions = []

    expected_pairs = set()

    predicted_pairs = set()

    mistakes = []

    started = perf_counter()

    for index, call in enumerate(calls):

        before = perf_counter()

        result = pipeline.audit(call)

        latency = (

            perf_counter() - before

        ) * 1000

        latencies.append(latency)

        expected = dataset[index]["policy"]

        findings = {

            violation.policy_id

            for violation
            in result.violations
        }

        predictions.append({

            "index": index,

            "policies": sorted(findings),

            "status": result.status.value,
        })

        if expected:

            expected_pairs.add(
                (index, expected)
            )

        for policy in findings:

            predicted_pairs.add(
                (index, policy)
            )

        if expected and findings:

            tp += 1

        elif expected and not findings:

            fn += 1

        elif not expected and findings:

            fp += 1

        else:

            tn += 1

        expected_findings = (

            {expected}

            if expected

            else set()
        )

        if findings != expected_findings:

            mistakes.append({

                "text": dataset[index]["text"],

                "expected": expected,

                "predicted": sorted(findings),

                "status": result.status.value,
            })

        completed = index + 1

        if (

            completed % 4 == 0

            or completed == len(calls)
        ):

            elapsed = (
                perf_counter() - started
            )

            print(

                f"[{completed}/{len(calls)}] "

                f"Latency={latency:.2f} ms | "

                f"Rate={completed / elapsed:.3f}/s",

                flush=True,
            )

    duration = perf_counter() - started

    precision = divide(
        tp,
        tp + fp,
    )

    recall = divide(
        tp,
        tp + fn,
    )

    f1 = divide(

        2 * precision * recall,

        precision + recall,
    )

    policy_f1 = divide(

        2 * len(
            expected_pairs
            & predicted_pairs
        ),

        len(expected_pairs)
        + len(predicted_pairs),
    )

    throughput = divide(
        len(dataset),
        duration,
    )

    return {

        "backend": backend,

        "threads": THREADS,

        "batch_size": batch_size,

        "threshold": THRESHOLD,

        "examples": len(dataset),

        "duration_seconds": round(
            duration, 4
        ),

        "throughput": round(
            throughput, 4
        ),

        "p50_ms": round(

            statistics.median(latencies),

            4,
        ),

        "p95_ms": round(

            percentile(
                latencies,
                0.95,
            ),

            4,
        ),

        "p99_ms": round(

            percentile(
                latencies,
                0.99,
            ),

            4,
        ),

        "precision": round(
            precision, 4
        ),

        "recall": round(
            recall, 4
        ),

        "f1": round(
            f1, 4
        ),

        "policy_f1": round(
            policy_f1, 4
        ),

        "accuracy": round(

            divide(
                tp + tn,
                len(dataset),
            ),

            4,
        ),

        "TP": tp,

        "FP": fp,

        "TN": tn,

        "FN": fn,

        "daily_capacity_estimate": round(

            throughput * 86400
        ),

        "workload_headroom": round(

            throughput
            / (100000 / 86400),

            4,
        ),

        "estimated_100k_hours": round(

            divide(
                100000,
                throughput * 3600,
            ),

            4,
        ),

        "predictions": predictions,

        "mistakes": mistakes,
    }


def compare_predictions(
    reference,
    candidate,
):

    reference_predictions = (
        reference["predictions"]
    )

    candidate_predictions = (
        candidate["predictions"]
    )

    differences = []

    if len(reference_predictions) != len(
        candidate_predictions
    ):

        differences.append({

            "error": (
                "Prediction count mismatch"
            ),

            "reference_count": len(
                reference_predictions
            ),

            "candidate_count": len(
                candidate_predictions
            ),
        })

    for expected, actual in zip(

        reference_predictions,

        candidate_predictions,
    ):

        if expected != actual:

            differences.append({

                "reference": expected,

                "onnx": actual,
            })

    candidate["prediction_parity"] = (
        not differences
    )

    candidate["prediction_differences"] = (
        differences
    )

    return candidate


def print_summary(results):

    print("\n" + "=" * 115)

    print("ONNX OPTIMIZATION SUMMARY")

    print("=" * 115)

    if not results:

        print(
            "No completed configurations."
        )

        return

    print(

        f"{'Backend':<12}"

        f"{'Batch':<8}"

        f"{'Calls/s':<12}"

        f"{'Precision':<12}"

        f"{'Recall':<10}"

        f"{'F1':<10}"

        f"{'Policy F1':<12}"

        f"{'P95 ms':<12}"

        f"{'Parity':<10}"
    )

    for result in results:

        print(

            f"{result['backend']:<12}"

            f"{result['batch_size']:<8}"

            f"{result['throughput']:<12.4f}"

            f"{result['precision']:<12.4f}"

            f"{result['recall']:<10.4f}"

            f"{result['f1']:<10.4f}"

            f"{result['policy_f1']:<12.4f}"

            f"{result['p95_ms']:<12.2f}"

            f"{result.get('prediction_parity', 'REF')}"
        )

    baseline = next(

        (

            result

            for result in results

            if result["backend"] == "PyTorch"
        ),

        None,
    )

    candidates = [

        result

        for result in results

        if result["backend"] == "ONNX"

        and result.get(
            "prediction_parity"
        ) is True
    ]

    if not candidates:

        print(

            "\nNo ONNX configuration "

            "with verified prediction parity."
        )

        return

    best = max(

        candidates,

        key=lambda r: r["throughput"],
    )

    print("\n" + "-" * 75)

    print(
        "BEST PARITY-PRESERVING ONNX CONFIG"
    )

    print("-" * 75)

    print(
        "Backend: ONNX Runtime"
    )

    print(
        "CPU threads:",
        best["threads"],
    )

    print(
        "Batch size:",
        best["batch_size"],
    )

    print(
        "Threshold:",
        best["threshold"],
    )

    print(
        "Throughput:",
        best["throughput"],
        "calls/sec",
    )

    if baseline is not None:

        speedup = divide(

            best["throughput"],

            baseline["throughput"],
        )

        print(
            "Speedup:",
            round(speedup, 3),
            "x",
        )

    print(
        "Precision:",
        best["precision"],
    )

    print(
        "Recall:",
        best["recall"],
    )

    print(
        "F1-score:",
        best["f1"],
    )

    print(
        "Policy F1:",
        best["policy_f1"],
    )

    print(
        "P50 latency:",
        best["p50_ms"],
        "ms",
    )

    print(
        "P95 latency:",
        best["p95_ms"],
        "ms",
    )

    print(
        "Prediction parity:",
        best["prediction_parity"],
    )

    print(
        "False positives:",
        best["FP"],
    )

    print(
        "False negatives:",
        best["FN"],
    )

    print(

        "Daily capacity estimate:",

        best["daily_capacity_estimate"],

        "calls/day",
    )

    print(

        "Workload headroom:",

        best["workload_headroom"],

        "x",
    )

    estimated_hours = divide(

        100000,

        best["throughput"] * 3600,
    )

    print(

        "Estimated 100K processing time:",

        round(estimated_hours, 2),

        "hours",
    )

    print("-" * 75)

    print(

        "Capacity figures are extrapolations "

        "from the measured synthetic workload."
    )


def recover_summary():

    candidates = []

    if OUTPUT.exists():

        candidates.append(OUTPUT)

    candidates.extend(

        OUTPUT.parent.glob(
            "onnx_optimization_backup_*.json"
        )
    )

    candidates.extend(

        OUTPUT.parent.glob(
            "onnx_optimization*.tmp"
        )
    )

    if not candidates:

        raise FileNotFoundError(

            "No saved ONNX benchmark "
            "results found."
        )

    valid_reports = []

    for path in candidates:

        try:

            results = json.loads(

                path.read_text(
                    encoding="utf-8"
                )
            )

            if (

                isinstance(results, list)

                and results

                and all(

                    isinstance(item, dict)

                    and "backend" in item

                    and "throughput" in item

                    and "batch_size" in item

                    and "predictions" in item

                    for item in results
                )
            ):

                valid_reports.append(
                    (path, results)
                )

        except (
            OSError,
            json.JSONDecodeError,
        ):

            continue

    if not valid_reports:

        raise RuntimeError(

            "No valid benchmark report "
            "could be recovered."
        )

    selected_path, results = max(

        valid_reports,

        key=lambda item: (

            len(item[1]),

            item[0].stat().st_mtime,
        ),
    )

    print("=" * 80)

    print(
        "RECOVERING EXISTING BENCHMARK RESULTS"
    )

    print("=" * 80)

    print(
        "Source:",
        selected_path,
    )

    print(
        "Completed configurations:",
        len(results),
    )

    print(
        "No model inference will be executed."
    )

    print_summary(results)


def main():

    parser = argparse.ArgumentParser(

        description=(
            "VoiceGuard X ONNX "
            "optimization benchmark"
        )
    )

    parser.add_argument(

        "--summary-only",

        action="store_true",

        help=(

            "Recover saved results without "
            "executing inference"
        ),
    )

    args = parser.parse_args()

    if args.summary_only:

        recover_summary()

        return

    print("=" * 80)

    print(
        "VOICEGUARD X - ONNX OPTIMIZATION LAB"
    )

    print("=" * 80)

    dataset = json.loads(

        Path(

            "src/data/language_final_test.json"

        ).read_text(

            encoding="utf-8"
        )
    )

    if not dataset:

        raise ValueError(
            "Empty evaluation dataset"
        )

    results = []

    original_threads = (
        torch.get_num_threads()
    )

    torch.set_num_threads(THREADS)

    try:

        print(

            "Loading PyTorch reference model...",

            flush=True,
        )

        reference_runtime = get_runtime()

        baseline = benchmark(

            reference_runtime,

            dataset,

            backend="PyTorch",

            batch_size=8,
        )

        results.append(baseline)

        save_results(results)

        print(

            "\nLoading ONNX Runtime...",

            flush=True,
        )

        runtime = ONNXRuntime(

            threads=THREADS,

            batch_size=8,
        )

        for batch_size in BATCH_SIZES:

            result = benchmark(

                runtime,

                dataset,

                backend="ONNX",

                batch_size=batch_size,
            )

            result = compare_predictions(

                baseline,

                result,
            )

            results.append(result)

            save_results(results)

            print(

                "Prediction parity:",

                result["prediction_parity"],

                flush=True,
            )

    except KeyboardInterrupt:

        print(

            "\nBenchmark interrupted. "

            "Completed configurations "

            "have been preserved.",

            flush=True,
        )

    finally:

        torch.set_num_threads(
            original_threads
        )

        # No redundant final save.
        # Each completed configuration
        # has already been saved.

        print_summary(results)


if __name__ == "__main__":

    main()
