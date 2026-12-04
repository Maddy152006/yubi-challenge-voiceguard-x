
import json
import statistics

from pathlib import Path
from time import perf_counter

import torch

from src.detection.nli_detector import get_runtime

from src.processing.atomic_pipeline import (
    AtomicAuditPipeline,
)

from tests.benchmarks.evaluate_nli import make_call


OUTPUT_PATH = Path(
    "tests/results/nli_optimization_fp32.json"
)

THREAD_CONFIGS = [1, 2, 4]

THRESHOLDS = [0.75, 0.85]


def percentile(values, p):

    if not values:
        return 0.0

    ordered = sorted(values)

    index = round(
        (len(ordered) - 1) * p
    )

    return ordered[index]


def save_results(results):

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = OUTPUT_PATH.with_suffix(
        ".tmp"
    )

    temporary_path.write_text(

        json.dumps(
            results,
            indent=2,
        ),

        encoding="utf-8",
    )

    temporary_path.replace(OUTPUT_PATH)

    print(
        f"Progress saved: {OUTPUT_PATH}",
        flush=True,
    )


def benchmark(
    runtime,
    dataset,
    threads,
    threshold,
):

    torch.set_num_threads(threads)

    pipeline = AtomicAuditPipeline(

        runtime=runtime,

        threshold=threshold,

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
        "Starting warm-up...",
        flush=True,
    )

    for index, call in enumerate(calls[:3]):

        begin = perf_counter()

        pipeline.audit(call)

        elapsed = (
            perf_counter() - begin
        ) * 1000

        print(

            f"Warm-up {index + 1}/3: "
            f"{elapsed:.2f} ms",

            flush=True,
        )

    print(
        "Warm-up complete.",
        flush=True,
    )

    latencies = []

    tp = fp = tn = fn = 0

    expected_pairs = set()

    predicted_pairs = set()

    mistakes = []

    started = perf_counter()

    for index, call in enumerate(calls):

        begin = perf_counter()

        result = pipeline.audit(call)

        latency = (
            perf_counter() - begin
        ) * 1000

        latencies.append(latency)

        expected = dataset[index]["policy"]

        findings = {

            violation.policy_id

            for violation
            in result.violations
        }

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

            current_rate = (
                completed / elapsed
            )

            print(

                f"[{completed}/{len(calls)}] "

                f"Last latency={latency:.2f} ms | "

                f"Throughput={current_rate:.3f}/s | "

                f"Elapsed={elapsed:.2f}s",

                flush=True,
            )

    duration = perf_counter() - started

    precision = (

        tp / (tp + fp)

        if tp + fp

        else 0.0
    )

    recall = (

        tp / (tp + fn)

        if tp + fn

        else 0.0
    )

    f1 = (

        2 * precision * recall
        / (precision + recall)

        if precision + recall

        else 0.0
    )

    denominator = (

        len(expected_pairs)

        + len(predicted_pairs)
    )

    policy_f1 = (

        2 * len(
            expected_pairs
            & predicted_pairs
        )

        / denominator

        if denominator

        else 0.0
    )

    accuracy = (
        (tp + tn) / len(dataset)
    )

    return {

        "backend": "FP32",

        "threads": threads,

        "threshold": threshold,

        "examples": len(dataset),

        "duration_seconds": round(
            duration, 4
        ),

        "throughput": round(
            len(dataset) / duration,
            4,
        ),

        "p50_ms": round(
            statistics.median(latencies),
            4,
        ),

        "p95_ms": round(
            percentile(latencies, 0.95),
            4,
        ),

        "p99_ms": round(
            percentile(latencies, 0.99),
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

        "accuracy": round(
            accuracy, 4
        ),

        "policy_f1": round(
            policy_f1, 4
        ),

        "TP": tp,

        "FP": fp,

        "TN": tn,

        "FN": fn,

        "daily_capacity_estimate": round(

            len(dataset)
            / duration
            * 86400

        ),

        "workload_headroom": round(

            (
                len(dataset) / duration
            )

            / (100000 / 86400),

            4,
        ),

        "mistakes": mistakes,
    }


def print_summary(results):

    print("\n" + "=" * 100)

    print("OPTIMIZATION SUMMARY")

    print("=" * 100)

    print(

        f"{'Backend':<9}"

        f"{'Threads':<9}"

        f"{'Threshold':<12}"

        f"{'Calls/s':<12}"

        f"{'Precision':<12}"

        f"{'Recall':<10}"

        f"{'F1':<10}"

        f"{'Policy F1':<12}"

        f"{'P95 ms':<12}"
    )

    ordered = sorted(

        results,

        key=lambda r: r["throughput"],

        reverse=True,
    )

    for result in ordered:

        print(

            f"{result['backend']:<9}"

            f"{result['threads']:<9}"

            f"{result['threshold']:<12.2f}"

            f"{result['throughput']:<12.4f}"

            f"{result['precision']:<12.4f}"

            f"{result['recall']:<10.4f}"

            f"{result['f1']:<10.4f}"

            f"{result['policy_f1']:<12.4f}"

            f"{result['p95_ms']:<12.2f}"
        )

    if not results:

        print(
            "\nNo completed configurations."
        )

        return

    fastest = max(

        results,

        key=lambda r: r["throughput"],
    )

    most_accurate = max(

        results,

        key=lambda r: (

            r["policy_f1"],

            r["recall"],

            r["precision"],
        ),
    )

    print("\nFASTEST CONFIGURATION")

    print(

        f"Threads: {fastest['threads']} | "

        f"Threshold: {fastest['threshold']} | "

        f"Throughput: "
        f"{fastest['throughput']:.4f} calls/s"
    )

    print("\nBEST DETECTION CONFIGURATION")

    print(

        f"Threads: "
        f"{most_accurate['threads']} | "

        f"Threshold: "
        f"{most_accurate['threshold']} | "

        f"Recall: "
        f"{most_accurate['recall']:.4f} | "

        f"F1: "
        f"{most_accurate['f1']:.4f} | "

        f"Policy F1: "
        f"{most_accurate['policy_f1']:.4f}"
    )


def main():

    print("=" * 80)

    print(
        "VOICEGUARD X - FP32 OPTIMIZATION LAB"
    )

    print("=" * 80)

    print(
        "INT8 quantization disabled."
    )

    dataset = json.loads(

        Path(
            "src/data/language_final_test.json"
        ).read_text(
            encoding="utf-8"
        )
    )

    if not dataset:

        raise ValueError(
            "Evaluation dataset is empty."
        )

    print(
        f"Evaluation examples: {len(dataset)}"
    )

    print(
        "Loading transformer...",
        flush=True,
    )

    runtime = get_runtime()

    print(
        "Transformer ready.",
        flush=True,
    )

    print(
        f"PyTorch version: {torch.__version__}"
    )

    results = []

    errors = []

    total_configs = (

        len(THREAD_CONFIGS)

        * len(THRESHOLDS)
    )

    config_number = 0

    original_threads = (
        torch.get_num_threads()
    )

    try:

        for threads in THREAD_CONFIGS:

            for threshold in THRESHOLDS:

                config_number += 1

                print("\n" + "=" * 80)

                print(

                    f"Configuration "
                    f"{config_number}/{total_configs}"

                    f" | Backend=FP32"

                    f" | Threads={threads}"

                    f" | Threshold={threshold}",

                    flush=True,
                )

                print("=" * 80)

                try:

                    result = benchmark(

                        runtime,

                        dataset,

                        threads,

                        threshold,
                    )

                    results.append(result)

                    printable = {

                        key: value

                        for key, value
                        in result.items()

                        if key != "mistakes"
                    }

                    print(

                        json.dumps(
                            printable,
                            indent=2,
                        ),

                        flush=True,
                    )

                    save_results(results)

                except Exception as error:

                    errors.append({

                        "threads": threads,

                        "threshold": threshold,

                        "error": repr(error),
                    })

                    print(

                        "Configuration failed:",

                        repr(error),

                        flush=True,
                    )

    except KeyboardInterrupt:

        print(
            "\nBenchmark stopped by user.",
            flush=True,
        )

        print(
            "Preserving completed results.",
            flush=True,
        )

    finally:

        torch.set_num_threads(
            original_threads
        )

        save_results(results)

        print_summary(results)

        if errors:

            print("\nCONFIGURATION ERRORS")

            print(
                json.dumps(
                    errors,
                    indent=2,
                )
            )

        print(
            "\nReport saved:",
            OUTPUT_PATH,
        )

    if not results:

        raise SystemExit(
            "No successful configurations."
        )


if __name__ == "__main__":

    main()
