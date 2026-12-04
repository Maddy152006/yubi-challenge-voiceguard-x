
import json
import statistics

from pathlib import Path
from time import perf_counter

from tests.benchmarks.evaluate_nli import make_call

from src.detection.onnx_runtime import (
    ONNXRuntime,
)

from src.processing.atomic_pipeline import (
    AtomicAuditPipeline,
)

from src.processing.batch_pipeline import (
    BatchedAuditPipeline,
)


def signature(result):

    return {

        "call_id": result.call_id,

        "status": result.status.value,

        "violations": sorted(

            (
                v.policy_id,
                v.event_id,
                v.detector,
            )

            for v in result.violations
        ),
    }


def save_report(results):

    output = Path(
        "tests/results/batch_optimization.json"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(

        json.dumps(results, indent=2),

        encoding="utf-8",
    )


def main():

    print("=" * 75)

    print(
        "VOICEGUARD X - CROSS-CALL BATCHING LAB"
    )

    print("=" * 75)

    dataset = json.loads(

        Path(
            "src/data/language_final_test.json"
        ).read_text(encoding="utf-8")
    )

    calls = [

        make_call(example["text"], index)

        for index, example in enumerate(dataset)
    ]

    print(
        "Loading ONNX Runtime...",
        flush=True,
    )

    runtime = ONNXRuntime(
        threads=4,
        batch_size=8,
    )

    baseline = AtomicAuditPipeline(

        runtime=runtime,

        threshold=0.75,

        margin=0.0,
    )

    results = []

    print(
        "\nSequential reference",
        flush=True,
    )

    baseline.audit(calls[0])

    started = perf_counter()

    reference = []

    for index, call in enumerate(calls):

        reference.append(
            baseline.audit(call)
        )

        if (index + 1) % 4 == 0:

            print(

                f"Reference: "
                f"{index + 1}/{len(calls)}",

                flush=True,
            )

    duration = perf_counter() - started

    baseline_rate = len(calls) / duration

    results.append({

        "mode": "sequential",

        "call_batch_size": 1,

        "hypothesis_batch_size": 8,

        "throughput": baseline_rate,

        "duration_seconds": duration,

        "prediction_parity": True,
    })

    save_report(results)

    expected = [

        signature(result)

        for result in reference
    ]

    print(
        f"Reference throughput: "
        f"{baseline_rate:.4f}/s"
    )

    for call_batch_size in [4, 8]:

        for hypothesis_batch_size in [8, 32]:

            print(

                f"\nCall batch={call_batch_size} | "

                f"Hypothesis batch="
                f"{hypothesis_batch_size}",

                flush=True,
            )

            pipeline = BatchedAuditPipeline(

                runtime=runtime,

                threshold=0.75,

                margin=0.0,

                batch_size=hypothesis_batch_size,
            )

            pipeline.audit_batch(
                calls[:call_batch_size]
            )

            observed = []

            batch_latencies = []

            started = perf_counter()

            for start in range(
                0,
                len(calls),
                call_batch_size,
            ):

                batch = calls[
                    start:start + call_batch_size
                ]

                begin = perf_counter()

                batch_results = (
                    pipeline.audit_batch(batch)
                )

                observed.extend(batch_results)

                batch_latencies.append(

                    (perf_counter() - begin)
                    * 1000
                )

                print(

                    f"Processed "
                    f"{len(observed)}/{len(calls)}",

                    flush=True,
                )

            duration = (
                perf_counter() - started
            )

            actual = [

                signature(result)

                for result in observed
            ]

            parity = actual == expected

            throughput = (
                len(observed) / duration
            )

            result = {

                "mode": "batched",

                "call_batch_size":
                    call_batch_size,

                "hypothesis_batch_size":
                    hypothesis_batch_size,

                "throughput": round(
                    throughput,
                    4,
                ),

                "duration_seconds": round(
                    duration,
                    4,
                ),

                "speedup": round(

                    throughput / baseline_rate,

                    4,
                ),

                "median_batch_latency_ms": round(

                    statistics.median(
                        batch_latencies
                    ),

                    4,
                ),

                "prediction_parity": parity,
            }

            results.append(result)

            save_report(results)

            print(
                json.dumps(result, indent=2),
                flush=True,
            )

    print("\n" + "=" * 90)

    print("CROSS-CALL BATCHING SUMMARY")

    print("=" * 90)

    print(

        f"{'Mode':<14}"

        f"{'Call batch':<14}"

        f"{'Hyp. batch':<14}"

        f"{'Calls/s':<14}"

        f"{'Parity':<12}"
    )

    for result in results:

        print(

            f"{result['mode']:<14}"

            f"{result['call_batch_size']:<14}"

            f"{result['hypothesis_batch_size']:<14}"

            f"{result['throughput']:<14.4f}"

            f"{result['prediction_parity']}"
        )

    candidates = [

        result

        for result in results

        if result["prediction_parity"]
    ]

    best = max(

        candidates,

        key=lambda item: item["throughput"],
    )

    print("\nFASTEST VALID CONFIGURATION")

    print(
        json.dumps(best, indent=2)
    )

    print(

        "\nReport saved: "

        "tests/results/batch_optimization.json"
    )


if __name__ == "__main__":

    main()
