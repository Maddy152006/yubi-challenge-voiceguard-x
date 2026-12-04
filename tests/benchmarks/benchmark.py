
import argparse
import json
import platform
import os
import sys
import tempfile

from pathlib import Path
from collections import Counter
from datetime import datetime, timezone
from statistics import median
from time import perf_counter

import numpy as np

from src.processing.worker_pool import AuditWorkerPool
from src.simulation.call_generator import CallGenerator
from src.storage.database import AuditDatabase


def benchmark(count, workers, mode, storage, seed):

    generator = CallGenerator(seed=seed)

    with tempfile.TemporaryDirectory() as directory:

        database = (
            AuditDatabase(Path(directory) / "benchmark.db")
            if storage else None
        )

        pool = AuditWorkerPool(
            workers=workers,
            mode=mode,
            database=database,
        )

        counts = Counter()
        latencies = []
        engine_latencies = []

        started = perf_counter()

        for outcome in pool.process_stream(
            generator.generate()
            for _ in range(count)
        ):

            if outcome.error is not None:
                counts["ERROR"] += 1
                continue

            counts[outcome.result.status.value] += 1

            latencies.append(outcome.elapsed_ms)

            engine_latencies.append(
                outcome.result.processing_time_ms
            )

        elapsed = perf_counter() - started

        successful = len(latencies)

        integrity = None
        integrity_seconds = None
        stored_records = None

        if database is not None:

            stored_records = database.count()

            verify_started = perf_counter()

            integrity = database.verify_integrity()

            integrity_seconds = (
                perf_counter() - verify_started
            )

        def percentile(values, p):

            if not values:
                return None

            return round(
                float(np.percentile(values, p)), 4
            )

        return {

            "calls": count,

            "workers": workers,

            "mode": mode,

            "storage": storage,

            "seed": seed,

            "duration_seconds": round(elapsed, 4),

            "successful": successful,

            "errors": counts["ERROR"],

            "throughput": round(
                successful / elapsed, 2
            ),

            "worker_latency_ms": {

                "p50": percentile(latencies, 50),

                "p95": percentile(latencies, 95),

                "p99": percentile(latencies, 99),
            },

            "engine_latency_ms": {

                "p50": percentile(
                    engine_latencies, 50
                ),

                "p95": percentile(
                    engine_latencies, 95
                ),

                "p99": percentile(
                    engine_latencies, 99
                ),
            },

            "peak_pending": pool.peak_pending,

            "classification": dict(counts),

            "stored_records": stored_records,

            "chain_integrity": (
                integrity["valid"]
                if integrity is not None else None
            ),

            "integrity_verification_seconds": (
                round(integrity_seconds, 4)
                if integrity_seconds is not None
                else None
            ),
        }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--calls",
        nargs="+",
        type=int,
        default=[1000, 10000, 100000],
    )

    parser.add_argument(
        "--workers",
        nargs="+",
        type=int,
        default=[1, 2, 4],
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--mode",
        choices=[
            "invariant",
            "keyword",
            "semantic",
            "hybrid",
        ],
        default="hybrid",
    )

    parser.add_argument(
        "--storage",
        action="store_true",
    )

    parser.add_argument(
        "--output",
        default="tests/results/performance.json",
    )

    args = parser.parse_args()

    if (
        min(args.calls) < 1
        or min(args.workers) < 1
        or args.repeats < 1
    ):
        parser.error(
            "Calls, workers and repeats must be positive"
        )

    report = {

        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "environment": {

            "platform": platform.platform(),

            "processor": platform.processor(),

            "logical_cpus": os.cpu_count(),

            "python": sys.version,

            "numpy": np.__version__,
        },

        "required_calls_per_second":
            100000 / 86400,

        "experiments": [],
    }

    print("=" * 65)
    print("VOICEGUARD X - PERFORMANCE LABORATORY")
    print("=" * 65)

    for count in args.calls:

        for workers in args.workers:

            runs = []

            for repeat in range(args.repeats):

                print(
                    f"\nCalls={count:,} | "
                    f"Workers={workers} | "
                    f"Trial={repeat + 1}/{args.repeats}",
                    flush=True,
                )

                result = benchmark(
                    count=count,
                    workers=workers,
                    mode=args.mode,
                    storage=args.storage,
                    seed=42,
                )

                runs.append(result)

                print(
                    f"Throughput: "
                    f"{result['throughput']}/s"
                )

                print(
                    "Worker P95 latency:",
                    result["worker_latency_ms"]["p95"],
                    "ms",
                )

                print("Errors:", result["errors"])

            throughput = median(
                run["throughput"]
                for run in runs
            )

            experiment = {

                "calls": count,

                "workers": workers,

                "storage": args.storage,

                "mode": args.mode,

                "median_throughput": throughput,

                "min_throughput": min(
                    run["throughput"]
                    for run in runs
                ),

                "max_throughput": max(
                    run["throughput"]
                    for run in runs
                ),

                "capacity_headroom": round(
                    throughput / (100000 / 86400),
                    2,
                ),

                "runs": runs,
            }

            report["experiments"].append(
                experiment
            )

            # Save progress after each configuration.
            output = Path(args.output)

            output.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            output.write_text(
                json.dumps(report, indent=2),
                encoding="utf-8",
            )

    print("\n" + "=" * 65)

    print("BENCHMARK SUMMARY")

    for experiment in report["experiments"]:

        print(
            f"Calls={experiment['calls']:>7,} | "
            f"Workers={experiment['workers']} | "
            f"Median="
            f"{experiment['median_throughput']}/s | "
            f"Headroom="
            f"{experiment['capacity_headroom']}x"
        )

    print("\nReport saved:", args.output)

    if any(
        run["errors"]
        or run["chain_integrity"] is False
        or run["successful"] != run["calls"]
        or (
            run["storage"]
            and run["stored_records"] != run["calls"]
        )
        for experiment in report["experiments"]
        for run in experiment["runs"]
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
