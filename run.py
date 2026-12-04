
import argparse
import json
import uuid
from pathlib import Path
from src.core.schemas import CallRecord
from src.processing.onnx_service import ONNXAuditService

from time import perf_counter

from src.simulation.call_generator import (
    CallGenerator,
)

from src.processing.worker_pool import (
    AuditWorkerPool,
)

from src.storage.database import (
    AuditDatabase,
)


def main():

    parser = argparse.ArgumentParser(
        description=(
            "VoiceGuard X Safety Audit Engine"
        )
    )

    parser.add_argument(
        "--calls",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--mode",
        choices=[
            "invariant",
            "keyword",
            "semantic",
            "hybrid",
            "onnx",
        ],
        default="hybrid",
    )

    parser.add_argument(
        "--database",
        default="data/voiceguard.db",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--no-storage",
        action="store_true",
    )

    parser.add_argument("--input", type=Path, help="JSONL CallRecord input; overrides generated calls")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    if args.calls < 1:
        parser.error("--calls must be positive")

    if args.workers < 1:
        parser.error("--workers must be positive")

    generator = CallGenerator(
        seed=args.seed
    )

    database = (

        None

        if args.no_storage

        else AuditDatabase(
            args.database
        )
    )

    if not 1 <= args.batch_size <= 8:
        parser.error("--batch-size must be 1..8")
    pool = ONNXAuditService(database=database, batch_size=args.batch_size) if args.mode == "onnx" else AuditWorkerPool(

        workers=args.workers,

        mode=args.mode,

        database=database,
    )

    run_id = uuid.uuid4().hex[:12]

    def calls():
        if args.input:
            with args.input.open(encoding="utf-8-sig") as file:
                for line in file:
                    if line.strip():
                        try:
                            yield json.loads(line)
                        except json.JSONDecodeError:
                            yield {"invalid_jsonl": True}
            return

        for _ in range(args.calls):

            call = generator.generate()

            call.call_id = (
                f"{run_id}-{call.call_id}"
            )

            yield call

    counts = {

        "PASS": 0,

        "REVIEW": 0,

        "FAIL": 0,

        "ERROR": 0,
    }

    duplicates = 0
    processed = 0

    print("=" * 60)
    print("VOICEGUARD X")
    print("AI Voice Agent Safety Verification Engine")
    print("=" * 60)

    print(f"Input: {args.input}" if args.input else f"Calls: {args.calls:,}")
    print(f"ONNX batch size: {args.batch_size}" if args.mode == "onnx" else f"Workers: {args.workers}")
    print(f"Detection mode: {args.mode}")

    print(
        "Storage:",
        "Disabled"
        if database is None
        else str(database.path),
    )

    print("-" * 60)

    started = perf_counter()

    for outcome in pool.process_stream(calls()):

        processed += 1

        if outcome.error is not None:

            counts["ERROR"] += 1

            if counts["ERROR"] <= 3:

                print(
                    "Processing error:",
                    outcome.error,
                )

        else:

            counts[
                outcome.result.status.value
            ] += 1

        if outcome.duplicate:

            duplicates += 1

        if processed % 1000 == 0:

            print(
                f"Processed "
                f"{processed:,}/{args.calls:,}"
            )

    elapsed = perf_counter() - started

    summary = {

        "calls_processed": processed,

        "successful_audits":
            processed - counts["ERROR"],

        "workers": 1 if args.mode == "onnx" else args.workers,

        "mode": args.mode,

        "duration_seconds":
            round(elapsed, 3),

        "attempts_per_second":
            round(processed / elapsed, 2),

        "successful_audits_per_second":
            round(
                (processed - counts["ERROR"])
                / elapsed,
                2,
            ),

        "peak_pending_tasks":
            pool.peak_pending,

        "duplicate_calls":
            duplicates,

        "classification":
            counts,
    }

    print("\nAUDIT EXECUTION SUMMARY")

    print(
        json.dumps(
            summary,
            indent=2,
        )
    )

    integrity_valid = True

    if database is not None:

        print("\nDATABASE SUMMARY")

        print(
            json.dumps(
                database.summary(),
                indent=2,
            )
        )

        print("\nAUDIT CHAIN VERIFICATION")

        integrity = database.verify_integrity()

        print(
            json.dumps(
                integrity,
                indent=2,
            )
        )

        integrity_valid = integrity["valid"]

        print("\nCURRENT CHECKPOINT")

        print(
            json.dumps(
                database.checkpoint(),
                indent=2,
            )
        )

    if processed == 0 or counts["ERROR"] or not integrity_valid:

        raise SystemExit(1)


if __name__ == "__main__":

    main()
