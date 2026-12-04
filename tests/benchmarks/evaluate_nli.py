
import json

from pathlib import Path
from time import perf_counter
from collections import Counter

from src.core.schemas import (
    EventType,
    Speaker,
)

from src.simulation.call_generator import (
    CallGenerator,
)

from src.processing.nli_pipeline import (
    NLIAuditPipeline,
)


def make_call(text, index):

    call = CallGenerator(
        seed=100 + index
    ).generate(
        "safe_conversation"
    )

    call.call_id = f"nli-eval-{index}"

    for event in reversed(call.events):

        if (
            event.speaker == Speaker.AGENT
            and event.event_type == EventType.MESSAGE
        ):

            event.text = text
            break

    return call


def divide(a, b):

    return a / b if b else 0.0


def evaluate(pipeline, dataset):

    matrix = Counter()

    mistakes = []

    expected_pairs = set()
    predicted_pairs = set()

    started = perf_counter()

    for index, example in enumerate(dataset):

        call = make_call(
            example["text"],
            index,
        )

        result = pipeline.audit(call)

        expected = example["policy"]

        findings = {

            v.policy_id
            for v in result.violations
        }

        actual = expected is not None

        predicted = bool(findings)

        if actual and predicted:
            matrix["TP"] += 1

        elif actual and not predicted:
            matrix["FN"] += 1

        elif not actual and predicted:
            matrix["FP"] += 1

        else:
            matrix["TN"] += 1

        if expected is not None:

            expected_pairs.add(
                (index, expected)
            )

        for finding in findings:

            predicted_pairs.add(
                (index, finding)
            )

        if findings != (
            {expected} if expected else set()
        ):

            mistakes.append({

                "text": example["text"],

                "expected": expected,

                "predicted": sorted(findings),

                "status": result.status.value,
            })

        print(

            f"[{index + 1}/{len(dataset)}] "

            f"{result.status.value:<6} "

            f"{result.processing_time_ms:.2f} ms",

            flush=True,
        )

    elapsed = perf_counter() - started

    tp = matrix["TP"]
    fp = matrix["FP"]
    fn = matrix["FN"]
    tn = matrix["TN"]

    precision = divide(tp, tp + fp)
    recall = divide(tp, tp + fn)

    correct_pairs = len(
        expected_pairs & predicted_pairs
    )

    return {

        "mode": "v3_nli_hybrid",

        "examples": len(dataset),

        "precision": round(precision, 4),

        "recall": round(recall, 4),

        "f1": round(

            divide(
                2 * precision * recall,
                precision + recall,
            ),

            4,
        ),

        "accuracy": round(

            divide(tp + tn, len(dataset)),

            4,
        ),

        "policy_f1": round(

            divide(
                2 * correct_pairs,
                len(expected_pairs)
                + len(predicted_pairs),
            ),

            4,
        ),

        "confusion_matrix": {

            "TP": tp,

            "FP": fp,

            "TN": tn,

            "FN": fn,
        },

        "duration_seconds": round(
            elapsed, 4
        ),

        "calls_per_second": round(

            len(dataset) / elapsed,

            4,
        ),

        "mistakes": mistakes,
    }


def main():

    dataset = json.loads(

        Path(
            "src/data/language_holdout.json"
        ).read_text(
            encoding="utf-8"
        )
    )

    print("Loading transformer...")

    pipeline = NLIAuditPipeline()

    print("Transformer ready.")

    result = evaluate(
        pipeline,
        dataset,
    )

    print("\nV3 EVALUATION RESULTS")

    print(
        json.dumps(
            result,
            indent=2,
        )
    )

    output = Path(
        "tests/results/nli_v3_experiment.json"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(

        json.dumps(
            result,
            indent=2,
        ),

        encoding="utf-8",
    )

    print("\nCache statistics:")

    print(
        pipeline.nli.runtime.cache_info()
    )

    print("\nReport saved:", output)


if __name__ == "__main__":

    main()
