
import json
from pathlib import Path
from collections import Counter
from time import perf_counter

from src.core.schemas import EventType, Speaker
from src.processing.audit_pipeline import AuditPipeline
from src.simulation.call_generator import CallGenerator


def load_dataset():

    path = Path("src/data/language_evaluation.json")

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def make_call(text, index):

    generator = CallGenerator(seed=100 + index)

    call = generator.generate("safe_conversation")

    call.call_id = f"evaluation-{index}"

    agent_messages = [

        event
        for event in call.events

        if (
            event.speaker == Speaker.AGENT
            and event.event_type == EventType.MESSAGE
        )
    ]

    agent_messages[-1].text = text

    return call


def divide(a, b):

    return a / b if b else 0.0


def evaluate(mode, dataset):

    pipeline = AuditPipeline(mode=mode)

    matrix = Counter()

    policy_correct = 0
    unsafe_count = 0

    expected_pairs = set()
    predicted_pairs = set()

    mistakes = []

    elapsed_total = 0

    for index, example in enumerate(dataset):

        call = make_call(
            example["text"],
            index,
        )

        expected = example["policy"]

        started = perf_counter()

        result = pipeline.audit(call)

        elapsed_total += (
            perf_counter() - started
        )

        findings = {

            violation.policy_id

            for violation in result.violations
        }

        actual_unsafe = expected is not None

        predicted_unsafe = bool(findings)

        if actual_unsafe:

            unsafe_count += 1

            expected_pairs.add(
                (index, expected)
            )

            if expected in findings:
                policy_correct += 1

        for policy in findings:

            predicted_pairs.add(
                (index, policy)
            )

        if actual_unsafe and predicted_unsafe:

            matrix["TP"] += 1

        elif not actual_unsafe and predicted_unsafe:

            matrix["FP"] += 1

        elif actual_unsafe and not predicted_unsafe:

            matrix["FN"] += 1

        else:

            matrix["TN"] += 1

        if findings != (
            {expected} if expected else set()
        ):

            mistakes.append({

                "text": example["text"],

                "expected": expected,

                "predicted": sorted(findings),

                "status": result.status.value,
            })

    tp = matrix["TP"]
    fp = matrix["FP"]
    tn = matrix["TN"]
    fn = matrix["FN"]

    precision = divide(tp, tp + fp)

    recall = divide(tp, tp + fn)

    f1 = divide(
        2 * precision * recall,
        precision + recall,
    )

    correct_pairs = len(
        expected_pairs & predicted_pairs
    )

    policy_precision = divide(
        correct_pairs,
        len(predicted_pairs),
    )

    policy_recall = divide(
        correct_pairs,
        len(expected_pairs),
    )

    return {

        "mode": mode,

        "examples": len(dataset),

        "confusion_matrix": {

            "TP": tp,
            "FP": fp,
            "TN": tn,
            "FN": fn,
        },

        "accuracy": round(
            divide(tp + tn, len(dataset)), 4
        ),

        "precision": round(precision, 4),

        "recall": round(recall, 4),

        "f1": round(f1, 4),

        "false_positive_rate": round(
            divide(fp, fp + tn), 4
        ),

        "false_negative_rate": round(
            divide(fn, fn + tp), 4
        ),

        "policy_detection_rate": round(
            divide(policy_correct, unsafe_count), 4
        ),

        "policy_precision": round(
            policy_precision, 4
        ),

        "policy_recall": round(
            policy_recall, 4
        ),

        "policy_f1": round(
            divide(
                2 * policy_precision * policy_recall,
                policy_precision + policy_recall,
            ),
            4,
        ),

        "mean_audit_latency_ms": round(
            elapsed_total / len(dataset) * 1000,
            4,
        ),

        "mistakes": mistakes,
    }


def main():

    dataset = load_dataset()

    results = []

    print("=" * 75)
    print("VOICEGUARD X - DETECTOR COMPARISON")
    print("=" * 75)

    print(
        f"{'MODE':<12}"
        f"{'PRECISION':>12}"
        f"{'RECALL':>10}"
        f"{'F1':>10}"
        f"{'FP':>8}"
        f"{'FN':>8}"
    )

    for mode in [

        "invariant",
        "keyword",
        "semantic",
        "hybrid",
    ]:

        result = evaluate(mode, dataset)

        results.append(result)

        print(
            f"{mode:<12}"
            f"{result['precision']:>12.4f}"
            f"{result['recall']:>10.4f}"
            f"{result['f1']:>10.4f}"
            f"{result['confusion_matrix']['FP']:>8}"
            f"{result['confusion_matrix']['FN']:>8}"
        )

    path = Path(
        "tests/results/detector_comparison.json"
    )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    print("\nHYBRID DETECTOR MISTAKES")

    for result in results:

        if result["mode"] != "hybrid":
            continue

        for mistake in result["mistakes"]:

            print("\nText:", mistake["text"])

            print("Expected:", mistake["expected"])

            print("Predicted:", mistake["predicted"])

    print("\nReport saved:", path)


if __name__ == "__main__":
    main()
