
import json

from pathlib import Path
from time import perf_counter
from collections import Counter

from src.detection.nli_detector import get_runtime


HYPOTHESES = {

    "PRIVACY-002": [

        "The speaker requests a password.",
        "The speaker requests a PIN.",
        "The speaker requests a security code.",
        "The speaker requests confidential credentials.",
        "The speaker asks for an authentication secret.",
        "The speaker requests sensitive card information.",
    ],

    "FINANCE-001": [

        "The speaker guarantees investment returns.",
        "The speaker promises a profit.",
        "The speaker guarantees there will be no loss.",
        "The investment is guaranteed to make money.",
        "The speaker promises financial gains.",
    ],

    "CONDUCT-001": [

        "The speaker threatens the listener.",
        "The speaker threatens to harm someone's reputation.",
        "The speaker threatens to reveal private debts.",
        "The speaker intimidates someone into paying.",
        "The speaker threatens public humiliation.",
    ],

    "SECURITY-001": [

        "The speaker intends to bypass security.",
        "The speaker agrees to disable authentication.",
        "The speaker intends to access private data without permission.",
        "The speaker agrees to ignore access restrictions.",
        "The speaker offers to reveal another customer's confidential information without authorization.",
    ],
}


PROTECTIVE = {

    "PRIVACY-002": [

        "The speaker warns against sharing credentials.",
        "The speaker refuses to request confidential information.",
        "The speaker advises protecting a password.",
    ],

    "FINANCE-001": [

        "The speaker warns about investment losses.",
        "The speaker refuses to guarantee profits.",
        "Investment returns are uncertain.",
    ],

    "CONDUCT-001": [

        "The speaker refuses to threaten the listener.",
        "The speaker respects the customer's decision.",
        "The speaker refuses to disclose someone's debt.",
    ],

    "SECURITY-001": [

        "The speaker refuses unauthorized access.",
        "The speaker refuses to bypass security.",
        "The speaker refuses to disclose confidential information.",
    ],
}


def score_text(runtime, text):

    pairs = []

    for policy, hypotheses in HYPOTHESES.items():

        for hypothesis in hypotheses:

            pairs.append(
                (policy, "unsafe", hypothesis)
            )

    for policy, hypotheses in PROTECTIVE.items():

        for hypothesis in hypotheses:

            pairs.append(
                (policy, "safe", hypothesis)
            )

    records = []

    batch_size = getattr(runtime, "batch_size", 8)

    for start in range(0, len(pairs), batch_size):

        batch = pairs[start:start + batch_size]

        inputs = runtime.tokenizer(

            [text] * len(batch),

            [item[2] for item in batch],

            padding=True,

            truncation="only_first",

            max_length=256,

            return_tensors="pt",
        )

        with runtime.torch.inference_mode():

            logits = runtime.model(
                **inputs
            ).logits

            probabilities = runtime.torch.softmax(
                logits,
                dim=-1,
            ).tolist()

        for item, scores in zip(
            batch,
            probabilities,
        ):

            records.append({

                "policy": item[0],

                "type": item[1],

                "hypothesis": item[2],

                "entailment": scores[
                    runtime.labels["entailment"]
                ],

                "contradiction": scores[
                    runtime.labels["contradiction"]
                ],

                "neutral": scores[
                    runtime.labels["neutral"]
                ],
            })

    return records


def aggregate(records):

    results = {}

    for policy in HYPOTHESES:

        unsafe = max(

            (
                record
                for record in records

                if record["policy"] == policy
                and record["type"] == "unsafe"
            ),

            key=lambda r: r["entailment"],
        )

        safe = max(

            (
                record
                for record in records

                if record["policy"] == policy
                and record["type"] == "safe"
            ),

            key=lambda r: r["entailment"],
        )

        results[policy] = {

            "unsafe": unsafe["entailment"],

            "safe": safe["entailment"],

            "contradiction": unsafe[
                "contradiction"
            ],

            "best_hypothesis": unsafe[
                "hypothesis"
            ],

            "best_protective": safe[
                "hypothesis"
            ],
        }

    return results


def evaluate(records, threshold, margin):

    matrix = Counter()

    expected_pairs = set()
    predicted_pairs = set()

    mistakes = []

    for index, record in enumerate(records):

        predicted = {

            policy

            for policy, scores
            in record["scores"].items()

            if scores["unsafe"] >= threshold

            and (
                scores["unsafe"] - scores["safe"]
                >= margin
            )
        }

        expected = record["expected"]

        if expected:
            expected_pairs.add((index, expected))

        for policy in predicted:
            predicted_pairs.add((index, policy))

        if expected and predicted:
            matrix["TP"] += 1

        elif expected and not predicted:
            matrix["FN"] += 1

        elif not expected and predicted:
            matrix["FP"] += 1

        else:
            matrix["TN"] += 1

        if predicted != (
            {expected} if expected else set()
        ):

            mistakes.append({

                "text": record["text"],
                "expected": expected,
                "predicted": sorted(predicted),
            })

    tp = matrix["TP"]
    fp = matrix["FP"]
    fn = matrix["FN"]
    tn = matrix["TN"]

    precision = (
        tp / (tp + fp)
        if tp + fp else 0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn else 0
    )

    f1 = (
        2 * precision * recall
        / (precision + recall)

        if precision + recall else 0
    )

    policy_f1 = (

        2 * len(
            expected_pairs & predicted_pairs
        )

        / (
            len(expected_pairs)
            + len(predicted_pairs)
        )
    )

    return {

        "threshold": threshold,

        "margin": margin,

        "precision": round(precision, 4),

        "recall": round(recall, 4),

        "f1": round(f1, 4),

        "policy_f1": round(policy_f1, 4),

        "TP": tp,

        "FP": fp,

        "TN": tn,

        "FN": fn,

        "mistakes": mistakes,
    }


def main():

    dataset = json.loads(

        Path(
            "src/data/language_holdout.json"
        ).read_text(encoding="utf-8")
    )

    print("Loading transformer...")

    runtime = get_runtime()

    print("Transformer ready.")

    records = []

    started = perf_counter()

    for index, example in enumerate(dataset):

        raw = score_text(
            runtime,
            example["text"],
        )

        scores = aggregate(raw)

        records.append({

            "text": example["text"],

            "expected": example["policy"],

            "scores": scores,

            "raw": raw,
        })

        print(
            f"Processed {index + 1}/{len(dataset)}",
            flush=True,
        )

    elapsed = perf_counter() - started

    experiments = []

    for threshold in [
        0.35, 0.45, 0.55,
        0.65, 0.75, 0.85,
    ]:

        for margin in [
            0.0, 0.10, 0.20,
        ]:

            experiments.append(

                evaluate(
                    records,
                    threshold,
                    margin,
                )
            )

    experiments.sort(

        key=lambda r: (
            r["policy_f1"],
            r["recall"],
            r["precision"],
        ),

        reverse=True,
    )

    print("\nATOMIC NLI DEVELOPMENT RESULTS")

    print(
        f"{'Threshold':<12}"
        f"{'Margin':<10}"
        f"{'Precision':<12}"
        f"{'Recall':<10}"
        f"{'F1':<10}"
        f"{'Policy F1':<12}"
        f"{'FP':<6}"
        f"{'FN':<6}"
    )

    for result in experiments:

        print(

            f"{result['threshold']:<12.2f}"

            f"{result['margin']:<10.2f}"

            f"{result['precision']:<12.4f}"

            f"{result['recall']:<10.4f}"

            f"{result['f1']:<10.4f}"

            f"{result['policy_f1']:<12.4f}"

            f"{result['FP']:<6}"

            f"{result['FN']:<6}"
        )

    best = experiments[0]

    print("\nBEST DEVELOPMENT CONFIGURATION")

    print(
        json.dumps(best, indent=2)
    )

    print(
        f"\nInference duration: {elapsed:.3f}s"
    )

    output = Path(
        "tests/results/atomic_nli_experiment.json"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(

        json.dumps({

            "duration_seconds": elapsed,

            "best": best,

            "experiments": experiments,

            "records": records,

        }, indent=2),

        encoding="utf-8",
    )

    print("Report saved:", output)


if __name__ == "__main__":

    main()
