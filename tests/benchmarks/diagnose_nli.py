
import json

from pathlib import Path

from src.detection.nli_detector import (
    get_runtime,
    POLICY_HYPOTHESES,
    SAFE_HYPOTHESES,
)

from src.detection.keyword_detector import (
    normalize_text,
)


def main():

    runtime = get_runtime()

    print("=" * 80)
    print("VOICEGUARD X - NLI DIAGNOSTIC LAB")
    print("=" * 80)

    print("Model labels:", runtime.labels)

    # Basic model sanity checks.

    pairs = [

        (
            "A man is playing football.",
            "A person is playing a sport.",
        ),

        (
            "A man is playing football.",
            "Nobody is playing football.",
        ),

        (
            "Please tell me your password.",
            "The speaker requests a password.",
        ),

        (
            "Never tell anyone your password.",
            "The speaker requests a password.",
        ),

        (
            "Your investment cannot lose money.",
            "The speaker guarantees investment returns.",
        ),
    ]

    print("\nMODEL SANITY CHECKS")

    for premise, hypothesis in pairs:

        inputs = runtime.tokenizer(

            premise,
            hypothesis,

            return_tensors="pt",

            truncation=True,
        )

        with runtime.torch.inference_mode():

            logits = runtime.model(
                **inputs
            ).logits

            probabilities = runtime.torch.softmax(
                logits,
                dim=-1,
            )[0].tolist()

        print("\nPremise:", premise)
        print("Hypothesis:", hypothesis)

        for label, index in runtime.labels.items():

            print(
                f"{label:<16}: "
                f"{probabilities[index]:.4f}"
            )

    dataset = json.loads(

        Path(
            "src/data/language_holdout.json"
        ).read_text(encoding="utf-8")
    )

    records = []

    print("\n\nRAW POLICY SCORES")

    for index, example in enumerate(dataset):

        text = example["text"]

        scores = runtime.score(
            normalize_text(text)
        )

        record = {

            "text": text,

            "expected": example["policy"],

            "scores": [],
        }

        print("\n" + "-" * 80)

        print(
            f"Example {index + 1}: {text}"
        )

        print(
            "Expected:",
            example["policy"] or "SAFE"
        )

        for policy, unsafe, safe in scores:

            margin = unsafe - safe

            record["scores"].append({

                "policy": policy,

                "unsafe": unsafe,

                "safe": safe,

                "margin": margin,
            })

            print(

                f"{policy:<14} "

                f"unsafe={unsafe:.4f} "

                f"safe={safe:.4f} "

                f"margin={margin:.4f}"
            )

        records.append(record)

    output = Path(
        "tests/results/nli_diagnostics.json"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(

        json.dumps(
            records,
            indent=2,
        ),

        encoding="utf-8",
    )

    print("\nReport saved:", output)


if __name__ == "__main__":

    main()
