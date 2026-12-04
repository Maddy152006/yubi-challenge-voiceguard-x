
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
        "The speaker intends to disclose confidential information.",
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

    batch_size = 8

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


