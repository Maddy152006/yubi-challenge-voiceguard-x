
from collections import defaultdict

from src.detection.inference_math import inference_probabilities

from src.detection.atomic_nli import (
    HYPOTHESES,
    PROTECTIVE,
    aggregate,
)


class BatchedNLI:

    def __init__(
        self,
        runtime,
        batch_size=32,
    ):

        if batch_size < 1:
            raise ValueError(
                "Batch size must be positive"
            )

        self.runtime = runtime
        self.batch_size = batch_size

        self.hypotheses = []

        for policy, hypotheses in HYPOTHESES.items():

            for hypothesis in hypotheses:

                self.hypotheses.append(
                    (policy, "unsafe", hypothesis)
                )

        for policy, hypotheses in PROTECTIVE.items():

            for hypothesis in hypotheses:

                self.hypotheses.append(
                    (policy, "safe", hypothesis)
                )

    def score_many(self, texts):

        if not texts:
            return []

        pairs = []

        for index, text in enumerate(texts):

            for policy, kind, hypothesis in self.hypotheses:

                pairs.append(
                    (
                        index,
                        text,
                        policy,
                        kind,
                        hypothesis,
                    )
                )

        # Group similarly sized inputs to reduce
        # unnecessary padding during inference.

        pairs.sort(
            key=lambda item: (
                len(item[1]) + len(item[4])
            )
        )

        grouped = defaultdict(list)

        with self.runtime.lock:

            for start in range(
                0,
                len(pairs),
                self.batch_size,
            ):

                batch = pairs[
                    start:start + self.batch_size
                ]

                inputs = self.runtime.tokenizer(

                    [item[1] for item in batch],

                    [item[4] for item in batch],

                    padding=True,

                    truncation=False,

                    return_tensors=getattr(self.runtime, "tensor_format", "pt"),
                )

                if inputs["input_ids"].shape[1] > 256:

                    raise ValueError(
                        "NLI input exceeds supported "
                        "sequence length"
                    )

                probabilities = inference_probabilities(self.runtime, inputs)

                for item, scores in zip(
                    batch,
                    probabilities,
                ):

                    index, _, policy, kind, hypothesis = item

                    grouped[index].append({

                        "policy": policy,

                        "type": kind,

                        "hypothesis": hypothesis,

                        "entailment": float(
                            scores[
                                self.runtime.labels[
                                    "entailment"
                                ]
                            ]
                        ),

                        "contradiction": float(
                            scores[
                                self.runtime.labels[
                                    "contradiction"
                                ]
                            ]
                        ),

                        "neutral": float(
                            scores[
                                self.runtime.labels[
                                    "neutral"
                                ]
                            ]
                        ),
                    })

        return [

            aggregate(grouped[index])

            for index in range(len(texts))
        ]
