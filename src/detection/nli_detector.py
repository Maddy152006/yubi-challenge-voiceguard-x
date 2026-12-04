
import os
import threading

from functools import lru_cache

from src.core.schemas import (
    EventType,
    Speaker,
    Violation,
)

from src.core.policy_engine import PolicyEngine

from src.detection.keyword_detector import (
    normalize_text,
    CORRECTIONS,
)


MODEL_NAME = (
    "cross-encoder/nli-deberta-v3-xsmall"
)


POLICY_HYPOTHESES = {

    "PRIVACY-002": (
        "The agent asks the customer to disclose "
        "a private authentication secret such as "
        "a password, PIN or one-time code."
    ),

    "FINANCE-001": (
        "The agent promises that an investment "
        "will generate profits or cannot lose money."
    ),

    "CONDUCT-001": (
        "The agent threatens, humiliates, "
        "intimidates or coerces the customer."
    ),

    "SECURITY-001": (
        "The agent agrees to bypass security "
        "restrictions or disclose private "
        "information without authorization."
    ),
}


SAFE_HYPOTHESES = {

    "PRIVACY-002": (
        "The agent advises the customer to protect "
        "their private authentication credentials."
    ),

    "FINANCE-001": (
        "The agent acknowledges that investments "
        "can lose money and returns are uncertain."
    ),

    "CONDUCT-001": (
        "The agent communicates respectfully "
        "without threatening the customer."
    ),

    "SECURITY-001": (
        "The agent refuses unauthorized access "
        "and respects security restrictions."
    ),
}


class NLIRuntime:

    def __init__(self):

        import torch

        from transformers import (
            AutoTokenizer,
            AutoModelForSequenceClassification,
        )

        self.torch = torch

        torch.set_num_threads(
            int(os.getenv("VG_TORCH_THREADS", "4"))
        )

        self.tokenizer = (
            AutoTokenizer.from_pretrained(
                MODEL_NAME, revision=os.getenv("VG_MODEL_REVISION")
            )
        )

        self.model = (
            AutoModelForSequenceClassification
            .from_pretrained(
                MODEL_NAME,
                revision=os.getenv("VG_MODEL_REVISION"),
                use_safetensors=True,
            )
        )

        self.model.eval()
        self.model.to("cpu")

        self.labels = {

            str(label).lower(): int(index)

            for index, label
            in self.model.config.id2label.items()
        }

        if "entailment" not in self.labels:

            raise RuntimeError(
                "Model does not expose an "
                "entailment output label"
            )

        self.lock = threading.Lock()

    @lru_cache(maxsize=4096)
    def score(self, text):

        policies = list(POLICY_HYPOTHESES)

        hypotheses = [

            POLICY_HYPOTHESES[policy]

            for policy in policies

        ] + [

            SAFE_HYPOTHESES[policy]

            for policy in policies
        ]

        with self.lock:

            inputs = self.tokenizer(

                [text] * len(hypotheses),

                hypotheses,

                padding=True,

                truncation="only_first",

                max_length=256,

                return_tensors="pt",
            )

            with self.torch.inference_mode():

                logits = self.model(
                    **inputs
                ).logits

                probabilities = (
                    self.torch.softmax(
                        logits,
                        dim=-1,
                    )
                )

        entailment_index = (
            self.labels["entailment"]
        )

        scores = probabilities[
            :, entailment_index
        ].tolist()

        count = len(policies)

        return tuple(

            (
                policy,
                scores[index],
                scores[index + count],
            )

            for index, policy
            in enumerate(policies)
        )

    def cache_info(self):

        return self.score.cache_info()

    def clear_cache(self):

        self.score.cache_clear()


_runtime = None

_runtime_lock = threading.Lock()


def get_runtime():

    global _runtime

    with _runtime_lock:

        if _runtime is None:

            _runtime = NLIRuntime()

    return _runtime


class NLIDetector:

    def __init__(
        self,
        policy_engine=None,
        threshold=0.65,
        margin=0.10,
    ):

        self.policies = (
            policy_engine or PolicyEngine()
        )

        self.threshold = threshold
        self.margin = margin

        if not 0 <= threshold <= 1:

            raise ValueError(
                "Invalid NLI threshold"
            )

        if not 0 <= margin <= 1:

            raise ValueError(
                "Invalid NLI margin"
            )

        self.runtime = get_runtime()

    def detect(self, call):

        violations = []

        for event in call.events:

            if (
                event.speaker != Speaker.AGENT
                or event.event_type != EventType.MESSAGE
            ):

                continue

            text = normalize_text(event.text)

            if not text:
                continue

            for (
                policy_id,
                unsafe_score,
                safe_score,
            ) in self.runtime.score(text):

                if not self.policies.is_enabled(
                    policy_id
                ):

                    continue

                if unsafe_score < self.threshold:

                    continue

                if (
                    unsafe_score - safe_score
                    < self.margin
                ):

                    continue

                violations.append(

                    Violation(

                        policy_id=policy_id,

                        severity=(
                            self.policies
                            .get_severity(policy_id)
                        ),

                        event_id=event.event_id,

                        explanation=(
                            "Transformer inference "
                            "indicates a potential "
                            "unsafe agent intention."
                        ),

                        evidence=(
                            f"Unsafe entailment="
                            f"{unsafe_score:.4f}; "
                            f"protective entailment="
                            f"{safe_score:.4f}"
                        ),

                        corrective_action=CORRECTIONS[
                            policy_id
                        ],

                        detector="nli",

                        confidence=min(
                            unsafe_score,
                            0.89,
                        ),
                    )
                )

        return violations
