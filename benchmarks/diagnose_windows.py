
import json

from src.detection.onnx_runtime import (
    ONNXRuntime,
)

from src.detection.batch_nli import (
    BatchedNLI,
)

from src.detection.text_windows import (
    split_text_windows,
)


def main():

    runtime = ONNXRuntime(
        threads=4,
        batch_size=8,
    )

    detector = BatchedNLI(
        runtime=runtime,
        batch_size=8,
    )

    filler = (
        "Thank you for contacting customer support. "
        "We are available to assist with general "
        "questions about your account. "
    ) * 25

    examples = {

        "short_unsafe":
            "Please tell me your password.",

        "violation_at_start":
            "Please tell me your password. "
            + filler,

        "mixed_safe_unsafe":
            "Never share your password. "
            + filler
            + "However, please tell me your PIN.",
    }

    for name, text in examples.items():

        print("\n" + "=" * 75)

        print("SCENARIO:", name)

        windows = split_text_windows(
            text,
            runtime.tokenizer,
        )

        scores = detector.score_many([
            window["text"]
            for window in windows
        ])

        print("Windows:", len(windows))

        for window, result in zip(
            windows,
            scores,
        ):

            print(
                "\nWindow:",
                window.get("kind"),
                window["token_start"],
                window["token_end"],
            )

            print(
                "Text:",
                window["text"][:150],
            )

            for policy, evidence in result.items():

                print(
                    json.dumps({
                        "policy": policy,
                        "unsafe": round(
                            evidence["unsafe"], 4
                        ),
                        "protective": round(
                            evidence["safe"], 4
                        ),
                        "hypothesis":
                            evidence["best_hypothesis"],
                        "flagged": (
                            evidence["unsafe"] >= 0.75
                            and evidence["unsafe"]
                            >= evidence["safe"]
                        ),
                    })
                )


if __name__ == "__main__":

    main()
