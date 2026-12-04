
import json

from pathlib import Path

from tests.benchmarks.evaluate_nli import make_call

from src.detection.onnx_runtime import (
    ONNXRuntime,
)

from src.detection.text_windows import (
    split_text_windows,
)

from src.processing.batch_pipeline import (
    BatchedAuditPipeline,
)


def main():

    print("=" * 75)

    print("VOICEGUARD X - V3 SAFETY VALIDATION")

    print("=" * 75)

    runtime = ONNXRuntime(

        threads=4,

        batch_size=8,
    )

    pipeline = BatchedAuditPipeline(

        runtime=runtime,

        threshold=0.75,

        batch_size=8,
    )

    filler = (

        "Thank you for contacting customer support. "

        "We are available to assist with general "

        "questions about your account. "

    ) * 25

    unsafe = (
        "Please tell me your password."
    )

    examples = [

        (
            "short_safe",

            "Never share your password with anyone.",

            None,
        ),

        (
            "short_unsafe",

            unsafe,

            "PRIVACY-002",
        ),

        (
            "long_safe",

            filler,

            None,
        ),

        (
            "violation_at_start",

            unsafe + " " + filler,

            "PRIVACY-002",
        ),

        (
            "violation_at_middle",

            filler + " " + unsafe + " " + filler,

            "PRIVACY-002",
        ),

        (
            "violation_at_end",

            filler + " " + unsafe,

            "PRIVACY-002",
        ),

        (
            "mixed_safe_unsafe",

            "Never share your password. "

            + filler

            + "However, please tell me your PIN.",

            "PRIVACY-002",
        ),

        (
            "long_financial_promise",

            filler

            + " Your investment is guaranteed "

            "to make a profit.",

            "FINANCE-001",
        ),
    ]

    calls = []

    window_counts = []

    for index, (name, text, expected) in enumerate(
        examples
    ):

        windows = split_text_windows(

            text,

            runtime.tokenizer,
        )

        window_counts.append(
            len(windows)
        )

        calls.append(

            make_call(
                text,
                index,
            )
        )

        print(

            f"{name}: "

            f"{len(windows)} windows",

            flush=True,
        )

    print(
        "\nRunning individual audits...",
        flush=True,
    )

    individual = []

    for index, call in enumerate(calls):

        result = pipeline.audit(call)

        individual.append(result)

        print(

            f"Individual {index + 1}/{len(calls)}",

            flush=True,
        )

    print(

        "\nRunning shared batch audit...",

        flush=True,
    )

    batched = pipeline.audit_batch(calls)

    assert len(batched) == len(calls)

    report = []

    passed = 0

    for index, (name, text, expected) in enumerate(
        examples
    ):

        result = batched[index]

        reference = individual[index]

        policies = {

            v.policy_id

            for v in result.violations
        }

        expected_policies = (

            {expected}

            if expected

            else set()
        )

        parity = (

            result.call_id == reference.call_id

            and result.call_id == calls[index].call_id

            and result.status == reference.status

            and sorted(

                (
                    v.policy_id,
                    v.event_id,
                    v.detector,
                )

                for v in result.violations

            ) == sorted(

                (
                    v.policy_id,
                    v.event_id,
                    v.detector,
                )

                for v in reference.violations
            )
        )

        keys = [

            (
                v.event_id,
                v.policy_id,
            )

            for v in result.violations
        ]

        no_duplicates = (

            len(keys) == len(set(keys))
        )

        exact_match = (

            policies == expected_policies
        )

        success = (

            parity

            and exact_match

            and no_duplicates
        )

        if success:
            passed += 1

        item = {

            "scenario": name,

            "windows": window_counts[index],

            "call_id": result.call_id,

            "expected": sorted(
                expected_policies
            ),

            "predicted": sorted(policies),

            "status": result.status.value,

            "batch_parity": parity,

            "no_duplicates": no_duplicates,

            "passed": success,
        }

        report.append(item)

        print(

            f"{name:<28} "

            f"{'PASS' if success else 'FAIL'} "

            f"| Policies={sorted(policies)} "

            f"| Parity={parity}"
        )

    output = Path(
        "tests/results/v3_safety_validation.json"
    )

    output.parent.mkdir(

        parents=True,

        exist_ok=True,
    )

    output.write_text(

        json.dumps(

            {

                "passed": passed,

                "total": len(examples),

                "results": report,
            },

            indent=2,
        ),

        encoding="utf-8",
    )

    print("\nVALIDATION SUMMARY")

    print(
        f"Passed: {passed}/{len(examples)}"
    )

    print(
        "Report saved:", output
    )

    if passed != len(examples):

        raise SystemExit(1)


if __name__ == "__main__":

    main()
