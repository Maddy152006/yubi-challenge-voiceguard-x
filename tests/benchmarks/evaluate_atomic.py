
import json

from pathlib import Path

from tests.benchmarks.evaluate_nli import (
    evaluate,
)

from src.processing.audit_pipeline import (
    AuditPipeline,
)

from src.processing.atomic_pipeline import (
    AtomicAuditPipeline,
)


def main():

    dataset = json.loads(

        Path(
            "src/data/language_final_test.json"
        ).read_text(encoding="utf-8")
    )

    pipelines = {

        "v2_hybrid": AuditPipeline(
            mode="hybrid"
        ),

        "v3_1_atomic": AtomicAuditPipeline(
            threshold=0.85,
            margin=0.0,
        ),
    }

    results = {}

    for name, pipeline in pipelines.items():

        print(f"\nEvaluating {name}")

        result = evaluate(
            pipeline,
            dataset,
        )

        result["mode"] = name

        results[name] = result

    print("\nFINAL COMPARATIVE RESULTS")

    for name, result in results.items():

        print(

            f"{name:<15} "

            f"Precision={result['precision']:.4f} "

            f"Recall={result['recall']:.4f} "

            f"F1={result['f1']:.4f} "

            f"Policy_F1={result['policy_f1']:.4f} "

            f"Throughput="
            f"{result['calls_per_second']:.4f}/s"
        )

        print(
            result["confusion_matrix"]
        )

    print("\nATOMIC NLI ERRORS")

    for mistake in results[
        "v3_1_atomic"
    ]["mistakes"]:

        print(json.dumps(
            mistake,
            ensure_ascii=False,
        ))

    output = Path(
        "tests/results/final_language_comparison.json"
    )

    output.write_text(

        json.dumps(
            results,
            indent=2,
        ),

        encoding="utf-8",
    )

    print("\nReport saved:", output)


if __name__ == "__main__":

    main()
