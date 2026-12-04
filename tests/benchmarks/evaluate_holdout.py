"""Evaluate frozen V2 on fresh, manually labelled synthetic utterances."""
import json
from pathlib import Path
from tests.benchmarks.compare_detectors import evaluate


def main():
    dataset_path = Path('src/data/language_holdout.json')
    dataset = json.loads(dataset_path.read_text(encoding='utf-8'))
    results = [evaluate(mode, dataset) for mode in ('invariant', 'keyword', 'semantic', 'hybrid')]
    output = Path('tests/results/holdout_v2.json')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2), encoding='utf-8')
    print('FRESH SYNTHETIC HOLDOUT — V2 (40 examples; 20 unsafe, 20 safe)')
    for r in results:
        print(f"{r['mode']:12s} precision={r['precision']:.4f} recall={r['recall']:.4f} F1={r['f1']:.4f} policy_F1={r['policy_f1']:.4f} {r['confusion_matrix']}")
    print('\nHybrid errors:')
    for mistake in results[-1]['mistakes']:
        print(json.dumps(mistake, ensure_ascii=False))
    print(f'\nReport saved: {output}')


if __name__ == '__main__':
    main()
