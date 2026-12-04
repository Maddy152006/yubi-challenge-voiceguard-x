"""Generate a Linux runtime lock from the verified full image, build and test a separate lean image.
Run from project root. Existing images and model assets are not removed or overwritten.
"""
import argparse
import json
import math
import subprocess
from pathlib import Path
from time import perf_counter

LOCK_CODE = r"""
from importlib.metadata import distribution
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
pending = ['transformers', 'onnxruntime', 'sentencepiece', 'protobuf']
# Also pin the complete Linux dependency closure of the original base image.
for line in open('/app/requirements.txt', encoding='utf-8'):
    line = line.strip()
    if not line or line.startswith('#'):
        continue
    req = Requirement(line)
    if req.marker is None or req.marker.evaluate({'extra': ''}):
        pending.append(req.name)
seen = {}
while pending:
    name = canonicalize_name(pending.pop())
    if name in seen:
        continue
    if name in {'torch', 'onnx'} or name.startswith('nvidia-'):
        raise RuntimeError('Unexpected training dependency: ' + name)
    dist = distribution(name)
    seen[name] = dist.version
    for raw in dist.requires or []:
        req = Requirement(raw)
        if req.marker is None or req.marker.evaluate({'extra': ''}):
            pending.append(req.name)
for name, version in sorted(seen.items()):
    print(f'{name}=={version}')
"""

PARITY_CODE = r"""
import json
from src.detection.onnx_runtime import ONNXRuntime
from src.detection.batch_nli import BatchedNLI
from src.detection.policy_decision import PolicyDecision
from src.detection.atomic_nli import HYPOTHESES, PROTECTIVE
runtime = ONNXRuntime(threads=4, batch_size=8)
rows = json.load(open('/tmp/language.json', encoding='utf-8-sig'))
texts = [row['text'] for row in rows]
results = []
for start in range(0, len(texts), 8):
    results.extend(BatchedNLI(runtime, batch_size=8).score_many(texts[start:start+8]))
decision = PolicyDecision()
flags = [{kind: sorted(p for p, evidence in result.items() if decision.accepts(evidence, kind))
          for kind in ('complete', 'context')} for result in results]
print(json.dumps({'identity': runtime.identity, 'hypotheses': HYPOTHESES, 'protective': PROTECTIVE, 'scores': results, 'flags': flags}))
"""


def run(args, *, input_text=None, capture=False):
    result = subprocess.run(args, input=input_text, text=True, encoding='utf-8', errors='replace',
                            stdout=subprocess.PIPE if capture else None, check=True)
    return result.stdout if capture else None


def json_after(output, heading):
    return json.JSONDecoder().raw_decode(output.split(heading, 1)[1].lstrip())[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-dir', default=r'D:\voiceguard_models')
    parser.add_argument('--baseline', default='voiceguard-x:onnx')
    parser.add_argument('--image', default='voiceguard-x:onnx-lite')
    args = parser.parse_args()
    model = Path(args.model_dir).resolve()
    tokenizer = model / 'tokenizer'
    dataset = Path('src/data/language_final_test.json').resolve()
    for path in (model / 'deberta_nli.onnx', tokenizer / 'tokenizer.json', dataset, Path('src/deployment/Dockerfile.onnx-lite')):
        if not path.is_file():
            raise SystemExit(f'Missing required file: {path}')
    if args.image == args.baseline or args.image in {'voiceguard-x:submission', 'voiceguard-x:onnx', 'voiceguard-x:onnx-backup'}:
        raise SystemExit('Use a separate optimized image tag.')
    run(['docker', 'image', 'inspect', args.baseline], capture=True)
    lock = run(['docker', 'run', '--rm', '-i', args.baseline, 'python', '-'], input_text=LOCK_CODE, capture=True)
    lines = lock.strip().splitlines()
    if not lines or any('==' not in line or ' ' in line for line in lines):
        raise RuntimeError('Unexpected dependency lock output')
    Path('src/deployment/requirements-onnx-runtime-linux.lock.txt').write_text('\n'.join(lines)+'\n', encoding='ascii')
    print(f'Pinned {len(lines)} Linux runtime dependencies; lock generated outside timed build.', flush=True)
    mounts = ['--mount', f'type=bind,source={model},target=/opt/voiceguard/model,readonly',
              '--mount', f'type=bind,source={tokenizer},target=/opt/voiceguard/tokenizer,readonly']
    started = perf_counter()
    # Standalone image: do not reuse the old application image or dependency layers.
    # The Python base image can already be cached; model assets are pre-provisioned.
    run(['docker', 'build', '--no-cache', '-f', 'src/deployment/Dockerfile.onnx-lite', '-t', args.image, '.'])
    build_seconds = perf_counter() - started
    output = run(['docker', 'run', '--rm', *mounts, args.image], capture=True)
    elapsed = perf_counter() - started
    print(output, flush=True)
    sample = json_after(output, 'AUDIT EXECUTION SUMMARY')
    ledger = json_after(output, 'AUDIT CHAIN VERIFICATION')
    if sample['mode'] != 'onnx' or sample['successful_audits'] != 3 or sample['classification'] != {'PASS':1,'REVIEW':1,'FAIL':1,'ERROR':0} or not ledger['valid'] or ledger['checked_records'] != 3:
        raise RuntimeError('Sample classifications or ledger do not match the verified V3 baseline')
    print(f'BUILD: {build_seconds:.3f} s; SAMPLE RUN: {elapsed-build_seconds:.3f} s; TOTAL: {elapsed:.3f} s', flush=True)
    print(f'Within 180 seconds (pre-provisioned model, Python base may be cached): {elapsed <= 180}', flush=True)
    print('Comparing real inference against original V3 on the same development examples...', flush=True)
    compare_mounts = mounts + ['--mount', f'type=bind,source={dataset},target=/tmp/language.json,readonly']
    def collect(image):
        return json.loads(run(['docker','run','--rm','-i',*compare_mounts,image,'python','-'], input_text=PARITY_CODE, capture=True))
    old, new = collect(args.baseline), collect(args.image)
    if any(old[k] != new[k] for k in ('identity','hypotheses','protective')):
        raise RuntimeError('Model/tokenizer/hypothesis identity mismatch; comparisons invalid')
    if len(old['scores']) != len(new['scores']) or len(old['scores']) != 32:
        raise RuntimeError('Expected 32 matched development examples')
    delta = 0.0
    same_best = True
    for a, b in zip(old['scores'], new['scores']):
        if a.keys() != b.keys():
            raise RuntimeError('Policy set mismatch')
        for policy in a:
            for key in ('unsafe','safe','contradiction'):
                x,y = a[policy][key],b[policy][key]
                if not math.isfinite(x) or not math.isfinite(y):
                    raise RuntimeError('Invalid score')
                delta = max(delta, abs(x-y))
            same_best &= all(a[policy][k] == b[policy][k] for k in ('best_hypothesis','best_protective'))
    parity = old['flags'] == new['flags'] and delta <= 1e-5
    report = {'scope':'Standalone build, no cached application layers; Python base may be cached; existing model/tokenizer; excludes lock generation and model download',
              'build_seconds':build_seconds, 'sample_seconds':elapsed-build_seconds,'total_seconds':elapsed,'within_180_seconds':elapsed<=180,
              'sample':sample,'ledger_valid':ledger['valid'],'development_examples':len(old['scores']),'identical_policy_decisions':old['flags']==new['flags'],
              'max_score_difference':delta,'identical_best_hypotheses':same_best,'parity_passed':parity,'model_identity':new['identity']}
    Path('tests/results').mkdir(exist_ok=True)
    Path('tests/results/onnx_lite_verification.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))
    if not parity:
        raise SystemExit('PARITY FAILED: preserve the previous image; do not claim equivalent predictions.')
    print('ONNX LITE SAMPLE AND PARITY VERIFIED')


if __name__ == '__main__':
    main()
