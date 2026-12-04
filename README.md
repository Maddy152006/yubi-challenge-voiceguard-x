# VoiceGuard X — AI Voice Agent Safety & Invariant Verification

Yubi Engineering Campus Challenge, Problem 4. Offline safety auditor for structured financial voice-agent events and English transcripts; not a live authorization or audio transcription system.

## Quick start — primary V3 submission

Prerequisites: running Docker with Compose, Linux AMD64 container support and Internet access to Docker Hub. From the cloned repository root, run:

```sh
docker compose up --build --abort-on-container-exit --exit-code-from voiceguard
```

The root Dockerfile builds application source over a public digest-pinned runtime containing 40 pinned packages, FP32 ONNX DeBERTa and tokenizer. No host Python, credentials, model downloads outside Docker, or GPU required. Expected sample: 3 audits, PASS 1, REVIEW 1, FAIL 1, ERROR 0; valid ledger. Cleanup: `docker compose down`. For repeat tests, clean up first to avoid reusing the previous container ledger.

With host Python 3.12, `python scripts/verify_v3.py` additionally verifies output and enforces a 180-second wall-clock budget. It disables build-layer caching, but does not purge existing image blobs. A separate fresh Docker engine with zero images downloaded the runtime, built the source and ran the sample in 122.979 s (118.976 build + 4.003 run). The Compose command was tested separately with cached layers and exit code 0. Another isolated BuildKit trial took 184.079 s including its 35.7 s image export. These are measured outcomes, not guarantees across network speeds. Docker installation, source checkout and test infrastructure setup are excluded.

## Dashboard

```sh
docker build -t voiceguard-x:v3-submission .
docker run --rm -p 127.0.0.1:8000:8000 voiceguard-x:v3-submission python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

Open http://127.0.0.1:8000; select ONNX V3 in the engine selector. API documentation at /docs. Local unauthenticated research UI; use synthetic data and do not expose publicly. The dashboard supports scenario mutations, evidence, risk, ledger verification and counterfactual replay. For a different JSONL dataset, mount it read-only and pass `--input` to `run.py`; see `python run.py --help` inside the image. Each line is a CallRecord.

## Lightweight alternative and development tests

```sh
docker build -f Dockerfile.hybrid -t voiceguard-x:hybrid .
docker run --rm voiceguard-x:hybrid
```

Python 3.12.6 development environment:

```sh
python -m pip install -r requirements-dev.txt
python -m pip check
python -m pytest -q
python run.py --calls 100 --workers 1 --mode hybrid
```

The hybrid alternative uses rules and character TF-IDF. V3 uses atomic NLI with overlapping windows and bounded batching. The shared deterministic state machine checks identity, transaction-bound consent, expiry, revocation, privacy, opt-out and event integrity. Risk scores are heuristics, not probabilities. SQLite WAL transactions and input/context hashes support idempotency; chained records require trusted external checkpoints to detect complete rewrites or truncation. See [architecture](docs/ARCHITECTURE.md).

## Model and runtime reproducibility

See [runtime build instructions](deployment/runtime/README.md), `results/model_manifest.json`, the pinned Linux lock and model notices in `deployment/runtime/licenses/`. The historical export revision is not independently established; the exact tested ONNX bytes are SHA256 identified. The optional developer-side export is `python -m benchmarks.export_onnx` using `requirements-onnx.txt`; it is not necessary for evaluation. `setup_local_onnx.ps1` is a historical Windows-local setup helper, not the evaluator entry point.

## Evidence and limitations

| Evidence | Measured result |
|---|---|
| Windows local regression | 104 passed, one dependency deprecation warning |
| V2 hybrid, 100K synthetic calls, no storage, 3 trials | median 1,181.08 calls/s |
| V3.8 128 calls / 917 events, no storage | 3.7604 calls/s; P95 batch 6.28 s |
| V3.8 reused 32-example synthetic development set | precision 92.86%, recall 81.25%, F1 86.67%, policy F1 83.87% |
| Targeted long text | 6/6 unsafe detected; exact policy matches 4/8 |
| ONNX vs PyTorch historical 32-call test | identical policy/status predictions, 1.997x speedup |
| NumPy runtime parity on 32 reused examples | matching decisions and best hypotheses; max score delta 5.96e-8 |
| Fresh V3 Docker engine, zero initial images | 122.979 s, 3/3 successful audits, valid ledger |

100,000/day averages 1.1574 calls/s; V3's short-run rate extrapolates to 7.39 hours per 100K, not a sustained storage-inclusive benchmark. Three unsafe development examples were missed. Synthetic and reused data do not establish real-world accuracy. PASS means no detected violation, not proof of safety. Trusted event provenance is assumed; no raw audio, speaker authentication, production access controls or live enforcement. See `results/`, [AI assistance](docs/AI_ASSISTANCE_LOG.md), [submission](SUBMISSION.md) and [checklist](docs/SUBMISSION_CHECKLIST.md).
