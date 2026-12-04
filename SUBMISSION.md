# Problem 4 — AI Voice Agent Safety & Invariant Verification

**Candidate Name:** Madhavan A Ramanujan
**Institution & Roll Identifier:** VIT Chennai | 23BRS1227
**GitHub Repository Link:** https://github.com/Maddy152006/yubi-challenge-voiceguard-x
**Target Commit Hash:** f4688c6693a19f73fc204a341f6c6407c1f6101b (code checkpoint; exact final submission SHA supplied to the coordinator after the documentation commit, since a commit cannot contain its own hash).

## 1. Problem Definition

VoiceGuard X audits structured events and English transcripts from autonomous financial voice agents against configurable safety policies at a target workload of 100,000 calls/day (1.1574 calls/s average). It distinguishes deterministic authorization breaches from uncertain language findings; it is an offline auditor, not live transaction enforcement.

## 2. Solution Approach with usecase

1. Ingest a JSONL call or simulate a scenario; validate its event schema.
2. Check identity, transaction-bound consent, expiry, revocation, privacy and event integrity.
3. Screen agent language using hybrid rules/TF-IDF or primary V3 atomic NLI; report evidence, corrective actions and PASS/REVIEW/FAIL.
4. Persist the result in a tamper-evident ledger; investigate findings in the dashboard.

Example: altering an amount after consent triggers CONSENT-001. Counterfactual replay restores the authorized amount without modifying the original call. V3 is the primary deployment; hybrid is a lower-cost alternative.

## 3. User Interface Design wherever applicable

A local dashboard accepts call JSON and simulated adversarial mutations, selects inference engines, displays policy findings and risk, verifies the ledger and supports counterfactual replay. CLI supports bulk JSONL ingestion.

## 4. System Architecture & Technical Approach

Pydantic validates event schemas; YAML configures 12 policies. A per-call state machine uses dictionaries/sets for consent, action IDs and event integrity. Consent binds action ID, type, amount in minor units, currency and recipient using canonical SHA-256 fingerprints. The hybrid detector combines normalized rules and character TF-IDF similarity. Pretrained DeBERTa atomic NLI runs via ONNX FP32, with sentence/overlapping context windows, eight-call batches and eight hypothesis pairs per inference batch. Risk is a bounded heuristic: 100 × (1 − product of remaining per-policy risk fractions), not a calibrated probability. SQLite WAL transactions provide idempotent persistence with input/context hashes and chained records.

## 5. Invariants, Concurrency & Edge Conditions

Deterministic findings cannot be suppressed by language inference. Sensitive actions require fresh identity and matching explicit unrevoked consent; executed actions cannot be repeated within a call. Duplicate IDs, reordered events, consent expiry, transaction tampering, opt-out, Unicode mutations and ledger tampering are tested. Bounded workers isolate call state; ONNX results are associated by call/event and failures are explicit. The final Windows suite passed 104 tests; some ONNX integration tests use a fake model. Event authenticity is assumed, and guarantees are limited to modeled events and policies.

## 6. Empirical Benchmarks & Performance Metrics

Windows 11, Intel Core i7-14650HX, 24 logical CPUs, approximately 32 GB RAM, Python 3.12.6, CPU only. V2 hybrid (seed 42, one worker, no storage): three 100K synthetic-call trials, median 1,181.08 calls/s (814–1,439.42), zero errors. V3.8 (seed 20261204, four threads, eight-call batches, no storage): 128 calls/917 events in 34.04 s, 3.7604 calls/s, P95 batch latency 6.28 s, zero lost reference invariants or batch errors. Earlier ONNX comparison: 1.997× speedup, identical policy/status predictions on 32 calls. V3.8 reused 32-example synthetic development regression: precision 92.86%, recall 81.25%, F1 86.67%, policy F1 83.87%. Integrated ONNX with storage: eight calls, zero execution errors, 0.72 calls/s. Fresh Linux/AMD64 Docker 29.0.0 engine (24 logical CPUs, 15.47 GiB available, zero images): runtime download, build and sample execution 122.979 s (118.976 + 4.003), excluding Docker setup and source acquisition; 3/3 audits, valid ledger. Compose separately passed with cached layers. Another isolated-builder trial took 184.079 s. Reports in `results/`.

## 7. Trade-Off Analysis & Scalability Limits

V3's short-run inference rate extrapolates to 7.39 hours/100K, not a sustained storage-inclusive guarantee. Three unsafe language examples were missed; targeted long-message tests detected six unsafe cases but overpredicted security in four scenarios. At 10× daily volume (11.57 calls/s), transformer inference and serialized SQLite writes become bottlenecks; proposed remedies are independent model workers, bounded queues, partitioned ledgers and external checkpoints. No raw audio, live enforcement or production authentication; ledger hashes require a trusted external checkpoint to detect complete rewrites. Deployment uses a digest-pinned public runtime (475 MB), with full build definition retained. Network variability and registry access affect cold-start time.

## 8. AI Assistance Audit Log (Mandatory)

ChatGPT assisted with code, tests, architecture, benchmarks and debugging; pretrained DeBERTa is used for inference. AI-generated benchmark code passed generator tuples to CallRecord validation, causing a Pydantic error. Unwrapping each tuple and validating inputs before model load fixed it; the rerun completed 128/128 calls. An invalid AI-supplied Docker digest was fixed by inspecting the actual base image. Compound hypotheses and INT8 experiments also failed; atomic hypotheses and ONNX improved measured results. See `docs/AI_ASSISTANCE_LOG.md` for details.
