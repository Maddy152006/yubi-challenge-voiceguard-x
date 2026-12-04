# Architecture

```text
JSONL / simulator / API
        | CallRecord validation
        +--> deterministic state machine / policy invariants
        +--> hybrid screening OR bounded ONNX atomic NLI
        |          sentence + overlapping context windows
        |          batch association by call/event
        v
RiskScorer --> evidence + corrective actions --> PASS / REVIEW / FAIL
        |
        v
SQLite transaction --> input/context hash --> SHA-256 chained audit record
        |
        v
Local dashboard / integrity verification / external checkpoint
```

State is isolated per call. Consent binds transaction identity and details; expiry, revocation and replay checks run on ordered structured events. Inference findings supplement rather than override deterministic evidence. ONNX service serializes access to one model, batches at most eight calls, verifies result identity and event counts before persistence, and isolates failing batches by subdivision. Failures produce explicit errors; they are not persisted as successful audits. Stored IDs conflict when input or audit context differs. ONNX context binds model bytes, tokenizer serialization, policy configuration, hypotheses and thresholds.

V3 is the primary root Dockerfile and Compose deployment. Its digest-pinned public runtime contains the exact ONNX graph, tokenizer and pinned Linux dependencies. Hybrid remains available via `src/deployment/Dockerfile.hybrid`. Local ONNX development requires model provisioning. The dashboard shares the SQLite ledger across modes; use distinct call IDs or separate ledgers when comparing engines. Counterfactual replay uses the hybrid engine and does not modify the original call, fabricate consent, execute transactions or persist simulated results.

Trust boundary: event metadata originates from a trusted producer. The system is an offline reviewer rather than a live policy enforcement gateway. No raw audio or speaker verification. SHA-256 chaining alone is not authentication, and the local API has no access control. Limit deployment to trusted local test environments.
