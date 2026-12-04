# AI assistance and debugging log

ChatGPT assisted with architecture, implementation drafts, tests, benchmarking, diagnosis, dashboard, integration and documentation. The candidate executed the Windows experiments and supplied actual outputs. Metrics below are recorded from those outputs, not invented benchmark results.

| Issue | Diagnosis | Change / observed result |
|---|---|---|
| Initial hybrid language detector | Overbroad matches and contextual limitations | V2 context-aware rules; development score improved but 40-example holdout F1 only 59.46%. |
| Initial compound NLI | Model passed simple NLI checks but missed paraphrases using compound hypotheses | Atomic hypotheses; 95% development F1 on 40 reused examples, then 82.76% F1 on fresh 32 synthetic examples. |
| PyTorch dynamic INT8 | First INT8 inference appeared stalled for about ten minutes; exact cause not proven | Abandoned INT8; FP32 thread tuning and incremental saves. |
| Threshold calibration | 0.75 recovered an additional unsafe statement | 86.67% F1 on reused 32 examples, not independent validation. |
| ONNX optimization | Export tested against PyTorch | Six premise/hypothesis predictions matched, max logit difference 0.00000536; 32-call policy/status parity and 1.997x speedup. |
| Windows file lock | Final redundant os.replace raised WinError 5 after earlier saves | Recovered report from temporary file; retry/fallback and summary-only mode. |
| Long message missed at beginning | Neutral context likely diluted signal; sentence score confirmed stronger | Sentence windows plus broader context; all six targeted unsafe cases detected. |
| Extra finance/security labels | Neutral context finance score 0.7535; disclosure hypothesis confused requesting and revealing | Context threshold 0.85 and hypothesis refinement removed extra finance label but security overprediction remains. |
| Workload benchmark crash | Generator stream returns tuples, audit expects CallRecord | Normalize tuple first item; reused saved language report; 128/128 calls, zero batch errors, zero lost reference invariants. |
| Integration review | CLI/API only exposed V2; deployment/documentation empty | Added optional V3 service, JSONL, dashboard engine selector, Docker and documentation. New integration tests use a fake inference pipeline, not the real model. |

The historical Windows run passed 94 tests before integration; the integrated Windows suite then passed 100 tests in 4.41 seconds (one dependency deprecation warning). Hybrid JSONL audited 3/3 and ONNX with storage audited 8/8; both ledger checks passed. Initially the Docker daemon could not start on Windows; moving Docker storage to D: resolved it. Subsequent tests verified deployment. The initial submission draft did not follow the required eight-section structure; the corrected report now follows that template. Known limits are reported rather than suppressing errors or tuning indefinitely on small test sets.

## Final deployment iterations

- Full V3 Docker installation took 355.287 s; removing unnecessary PyTorch runtime dependency and using NumPy softmax reduced the measured build/run to 228.254 s, still above target (local model assets excluded). Parity on 32 reused examples preserved decisions and best hypotheses; maximum score delta 5.96e-8.
- ChatGPT supplied a truncated base digest; Docker rejected its length. Resolved by retrieving the actual RepoDigests with docker image inspect. A later PyPI download timed out; increased pip timeout and retries. No model change.
- Published digest-pinned runtime bundles dependencies and model, not application source. Model SHA256 and pip check passed. Isolated BuildKit cold test took 184.079 s, including 35.7 s export. Fresh nested Docker engine with zero images took 122.979 s including actual download/build/run, excluding test infrastructure setup and source copy. Both sample audits succeeded. Compose separately passed with cached layers; repeated execution preserved the same three ledger records and head hash despite three duplicate IDs.
- Final local regression: 104 passed, one Starlette/AnyIO deprecation warning, 9.13 s; pip check passed. Final CI/remote checkout not yet verified. No claim that all network environments meet 180 s.
