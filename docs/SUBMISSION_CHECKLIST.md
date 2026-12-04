# Submission compliance checklist

- [x] Problem 4 selected; required modular source and tests present.
- [x] Fresh V3 deployment measured 122.979 s with zero initial Docker images; Compose separately verified with cached layers.
- [x] 104 local tests passed and pip check clean; synthetic adversarial and performance evidence recorded.
- [x] Public runtime digest, Linux dependency lock, model hash and attribution recorded.
- [ ] Apply final root Dockerfile/CI/documentation patch and verify commands.
- [ ] Check optional development dependency pins, upstream model notices and clean Linux CI.
- [ ] Review tracked files and history for credentials and private data.
- [ ] Complete report checkpoint SHA (800 words maximum).
- [ ] Push reviewed branch, verify reviewer access and CI, record exact final remote SHA.
- [ ] Submit name, roll, problem title, GitHub URL and final SHA to coordinator before cutoff.

The prebuilt runtime is disclosed; no claim of guaranteed network-independent startup or production safety. Report checkpoint precedes the metadata-only commit; send the exact final commit SHA separately because a commit cannot embed its own SHA.
