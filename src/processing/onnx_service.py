"""Bounded ONNX batch auditing with the existing immutable audit ledger."""
from itertools import islice
from threading import Lock
from time import perf_counter
from src.core.schemas import CallRecord
from src.processing.worker_pool import ProcessingOutcome
from src.storage.hash_chain import fingerprint


class ONNXAuditService:
    def __init__(self, database=None, batch_size=8, pipeline=None, identity=None):
        if not 1 <= batch_size <= 8:
            raise ValueError("ONNX call batch must be 1..8")
        self.database = database
        self.batch_size = batch_size
        self.pipeline = pipeline
        self.identity = identity
        self.lock = Lock()
        self.peak_pending = 0

    def _ready(self):
        if self.pipeline is None:
            from src.processing.batch_pipeline import BatchedAuditPipeline
            self.pipeline = BatchedAuditPipeline()
        if self.identity is None:
            from src.detection.atomic_nli import HYPOTHESES, PROTECTIVE
            self.identity = fingerprint({
                "engine_version": "3.8.0",
                "mode": "onnx",
                "runtime": self.pipeline.runtime.identity,
                "policy": self.pipeline.policies.config,
                "threshold": self.pipeline.threshold,
                "context_threshold": self.pipeline.decision.context_threshold,
                "margin": self.pipeline.margin,
                "hypotheses": HYPOTHESES,
                "protective": PROTECTIVE,
                "window_size": 180, "overlap": 48,
            })

    @staticmethod
    def _error(call_id, error, started):
        return ProcessingOutcome(call_id, None, error=f"{type(error).__name__}: {str(error)[:300]}",
                                 elapsed_ms=(perf_counter()-started)*1000)

    def _batch(self, items):
        started = perf_counter()
        outputs = [None] * len(items)
        pending = []
        with self.lock:
            try:
                self._ready()
            except Exception as exc:
                return [self._error(getattr(x, "call_id", "unknown"), exc, started) for x in items]
            for i, item in enumerate(items):
                call_id = getattr(item, "call_id", "unknown")
                try:
                    call = CallRecord.model_validate(item)
                    call_id = call.call_id
                    digest = fingerprint(call.model_dump(mode="json"))
                    existing = self.database.get(call_id, digest, self.identity) if self.database else None
                    if existing is not None:
                        outputs[i] = ProcessingOutcome(call_id, existing, True, True,
                                                       elapsed_ms=(perf_counter()-started)*1000)
                    else:
                        pending.append((i, call, digest))
                except Exception as exc:
                    outputs[i] = self._error(call_id, exc, started)
            def execute(group):
                if not group:
                    return
                try:
                    results = self.pipeline.audit_batch([x[1] for x in group])
                    if len(results) != len(group) or any(
                        r.call_id != c.call_id or r.events_processed != len(c.events)
                        for (_, c, _), r in zip(group, results)
                    ):
                        raise RuntimeError("Audit result association mismatch")
                except Exception as exc:
                    # Isolate invalid/oversized calls without silently clearing them.
                    if len(group) > 1:
                        mid = len(group)//2
                        execute(group[:mid])
                        execute(group[mid:])
                    else:
                        i, call, _ = group[0]
                        outputs[i] = self._error(call.call_id, exc, started)
                    return
                for (i, call, digest), result in zip(group, results):
                    try:
                        inserted = True
                        if self.database:
                            result, inserted = self.database.save(result, digest, self.identity)
                        outputs[i] = ProcessingOutcome(call.call_id, result, self.database is not None,
                                                       not inserted, elapsed_ms=(perf_counter()-started)*1000)
                    except Exception as exc:
                        outputs[i] = self._error(call.call_id, exc, started)
            execute(pending)
        return outputs

    def process_one(self, call):
        return self._batch([call])[0]

    def process_stream(self, calls):
        self.peak_pending = 0
        iterator = iter(calls)
        while batch := list(islice(iterator, self.batch_size)):
            self.peak_pending = max(self.peak_pending, len(batch))
            yield from self._batch(batch)
