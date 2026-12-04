
import threading

from concurrent.futures import (
    ThreadPoolExecutor,
    wait,
    FIRST_COMPLETED,
)

from dataclasses import dataclass
from time import perf_counter

from src.core.schemas import (
    CallRecord,
    AuditResult,
)

from src.processing.audit_pipeline import (
    AuditPipeline,
)

from src.storage.hash_chain import fingerprint


@dataclass
class ProcessingOutcome:

    call_id: str

    result: AuditResult | None

    persisted: bool = False

    duplicate: bool = False

    error: str | None = None

    elapsed_ms: float = 0.0


class AuditWorkerPool:

    def __init__(
        self,
        workers=4,
        max_pending=None,
        mode="hybrid",
        database=None,
        policy_path=None,
    ):

        if workers < 1:

            raise ValueError(
                "Worker count must be positive"
            )

        self.workers = workers

        self.max_pending = (
            workers * 4
            if max_pending is None
            else max_pending
        )

        if self.max_pending < workers:

            raise ValueError(
                "max_pending cannot be below "
                "worker count"
            )

        self.mode = mode
        self.database = database
        self.policy_path = policy_path

        self.local = threading.local()

        self.peak_pending = 0

    def _get_pipeline(self):

        if not hasattr(
            self.local,
            "pipeline",
        ):

            self.local.pipeline = AuditPipeline(

                policy_path=self.policy_path,

                mode=self.mode,
            )

            self.local.audit_context = fingerprint({

                "engine_version": "2.0.0",

                "mode": self.mode,

                "policy":
                    self.local.pipeline
                    .policy_engine.config,
            })

        return self.local.pipeline

    def process_one(self, call):

        started = perf_counter()

        call_id = "unknown"

        try:

            if not isinstance(call, CallRecord):

                if isinstance(call, dict):

                    call_id = str(
                        call.get("call_id", "unknown")
                    )

                call = CallRecord.model_validate(
                    call
                )

            call_id = call.call_id

            pipeline = self._get_pipeline()

            audit_context = (
                self.local.audit_context
            )

            input_hash = None

            if self.database is not None:

                input_hash = fingerprint(
                    call.model_dump(mode="json")
                )

                existing = self.database.get(

                    call_id,

                    input_hash,

                    audit_context,
                )

                if existing is not None:

                    return ProcessingOutcome(

                        call_id=call_id,

                        result=existing,

                        persisted=True,

                        duplicate=True,

                        elapsed_ms=(
                            perf_counter() - started
                        ) * 1000,
                    )

            result = pipeline.audit(call)

            persisted = False
            duplicate = False

            if self.database is not None:

                result, inserted = (
                    self.database.save(

                        result,

                        input_hash,

                        audit_context,
                    )
                )

                persisted = True
                duplicate = not inserted

            return ProcessingOutcome(

                call_id=call_id,

                result=result,

                persisted=persisted,

                duplicate=duplicate,

                elapsed_ms=(
                    perf_counter() - started
                ) * 1000,
            )

        except Exception as error:

            return ProcessingOutcome(

                call_id=call_id,

                result=None,

                error=(
                    f"{type(error).__name__}: "
                    f"{str(error)[:300]}"
                ),

                elapsed_ms=(
                    perf_counter() - started
                ) * 1000,
            )

    def process_stream(self, calls):

        self.peak_pending = 0

        iterator = iter(calls)

        with ThreadPoolExecutor(
            max_workers=self.workers
        ) as executor:

            pending = set()

            exhausted = False

            while True:

                while (

                    not exhausted

                    and len(pending)
                    < self.max_pending

                ):

                    try:

                        call = next(iterator)

                    except StopIteration:

                        exhausted = True

                        break

                    future = executor.submit(
                        self.process_one,
                        call,
                    )

                    pending.add(future)

                    self.peak_pending = max(

                        self.peak_pending,

                        len(pending),
                    )

                if not pending:

                    break

                completed, pending = wait(

                    pending,

                    return_when=FIRST_COMPLETED,
                )

                for future in completed:

                    yield future.result()

    def process_batch(self, calls):

        return list(
            self.process_stream(calls)
        )
