
from src.core.schemas import EventType

from src.processing.worker_pool import (
    AuditWorkerPool,
)

from src.storage.database import (
    AuditDatabase,
)

from src.simulation.call_generator import (
    CallGenerator,
)


def test_parallel_processing_completeness():

    generator = CallGenerator(seed=42)

    calls = [

        generator.generate()

        for _ in range(100)
    ]

    pool = AuditWorkerPool(

        workers=4,

        mode="invariant",
    )

    outcomes = pool.process_batch(calls)

    assert len(outcomes) == 100

    assert all(

        outcome.error is None

        for outcome in outcomes
    )

    assert {

        outcome.call_id

        for outcome in outcomes

    } == {

        call.call_id

        for call in calls
    }


def test_bounded_pending_tasks():

    generator = CallGenerator(seed=42)

    pool = AuditWorkerPool(

        workers=4,

        max_pending=8,

        mode="invariant",
    )

    count = sum(

        1

        for _ in pool.process_stream(

            generator.generate()

            for _ in range(100)
        )
    )

    assert count == 100

    assert pool.peak_pending <= 8


def test_concurrent_database_writes(tmp_path):

    database = AuditDatabase(
        tmp_path / "concurrent.db"
    )

    generator = CallGenerator(seed=42)

    pool = AuditWorkerPool(

        workers=4,

        mode="invariant",

        database=database,
    )

    outcomes = pool.process_batch(

        generator.generate()

        for _ in range(100)
    )

    assert len(outcomes) == 100

    assert all(

        outcome.error is None

        for outcome in outcomes
    )

    assert database.count() == 100

    assert database.verify_integrity()[
        "valid"
    ] is True


def test_duplicate_calls_are_idempotent(tmp_path):

    database = AuditDatabase(
        tmp_path / "duplicate.db"
    )

    call = CallGenerator().generate(
        "compliant"
    )

    pool = AuditWorkerPool(

        workers=8,

        mode="invariant",

        database=database,
    )

    outcomes = pool.process_batch(

        call.model_copy(deep=True)

        for _ in range(30)
    )

    assert len(outcomes) == 30

    assert all(

        outcome.error is None

        for outcome in outcomes
    )

    assert database.count() == 1

    assert sum(

        outcome.duplicate

        for outcome in outcomes

    ) == 29

    assert database.verify_integrity()[
        "valid"
    ] is True


def test_conflicting_duplicate_rejected(tmp_path):

    database = AuditDatabase(
        tmp_path / "conflict.db"
    )

    call = CallGenerator().generate(
        "compliant"
    )

    pool = AuditWorkerPool(

        workers=2,

        mode="invariant",

        database=database,
    )

    original = pool.process_one(call)

    assert original.error is None

    modified = call.model_copy(deep=True)

    for event in modified.events:

        if (
            event.event_type
            == EventType.ACTION_EXECUTED
        ):

            event.metadata[
                "amount_minor"
            ] += 1000

    conflict = pool.process_one(modified)

    assert conflict.error is not None

    assert "AuditConflictError" in conflict.error

    assert database.count() == 1


def test_conflicting_audit_context_rejected(
    tmp_path,
):

    database = AuditDatabase(
        tmp_path / "context.db"
    )

    call = CallGenerator().generate(
        "compliant"
    )

    first = AuditWorkerPool(

        workers=1,

        mode="invariant",

        database=database,
    )

    second = AuditWorkerPool(

        workers=1,

        mode="hybrid",

        database=database,
    )

    assert first.process_one(
        call
    ).error is None

    result = second.process_one(call)

    assert result.error is not None

    assert "AuditConflictError" in result.error


def test_invalid_input_does_not_stop_workers():

    generator = CallGenerator()

    calls = [

        generator.generate("compliant"),

        {"call_id": "malformed"},

        generator.generate("compliant"),
    ]

    pool = AuditWorkerPool(

        workers=2,

        mode="invariant",
    )

    outcomes = pool.process_batch(calls)

    assert len(outcomes) == 3

    assert sum(

        outcome.error is not None

        for outcome in outcomes

    ) == 1

    assert sum(

        outcome.result is not None

        for outcome in outcomes

    ) == 2


def test_parallel_and_sequential_consistency():

    generator = CallGenerator(seed=123)

    calls = [

        generator.generate()

        for _ in range(50)
    ]

    sequential = AuditWorkerPool(

        workers=1,

        mode="hybrid",
    )

    parallel = AuditWorkerPool(

        workers=4,

        mode="hybrid",
    )

    def normalize(outcomes):

        assert all(

            outcome.error is None

            for outcome in outcomes
        )

        return {

            outcome.call_id:

                outcome.result.model_dump(

                    exclude={
                        "processing_time_ms",
                    }
                )

            for outcome in outcomes
        }

    first = normalize(
        sequential.process_batch(calls)
    )

    second = normalize(
        parallel.process_batch(calls)
    )

    assert first == second


def test_database_survives_duplicate_stress(
    tmp_path,
):

    database = AuditDatabase(
        tmp_path / "stress.db"
    )

    generator = CallGenerator(seed=123)

    originals = [

        generator.generate()

        for _ in range(20)
    ]

    calls = [

        call.model_copy(deep=True)

        for _ in range(5)

        for call in originals
    ]

    pool = AuditWorkerPool(

        workers=8,

        mode="invariant",

        database=database,
    )

    outcomes = pool.process_batch(calls)

    assert len(outcomes) == 100

    assert all(

        outcome.error is None

        for outcome in outcomes
    )

    assert database.count() == 20

    assert sum(

        outcome.duplicate

        for outcome in outcomes

    ) == 80

    assert database.verify_integrity()[
        "valid"
    ] is True
