
import json

from src.storage.hash_chain import (
    HashChain,
    GENESIS_HASH,
    fingerprint,
)

from src.storage.database import AuditDatabase

from src.processing.worker_pool import (
    AuditWorkerPool,
)

from src.simulation.call_generator import (
    CallGenerator,
)


def populate_database(tmp_path, count=5):

    database = AuditDatabase(
        tmp_path / "test.db"
    )

    generator = CallGenerator(seed=42)

    pool = AuditWorkerPool(

        workers=2,

        mode="invariant",

        database=database,
    )

    results = pool.process_batch(

        generator.generate("compliant")

        for _ in range(count)
    )

    assert all(
        r.error is None
        for r in results
    )

    return database


def test_canonical_hash_deterministic():

    first = {
        "name": "test",
        "amount": 100,
    }

    second = {
        "amount": 100,
        "name": "test",
    }

    assert fingerprint(first) == fingerprint(second)


def test_empty_chain():

    result = HashChain.verify([])

    assert result["valid"] is True

    assert result["head_hash"] == GENESIS_HASH

    assert result["checked_records"] == 0


def test_valid_audit_chain(tmp_path):

    database = populate_database(tmp_path)

    result = database.verify_integrity()

    assert result["valid"] is True

    assert result["checked_records"] == 5


def test_modified_payload_detected(tmp_path):

    database = populate_database(tmp_path)

    with database.connection() as conn:

        row = conn.execute("""
            SELECT payload_json
            FROM audits
            WHERE sequence = 2
        """).fetchone()

        payload = json.loads(
            row["payload_json"]
        )

        payload["result"]["processing_time_ms"] = 999

        conn.execute(
            """
            UPDATE audits
            SET payload_json = ?
            WHERE sequence = 2
            """,
            (json.dumps(payload),),
        )

    result = database.verify_integrity()

    assert result["valid"] is False


def test_modified_index_column_detected(tmp_path):

    database = populate_database(tmp_path)

    with database.connection() as conn:

        conn.execute("""
            UPDATE audits
            SET status = 'FAIL'
            WHERE sequence = 2
        """)

    assert database.verify_integrity()[
        "valid"
    ] is False


def test_modified_previous_hash_detected(tmp_path):

    database = populate_database(tmp_path)

    with database.connection() as conn:

        conn.execute(
            """
            UPDATE audits
            SET previous_hash = ?
            WHERE sequence = 3
            """,
            ("a" * 64,),
        )

    assert database.verify_integrity()[
        "valid"
    ] is False


def test_middle_record_deletion_detected(tmp_path):

    database = populate_database(tmp_path)

    with database.connection() as conn:

        conn.execute("""
            DELETE FROM audits
            WHERE sequence = 3
        """)

    assert database.verify_integrity()[
        "valid"
    ] is False


def test_trusted_checkpoint(tmp_path):

    database = populate_database(tmp_path)

    checkpoint = database.checkpoint()

    result = database.verify_integrity(
        checkpoint
    )

    assert result["valid"] is True


def test_tail_deletion_detected_with_checkpoint(
    tmp_path,
):

    database = populate_database(tmp_path)

    checkpoint = database.checkpoint()

    with database.connection() as conn:

        conn.execute("""
            DELETE FROM audits
            WHERE sequence = 5
        """)

    # The remaining prefix is internally valid.
    assert database.verify_integrity()[
        "valid"
    ] is True

    # The original external checkpoint
    # exposes the truncated history.
    result = database.verify_integrity(
        checkpoint
    )

    assert result["valid"] is False


def test_database_summary(tmp_path):

    database = populate_database(tmp_path)

    summary = database.summary()

    assert summary["total"] == 5

    assert summary["passed"] == 5

    assert summary["failed"] == 0


def test_database_persistence(tmp_path):

    database = populate_database(tmp_path)

    reopened = AuditDatabase(database.path)

    assert reopened.count() == 5

    assert reopened.verify_integrity()[
        "valid"
    ] is True
