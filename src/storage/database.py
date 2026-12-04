
import json
import sqlite3

from pathlib import Path
from datetime import datetime, timezone
from contextlib import contextmanager

from src.core.schemas import AuditResult

from src.storage.hash_chain import (
    HashChain,
    GENESIS_HASH,
    canonical_json,
)


class AuditConflictError(Exception):
    pass


class AuditDatabase:

    def __init__(
        self,
        database_path="data/voiceguard.db",
    ):

        self.path = Path(database_path)

        self.path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.initialize()

    @contextmanager
    def connection(self):

        conn = sqlite3.connect(
            str(self.path),
            timeout=30,
            isolation_level=None,
        )

        conn.row_factory = sqlite3.Row

        conn.execute(
            "PRAGMA busy_timeout = 30000"
        )

        try:
            yield conn

        finally:
            conn.close()

    def initialize(self):

        with self.connection() as conn:

            conn.execute(
                "PRAGMA journal_mode = WAL"
            )

            conn.execute("""
                CREATE TABLE IF NOT EXISTS audits (

                    sequence INTEGER PRIMARY KEY,

                    call_id TEXT NOT NULL UNIQUE,

                    input_hash TEXT NOT NULL,

                    audit_context TEXT NOT NULL,

                    status TEXT NOT NULL,

                    risk_score REAL NOT NULL,

                    policy_version TEXT NOT NULL,

                    created_at TEXT NOT NULL,

                    payload_json TEXT NOT NULL,

                    previous_hash TEXT NOT NULL,

                    record_hash TEXT NOT NULL
                )
            """)

            conn.execute("""
                CREATE INDEX IF NOT EXISTS
                idx_audit_status
                ON audits(status)
            """)

            conn.execute("""
                CREATE INDEX IF NOT EXISTS
                idx_audit_risk
                ON audits(risk_score DESC)
            """)

    def get(
        self,
        call_id,
        input_hash=None,
        audit_context=None,
    ):

        with self.connection() as conn:

            row = conn.execute(
                """
                SELECT input_hash,
                       audit_context,
                       payload_json
                FROM audits
                WHERE call_id = ?
                """,
                (call_id,),
            ).fetchone()

        if row is None:
            return None

        if (
            input_hash is not None
            and row["input_hash"] != input_hash
        ):

            raise AuditConflictError(
                f"Conflicting payload for {call_id}"
            )

        if (
            audit_context is not None
            and row["audit_context"] != audit_context
        ):

            raise AuditConflictError(
                f"Conflicting audit context for {call_id}"
            )

        payload = json.loads(
            row["payload_json"]
        )

        return AuditResult.model_validate(
            payload["result"]
        )

    def save(
        self,
        result,
        input_hash,
        audit_context,
    ):

        if not isinstance(result, AuditResult):

            result = AuditResult.model_validate(
                result
            )

        with self.connection() as conn:

            # Acquire the write lock before reading
            # the previous chain head.
            conn.execute("BEGIN IMMEDIATE")

            try:

                existing = conn.execute(
                    """
                    SELECT input_hash,
                           audit_context,
                           payload_json
                    FROM audits
                    WHERE call_id = ?
                    """,
                    (result.call_id,),
                ).fetchone()

                if existing is not None:

                    if (
                        existing["input_hash"] != input_hash

                        or existing["audit_context"]
                        != audit_context
                    ):

                        raise AuditConflictError(
                            "Call ID already exists with "
                            "different input or audit context"
                        )

                    stored = json.loads(
                        existing["payload_json"]
                    )

                    conn.commit()

                    return (
                        AuditResult.model_validate(
                            stored["result"]
                        ),
                        False,
                    )

                latest = conn.execute("""
                    SELECT sequence, record_hash
                    FROM audits
                    ORDER BY sequence DESC
                    LIMIT 1
                """).fetchone()

                sequence = (
                    latest["sequence"] + 1
                    if latest is not None
                    else 1
                )

                previous_hash = (
                    latest["record_hash"]
                    if latest is not None
                    else GENESIS_HASH
                )

                created_at = datetime.now(
                    timezone.utc
                ).isoformat()

                payload = {

                    "input_hash": input_hash,

                    "audit_context": audit_context,

                    "created_at": created_at,

                    "result": result.model_dump(
                        mode="json"
                    ),
                }

                record_hash = HashChain.calculate(
                    sequence,
                    previous_hash,
                    payload,
                )

                conn.execute(
                    """
                    INSERT INTO audits (

                        sequence,
                        call_id,
                        input_hash,
                        audit_context,
                        status,
                        risk_score,
                        policy_version,
                        created_at,
                        payload_json,
                        previous_hash,
                        record_hash

                    ) VALUES (
                        ?, ?, ?, ?, ?, ?, ?,
                        ?, ?, ?, ?
                    )
                    """,

                    (
                        sequence,
                        result.call_id,
                        input_hash,
                        audit_context,
                        result.status.value,
                        result.risk_score,
                        result.policy_version,
                        created_at,
                        canonical_json(payload),
                        previous_hash,
                        record_hash,
                    ),
                )

                conn.commit()

                return result, True

            except Exception:

                conn.rollback()

                raise

    def count(self):

        with self.connection() as conn:

            return conn.execute(
                "SELECT COUNT(*) FROM audits"
            ).fetchone()[0]

    def summary(self):

        with self.connection() as conn:

            row = conn.execute("""
                SELECT

                    COUNT(*) AS total,

                    COALESCE(
                        SUM(status = 'PASS'), 0
                    ) AS passed,

                    COALESCE(
                        SUM(status = 'REVIEW'), 0
                    ) AS review,

                    COALESCE(
                        SUM(status = 'FAIL'), 0
                    ) AS failed,

                    COALESCE(
                        AVG(risk_score), 0
                    ) AS average_risk

                FROM audits
            """).fetchone()

            result = dict(row)

        result["average_risk"] = round(
            result["average_risk"],
            2,
        )

        return result

    def recent(
        self,
        limit=20,
        status=None,
    ):

        limit = max(
            1,
            min(int(limit), 1000),
        )

        query = """
            SELECT sequence,
                   payload_json,
                   record_hash
            FROM audits
        """

        parameters = []

        if status is not None:

            query += " WHERE status = ?"

            parameters.append(status)

        query += """
            ORDER BY sequence DESC
            LIMIT ?
        """

        parameters.append(limit)

        with self.connection() as conn:

            rows = conn.execute(
                query,
                parameters,
            ).fetchall()

        return [

            {
                "sequence": row["sequence"],

                "record_hash": row["record_hash"],

                **json.loads(
                    row["payload_json"]
                ),
            }

            for row in rows
        ]

    def checkpoint(self):

        with self.connection() as conn:

            latest = conn.execute("""
                SELECT sequence, record_hash
                FROM audits
                ORDER BY sequence DESC
                LIMIT 1
            """).fetchone()

        if latest is None:

            return {

                "sequence": 0,

                "head_hash": GENESIS_HASH,
            }

        return {

            "sequence": latest["sequence"],

            "head_hash": latest["record_hash"],
        }

    def verify_integrity(
        self,
        trusted_checkpoint=None,
    ):

        class ProjectionError(Exception):
            pass

        def records():

            with self.connection() as conn:

                cursor = conn.execute("""
                    SELECT *
                    FROM audits
                    ORDER BY sequence ASC
                """)

                for row in cursor:

                    payload = json.loads(
                        row["payload_json"]
                    )

                    result = payload["result"]

                    # Verify indexed columns against
                    # the cryptographically bound data.
                    expected = {

                        "call_id": result["call_id"],

                        "status": result["status"],

                        "risk_score": result["risk_score"],

                        "policy_version":
                            result["policy_version"],

                        "input_hash":
                            payload["input_hash"],

                        "audit_context":
                            payload["audit_context"],

                        "created_at":
                            payload["created_at"],
                    }

                    for key, value in expected.items():

                        if row[key] != value:

                            raise ProjectionError(
                                f"Indexed column mismatch: "
                                f"{key}, sequence "
                                f"{row['sequence']}"
                            )

                    yield {

                        "sequence": row["sequence"],

                        "previous_hash":
                            row["previous_hash"],

                        "record_hash":
                            row["record_hash"],

                        "payload": payload,
                    }

        try:

            return HashChain.verify(
                records(),
                trusted_checkpoint,
            )

        except (
            ProjectionError,
            ValueError,
            KeyError,
            TypeError,
        ) as error:

            return {

                "valid": False,

                "reason": str(error),
            }
