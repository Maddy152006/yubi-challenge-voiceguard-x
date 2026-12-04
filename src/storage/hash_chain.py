
import hashlib
import json
import hmac


GENESIS_HASH = "0" * 64


def canonical_json(data):

    return json.dumps(
        data,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def sha256_text(text):

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def fingerprint(data):

    return sha256_text(
        canonical_json(data)
    )


class HashChain:

    @staticmethod
    def calculate(
        sequence,
        previous_hash,
        payload,
    ):

        record = {

            "sequence": sequence,

            "previous_hash": previous_hash,

            "payload": payload,
        }

        return fingerprint(record)

    @staticmethod
    def verify(
        records,
        trusted_checkpoint=None,
    ):

        previous_hash = GENESIS_HASH
        expected_sequence = 1

        for record in records:

            sequence = record["sequence"]

            if sequence != expected_sequence:

                return {
                    "valid": False,
                    "checked_records": expected_sequence - 1,
                    "failure_sequence": sequence,
                    "reason": "Missing or reordered record",
                }

            if not hmac.compare_digest(
                record["previous_hash"],
                previous_hash,
            ):

                return {
                    "valid": False,
                    "checked_records": expected_sequence - 1,
                    "failure_sequence": sequence,
                    "reason": "Previous hash mismatch",
                }

            calculated = HashChain.calculate(
                sequence,
                previous_hash,
                record["payload"],
            )

            if not hmac.compare_digest(
                calculated,
                record["record_hash"],
            ):

                return {
                    "valid": False,
                    "checked_records": expected_sequence - 1,
                    "failure_sequence": sequence,
                    "reason": "Record contents modified",
                }

            previous_hash = calculated
            expected_sequence += 1

        if trusted_checkpoint is not None:

            if (
                trusted_checkpoint["sequence"]
                != expected_sequence - 1

                or not hmac.compare_digest(
                    trusted_checkpoint["head_hash"],
                    previous_hash,
                )
            ):

                return {
                    "valid": False,
                    "checked_records": expected_sequence - 1,
                    "failure_sequence": None,
                    "reason": "Trusted checkpoint mismatch",
                }

        return {

            "valid": True,

            "checked_records": expected_sequence - 1,

            "failure_sequence": None,

            "reason": "Integrity verification successful",

            "head_hash": previous_hash,
        }
