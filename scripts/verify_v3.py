"""Time the default V3 build and sample, then verify real output."""
import json
import subprocess
import time
from pathlib import Path

LIMIT = 180
IMAGE = "voiceguard-x:v3-verified"
ROOT = Path(__file__).resolve().parents[1]


def validate(output):
    def section(name):
        return json.JSONDecoder().raw_decode(output.split(name, 1)[1].lstrip())[0]
    audit = section("AUDIT EXECUTION SUMMARY")
    ledger = section("AUDIT CHAIN VERIFICATION")
    db = section("DATABASE SUMMARY")
    if (audit["mode"] != "onnx" or audit["calls_processed"] != 3
            or audit["successful_audits"] != 3 or audit["duplicate_calls"] != 0
            or audit["classification"] != {"PASS": 1, "REVIEW": 1, "FAIL": 1, "ERROR": 0}
            or ledger["valid"] is not True or ledger["checked_records"] != 3
            or db["total"] != 3):
        raise ValueError("Unexpected V3 sample or ledger result")


def main():
    start = time.monotonic()
    def remaining():
        return max(0.001, LIMIT - (time.monotonic() - start))
    try:
        subprocess.run(["docker", "build", "--platform", "linux/amd64", "--pull",
                        "--no-cache", "-t", IMAGE, "."], cwd=ROOT,
                       check=True, timeout=remaining())
        build = time.monotonic() - start
        result = subprocess.run(["docker", "run", "--rm", "--platform", "linux/amd64", IMAGE],
                                cwd=ROOT, check=True, capture_output=True, text=True,
                                timeout=remaining())
        print(result.stdout, flush=True)
        print(result.stderr, flush=True)
        validate(result.stdout)
        elapsed = time.monotonic() - start
        print(f"Build: {build:.3f}s; run/verification: {elapsed-build:.3f}s; total: {elapsed:.3f}s")
        if elapsed > LIMIT:
            raise ValueError("180-second budget exceeded")
        print("V3 SAMPLE VERIFIED")
    except (subprocess.SubprocessError, OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        raise SystemExit(f"FAILED: {exc}") from exc


if __name__ == "__main__":
    main()
