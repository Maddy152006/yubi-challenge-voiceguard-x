"""Build and run the hybrid sample within the challenge's 180-second budget."""
import json
import subprocess
import time

LIMIT = 180
IMAGE = 'voiceguard-x:submission'


def main():
    start = time.monotonic()
    def remaining():
        return max(0.001, LIMIT - (time.monotonic() - start))
    try:
        subprocess.run(['docker', 'build', '-f', 'src/deployment/Dockerfile.hybrid', '-t', IMAGE, '.'], check=True, timeout=remaining())
        result = subprocess.run(['docker', 'run', '--rm', IMAGE], check=True,
                                timeout=remaining(), capture_output=True, text=True)
        print(result.stdout, flush=True)
        if result.stderr:
            print(result.stderr, flush=True)
        def section(name):
            return json.JSONDecoder().raw_decode(result.stdout.split(name, 1)[1].lstrip())[0]
        audit = section('AUDIT EXECUTION SUMMARY')
        ledger = section('AUDIT CHAIN VERIFICATION')
        if (audit['calls_processed'] != 3 or audit['successful_audits'] != 3
                or audit['classification'] != {'PASS': 1, 'REVIEW': 0, 'FAIL': 2, 'ERROR': 0}
                or not ledger['valid'] or ledger['checked_records'] != 3):
            raise RuntimeError('Sample audit or ledger verification failed')
        elapsed = time.monotonic() - start
        print(f'BUILD + SAMPLE RUN: {elapsed:.3f} seconds (limit {LIMIT})', flush=True)
        if elapsed > LIMIT:
            raise RuntimeError('Three-minute execution requirement not met')
        print('DOCKER SAMPLE VERIFIED', flush=True)
    except subprocess.TimeoutExpired as error:
        raise SystemExit(f'FAILED: build/run exceeded {LIMIT} seconds: {error}') from error
    except (OSError, subprocess.CalledProcessError, ValueError, KeyError, IndexError, RuntimeError) as error:
        raise SystemExit(f'FAILED: {error}') from error


if __name__ == '__main__':
    main()
