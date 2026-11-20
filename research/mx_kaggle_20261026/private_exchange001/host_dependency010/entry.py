"""Prospective native-host entry; dependency checks never authenticate or allocate."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[4]
SDK_PROBE = """import json,sys
import requests
from kagglesdk.kernels.types import kernels_api_service
from research.kaggle_adapter_20261024 import account
from research.b1_remaining_kaggle_20261025 import session_termination_probe
print(json.dumps(dict(status='SDK_IMPORT_ONLY_PASS', executable=sys.executable)))
"""


def check(host_python, sdk_python):
    host = Path(host_python).resolve(strict=True)
    sdk = Path(sdk_python).resolve(strict=True)
    if host != Path(sys.executable).resolve():
        raise ValueError('Run this entry with the explicitly selected native host interpreter')
    # Fail before observer claim, host construction, credentials or provider reads.
    from research.act_time_kaggle_20261026.revision005.windows_store_bridge import dependency_check
    native = dependency_check()
    child = subprocess.run([str(sdk), '-B', '-c', SDK_PROBE], cwd=ROOT,
                           capture_output=True, text=True, timeout=30)
    if child.returncode:
        raise RuntimeError('SDK import preflight failed; no observer started')
    probe = json.loads(child.stdout)
    if (probe.get('status') != 'SDK_IMPORT_ONLY_PASS'
            or Path(probe['executable']).resolve() != sdk):
        raise ValueError('SDK subprocess interpreter identity differs')
    return dict(status='HOST_AND_SDK_IMPORT_ONLY_PASS', host_python=str(host),
                sdk_python=str(sdk), host_check=native, sdk_check=probe,
                provider_calls=0, credential_reads=0, exports=0)


def run(base, prepared, output, *, host_python, sdk_python):
    evidence = check(host_python, sdk_python)
    from ..launch005.observer import run as original_run
    # Original code retains exact source/version, claims, deadlines and budgets.
    return original_run(base, prepared, output, evidence['sdk_python'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host-python', required=True)
    parser.add_argument('--sdk-python', required=True)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--base')
    parser.add_argument('--prepared')
    parser.add_argument('--output')
    args = parser.parse_args()
    if args.check_only:
        print(json.dumps(check(args.host_python, args.sdk_python)))
    else:
        if not all((args.base, args.prepared, args.output)):
            parser.error('--base, --prepared and --output are required for observation')
        run(args.base, args.prepared, args.output,
            host_python=args.host_python, sdk_python=args.sdk_python)


if __name__ == '__main__':
    main()
