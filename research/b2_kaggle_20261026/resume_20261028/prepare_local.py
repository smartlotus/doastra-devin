"""Run the unchanged 012 input preparation in this department's new report scope.

No provider operations, credential files, native simulation, or large copies.
The original root entrypoints remain responsible for final staging and dispatch.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'reports/b2_kaggle_20261026/resume_20261028'
SOURCE = ROOT / 'research/b2_kaggle_20261026/continuation012/prepare.py'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(destination):
    destination = Path(destination).resolve()
    destination.relative_to(OUT.resolve())
    spec = importlib.util.spec_from_file_location('b2_resume_original012', SOURCE)
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    # Only this isolated instance's output scope changes; frozen files stay intact.
    original.OUT = OUT
    result = original.prepare(destination)
    prior = original.read(ROOT / 'reports/b2_kaggle_20261026/continuation012/draft001/STAGING.json')
    if result['files'] != prior['files']:
        raise ValueError('UNCHANGED_012_INPUT_IDENTITIES_REQUIRED')
    public_paths = [
        'reports/b2_kaggle_20261026/launch011_root_reentry001/BOOTSTRAP_BINDING.json',
        '.runtime/b2_kaggle_20261026/launch011/bootstrap_input001/private/READBACK.json',
    ]
    for version in ('launch011', 'continuation012'):
        for suffix in ('STAGING.json', 'upload/READBACK.json', 'lifecycle/SUBMISSION.json'):
            public_paths.append(f'reports/b2_kaggle_20261026/{version}/final001/{suffix}')
    # Existence and hashes only: never open access.json or traverse private stores.
    evidence = {p: {'exists': (ROOT / p).is_file(),
                    'sha256': sha(ROOT / p) if (ROOT / p).is_file() else None}
                for p in public_paths}
    largest = max(v['bytes'] for v in result['files'].values())
    required = result['logical_bytes'] + largest + 3 * 1024**3
    free = shutil.disk_usage(ROOT).free
    observation = dict(
        observed_utc=datetime.now(timezone.utc).isoformat(),
        status='LOCAL_INPUTS_VERIFIED_EXTERNAL_CONTINUATION_PENDING',
        original_prepare_sha256=sha(SOURCE),
        original_012_payload_identity_equal=True,
        logical_bytes=result['logical_bytes'], library_count=18,
        public_evidence=evidence, free_bytes=free,
        original_readback_floor_bytes=required,
        readback_shortfall_bytes=max(0, required-free),
        capacity_is_snapshot_not_reservation=True,
        bootstrap_remote_state='UNKNOWN_NOT_QUERIED',
        provider_calls=0, credential_reads=0, native_calls=0,
        independent_payload_copy_bytes=0,
    )
    original.save(destination / 'OBSERVATION.json', observation)
    return observation


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.destination), indent=2))
