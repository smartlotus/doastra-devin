"""Build, verify and restore a pinned, non-executable P3A evidence package.

Only standard-library I/O. No provider, model, native, lifecycle or credential calls.
Restoration is into a new directory in this work package, never into a frozen run.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import zipfile

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/p3a_kaggle_20261026'
RUN = 'runs/p3a_data_scale_20261020_v3'
PROV = 'reports/20261020_p3a_post_censoring_decision_v1/ASSET_PROVENANCE_11.json'
SUMMARY = 'reports/20261020_p3a_reentry_v3/STAGE_SUMMARY.json'
RAW = 'reports/20261020_p3a_reentry_v3/TERMINAL_RAW_MANIFEST.json'
FINAL = 'reports/20261020_p3a_minimal_json_producer_v1/FINAL_RESULT.json'
PINS = {
    PROV: 'a54f94b8c5cb016399f7b495b0a5e5aa064cefd0b11492b334176ec745672efb',
    SUMMARY: 'b0be7f09445b3c24036d2538f48a17bd28f0c396a9ed06b9cd16ba9e918583e1',
    RAW: '0b66981868888f9ca27877e7df619d9984e0cb581958e3191221fcd9e738532b',
    FINAL: '6e66ab777b8045d75df6907283b2d09b6b6f49a7d5f9a655e25b8a635a5d9264',
}
DIGEST = '446b440d4ef5a963215cd9a2cb2bf2c6d5a3fe8970f5a235aaad4b3c9de69faa'
ROLE = 'SELECTED_ENGINEERING_ASSETS_NOT_FORMAL_TRAINING_POOL'
MAX_BYTES = 64 * 1024 * 1024


def sha(data):
    return hashlib.sha256(data).hexdigest()


def decode(data):
    return json.loads(data.decode('utf-8-sig'))


def safe_name(name):
    p = PurePosixPath(name)
    if not name or p.is_absolute() or '..' in p.parts or '\\' in name or ':' in name or str(p) != name:
        raise ValueError('Unsafe archive path: ' + name)
    return name


def output_path(path):
    path = Path(path).resolve()
    if path == OUT.resolve() or not path.is_relative_to(OUT.resolve()):
        raise ValueError('Output must be a new child of this package report directory')
    return path


def expected_inputs(read):
    """Recover exact allowlist from independently pinned historical manifests."""
    for name, digest in PINS.items():
        if sha(read(name)) != digest:
            raise ValueError('Historical input identity differs: ' + name)
    prov, summary, raw, final = [decode(read(p)) for p in (PROV, SUMMARY, RAW, FINAL)]
    if summary['run_closed'] is not True or final['no_auto_successor'] is not True:
        raise ValueError('Closed route boundary changed')
    if final['status'] != 'STOP_PRODUCER_BOOTSTRAP' or prov['parent_contract_digest'] != DIGEST:
        raise ValueError('Terminal identity changed')
    expected = dict(PINS)
    raw_hashes = {k.replace('\\', '/'): v for k, v in raw['files_sha256'].items()}
    for asset in prov['assets']:
        for name, digest in asset['source_files_sha256'].items():
            safe_name(name)
            if raw_hashes.get(name) != digest:
                raise ValueError('Asset/raw manifest disagreement')
            expected[RUN + '/' + name] = digest
    # Carry failure and pending-UNKNOWN evidence, not just selected successes.
    for name in ('BUDGET.json', 'ERROR.json', 'COVERAGE_AT_ERROR.json', 'collection/unit_9_receipt.json'):
        expected[RUN + '/' + name] = raw_hashes[name]
    if len(prov['assets']) != 11 or summary['registered'] != 64 or summary['unknown_root_not_replayable'] != 2036102112:
        raise ValueError('Cohort boundary changed')
    return expected


def check_contents(read, names):
    expected = expected_inputs(read)
    if set(names) != set(expected):
        raise ValueError('Missing or unregistered package members')
    total = 0
    files = {}
    for name, digest in sorted(expected.items()):
        safe_name(name)
        data = read(name)
        total += len(data)
        if total > MAX_BYTES or sha(data) != digest:
            raise ValueError('Payload identity or finite size limit failed: ' + name)
        files[name] = dict(sha256=digest, bytes=len(data))
    budget = decode(read(RUN + '/BUDGET.json'))
    rows = budget['collection_rows']
    if budget['contract_digest'] != DIGEST or budget['status'] != 'INCOMPLETE' or budget['updates'] != 0:
        raise ValueError('Closed run state differs')
    if len(rows) != 12 or sum(r['label_qualified'] for r in rows) != 11:
        raise ValueError('Raw committed/qualified counts differ')
    if budget['pending']['key'] != 'collect:2036102112|home':
        raise ValueError('UNKNOWN identity differs')
    return dict(schema='p3a-engineering-asset-recovery-v1', role=ROLE, launch_ready=False,
                resume_allowed=False, registered=64, qualified=11, hold_fail=1, unknown=1,
                not_run=51, formal_updates=0, contract_digest=DIGEST,
                no_auto_successor=True, payload_bytes=total, files=files)


def build(path):
    path = output_path(path)
    def read(name):
        source = (ROOT / safe_name(name)).resolve()
        if not source.is_relative_to(ROOT):
            raise ValueError('Source escaped project')
        return source.read_bytes()
    expected = expected_inputs(read)
    manifest = check_contents(read, expected)
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, 'x', compression=zipfile.ZIP_STORED) as z:
        for name, details in manifest['files'].items():
            data = read(name)
            if sha(data) != details['sha256']:
                raise ValueError('Source changed during packaging')
            info = zipfile.ZipInfo(name, (2026, 10, 26, 0, 0, 0))
            z.writestr(info, data)
        z.writestr(zipfile.ZipInfo('MANIFEST.json', (2026, 10, 26, 0, 0, 0)),
                   json.dumps(manifest, indent=2, sort_keys=True))
    return verify(path)


def inspect_zip(z):
    infos = z.infolist()
    names = [safe_name(i.filename) for i in infos]
    if len(names) != len(set(names)) or sum(i.file_size for i in infos) > MAX_BYTES:
        raise ValueError('Duplicate member or size limit')
    if any(i.is_dir() or (i.external_attr >> 16) & 0o170000 == 0o120000 for i in infos):
        raise ValueError('Only regular evidence members accepted')
    if 'MANIFEST.json' not in names:
        raise ValueError('Missing manifest')
    manifest = check_contents(z.read, set(names) - {'MANIFEST.json'})
    if decode(z.read('MANIFEST.json')) != manifest:
        raise ValueError('Manifest declaration differs from pinned evidence')
    return manifest


def verify(path):
    with zipfile.ZipFile(path) as z:
        manifest = inspect_zip(z)
    return dict(status='PASS_ASSET_PACKAGE_ONLY', archive_sha256=sha(Path(path).read_bytes()),
                archive_bytes=Path(path).stat().st_size, member_count=len(manifest['files']) + 1,
                **{k: v for k, v in manifest.items() if k != 'files'})


def restore(path, destination):
    destination = output_path(destination)
    # Validate the entire pinned package before creating any destination files.
    with zipfile.ZipFile(path) as z:
        manifest = inspect_zip(z)
        destination.mkdir(parents=True, exist_ok=False)
        for name in [*manifest['files'], 'MANIFEST.json']:
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as f:
                f.write(z.read(name))
    restored = check_contents(lambda n: (destination / n).read_bytes(), manifest['files'])
    if restored != manifest:
        raise ValueError('Restore readback mismatch')
    return dict(status='PASS_ASSET_RESTORE_ONLY', files_verified=len(manifest['files']),
                payload_bytes=manifest['payload_bytes'], launch_ready=False, resume_allowed=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['build', 'verify', 'restore'])
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--destination', type=Path)
    args = parser.parse_args()
    if args.action == 'build':
        result = build(args.archive)
    elif args.action == 'verify':
        result = verify(args.archive)
    else:
        if args.destination is None:
            parser.error('restore requires --destination')
        result = restore(args.archive, args.destination)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
