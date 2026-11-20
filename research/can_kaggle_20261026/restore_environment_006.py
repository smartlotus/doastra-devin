"""One bounded root-owned GET of the original Can environment; no extraction."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import tarfile
import time

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / '.runtime/can_kaggle_20261026/environment_restore006'
REPORT = ROOT / 'reports/can_kaggle_20261026/environment_restore006'
FILE_ID = '1SvlDOlx1gJMox31Ab_z_-EwqohOJpipr'
PARENT = '1uCIA2kFBbrdkWAEgBffd9DGkA8BmOwrc'
OUTPUT_NAMESPACE = '1qieLVVOBdmSlahWJSo4UP_JTg-5GXnVV'
SIZE = 365117440
SHA = 'db1accf72b29bcec5a89008f8d3edd48170f17a1b479070d34664e05400b9db2'


def save(name, value):
    with (REPORT / name).open('x', encoding='utf8') as stream:
        json.dump(value, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())


def main():
    if os.name != 'posix':
        raise ValueError('Use existing project Linux Drive runtime')
    if shutil.disk_usage(ROOT).free < SIZE + 2 * 1024**3:
        raise ValueError('Preserve 2 GiB local headroom')
    continuation = sys.argv[1:] == ['--resume-metadata-correction']
    if sys.argv[1:] and not continuation:
        raise ValueError('Only explicit original metadata correction supported')
    seconds = 600
    if continuation:
        intent = json.loads((REPORT / 'INTENT.json').read_bytes())
        meta = json.loads((REPORT / 'METADATA_RECHECK.json').read_bytes())
        contract = json.loads((ROOT / 'reports/branch3_can_r2_20261020/can_min_path_diag_v4/CPU_PREPARATION_CONTRACT.json').read_bytes())
        original = contract['storage']['environment']
        if (intent['file_id'] != FILE_ID or meta['parents'] != [PARENT]
                or contract['storage']['namespace_parent_id'] != OUTPUT_NAMESPACE
                or any(original[k] != v for k, v in dict(file_id=FILE_ID, bytes=SIZE, sha256=SHA).items())
                or any(DEST.iterdir())):
            raise ValueError('Exact original input and metadata-only failure required')
        seconds = int(600 - (time.time() - (REPORT / 'INTENT.json').stat().st_mtime))
        if seconds <= 0:
            raise ValueError('Original read window expired')
        save('METADATA_CORRECTION_001.json', dict(reason='Original contract namespace is output; input environment has its own observed parent',
             expected_asset_parent=PARENT, original_output_namespace=OUTPUT_NAMESPACE,
             remaining_seconds=seconds, original_file_hash_unchanged=True, provider_writes=0))
    else:
        DEST.mkdir(parents=True, exist_ok=False)
        REPORT.mkdir(parents=True, exist_ok=False)
        save('INTENT.json', dict(file_id=FILE_ID, parent_id=PARENT, bytes=SIZE, sha256=SHA,
             max_seconds=600, operations='GET original metadata and media only',
             extraction=False, new_scientific_calls=0, automatic_replay=False))
    def timeout(*args):
        raise TimeoutError('Original read window expired; retain partial')
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(seconds)
    try:
        from research.pusht_formal_act_20261024.runtime_assets.drive_transport import DriveAPI, LocalAuth
        api = DriveAPI(LocalAuth())
        metadata = api.metadata(FILE_ID)
        if metadata.get('trashed') or PARENT not in metadata.get('parents', []) or int(metadata['size']) != SIZE:
            raise ValueError('Original parent/size differs')
        pending = DEST / 'environment.tar.pending'
        with pending.open('xb') as stream:
            count = api.verify_bytes(FILE_ID, SHA, SIZE, output=stream)
            stream.flush()
            os.fsync(stream.fileno())
        with pending.open('rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        if count != SIZE or pending.stat().st_size != SIZE or actual != SHA:
            raise ValueError('Complete original archive differs')
        target = DEST / 'environment.tar'
        pending.rename(target)
        with tarfile.open(target) as archive:
            members = [dict(name=m.name, bytes=m.size, type=m.type.decode('ascii'),
                            link=m.linkname) for m in archive.getmembers()]
        save('INVENTORY.json', dict(members=members,
             uncompressed_regular_bytes=sum(m['bytes'] for m in members if m['type'] in ('0', '\0'))))
        save('RESULT.json', dict(status='ORIGINAL_ENVIRONMENT_FULL_BYTES_VERIFIED_NOT_INSTALLED',
             file_id=FILE_ID, parent_id=PARENT, bytes=SIZE, sha256=actual,
             local_path=target.relative_to(ROOT).as_posix(), members=len(members),
             extraction=False, model_calls=0, native_calls=0))
        print(json.dumps(dict(status='FULL_BYTES_VERIFIED', bytes=SIZE, members=len(members))))
    except BaseException as error:
        save('CONTINUATION_ERROR_001.json' if continuation else 'ERROR.json', dict(error_type=type(error).__name__, partial_retained=True,
             automatic_replay=False, new_scientific_calls=0))
        print(json.dumps(dict(status='READ_INCOMPLETE', error_type=type(error).__name__)))
        raise SystemExit(1)
    finally:
        signal.alarm(0)


if __name__ == '__main__':
    main()
