"""One bounded readback of the existing native wheelhouse; no cloud allocation."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .environment import ARCHIVES, sha

ROOT = Path(__file__).resolve().parents[2]
ATTEMPT = ROOT / '.runtime/mx_kaggle_20261025/native001'
FILE_ID = '1Wrf7P29z4Qub-NUI02LKOFGdpx0NhGSD'


def save(path, value):
    with path.open('x', encoding='utf8') as stream:
        json.dump(value, stream, indent=2);stream.flush();os.fsync(stream.fileno())


def worker():
    from scripts.colab_maintenance_20261021.storage.mainline_access_v4 import export_mainline, READER_REL, READER_SHA
    from scripts.colab_maintenance_20261021.storage.readonly_drive import create
    from research.pusht_dataset192_export_fix_20261023 import transport_put_v4 as transport
    from research.pusht_dataset192_mainline_recovery_v7_20261023.route import FrozenRoute
    ref = ARCHIVES['native']
    try:
        route = FrozenRoute(transport, export_mainline)
        access = route.export(ATTEMPT / 'ACCESS_EXPORT.json', minimum=300)
        if access.get('status') != 'MAINLINE_ACCESS_V2_READY':
            raise ValueError('Existing read access unavailable')
        reader = create(ROOT / READER_REL, READER_SHA, access['access_path'], session=route.session())
        route.check()
        partial = ATTEMPT / 'native.tar.partial'
        with partial.open('xb') as out:
            count = reader.verify_bytes(FILE_ID, ref['sha256'], ref['bytes'], out)
            out.flush();os.fsync(out.fileno())
        if count != ref['bytes'] or partial.stat().st_size != count or sha(partial) != ref['sha256']:
            raise ValueError('Native archive full readback differs')
        os.link(partial, ATTEMPT / 'native.tar')
        partial.unlink()
        save(ATTEMPT / 'READBACK.json', dict(status='ORIGINAL_NATIVE_ARCHIVE_FULL_BYTES_VERIFIED',
            file_id=FILE_ID, **ref, original_object_modified=False, provider_GETs=1,
            provider_writes=0, VM_calls=0, model_calls=0, route=route.receipt()))
        return 0
    except BaseException as error:
        save(ATTEMPT / 'ERROR.json', dict(error_type=type(error).__name__, automatic_retry=False,
            status='PRESERVE_PARTIAL_OR_ACCESS_AUDIT', VM_calls=0))
        return 2


def main():
    ATTEMPT.mkdir(parents=True, exist_ok=False)
    save(ATTEMPT / 'INTENT.json', dict(file_id=FILE_ID, **ARCHIVES['native'],
        deadline_seconds=180, automatic_retry=False, provider_writes=0, VM_calls=0))
    started = time.monotonic()
    with (ATTEMPT / 'worker.log').open('xb') as log:
        try:
            child = subprocess.run([sys.executable, '-B', '-m',
                'research.mx_kaggle_20261025.restore_native', '--worker'], cwd=ROOT,
                stdout=log, stderr=subprocess.STDOUT, timeout=180)
            result = dict(returncode=child.returncode, timed_out=False)
        except subprocess.TimeoutExpired:
            result = dict(returncode=None, timed_out=True)
    result.update(elapsed_seconds=time.monotonic()-started, automatic_retry=False)
    save(ATTEMPT / 'EXIT.json', result)
    # Worker success requires retained actual bytes, not just an exit code.
    if result['returncode'] == 0:
        ref = ARCHIVES['native'];path=ATTEMPT/'native.tar'
        if path.stat().st_size != ref['bytes'] or sha(path) != ref['sha256']:
            raise ValueError('Retained native readback differs')
        print(json.dumps(json.loads((ATTEMPT/'READBACK.json').read_bytes()), indent=2))
        return 0
    print(json.dumps(result));return 2


if __name__ == '__main__':
    if sys.argv[1:] == ['--worker']:
        raise SystemExit(worker())
    if sys.argv[1:]:
        raise SystemExit('Fixed native archive readback accepts no overrides')
    raise SystemExit(main())
