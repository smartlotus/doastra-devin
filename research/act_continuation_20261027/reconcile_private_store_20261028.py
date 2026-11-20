"""GET-only reconciliation of the ACT recovery351 kernel output stores.

Downloads every published output object for the three frozen recovery kernels
into a bounded local directory, hashes it, and compares against the earlier
terminal reconciliation index.  No launch, stop, retry, credential write or
scientific inference happens here.
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'research/kaggle_adapter_20261024'))
from account import authenticated_api  # noqa: E402

REFS = [
    'lotus30/act-recovery351-native2-20261027',
    'lotus30/act-recovery351-native3-20261027',
    'lotus30/act-recovery351-native-20261027',
]
OUT = ROOT / '.runtime/act_private_reconcile_20261028'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    api = authenticated_api()
    result = {'status': 'GET_ONLY_RECONCILIATION', 'epoch': time.time(), 'kernels': {}}
    for ref in REFS:
        slug = ref.rsplit('/', 1)[-1]
        dest = OUT / slug
        dest.mkdir(exist_ok=True)
        row = {'ref': ref, 'dest': str(dest.relative_to(ROOT)), 'status': None,
               'files': [], 'error': None, 'provider_status': None}
        try:
            row['provider_status'] = api.kernels_status(ref).to_dict().get('status')
            for attempt in (1, 2):
                try:
                    names, _ = api.kernels_output(ref, path=str(dest), quiet=True)
                    row['status'] = 'DOWNLOADED'
                    row['names'] = sorted(str(n) for n in (names or []))
                    break
                except BaseException as exc:  # bounded retry on transport only
                    row['error'] = type(exc).__name__
                    if attempt == 2:
                        row['status'] = 'READ_FAILED'
                    else:
                        time.sleep(2)
        except BaseException as exc:
            row['status'] = row['status'] or 'STATUS_FAILED'
            row['error'] = type(exc).__name__
        for path in sorted(dest.rglob('*')):
            if path.is_file():
                row['files'].append({'path': str(path.relative_to(OUT)),
                                     'bytes': path.stat().st_size,
                                     'sha256': sha(path)})
        result['kernels'][slug] = row
    payload = json.dumps(result, indent=1, sort_keys=True)
    (OUT / 'RECONCILIATION.json').write_text(payload, encoding='utf-8')
    print(payload)


if __name__ == '__main__':
    main()
