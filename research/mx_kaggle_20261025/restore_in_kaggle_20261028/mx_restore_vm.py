"""VM-side MX C0/C1 restore from the owner's private Drive namespace.

Streams the two verified step250 capsules with the pinned Drive reader, checks
the exact byte count and SHA-256, and writes a small receipt. No training, no
model call, no provider write.
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from drive_transport_models_v2 import DriveAPI, ShortAuth  # noqa: E402

SLOT = Path(sys.argv[1])
OUT = Path('/tmp/mx_restore')
RESULT = Path('/kaggle/working/MX_RESTORE_RECEIPT.json')
FILES = {
    'C0': {'file_id': '1Tv0zpes5EGJGcpsBiIVw2Td7qovZFTeV',
           'bytes': 390569489,
           'sha256': 'e27f6c6b7730eedde5462c655cfc2887635457d95c1f6eb55ad0beaf14d4d837',
           'generation': 'MX-FORMAL-f6060a1f5ef8-C0-STEP0250'},
    'C1': {'file_id': '19unFTNA8E1eLa3gK0lDnUJjuAkwEzSTu',
           'bytes': 390569489,
           'sha256': 'cc844725e7208464227815b58fe61bdbf6aba8c62ed762e3dfa557e75b0d9302',
           'generation': 'MX-FORMAL-f6060a1f5ef8-C1-STEP0250'},
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    api = DriveAPI(ShortAuth(SLOT))
    rows = {}
    started = time.time()
    for arm, ref in FILES.items():
        target = OUT / (arm + '.checkpoint')
        row = {'file_id': ref['file_id'], 'expected_bytes': ref['bytes'],
               'expected_sha256': ref['sha256'], 'generation': ref['generation']}
        try:
            with target.open('xb') as out:
                count = api.verify_bytes(ref['file_id'], ref['sha256'], ref['bytes'], out)
            row['actual_bytes'] = count
            row['path'] = str(target)
            row['status'] = 'FULL_BYTES_SHA256_VERIFIED' if count == ref['bytes'] else 'SIZE_MISMATCH'
        except BaseException as exc:
            row['status'] = 'FAILED'
            row['error_type'] = type(exc).__name__
            row['error'] = str(exc)[:200]
        rows[arm] = row
    value = {'status': ('MX_C0_C1_RESTORE_VERIFIED'
                        if all(r.get('status') == 'FULL_BYTES_SHA256_VERIFIED' for r in rows.values())
                        else 'MX_C0_C1_RESTORE_INCOMPLETE'),
             'seconds': time.time() - started, 'slot': str(SLOT), 'arms': rows,
             'training_calls': 0, 'model_calls': 0, 'provider_writes': 0}
    RESULT.write_text(json.dumps(value, indent=1, sort_keys=True) + '\n', encoding='utf-8')
    print(json.dumps(value, indent=1, sort_keys=True))


if __name__ == '__main__':
    main()
