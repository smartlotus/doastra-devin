"""Bind a small private credential envelope to the immutable archive manifest."""
import base64
import hashlib
import json
from pathlib import Path
import re
import zlib


FIELDS = {'source_url', 'upload_url', 'drive_access_token', 'drive_expiry_epoch'}
STATIC = {'archive', 'folder_id', 'drive_file_id', 'run_id', 'prep', 'compact_results', 'expected_spec'}
PREFIX = 'AB_A_NATIVE_TRANSFER_RECEIPT_V2 '


def compose(raw, binding):
    if len(raw.encode()) > 16 * 1024 or len(binding) > 256 * 1024:
        raise ValueError('Transfer envelope exceeds its bound')
    envelope = json.loads(raw)
    if set(envelope) != FIELDS | {'binding_sha256'}:
        raise ValueError('Unexpected transfer envelope fields')
    if hashlib.sha256(binding).hexdigest() != envelope['binding_sha256']:
        raise ValueError('Immutable transfer manifest differs')
    static = json.loads(binding)
    if set(static) != STATIC:
        raise ValueError('Unexpected immutable transfer fields')
    return dict(static, **{key: envelope[key] for key in FIELDS})


def decode_receipt_log(log):
    matches = re.findall(re.escape(PREFIX) + r'([A-Za-z0-9+/=]+)', log)
    if len(matches) != 1 or len(matches[0]) > 64 * 1024:
        raise ValueError('One bounded native transfer receipt required')
    decoder = zlib.decompressobj()
    body = decoder.decompress(base64.b64decode(matches[0], validate=True), 256 * 1024 + 1)
    if len(body) > 256 * 1024 or not decoder.eof or decoder.unused_data:
        raise ValueError('Native transfer receipt compression differs')
    return json.loads(body)


def main():
    import os
    import signal
    import sys
    import cloud_worker as worker

    base = worker.load_base()
    signal.signal(signal.SIGALRM, base.deadline)
    signal.alarm(base.WALL_SECONDS)
    try:
        spec = compose(os.environ.pop('AB_A_TRANSFER_SPEC', ''), Path('TRANSFER_BINDING.json').read_bytes())
        spec = worker.parse_spec(json.dumps(spec, separators=(',', ':')), base)
        receipt = worker.transfer(spec, base.build_opener(base.NoRedirect()), base)
        body = json.dumps(receipt, separators=(',', ':'), allow_nan=False).encode()
        encoded = base64.b64encode(zlib.compress(body, 9)).decode()
        if len(body) > 256 * 1024 or len(encoded) > 48 * 1024:
            raise ValueError('Native transfer receipt exceeds its output bound')
        print(PREFIX + encoded, flush=True)
        return 0
    except Exception:
        print('AB_A_NATIVE_TRANSFER_FAILED invalid_input_or_transport_failure', file=sys.stderr, flush=True)
        return 1
    finally:
        signal.alarm(0)


if __name__ == '__main__':
    raise SystemExit(main())
