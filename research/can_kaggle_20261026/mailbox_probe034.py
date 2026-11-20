"""One real bounded mailbox readback; no experiment or provider allocation."""
import hashlib
import importlib.util
import json
from pathlib import Path
import time
import uuid

from research.can_kaggle_20261026.owner027.adapter import DriveMailbox, write


def main():
    root = Path(__file__).resolve().parents[2]
    destination = root / 'reports/can_kaggle_20261026/mailbox_probe034'
    destination.mkdir(exist_ok=False)
    source = root / 'reports/act_time_kaggle_20261026/revision007_launch/source_closure001/drive_transport.py'
    assert hashlib.sha256(source.read_bytes()).hexdigest() == '442887732886fdaa2477aee965194407ab91d961fcb87fa8c7f4e73a9e360bb1'
    spec = importlib.util.spec_from_file_location('original_drive', source)
    transport = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(transport)
    namespace = json.loads((root / 'reports/can_kaggle_20261026/cloud026/packet003/packet/DRIVE_NAMESPACE_CAN.json').read_bytes())
    channel = hashlib.sha256(b'CAN_MAILBOX_TRANSPORT_PROBE034_NO_SCIENCE').hexdigest()
    deadline = time.time() + 120
    api = transport.DriveAPI(transport.LocalAuth())
    mailbox = DriveMailbox(api, namespace['parent_id'], channel, destination / 'journal')
    message = dict(kind='TRANSPORT_PROBE', nonce=uuid.uuid4().hex,
                   channel=channel, scientific_calls=0, allocations=0)
    write(destination / 'INTENT.json', message)
    try:
        receipt = mailbox.put(message, deadline)
        rows = mailbox.list(deadline)
        matches = [r for r in rows if r['evidence_reference'] == receipt['evidence_reference']]
        if len(matches) != 1 or matches[0]['value'] != message:
            raise ValueError('Exact provider message readback mismatch')
        result = dict(status='REAL_MAILBOX_PUT_LIST_FULL_READBACK_PASS', receipt=receipt,
                      scientific_calls=0, allocations=0, external_owner_binding_verified=False)
    except Exception as error:
        result = dict(status='UNKNOWN_RECONCILE_NO_REPLAY', error_type=type(error).__name__)
    write(destination / 'RESULT.json', result)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
