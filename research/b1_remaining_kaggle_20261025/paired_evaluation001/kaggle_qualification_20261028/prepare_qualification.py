"""Prepare one bounded B1 Kaggle T1 qualification (build only, no kernel push).

Mints a short-lived owner credential into a private slot dataset, builds the
qualification notebook and the Kaggle kernel metadata.  It does not submit the
kernel, does not create a VM and does not write any scientific result.
"""
import argparse
import hashlib
import json
import os
import sys
import time
import types
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
ADAPTER = ROOT / 'research/b1_remaining_kaggle_20261025/paired_evaluation001/kaggle_t1_transport001'
TRANSPORT = ROOT / 'webhelp/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/drive_transport_20261021'
DRIVE_PRIVATE = ROOT / '.runtime/drive_transport_20261021/private'
RECEIPT = ROOT / 'reports/b1_remaining_kaggle_20261025/paired_evaluation001/input_publication002/verified_ranges/001/RESULT.json'
SCOPES = ['https://www.googleapis.com/auth/drive.readonly',
          'https://www.googleapis.com/auth/drive.file']

if sys.platform == 'win32':
    # The pinned transport uses fcntl advisory locks; this host is the single
    # writer for one event, so a no-op lock preserves its serialisation here.
    _fcntl = types.ModuleType('fcntl')
    _fcntl.LOCK_EX = _fcntl.LOCK_NB = _fcntl.LOCK_UN = 0
    _fcntl.flock = lambda *a, **k: None
    sys.modules['fcntl'] = _fcntl

sys.path.insert(0, str(ROOT / 'research/kaggle_adapter_20261024'))
sys.path.insert(0, str(TRANSPORT))
PACKAGE = types.ModuleType('b1_kaggle_adapters')
PACKAGE.__path__ = [str(ADAPTER)]
sys.modules['b1_kaggle_adapters'] = PACKAGE
from b1_kaggle_adapters import kaggle_runtime  # noqa: E402
from drive_transport_models_v2 import LocalAuth  # noqa: E402


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def publish_slot(destination, dataset_id, title):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    auth = LocalAuth(private=DRIVE_PRIVATE)
    token, expiry = auth.bearer(force=True)
    if expiry is None:
        raise SystemExit('Actual credential expiry required')
    if expiry.tzinfo is None:
        # google-auth returns a naive UTC expiry; .timestamp() would otherwise
        # interpret it as local time and place the slot hours in the past.
        from datetime import timezone
        expiry = expiry.replace(tzinfo=timezone.utc)
    expires = min(expiry.timestamp(), time.time() + 1200)
    slot = {'access_token': token, 'expires_at_epoch': expires, 'scopes': list(SCOPES)}
    raw = (json.dumps(slot, sort_keys=True) + '\n').encode()
    (destination / 'access.json').write_bytes(raw)
    (destination / 'dataset-metadata.json').write_text(json.dumps(
        {'title': title, 'id': dataset_id, 'licenses': [{'name': 'other'}]}, indent=1) + '\n',
        encoding='utf-8')
    # Publication itself is done by the project Kaggle venv (separate process),
    # because this interpreter has google-auth but not the Kaggle SDK.
    return {'slot_sha256': hashlib.sha256(raw).hexdigest(),
            'expires_at_epoch': expires,
            'dataset': dataset_id,
            'slot_dir': str(destination.resolve())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--kernel-id', default='lotus30/b1-kaggle-qual-20261028-003')
    parser.add_argument('--title', default='B1 Kaggle Qual 20261028 003')
    parser.add_argument('--endpoint', default=None)
    parser.add_argument('--slot-dataset', default='lotus30/b1-kaggle-t1-slot-20261028-001')
    parser.add_argument('--out', required=True)
    parser.add_argument('--relay-seconds', type=int, default=1500)
    parser.add_argument('--hard-seconds', type=int, default=1800)
    parser.add_argument('--wait-seconds', type=int, default=120)
    parser.add_argument('--max-child-seconds', type=int, default=1700)
    args = parser.parse_args()
    endpoint = args.endpoint or (args.kernel_id + '/version/1')
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    slot_dir = out / 'slot_dataset'
    slot = publish_slot(slot_dir, args.slot_dataset, 'B1 Kaggle T1 Slot 20261028 001')
    notebook_uuid = str(uuid.uuid4())
    mount = '/kaggle/input'
    # Kaggle mounts datasets at /kaggle/input/datasets/<owner>/<slug>/.
    code_root = '/kaggle/input/datasets/lotus30/b1-kaggle-t1-adapter-20261028'
    value = {
        'receipt': str(RECEIPT),
        'mount': mount,
        'packet': mount + '/datasets/lotus30/b1-paired-inputs-20261027-g002-bin/INPUT_PACKET.tar.bin',
        'code_root': code_root,
        'adapter_dir': code_root + '/kaggle_t1_transport001',
        'protocol_dir': code_root + '/reports/branch1_t1_confirm_r2_qual_20261021',
        'work': '/kaggle/working/b1_t1',
        'remote': '/b1-t1/qualification-20261028-001',
        'context': {'task_id': 'B1-PAIRED-EVAL-20261027', 'endpoint': endpoint,
                    'notebook_uuid': notebook_uuid,
                    'source_packet_sha256': 'ff1d2f534e0225ee6fb3b05fc1db13ea816b1d7bb028e435f2b0a8ef29b4fc40'},
        'request_id': 'qualification_renewal',
        'slot': {'path': '/kaggle/input/datasets/lotus30/' + args.slot_dataset.split('/')[-1] + '/access.json',
                 'sha256': slot['slot_sha256']},
        'store_factory': 'b1_store_factory:build',
        'store_config': {'slot_path': '/kaggle/working/b1_t1/private/access.json',
                         'private': '/kaggle/working/b1_t1/private/store'},
        'binding': {'endpoint': endpoint, 'execution_mode': 'KAGGLE_KERNEL_T1'},
        'relay_seconds': args.relay_seconds,
        'hard_seconds': args.hard_seconds,
        'wait_seconds': args.wait_seconds,
        'max_child_seconds': args.max_child_seconds,
    }
    built = kaggle_runtime.build_notebook(value, out / 'qualification.ipynb')
    metadata = {
        'id': args.kernel_id,
        'title': args.title,
        'code_file': 'qualification.ipynb',
        'language': 'python',
        'kernel_type': 'notebook',
        'is_private': True,
        'enable_gpu': False,
        'enable_tpu': False,
        'enable_internet': True,
        'dataset_sources': ['lotus30/b1-paired-inputs-20261027-g002-bin',
                            'lotus30/b1-kaggle-t1-adapter-20261028',
                            args.slot_dataset],
        'competition_sources': [],
        'kernel_sources': [],
    }
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=1) + '\n',
                                              encoding='utf-8')
    summary = dict(status='QUALIFICATION_PREPARED_NOT_SUBMITTED', endpoint=endpoint,
                   kernel_id=args.kernel_id, notebook_uuid=notebook_uuid,
                   slot_sha256=slot['slot_sha256'], slot_expires_at_epoch=slot['expires_at_epoch'],
                   slot_dir=slot['slot_dir'], slot_dataset=args.slot_dataset,
                   notebook=built, out=str(out), metadata=metadata,
                   relay_seconds=args.relay_seconds, hard_seconds=args.hard_seconds,
                   wait_seconds=args.wait_seconds)
    (out / 'PREPARED.json').write_text(json.dumps(summary, indent=1, sort_keys=True) + '\n',
                                       encoding='utf-8')
    print(json.dumps({k: summary[k] for k in ('status', 'endpoint', 'notebook_uuid',
                                              'slot_sha256', 'slot_expires_at_epoch',
                                              'slot_dir', 'slot_dataset')},
                     indent=1))


if __name__ == '__main__':
    main()
