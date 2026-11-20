"""Prepare the Kaggle B1 block kernel (build only; run at execution time).

Mints a short-lived owner slot, stages the block code tree plus the VM wrapper,
and writes the notebook/metadata. Publication and submission are done by the
caller with the project Kaggle venv immediately before the run.
"""
import argparse
import hashlib
import json
import shutil
import sys
import time
import types
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
TRANSPORT = ROOT / 'webhelp/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/drive_transport_20261021'
DRIVE_PRIVATE = ROOT / '.runtime/drive_transport_20261021/private'
BLOCK_DIR = ROOT / 'research/b1_remaining_kaggle_20261025/paired_evaluation001/job_prepare004'
WRAPPER = ROOT / 'research/b1_remaining_kaggle_20261025/paired_evaluation001/kaggle_block_20261028/run_block_vm.py'
SCOPES = ['https://www.googleapis.com/auth/drive.readonly',
          'https://www.googleapis.com/auth/drive.file']

if sys.platform == 'win32':
    _fcntl = types.ModuleType('fcntl')
    _fcntl.LOCK_EX = _fcntl.LOCK_NB = _fcntl.LOCK_UN = 0
    _fcntl.flock = lambda *a, **k: None
    sys.modules['fcntl'] = _fcntl
sys.path.insert(0, str(TRANSPORT))
from drive_transport_models_v2 import LocalAuth  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    parser.add_argument('--slot-dataset', default='b1-block-slot-20261028-001')
    parser.add_argument('--code-dataset', default='b1-block-code-20261028')
    parser.add_argument('--kernel-id', default='lotus30/b1-block-20261028-001')
    parser.add_argument('--title', default='B1 Block 20261028 001')
    parser.add_argument('--endpoint', default='lotus30/b1-block-20261028-001/version/1')
    parser.add_argument('--slot-seconds', type=int, default=3000)
    parser.add_argument('--lease-seconds', type=int, default=9900)
    args = parser.parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    auth = LocalAuth(private=DRIVE_PRIVATE)
    token, expiry = auth.bearer(force=True)
    if expiry is None:
        raise SystemExit('Actual credential expiry required')
    if expiry.tzinfo is None:
        from datetime import timezone
        expiry = expiry.replace(tzinfo=timezone.utc)
    expires = min(expiry.timestamp(), time.time() + args.slot_seconds)
    slot_dir = out / 'slot_dataset'
    slot_dir.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps({'access_token': token, 'expires_at_epoch': expires,
                       'scopes': list(SCOPES)}, sort_keys=True) + '\n').encode()
    (slot_dir / 'access.json').write_bytes(raw)
    (slot_dir / 'dataset-metadata.json').write_text(json.dumps(
        {'title': 'B1 Block Slot 20261028 001', 'id': 'lotus30/' + args.slot_dataset,
         'licenses': [{'name': 'other'}]}, indent=1) + '\n', encoding='utf-8')

    code_dir = out / 'code_dataset'
    code_dir.mkdir(parents=True, exist_ok=True)
    target = code_dir / 'research/b1_remaining_kaggle_20261025/paired_evaluation001/job_prepare004'
    target.mkdir(parents=True, exist_ok=True)
    (code_dir / 'research/__init__.py').write_bytes((ROOT / 'research/__init__.py').read_bytes())
    for name in ('__init__.py', 'block_job.py', 'entry_block.py', 'BLOCK001.json', 'SPEC_BLOCK.json'):
        (target / name).write_bytes((BLOCK_DIR / name).read_bytes())
    (code_dir / 'run_block_vm.py').write_bytes(WRAPPER.read_bytes())
    transport_src = ROOT / 'research/b1_remaining_kaggle_20261025/paired_evaluation001/kaggle_t1_transport001'
    transport_dst = code_dir / 'kaggle_t1_transport001'
    transport_dst.mkdir(parents=True, exist_ok=True)
    for name in ('contents.py', 'store_backend.py', 'relay.py', 'kaggle_runtime.py', 'mailbox.py'):
        (transport_dst / name).write_bytes((transport_src / name).read_bytes())
    (code_dir / 'drive_transport_models_v2.py').write_bytes(
        (TRANSPORT / 'drive_transport_models_v2.py').read_bytes())
    (code_dir / 'dataset-metadata.json').write_text(json.dumps(
        {'title': 'B1 Block Code 20261028', 'id': 'lotus30/' + args.code_dataset,
         'licenses': [{'name': 'other'}]}, indent=1) + '\n', encoding='utf-8')

    slot_path = '/kaggle/input/datasets/lotus30/' + args.slot_dataset + '/access.json'
    code_root = '/kaggle/input/datasets/lotus30/' + args.code_dataset
    packet_tar = '/kaggle/input/datasets/lotus30/b1-paired-inputs-20261027-g002-bin/INPUT_PACKET.tar.bin'
    wheels = '/kaggle/input/datasets/lotus30/doastra-original-cp313-environment-20261024-v2'
    notebook_uuid = str(uuid.uuid4())
    remote = '/b1-t1/block-20261028-001'
    code = (
        'import json, subprocess, sys\n'
        'run = subprocess.run([sys.executable, "-B", ' + repr(code_root + '/run_block_vm.py') + ',\n'
        '    "--packet-tar", ' + repr(packet_tar) + ', "--wheels", ' + repr(wheels) + ',\n'
        '    "--slot", ' + repr(slot_path) + ', "--code-root", ' + repr(code_root) + ',\n'
        '    "--endpoint", ' + repr(args.endpoint) + ',\n'
        '    "--notebook-uuid", ' + repr(notebook_uuid) + ', "--remote", ' + repr(remote) + ',\n'
        '    "--lease-seconds", ' + repr(str(args.lease_seconds)) + '],\n'
        '    check=False)\n'
        'print(json.dumps({"returncode": run.returncode}))\n'
        'if run.returncode:\n'
        '    raise SystemExit(run.returncode)\n')
    notebook = dict(nbformat=4, nbformat_minor=5,
                    metadata=dict(kernelspec=dict(name='python3', display_name='Python 3',
                                                  language='python'),
                                  language_info=dict(name='python')),
                    cells=[dict(id='b1-block', cell_type='code', metadata={},
                                execution_count=None, outputs=[],
                                source=code.splitlines(keepends=True))])
    (out / 'qualification.ipynb').write_text(json.dumps(notebook, indent=1) + '\n', encoding='utf-8')
    metadata = {'id': args.kernel_id, 'title': args.title,
                'code_file': 'qualification.ipynb', 'language': 'python',
                'kernel_type': 'notebook', 'is_private': True,
                'enable_gpu': True, 'enable_tpu': False, 'enable_internet': True,
                'dataset_sources': ['lotus30/b1-paired-inputs-20261027-g002-bin',
                                    'lotus30/doastra-original-cp313-environment-20261024-v2',
                                    'lotus30/' + args.slot_dataset,
                                    'lotus30/' + args.code_dataset],
                'competition_sources': [], 'kernel_sources': []}
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=1) + '\n', encoding='utf-8')
    summary = dict(status='B1_BLOCK_KERNEL_PREPARED_NOT_SUBMITTED', kernel_id=args.kernel_id,
                   endpoint=args.endpoint, notebook_uuid=notebook_uuid, remote=remote,
                   slot_dataset=args.slot_dataset, code_dataset=args.code_dataset,
                   slot_sha256=hashlib.sha256(raw).hexdigest(),
                   slot_expires_at_epoch=expires, lease_seconds=args.lease_seconds, out=str(out))
    (out / 'PREPARED.json').write_text(json.dumps(summary, indent=1, sort_keys=True) + '\n',
                                       encoding='utf-8')
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
