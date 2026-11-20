"""Prepare one bounded Kaggle MX C0/C1 restore job (build only).

Mints a short-lived owner access into a private slot dataset directory, stages
the pinned Drive reader plus the VM restore script as a code dataset directory,
and writes the kernel notebook/metadata. Publication and submission are done by
the caller with the project Kaggle venv.
"""
import argparse
import hashlib
import json
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TRANSPORT = ROOT / 'webhelp/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/drive_transport_20261021'
DRIVE_PRIVATE = ROOT / '.runtime/drive_transport_20261021/private'
VM_SCRIPT = ROOT / 'research/mx_kaggle_20261025/restore_in_kaggle_20261028/mx_restore_vm.py'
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
    parser.add_argument('--slot-dataset', default='mx-restore-slot-20261028-001')
    parser.add_argument('--code-dataset', default='mx-restore-code-20261028')
    parser.add_argument('--kernel-id', default='lotus30/mx-restore-20261028-001')
    parser.add_argument('--title', default='MX Restore 20261028 001')
    parser.add_argument('--slot-seconds', type=int, default=3000)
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
        {'title': 'MX Restore Slot 20261028 001', 'id': 'lotus30/' + args.slot_dataset,
         'licenses': [{'name': 'other'}]}, indent=1) + '\n', encoding='utf-8')
    code_dir = out / 'code_dataset'
    code_dir.mkdir(parents=True, exist_ok=True)
    (code_dir / 'mx_restore_vm.py').write_bytes(VM_SCRIPT.read_bytes())
    (code_dir / 'drive_transport_models_v2.py').write_bytes(
        (TRANSPORT / 'drive_transport_models_v2.py').read_bytes())
    (code_dir / 'dataset-metadata.json').write_text(json.dumps(
        {'title': 'MX Restore Code 20261028', 'id': 'lotus30/' + args.code_dataset,
         'licenses': [{'name': 'other'}]}, indent=1) + '\n', encoding='utf-8')
    slot_path = '/kaggle/input/datasets/lotus30/' + args.slot_dataset + '/access.json'
    code_root = '/kaggle/input/datasets/lotus30/' + args.code_dataset
    code = (
        'import json, subprocess, sys\n'
        'run = subprocess.run([sys.executable, "-B", ' + repr(code_root + '/mx_restore_vm.py') +
        ', ' + repr(slot_path) + '], check=False)\n'
        'print(json.dumps({"returncode": run.returncode}))\n'
        'if run.returncode:\n'
        '    raise SystemExit(run.returncode)\n')
    notebook = dict(nbformat=4, nbformat_minor=5,
                    metadata=dict(kernelspec=dict(name='python3', display_name='Python 3',
                                                  language='python'),
                                  language_info=dict(name='python')),
                    cells=[dict(id='mx-restore', cell_type='code', metadata={},
                                execution_count=None, outputs=[],
                                source=code.splitlines(keepends=True))])
    (out / 'qualification.ipynb').write_text(json.dumps(notebook, indent=1) + '\n',
                                             encoding='utf-8')
    metadata = {'id': args.kernel_id, 'title': args.title,
                'code_file': 'qualification.ipynb', 'language': 'python',
                'kernel_type': 'notebook', 'is_private': True,
                'enable_gpu': False, 'enable_tpu': False, 'enable_internet': True,
                'dataset_sources': ['lotus30/' + args.code_dataset,
                                    'lotus30/' + args.slot_dataset],
                'competition_sources': [], 'kernel_sources': []}
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=1) + '\n',
                                              encoding='utf-8')
    summary = dict(status='MX_RESTORE_JOB_PREPARED_NOT_SUBMITTED',
                   kernel_id=args.kernel_id, slot_dataset=args.slot_dataset,
                   code_dataset=args.code_dataset, slot_path=slot_path,
                   code_root=code_root, slot_expires_at_epoch=expires,
                   slot_sha256=hashlib.sha256(raw).hexdigest(), out=str(out))
    (out / 'PREPARED.json').write_text(json.dumps(summary, indent=1, sort_keys=True) + '\n',
                                       encoding='utf-8')
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
