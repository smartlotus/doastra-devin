"""Kaggle VM wrapper for the bounded B1 development block.

Installs the pinned environment into the user site, extracts the packet, builds
a T1 exchange base from the mounted slot, and invokes entry_block --execute.
The host side must serve T1 renewals for the duration; without it the run stops
at the first credential boundary.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import types
from pathlib import Path

OUT = Path('/kaggle/working')
RESULT = OUT / 'B1_BLOCK_VM_RESULT.json'


def note(event, **fields):
    print(json.dumps(dict(event=event, epoch=time.time(), **fields), sort_keys=True), flush=True)


def run(argv, **kwargs):
    started = time.time()
    proc = subprocess.run(argv, capture_output=True, text=True, **kwargs)
    note('run', argv=argv[:4], returncode=proc.returncode, seconds=time.time() - started,
         tail=(proc.stdout or '')[-500:], error=(proc.stderr or '')[-500:])
    return proc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--packet-tar', required=True)
    parser.add_argument('--wheels', required=True)
    parser.add_argument('--slot', required=True)
    parser.add_argument('--code-root', required=True)
    parser.add_argument('--work', default='/tmp/b1_block')
    parser.add_argument('--endpoint', required=True)
    parser.add_argument('--notebook-uuid', required=True)
    parser.add_argument('--remote', default='/b1-t1/block-20261028-001')
    parser.add_argument('--lease-seconds', type=int, default=9900)
    args = parser.parse_args()
    started = time.time()
    result = {'mode': 'B1_BLOCK_VM', 'status': None}

    apt = run(['apt-get', 'update'])
    apt2 = run(['apt-get', 'install', '-y', '--no-install-recommends', 'libosmesa6'])
    result['apt'] = [apt.returncode, apt2.returncode]
    site = Path.home() / '.local'
    lock = Path(args.wheels) / 'linux_requirements.lock'
    pip = run([sys.executable, '-m', 'pip', 'install', '--user', '--no-index',
               '--find-links', str(Path(args.wheels) / 'wheels'), '-r', str(lock)])
    pip2 = run([sys.executable, '-m', 'pip', 'install', '--user', 'mujoco==3.3.7'])
    # CPU-validated combination (combo4): transformers 4.57.1 accepts the
    # contract's safetensors 0.6.2 but needs hub < 1.0; hub 0.34.4 then lacks
    # is_offline_mode, which a .pth shim injects (sitecustomize is not imported).
    pip3 = run([sys.executable, '-m', 'pip', 'install', '--user', '--no-deps',
                'huggingface_hub==0.34.4', 'transformers==4.57.1', 'tokenizers==0.22.1'])
    result['pip'] = [pip.returncode, pip2.returncode, pip3.returncode]
    import site
    user_site = Path(site.getusersitepackages())
    user_site.mkdir(parents=True, exist_ok=True)
    (user_site / 'b1_hub_shim.py').write_text(
        'import os\n'
        'try:\n'
        '    import huggingface_hub as _hub\n'
        '    if not hasattr(_hub, "is_offline_mode"):\n'
        '        _hub.is_offline_mode = lambda: os.environ.get("HF_HUB_OFFLINE", "").lower() in ("1", "true", "yes")\n'
        'except Exception:\n'
        '    pass\n', encoding='utf-8')
    (user_site / 'zz_b1_hub_shim.pth').write_text('import b1_hub_shim\n', encoding='utf-8')
    if pip.returncode or pip2.returncode:
        result['status'] = 'ENV_INSTALL_FAILED'
        RESULT.write_text(json.dumps(result, indent=1, sort_keys=True) + '\n', encoding='utf-8')
        return
    offline_probe = run([sys.executable, '-c',
        'import os; os.environ["HF_HUB_OFFLINE"]="1"; '
        'from huggingface_hub import is_offline_mode; assert is_offline_mode() is True'])
    result['offline_probe'] = offline_probe.returncode
    if offline_probe.returncode:
        result['status'] = 'OFFLINE_MODE_SHIM_FAILED'
        RESULT.write_text(json.dumps(result, indent=1, sort_keys=True) + '\n', encoding='utf-8')
        return

    packet = Path('/tmp/b1_packet')
    if not (packet / 'PACKET_INDEX.json').is_file():
        packet.mkdir(parents=True, exist_ok=True)
        extract = run(['tar', '-xf', args.packet_tar, '-C', str(packet)])
        result['extract_returncode'] = extract.returncode
    index_sha = hashlib.sha256((packet / 'PACKET_INDEX.json').read_bytes()).hexdigest()
    result['packet_index_sha256'] = index_sha

    exchange = Path('/tmp/b1_exchange')
    (exchange / 'private').mkdir(parents=True, exist_ok=True)
    (exchange / 'storage').mkdir(parents=True, exist_ok=True)
    slot = Path(args.slot)
    (exchange / 'private/access.json').write_bytes(slot.read_bytes())
    job_config = {'task_id': 'B1-PAIRED-EVAL-20261027',
                  'owner_thread': '01a17bf5-214e-79d2-8649-9eea6ffdfb40',
                  'endpoint': args.endpoint,
                  'provider_lease_deadline_epoch': time.time() + args.lease_seconds}
    (exchange / 'JOB_CONFIG.json').write_text(json.dumps(job_config, indent=1) + '\n',
                                              encoding='utf-8')
    result['exchange'] = str(exchange)
    result['job_config'] = job_config

    adapter = Path(args.code_root) / 'kaggle_t1_transport001'
    package = types.ModuleType('b1_kaggle_adapters')
    package.__path__ = [str(adapter)]
    sys.modules['b1_kaggle_adapters'] = package
    sys.path.insert(0, args.code_root)
    from b1_kaggle_adapters import mailbox as mailbox_module  # noqa: E402
    from b1_kaggle_adapters import store_backend  # noqa: E402
    from drive_transport_models_v2 import DriveAPI, ShortAuth, Store  # noqa: E402
    store_private = exchange / 'transport_private'
    store_private.mkdir(parents=True, exist_ok=True)
    namespaces = store_private / 'namespaces.json'
    if not namespaces.exists():
        namespaces.write_text(json.dumps(
            {'b1': {'id': '1CnEC9iU0jTBs3N4kvNfa7PUC-SujCSTh', 'status': 'READY'}},
            sort_keys=True) + '\n', encoding='utf-8')
    backend = store_backend.Backend(Store(DriveAPI(ShortAuth(slot)), private=store_private))
    context = {'task_id': 'B1-PAIRED-EVAL-20261027', 'endpoint': args.endpoint,
               'notebook_uuid': args.notebook_uuid,
               'source_packet_sha256': 'ff1d2f534e0225ee6fb3b05fc1db13ea816b1d7bb028e435f2b0a8ef29b4fc40'}
    box = mailbox_module.Mailbox(backend, exchange / 'mailbox', args.remote, context,
                                 exchange, time.time() + args.lease_seconds - 120)
    box.start()
    result['mailbox'] = 'STARTED'

    env = dict(os.environ, B1_EXCHANGE_BASE=str(exchange),
               PYTHONPATH=args.code_root + os.pathsep + str(packet / 'deployment'),
               MUJOCO_GL='osmesa', PYOPENGL_PLATFORM='osmesa',
               PYTHONDONTWRITEBYTECODE='1')
    python = str(Path(sys.executable).resolve())
    work = Path(args.work)
    command = [python, '-B', '-m',
               'research.b1_remaining_kaggle_20261025.paired_evaluation001.job_prepare004.entry_block',
               '--packet', str(packet), '--index-sha256', index_sha,
               '--work', str(work), '--run', str(work / 'run'), '--python', python, '--execute']
    note('entry_block_start', command=command)
    proc = subprocess.run(command, capture_output=True, text=True, env=env, cwd=args.code_root,
                          timeout=args.lease_seconds - 300)
    result['entry_block_returncode'] = proc.returncode
    result['entry_block_stdout_tail'] = (proc.stdout or '')[-3000:]
    result['entry_block_stderr_tail'] = (proc.stderr or '')[-3000:]
    for name in ('PREFLIGHT.json', 'JOB_RESULT.json'):
        for candidate in (work / name, work / 'run' / name):
            if candidate.is_file() and candidate.stat().st_size <= 1 << 20:
                (OUT / ('block_' + name)).write_bytes(candidate.read_bytes())
    # Preserve diagnostic/supervision evidence even when the block stops early.
    run_root = work / 'run'
    if run_root.is_dir():
        for path in run_root.rglob('*'):
            suffix = path.suffix.lower()
            if not path.is_file() or suffix not in ('.json', '.log', '.txt', '.tar', '.npz'):
                continue
            cap = 16 << 20 if suffix in ('.tar', '.npz') else (1 << 20)
            if path.stat().st_size > cap:
                continue
            relative = path.relative_to(run_root)
            target = OUT / 'block_run' / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(path.read_bytes())
    result['status'] = ('B1_BLOCK_EXECUTED' if proc.returncode == 0
                        else 'B1_BLOCK_TERMINAL_FAILURE')
    result['seconds'] = time.time() - started
    RESULT.write_text(json.dumps(result, indent=1, sort_keys=True) + '\n', encoding='utf-8')
    note('done', status=result['status'])


if __name__ == '__main__':
    main()
