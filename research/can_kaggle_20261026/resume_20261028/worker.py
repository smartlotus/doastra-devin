"""New successor-only native child. Root dispatch and environment proofs required."""
from pathlib import Path
import faulthandler
import hashlib
import json
import os
import platform
import resource
import signal
import sys


def main(base):
    from research.can_kaggle_20261026.resume_20261028.successor import validate, JOB
    base = Path(base).resolve()
    if base != Path('/kaggle/working/can_reset_successor_20261028_001'):
        raise ValueError('No old or alternate run path')
    c = json.loads((base/'NATIVE_CONTRACT.json').read_text())
    parent_raw = (base/'PARENT_REFERENCE.json').read_bytes()
    if hashlib.sha256(parent_raw).hexdigest() != c['successor_binding']['parent_sha256']:
        raise ValueError('Parent reference bytes differ')
    validate(json.loads(parent_raw), c)
    digest = hashlib.sha256((base/'NATIVE_CONTRACT.json').read_bytes()).hexdigest()
    dispatch = json.loads((base/'DISPATCH_RESERVED.json').read_text())
    if dispatch['job'] != JOB or dispatch['contract_sha256'] != digest or digest != os.environ.get('CAN_NATIVE_CONTRACT_SHA256'):
        raise ValueError('Exact root dispatch required')
    if (base/'STOP').exists() or (base/'OWNER_EXIT.json').exists():
        raise ValueError('Stopped/closed run')
    if sys.version_info[:3] != (3,13,16) or platform.libc_ver() != ('glibc','2.39') or platform.machine() != 'x86_64':
        raise ValueError('Original exact runtime required')
    for rel, expected in c['source_files'].items():
        if hashlib.sha256((base/'source'/rel).read_bytes()).hexdigest() != expected:
            raise ValueError('Source changed')
    fault = os.open(base/'NATIVE_FATAL_PYTHON_STACK.txt', os.O_CREAT|os.O_EXCL|os.O_WRONLY, 0o600)
    faulthandler.enable(file=fault, all_threads=True)
    faulthandler.register(signal.SIGUSR1, file=fault, all_threads=True, chain=False)
    resource.setrlimit(resource.RLIMIT_CORE, (0,0))
    restored = json.loads((base/'ENVIRONMENT_RESTORED.json').read_text())
    from extensions.can_r2 import c3_local_loader as local
    folder=base/'locality'; folder.mkdir(exist_ok=False)
    local.configure(Path(restored['library_map'][c['original_osmesa_library_path']]).resolve(), c['osmesa_library_sha256'], folder)
    local.select_platform()
    from research.can_kaggle_20261026.resume_20261028.native_core import main as native_main
    native_main(base)
    scope=local.verify_local('AFTER_NATIVE_CLEANUP')
    with (base/'NATIVE_LOCALITY_EXIT.json').open('x') as f:
        json.dump(dict(status='LOCAL_SCOPE_RETURNED_AFTER_CORE_CLEANUP',scope=scope),f)
        f.flush(); os.fsync(f.fileno())


if __name__ == '__main__':
    main(sys.argv[1])
