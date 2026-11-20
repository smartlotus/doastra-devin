"""Dedicated outer subreaper; original controller021 owns nested sessions."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import hashlib

def supervise(argv, hard_deadline_epoch, output, controller_path, controller_sha256):
    if hashlib.sha256(Path(controller_path).read_bytes()).hexdigest() != controller_sha256:
        raise ValueError('Original process controller changed')
    spec = importlib.util.spec_from_file_location('original_owned021', controller_path)
    owned = importlib.util.module_from_spec(spec); spec.loader.exec_module(owned)
    output = Path(output); output.mkdir(exist_ok=False)
    epoch, mono = time.time(), time.monotonic()
    if hard_deadline_epoch-epoch <= 10:
        raise TimeoutError('Original provider window exhausted')
    env = {k:v for k,v in os.environ.items() if not k.startswith('PYTHON') and k not in ('LD_PRELOAD','LD_LIBRARY_PATH')}
    return owned.supervise(argv, output, output, mono+hard_deadline_epoch-epoch-10,
        mono+hard_deadline_epoch-epoch, lambda:(output/'STOP').exists(),
        cwd=output, env=env, no_progress_seconds=hard_deadline_epoch-epoch)

if __name__ == '__main__':
    try:
        bundle, digest = Path(sys.argv[1]), sys.argv[2]
        if hashlib.sha256((bundle/'BUNDLE.json').read_bytes()).hexdigest() != digest:
            raise ValueError('Bundle manifest differs')
        m = json.loads((bundle/'BUNDLE.json').read_bytes())
        for name in ('vm_runner.py','owned_controller.py','CONTRACT.json'):
            if hashlib.sha256((bundle/name).read_bytes()).hexdigest() != m['files'][name]['sha256']:
                raise ValueError('Supervisor input differs')
        contract = json.loads((bundle/'CONTRACT.json').read_bytes())
        result = supervise([sys.executable,'-I','-B',str(bundle/'vm_runner.py'),str(bundle),digest],
            contract['hard_deadline_epoch'], '/kaggle/working/can_outer032',
            bundle/'owned_controller.py',m['files']['owned_controller.py']['sha256'])
        print(json.dumps(result))
        sys.exit(0 if result['returncode'] == 0 and result['owned_exit_confirmed'] else 1)
    except Exception as exc:
        print(json.dumps({'status':'OUTER032_FAILED','error_type':type(exc).__name__}))
        sys.exit(1)
