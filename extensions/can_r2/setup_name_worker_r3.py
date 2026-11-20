"""Install the proven LOCAL loader before importing the frozen C1-derived core."""
from pathlib import Path
import faulthandler
import hashlib
import json
import os
import resource
import signal
import sys


def main(base):
    base=Path(base);raw=(base/'NATIVE_CONTRACT.json').read_bytes();c=json.loads(raw)
    if c.get('status')!='FROZEN_CAN_SETUP_NAME_R3' or c.get('max_allocations',0)<1:raise ValueError('NOT_RESOURCE_AUTHORIZED:package0 cannot execute cloud/native')
    if hashlib.sha256(raw).hexdigest()!=os.environ.get('CAN_NATIVE_CONTRACT_SHA256') or c['job']!='CAN_SETUP_NAME_R3':raise ValueError('Exact new C4 contract required')
    fault=os.open(base/'NATIVE_FATAL_PYTHON_STACK.txt',os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    faulthandler.enable(file=fault,all_threads=True);faulthandler.register(signal.SIGUSR1,file=fault,all_threads=True,chain=False)
    resource.setrlimit(resource.RLIMIT_CORE,(0,0));resource.setrlimit(resource.RLIMIT_AS,(8*1024**3,8*1024**3))
    resource.setrlimit(resource.RLIMIT_CPU,(c['native_wall_seconds']+5,)*2);resource.setrlimit(resource.RLIMIT_FSIZE,(c['output_bytes'],)*2)
    restored=json.loads((base/'ENVIRONMENT_RESTORED.json').read_text())
    library=Path(restored['library_map'][c['original_osmesa_library_path']]).resolve();folder=base/'locality';folder.mkdir(exist_ok=False)
    from extensions.can_r2 import c3_local_loader as local
    local.configure(library,c['osmesa_library_sha256'],folder);local.select_platform()
    # This import may import NumPy; the platform has already been selected.
    from extensions.can_r2.reset_component_core_r3 import main as native_main
    native_main(base)
    scope=local.verify_local('AFTER_NATIVE_CLEANUP')
    with (base/'NATIVE_LOCALITY_EXIT.json').open('x') as f:json.dump(dict(status='LOCAL_SCOPE_RETURNED_AFTER_CORE_CLEANUP',scope=scope),f,indent=2);f.flush();os.fsync(f.fileno())
    # Raw fatal FD and the process-local platform survive through finalization.


if __name__=='__main__':main(sys.argv[1])
