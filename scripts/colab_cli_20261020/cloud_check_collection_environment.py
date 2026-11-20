"""Finish the existing native environment check without rebuilding/reinstalling."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import time

root=Path('/content/pusht_round2_20261020_v1')
py=root/'venv/bin/python'
began=(root/'create_venv.log').stat().st_mtime
if time.time()-began>900: raise RuntimeError('Original900s preparation window exhausted; do not reset it')
with (root/'pip_check_host_driver.log').open('x') as output:
    subprocess.run([sys.executable,'-m','pip','--python',str(py),'check'],check=True,
                   stdout=output,stderr=subprocess.STDOUT,timeout=60)
script=r'''
from pathlib import Path
import hashlib,importlib.metadata as md,json,platform,sys,ctypes.util
root=Path(sys.argv[1]);package=root/'package';sys.path.insert(0,str(package))
from pusht_r2.worker import verify_package
c=verify_package(package)
import mujoco,numpy
assert mujoco.__version__=='3.3.7' and numpy.__version__=='2.2.6'
assert ctypes.util.find_library('OSMesa') is not None
library=Path(mujoco.__file__).parent/'libmujoco.so.3.3.7'
r=dict(status='PREPARED_IMPORT_ONLY_NOT_NATIVE_QUALIFIED',session='pusht-mainline-collect-cpu-20261020',
 role='MAINLINE_PUSHT_NATIVE_COLLECTION_CPU_ONLY',versions={d:md.version(d) for d in ('mujoco','numpy','pillow','PyOpenGL','glfw')},
 python=sys.version,platform=platform.platform(),mujoco_library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
 contract_id=c['contract_id'],model_constructors=0,physics_calls=0,renders=0,formal_updates=0)
with (root/'NATIVE_ENVIRONMENT.json').open('x') as f:json.dump(r,f,indent=2)
print(json.dumps(r,indent=2))
'''
subprocess.run([str(py),'-B','-c',script,str(root)],check=True,timeout=60,
               env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'))
print('Continued existing installation; pip itself remained outside the isolated venv. No native unit opened.',flush=True)
