"""Run exactly the frozen full producer qualification on the mainline CPU VM."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib
import json
import os
import platform
import subprocess
import time

root=Path('/content/pusht_round2_20261020_v1')
package=root/'package';c=json.loads((package/'ROUND2_CONTRACT.json').read_text())
environment=json.loads((root/'NATIVE_ENVIRONMENT.json').read_text())
assert c['contract_id']==environment['contract_id']
assert environment['versions']['mujoco']=='3.3.7' and environment['versions']['numpy']=='2.2.6'
drive=Path('/content/drive/MyDrive/doastra_round2/mainline_pusht')
if not drive.is_dir(): raise RuntimeError('Actual Drive mount required before native qualification')
durable=drive/('cohort_'+c['contract_id'][:16]);durable.mkdir(exist_ok=True)
identity=dict(machine_name='pusht-mainline-collect-cpu-20261020',
 display_name='PushT MAINLINE | new24/96 collection | CPU software rendering',
 endpoint='m-s-kkb-euw4b1-4dykhbnde8j9',owner_thread='01a1425a-d16e-7612-a366-4d9ce6d6d060',
 role='PUSHT_MAINLINE_NATIVE_PRODUCER_QUALIFICATION_THEN_CONDITIONAL_COLLECTION',
 hostname=platform.node(),other_branches_allowed=False,contract_id=c['contract_id'],
 observed_at_utc=datetime.now(timezone.utc).isoformat())
with (root/'MACHINE_IDENTITY.json').open('x') as f:json.dump(identity,f,indent=2)
registry=drive/'runtime_registry';registry.mkdir(exist_ok=True)
with (registry/'pusht-mainline-collect-cpu-20261020.json').open('x') as f:json.dump(identity,f,indent=2)
with (durable/'NATIVE_ENVIRONMENT.json').open('x') as f:json.dump(environment,f,indent=2)
with (durable/'ROUND2_CONTRACT.json').open('x') as f:json.dump(c,f,indent=2)
command=[str(root/'venv/bin/python'),'-B','-m','pusht_r2.worker','--root',str(package),
         '--local',str(root/'qualification_raw'),'--durable',str(durable/'qualification'),'--mode','qualification']
env=dict(os.environ,PYTHONPATH=str(package),PYTHONDONTWRITEBYTECODE='1',MUJOCO_GL='osmesa',
         PYOPENGL_PLATFORM='osmesa',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
with (root/'qualification_stdout.log').open('x') as output:
    worker=subprocess.Popen(command,env=env,stdout=output,stderr=subprocess.STDOUT)
    launch=dict(pid=worker.pid,started_wall=time.time(),contract_id=c['contract_id'],
                mode='qualification',command=command,maximum_attempts=1,maximum_native_wall_s=1800)
    with (root/'QUALIFICATION_LAUNCH.json').open('x') as f:json.dump(launch,f,indent=2)
    print(json.dumps(dict(event='REAL_NATIVE_WORKER_STARTED',**launch)),flush=True)
    code=worker.wait(timeout=2100)
print((root/'qualification_stdout.log').read_text()[-6000:],flush=True)
with (root/'QUALIFICATION_PROCESS_EXIT.json').open('x') as f:
    json.dump(dict(pid=worker.pid,exit_code=code,exited_wall=time.time(),contract_id=c['contract_id']),f,indent=2)
if code: raise RuntimeError('Native producer qualification did not pass; no automatic successor/root/collection')
result=json.loads((durable/'qualification/FINAL_RESULT.json').read_text())
assert result['status']=='PASS_FULL_LINUX_PRODUCER_UNIT'
print('Full qualification returned PASS; raw archive audit is still required before production.',flush=True)
