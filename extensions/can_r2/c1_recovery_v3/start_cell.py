"""File-backed detached environment worker; reservation exists before validation."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import time

base=Path('/content/doastra_can_c1_recovery_v3')
base.mkdir(exist_ok=True)
with (base/'DISPATCH_RESERVED.json').open('x') as f:
    json.dump(dict(epoch=time.time(),log=str(base/'worker.log'),scope='environment_only_no_native'),f)
raw=(base/'CONTRACT.json').read_bytes()
assert hashlib.sha256(raw).hexdigest()==os.environ['CAN_C1_CONTRACT_SHA256']
c=json.loads(raw)
for name,h in c['uploaded_inputs'].items():
    assert hashlib.sha256((base/name).read_bytes()).hexdigest()==h
assert os.path.ismount('/content/drive') and Path('/content/drive/MyDrive').is_dir()
assert time.time()<c['dispatch_deadline_epoch'], 'No late dispatch'
with (base/'worker.log').open('xb') as log:
    child=subprocess.Popen([sys.executable,'-B',str(base/'worker.py')],cwd=base,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
ticks=int(Path('/proc/'+str(child.pid)+'/stat').read_text().rsplit(') ',1)[1].split()[19])
with (base/'DISPATCH.json').open('x') as f:
    json.dump(dict(epoch=time.time(),pid=child.pid,proc_start_ticks=ticks,contract_sha256=hashlib.sha256(raw).hexdigest(),status='CREATED_NOT_COMPLETED'),f,indent=2)
print(json.dumps(dict(pid=child.pid,proc_start_ticks=ticks,status='CREATED_NOT_COMPLETED')))
