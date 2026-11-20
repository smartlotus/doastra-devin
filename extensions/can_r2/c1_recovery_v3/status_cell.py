from pathlib import Path
import json
import os
import time

b=Path('/content/doastra_can_c1_recovery_v3')
r=dict(epoch=time.time(),drive_mounted=os.path.ismount('/content/drive') and Path('/content/drive/MyDrive').is_dir(),mujoco_imported_by_observer=False)
for name in ('DISPATCH.json','run/FINAL_RESULT.json','run/DRIVE_RECEIPT.json','run/SYNC_FAILURE.json'):
    p=b/name
    if p.exists():r[name]=json.loads(p.read_text())
if 'DISPATCH.json' in r:
    owner=r['DISPATCH.json'];p=Path('/proc/'+str(owner['pid'])+'/stat')
    r['owner_process']=None
    if p.exists():
        fields=p.read_text().rsplit(') ',1)[1].split()
        r['owner_process']=dict(same_start=int(fields[19])==owner['proc_start_ticks'],state=fields[0])
p=b/'worker.log'
if p.exists():r['worker_log_tail']=p.read_text(errors='replace')[-3000:]
print(json.dumps(r,indent=2))
