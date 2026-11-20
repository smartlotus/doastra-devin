"""Current owned-VM evidence only; no simulation or control calls."""
from pathlib import Path
import json
import time

base=Path('/content/doastra_can_c1_prerequisite_c_v2/calibration_continuation_r1')
result=dict(observed_epoch=time.time(),scope='Can calibration continuation R1',native_imported=False)
for name in ('SUPERVISOR_STARTED.json','restore_OWNER.json','restore_EXIT.json','ENVIRONMENT_RESTORED.json','native_OWNER.json','native_EXIT.json','run/G0_HOOKS_INSTALLED.json','run/G2_COMPLETE.json','run/CURRENT_UNIT.json','run/FINAL_RESULT.json','SUPERVISOR_RESULT.json','FINAL_DRIVE_RECEIPT.json','FINAL_SYNC_FAILURE.json','FLUSH_RESULT.json','OWNER_EXIT.json'):
    p=base/name
    if p.exists():
        try:result[name]=json.loads(p.read_text())
        except json.JSONDecodeError:result[name]=dict(status='ATOMIC_READ_NOT_ESTABLISHED_RECHECK_SAME_OWNER')
for name in ('SUPERVISOR_STARTED.json','restore_OWNER.json','native_OWNER.json'):
    owner=result.get(name,{})
    if 'pid' not in owner:continue
    path=Path('/proc')/str(owner['pid'])/'stat'
    state=None
    if path.exists():
        fields=path.read_text().rsplit(') ',1)[1].split()
        state=dict(state=fields[0],same_start=int(fields[19])==owner['start_ticks'])
    result[name+'_process']=state
print(json.dumps(result,indent=2))
