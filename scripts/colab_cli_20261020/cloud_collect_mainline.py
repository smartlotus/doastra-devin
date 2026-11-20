"""Start/resume the new128-attempt cohort only after actual raw qualification."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib
import json
import os
import subprocess
import time

root=Path('/content/pusht_round2_20261020_v1');package=root/'package'
c=json.loads((package/'ROUND2_CONTRACT.json').read_text())
durable=Path('/content/drive/MyDrive/doastra_round2/mainline_pusht')/('cohort_'+c['contract_id'][:16])
q=json.loads((durable/'qualification/FINAL_RESULT.json').read_text())
audit=json.loads((root/'QUALIFICATION_RAW_AUDIT.json').read_text())
assert q['status']=='PASS_FULL_LINUX_PRODUCER_UNIT' and q['contract_id']==c['contract_id']
assert audit['status']=='PASS_RAW_HASH_COUNTER_HOLD_REPLAY_RECOMPUTE' and audit['source_contract']==c['contract_id']
assert audit['native_fields']==22 and audit['held_controls']==10 and audit['label_qualified']
if not (durable/'QUALIFICATION_RAW_AUDIT.json').exists():
    with (durable/'QUALIFICATION_RAW_AUDIT.json').open('x') as f:json.dump(audit,f,indent=2)
resume=os.environ.pop('PUSHT_COLLECT_RESUME','0')=='1'
collect=durable/'collection'
if collect.exists():
    if not resume: raise RuntimeError('Existing collection; inspect actual owner instead of duplicate launch')
    owner=json.loads((collect/'OWNER.json').read_text())
    final=json.loads((collect/'OWNER_EXIT.json').read_text())
    if final['status']!='PAUSED':raise RuntimeError('Only clean PAUSED native unit boundary can resume')
    if Path('/proc/'+str(owner['pid'])).exists():raise RuntimeError('Old PID still exists; verify identity before resume')
    if (collect/'STOP').exists():(collect/'STOP').unlink()
elif resume: raise RuntimeError('No paused cohort to resume')
claim_name='resume_'+str(owner['started_wall']) if resume else 'new'
with (root/('COLLECTION_DISPATCH_'+claim_name+'.json')).open('x') as claim:
    json.dump(dict(mode=claim_name,contract_id=c['contract_id'],requested_wall=time.time()),claim)
command=[str(root/'venv/bin/python'),'-B','-m','pusht_r2.worker','--root',str(package),
         '--local',str(root/'collection_raw'),'--durable',str(collect),'--mode','collect']
if resume:command.append('--resume')
env=dict(os.environ,PYTHONPATH=str(package),PYTHONDONTWRITEBYTECODE='1',MUJOCO_GL='osmesa',
         PYOPENGL_PLATFORM='osmesa',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
stamp=str(time.time_ns())
log=root/('collection_stdout_'+stamp+'.log')
with log.open('x') as output:
    worker=subprocess.Popen(command,env=env,stdout=output,stderr=subprocess.STDOUT)
    stat=Path('/proc/'+str(worker.pid)+'/stat').read_text().rsplit(')',1)[1].split()
    launch=dict(pid=worker.pid,linux_start_ticks=int(stat[19]),boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        launched_at_utc=datetime.now(timezone.utc).isoformat(),contract_id=c['contract_id'],
        session='pusht-mainline-collect-cpu-20261020',endpoint='m-s-kkb-euw4b1-4dykhbnde8j9',
        mode='resume' if resume else 'new',log=str(log),command=command,
        attempts=128,total_active_wall_cap_s=86400,session_wall_cap_s=21600,
        formal_updates=0,other_project_runtime_controlled=False)
    with (root/('COLLECTION_LAUNCH_'+stamp+'.json')).open('x') as f:json.dump(launch,f,indent=2)
    with (root/'CURRENT_COLLECTION_LAUNCH.json').open('w') as f:json.dump(launch,f,indent=2)
    print(json.dumps(dict(event='ACTUAL_COLLECTION_PROCESS_STARTED',**launch)),flush=True)
    code=worker.wait(timeout=24000)
exit_result=dict(pid=worker.pid,exit_code=code,exited_at_utc=datetime.now(timezone.utc).isoformat(),
                 contract_id=c['contract_id'],log=str(log))
with (root/('COLLECTION_PROCESS_EXIT_'+stamp+'.json')).open('x') as f:json.dump(exit_result,f,indent=2)
# Preserve every opened native root even if an I/O failure prevented the raw
# worker's in-memory rows from reaching its result projection.
reconciled=[]
for unit in c['collection_units']:
    stem=collect/('root_'+str(unit['root']))
    committed=stem.with_name(stem.name+'.COMMITTED.json')
    opened=stem.with_name(stem.name+'.OPENED.json')
    if committed.exists():
        receipt=json.loads(committed.read_text());row=receipt['row']
        archive=collect/receipt['archive']
        h=hashlib.sha256()
        with archive.open('rb') as stream:
            for block in iter(lambda:stream.read(1024**2),b''):h.update(block)
        if archive.stat().st_size!=receipt['bytes'] or h.hexdigest()!=receipt['sha256']:
            row=dict(unit,status='UNKNOWN',label_qualified=False,error='Committed archive mismatch')
    elif opened.exists():row=dict(unit,status='UNKNOWN',label_qualified=False,error='Opened without durable unit commit')
    else:row=dict(unit,status='NOT_RUN',label_qualified=False)
    reconciled.append(row)
final=dict(contract_id=c['contract_id'],raw_worker_exit=exit_result,registered=128,units=reconciled,
           qualified=sum(u['status']=='QUALIFIED' for u in reconciled),
           unknown=sum(u['status']=='UNKNOWN' for u in reconciled),
           not_run=sum(u['status']=='NOT_RUN' for u in reconciled),formal_updates=0,
           status='PENDING_RAW_DATA_QUALITY_AND_SELECTION_AUDIT')
with (collect/('RECONCILED_ATTEMPTS_'+stamp+'.json')).open('x') as f:json.dump(final,f,indent=2)
print(json.dumps(dict(event='COLLECTION_PROCESS_EXIT',**exit_result,
                     qualified=final['qualified'],unknown=final['unknown'],not_run=final['not_run'])),flush=True)
print(log.read_text()[-4000:],flush=True)
if code:raise RuntimeError('Cohort exited incomplete; retain negative/UNKNOWN and do not requeue roots')
