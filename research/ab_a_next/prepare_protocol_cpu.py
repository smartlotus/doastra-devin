"""Prepare an independent CPU real-input compatibility check, not a rollout."""
import base64
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


TASK=Path(__file__).resolve().parents[2]
RUN='ab_a_next_a2_protocol_20261112_001'


def sha(body):return hashlib.sha256(body).hexdigest()


def prepare():
    folder=TASK/'plans/20261112_ab_a_next/protocol_cpu_001'
    if folder.exists():raise FileExistsError('Reconcile the existing prepared CPU run')
    old=json.loads((TASK/'plans/20261112_ab_a_next/cloud_audit_002/INPUTS.json').read_bytes())
    entry,=[row for row in old['archives'] if row['run_id']=='ab_a_a04_pair_20261111_002']
    sources={name:(TASK/'research/ab_a_next'/name).read_bytes() for name in
             ('cloud_journal_audit.py','sequence_protocol.py','protocol_archive_check.py')}
    pins=dict(run_id=RUN,source_archive=entry,authority='USER_A_LINE_AUTONOMOUS_CLOUD_AUTHORIZATION_20261112')
    pins_body=json.dumps(pins,separators=(',',':')).encode()
    code='''from pathlib import Path
import base64, hashlib, importlib.util, json, os, platform, sys, tarfile, time
assert Path.cwd().resolve()==Path('/kaggle/working'), 'Cloud working directory required'
sys.dont_write_bytecode=True
run_id={run!r}
work=Path('/kaggle/working')/run_id
work.mkdir(exist_ok=False)
started=time.monotonic();deadline=started+180
pins_body=base64.b64decode({pins!r})
assert hashlib.sha256(pins_body).hexdigest()=={pins_sha!r}
pins=json.loads(pins_body);entry=pins['source_archive']
(work/'INPUTS.json').write_bytes(pins_body)
source_b64={sources!r}
source_hashes={source_hashes!r}
for name,encoded in source_b64.items():
    body=base64.b64decode(encoded)
    assert hashlib.sha256(body).hexdigest()==source_hashes[name]
    (work/name).write_bytes(body)
sys.path.insert(0,str(work))
inventory=[];completed=[];error=None;result=None
try:
    import protocol_archive_check
    candidates=list(Path('/kaggle/input').rglob(entry['uploaded']['name']))
    assert len(candidates)==1, 'Pinned historical archive missing or ambiguous'
    result=protocol_archive_check.check(candidates[0],entry,deadline)
    body=(json.dumps(result,separators=(',',':'),allow_nan=False)+'\\n').encode()
    assert len(body)<128*1024
    (work/'PROTOCOL_CHECK.json').write_bytes(body)
    (Path('/kaggle/working')/'PROTOCOL_CHECK.json').write_bytes(body)
    inventory.append({{'name':'PROTOCOL_CHECK.json','bytes':len(body),'sha256':hashlib.sha256(body).hexdigest()}})
    completed.append(entry['run_id'])
    assert time.monotonic()<deadline, 'CPU check deadline reached'
except Exception as failure:
    error={{'type':type(failure).__name__,'message':str(failure)[:300]}}
final_deadline=time.monotonic()+60
compute={{'run_id':run_id,'active_seconds':time.monotonic()-started,'runtime':platform.platform(),
    'logical_cpus':os.cpu_count(),'source_sha256':source_hashes['cloud_journal_audit.py'],
    'pins_sha256':{pins_sha!r},'code_hashes':source_hashes,'native_calls':0,'model_loads':0,
    'policy_queries':0,'optimizer_updates':0,'new_Y_labels':0,'automatic_replay':False,
    'result_inventory':inventory,'completed_sources':completed,
    'remaining_planned_sources':[] if completed else [entry['run_id']], 'error':error,
    'status':'CPU_COMPUTED_DURABLE_UPLOAD_PENDING' if error is None else 'PARTIAL_OR_FAILED_DURABLE_UPLOAD_PENDING'}}
(work/'COMPUTE.json').write_text(json.dumps(compute,separators=(',',':'))+'\\n')
(Path('/kaggle/working')/'AUDIT_COMPUTE_RECEIPT.json').write_text(json.dumps(compute,separators=(',',':'))+'\\n')
manifest=[{{'name':p.name,'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}} for p in sorted(work.iterdir())]
(work/'MANIFEST.json').write_text(json.dumps({{'files':manifest}},separators=(',',':'))+'\\n')
pending=Path('/kaggle/working')/(run_id+'.tar.gz')
with tarfile.open(pending,'x:gz') as archive:
    for path in sorted(work.iterdir()):
        assert time.monotonic()<final_deadline, 'Finalization deadline reached'
        archive.add(path,arcname=path.name,recursive=False)
digest=hashlib.sha256(pending.read_bytes()).hexdigest()
archive=pending.with_name('doastra_'+run_id+'_'+digest[:16]+'.tar.gz');pending.rename(archive)
receipt=dict(compute,archive={{'name':archive.name,'bytes':archive.stat().st_size,'sha256':digest}},durable_accepted=False,full_byte_readback_required=True)
(Path('/kaggle/working')/'AUDIT_COMPUTE_RECEIPT.json').write_text(json.dumps(receipt,separators=(',',':'))+'\\n')
print(json.dumps({{'status':receipt['status'],'error':error,'archive':receipt['archive'],
    'planned_slots':result['planned_slots'] if result else None,'materialized_cuts':result['materialized_cuts'] if result else None}}))
'''.format(run=RUN,pins=base64.b64encode(pins_body).decode(),pins_sha=sha(pins_body),
           sources={name:base64.b64encode(body).decode() for name,body in sources.items()},source_hashes={name:sha(body) for name,body in sources.items()})
    compile(code,'protocol_cpu_notebook','exec')
    notebook=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python')),
        cells=[dict(cell_type='code',source=code.splitlines(keepends=True),metadata={},execution_count=None,outputs=[])])
    body=(json.dumps(notebook,separators=(',',':'))+'\n').encode()
    profile=TASK/'research/ab_a_next/a1_ci_transfer.py'
    proposal=dict(schema='ab-a-next-cpu-protocol-proposal-v1',status='PREPARED_NOT_SUBMITTED',execution_enabled=False,
        run_id=RUN,ref='lotus30/doastra-ab-a-next-a2-protocol-20261112-001',
        purpose='Exercise six-step protocol on all30real historical saved plan pairs; retain2unavailable slots. Static compatibility only, no new native outcome.',
        enable_gpu=False,enable_tpu=False,enable_internet=False,is_private=True,session_timeout_seconds=420,
        audit_active_wall_seconds_cap=180,finalization_wall_seconds_cap=60,
        kernel_sources=[entry['compute']['ref']+'/1'],inputs=dict(pins_sha256=sha(pins_body),archive_count=1,member_count=171),
        parser=dict(path='research/ab_a_next/cloud_journal_audit.py',bytes=len(sources['cloud_journal_audit.py']),sha256=sha(sources['cloud_journal_audit.py'])),
        code_pins=[dict(path='research/ab_a_next/'+name,bytes=len(data),sha256=sha(data)) for name,data in sources.items()],
        notebook=dict(name='notebook.ipynb',bytes=len(body),sha256=sha(body)),compact_result_names=['PROTOCOL_CHECK.json'],
        transfer_worker='research/ab_a_next/a2_ci_transfer.py',
        transfer_support_files=[dict(path='research/ab_a_next/a1_ci_transfer.py',cloud_name='ab_a_profile_base.py',bytes=profile.stat().st_size,sha256=sha(profile.read_bytes()))],
        durable_destination=dict(provider='Google Drive',folder_id='1XWBGBjWPqo_SyZlBAwtydT64SkxUn4am',full_byte_readback_required=True),
        authority='USER_A_LINE_AUTONOMOUS_CLOUD_AUTHORIZATION_20261112',new_native_calls_cap=0,new_model_loads_cap=0,new_policy_queries_cap=0,new_optimizer_updates_cap=0,
        host_download_bytes_cap=384*1024,new_task_outcomes_created=False,code_qualified=False,automatic_replay=False)
    folder.mkdir(parents=True)
    for name,data in [('INPUTS.json',pins_body),('notebook.ipynb',body),('PROPOSAL.json',(json.dumps(proposal,indent=2)+'\n').encode())]:
        (folder/name).write_bytes(data)
    return dict(status=proposal['status'],run_id=RUN,notebook_bytes=len(body),new_GPU=False,new_native_calls=0)


if __name__=='__main__':print(json.dumps(prepare()))
