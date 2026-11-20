"""Prepare cloud-only source inspection of anexisting frozen native input packet."""
import base64
import hashlib
import json
from pathlib import Path

TASK=Path(__file__).resolve().parents[2];PROJECT=TASK.parents[1]
RUN='ab_a_next_a2_reset_sources_20261113_001'
DATASET='lotus30/doastra-smol-native-qual-input-20261101-028/1'


def sha(body):return hashlib.sha256(body).hexdigest()


def prepare():
    folder=TASK/'plans/20261112_ab_a_next/reset_sources_cpu_001'
    if folder.exists():raise FileExistsError('Reconcile theexisting frozen sourceinspection proposal')
    manifest=(PROJECT/'.runtime/ab_a_native_env/reports/ab_a/A02/NATIVE_CLOUD_INPUT_MANIFEST.json').read_bytes()
    if len(manifest)!=8065 or sha(manifest)!='e617ac57f44c2df30f1897c9843d3fc0d2dbd1632e57e1bf17b327c9787b6237':raise ValueError('Original inputmanifest differs')
    value=json.loads(manifest);selected={n:r for n,r in value['files'].items() if n.startswith('environment/') and n.endswith(('.py','.xml'))}
    if len(selected)!=7 or sum(r['bytes'] for r in selected.values())!=39440:raise ValueError('Exactseven frozen environment sourcefiles required')
    sources={n:(TASK/'research/ab_a_next'/n).read_bytes() for n in ('cloud_journal_audit.py','frozen_reset_source_cpu.py')}
    sources['NATIVE_MANIFEST.json']=manifest
    pins=dict(run_id=RUN,authority='USER_A_LINE_AUTONOMOUS_CLOUD_AUTHORIZATION_20261112',
        purpose='Verify allmembers ofexisting frozen32409600-byte cloudnativepacket andreturnseven exactenvironment sources;no environment import,model,simulation,render ornewroot',
        packet=value['packet'],manifest_sha256=sha(manifest),dataset_source=DATASET,selected=selected,
        source_hashes={n:sha(b) for n,b in sources.items()})
    pb=json.dumps(pins,separators=(',',':')).encode()
    code='''from pathlib import Path
import base64,hashlib,json,os,platform,sys,tarfile,time
assert Path.cwd().resolve()==Path('/kaggle/working'),'Cloud working directory required'
sys.dont_write_bytecode=True
run_id={run!r};work=Path('/kaggle/working')/run_id;work.mkdir(exist_ok=False)
started=time.monotonic();deadline=started+120
pb=base64.b64decode({pins!r});assert hashlib.sha256(pb).hexdigest()=={pins_sha!r}
pins=json.loads(pb);(work/'INPUTS.json').write_bytes(pb)
hashes={hashes!r}
for name,encoded in {sources!r}.items():
    body=base64.b64decode(encoded);assert hashlib.sha256(body).hexdigest()==hashes[name]
    (work/name).write_bytes(body)
sys.path.insert(0,str(work));inventory=[];completed=[];error=None
try:
    import frozen_reset_source_cpu
    result=frozen_reset_source_cpu.run(work,pins,deadline)
    body=(json.dumps(result,separators=(',',':'),allow_nan=False)+'\\n').encode();assert len(body)<=128*1024
    (work/'RESET_ENV_SOURCES.json').write_bytes(body);(Path('/kaggle/working')/'RESET_ENV_SOURCES.json').write_bytes(body)
    inventory.append(dict(name='RESET_ENV_SOURCES.json',bytes=len(body),sha256=hashlib.sha256(body).hexdigest()))
    completed.append('FROZEN_RESET_ENV_SOURCE_INSPECTION');assert time.monotonic()<deadline
except Exception as failure:error=dict(type=type(failure).__name__,message=str(failure)[:300])
final_deadline=time.monotonic()+60
compute=dict(run_id=run_id,active_seconds=time.monotonic()-started,runtime=platform.platform(),python=platform.python_version(),logical_cpus=os.cpu_count(),
    source_sha256=hashes['cloud_journal_audit.py'],pins_sha256={pins_sha!r},code_hashes=hashes,
    native_calls=0,model_loads=0,policy_queries=0,optimizer_updates=0,new_Y_labels=0,automatic_replay=False,
    result_inventory=inventory,completed_sources=completed,remaining_planned_sources=[] if completed else ['FROZEN_RESET_ENV_SOURCE_INSPECTION'],error=error,
    status='CPU_COMPUTED_DURABLE_UPLOAD_PENDING' if error is None else 'PARTIAL_OR_FAILED_DURABLE_UPLOAD_PENDING')
(work/'COMPUTE.json').write_text(json.dumps(compute,separators=(',',':'))+'\\n')
manifest=[dict(name=p.name,bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(work.iterdir()) if p.is_file()]
assert len(manifest)<=11 and all(r['bytes']<=512*1024 for r in manifest)
(work/'MANIFEST.json').write_text(json.dumps(dict(files=manifest),separators=(',',':'))+'\\n')
pending=Path('/kaggle/working')/(run_id+'.tar.gz')
with tarfile.open(pending,'x:gz') as archive:
    for path in sorted(work.iterdir()):
        assert path.is_file() and not path.is_symlink() and time.monotonic()<final_deadline
        archive.add(path,arcname=path.name,recursive=False)
digest=hashlib.sha256(pending.read_bytes()).hexdigest();archive=pending.with_name('doastra_'+run_id+'_'+digest[:16]+'.tar.gz');pending.rename(archive)
receipt=dict(compute,archive=dict(name=archive.name,bytes=archive.stat().st_size,sha256=digest),durable_accepted=False,full_byte_readback_required=True)
(Path('/kaggle/working')/'AUDIT_COMPUTE_RECEIPT.json').write_text(json.dumps(receipt,separators=(',',':'))+'\\n')
print(json.dumps(dict(status=receipt['status'],error=error,archive=receipt['archive'])))
'''.format(run=RUN,pins=base64.b64encode(pb).decode(),pins_sha=sha(pb),hashes={n:sha(b) for n,b in sources.items()},sources={n:base64.b64encode(b).decode() for n,b in sources.items()})
    compile(code,'reset_sources_cpu_notebook','exec')
    nb=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python')),
        cells=[dict(cell_type='code',source=code.splitlines(keepends=True),metadata={},execution_count=None,outputs=[])])
    nb_body=(json.dumps(nb,separators=(',',':'))+'\n').encode();profile=TASK/'research/ab_a_next/a1_ci_transfer.py'
    proposal=dict(schema='ab-a-next-frozen-reset-source-cpu-proposal-v1',status='PREPARED_NOT_SUBMITTED',execution_enabled=False,
        run_id=RUN,ref='lotus30/doastra-ab-a-next-a2-reset-sources-20261113-001',purpose=pins['purpose'],
        enable_gpu=False,enable_tpu=False,enable_internet=False,is_private=True,session_timeout_seconds=300,
        audit_active_wall_seconds_cap=120,finalization_wall_seconds_cap=60,cap_is_measured_completion_estimate=False,
        kernel_sources=[],dataset_sources=[DATASET],
        inputs=dict(pins_sha256=sha(pb),archive_count=1,member_count=len(value['files']),input_cloud_bytes=value['packet']['bytes']),
        parser=dict(path='research/ab_a_next/cloud_journal_audit.py',bytes=len(sources['cloud_journal_audit.py']),sha256=sha(sources['cloud_journal_audit.py'])),
        code_pins=[dict(path=(folder/'source'/n).relative_to(TASK).as_posix(),bytes=len(b),sha256=sha(b)) for n,b in sources.items()],
        notebook=dict(name='notebook.ipynb',bytes=len(nb_body),sha256=sha(nb_body)),compact_result_names=['RESET_ENV_SOURCES.json'],
        transfer_worker='research/ab_a_next/reset_source_ci_transfer.py',
        transfer_support_files=[dict(path='research/ab_a_next/a1_ci_transfer.py',cloud_name='ab_a_profile_base.py',bytes=profile.stat().st_size,sha256=sha(profile.read_bytes()))],
        durable_destination=dict(provider='Google Drive',folder_id='1XWBGBjWPqo_SyZlBAwtydT64SkxUn4am',full_byte_readback_required=True),
        authority=pins['authority'],new_native_calls_cap=0,new_model_loads_cap=0,new_policy_queries_cap=0,new_optimizer_updates_cap=0,
        host_download_bytes_cap=256*1024,new_task_outcomes_created=False,native_qualified=False,automatic_replay=False)
    folder.mkdir(parents=True);(folder/'source').mkdir()
    for name,body in sources.items():(folder/'source'/name).write_bytes(body)
    (folder/'INPUTS.json').write_bytes(pb);(folder/'notebook.ipynb').write_bytes(nb_body)
    (folder/'PROPOSAL.json').write_bytes((json.dumps(proposal,indent=2)+'\n').encode())
    return dict(status=proposal['status'],run_id=RUN,notebook_bytes=len(nb_body),cloud_input_bytes=value['packet']['bytes'],selected_source_bytes=39440)


if __name__=='__main__':print(json.dumps(prepare()))
