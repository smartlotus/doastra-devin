"""Prepare one cloud CPU audit of the existing, small P1 reset inputs."""
import base64
import hashlib
import json
from pathlib import Path
import zlib

TASK=Path(__file__).resolve().parents[2]
PROJECT=TASK.parents[1]
RUN='ab_a_next_a2_retained_resets_20261113_002'


def sha(body):return hashlib.sha256(body).hexdigest()


def prepare():
    folder=TASK/'plans/20261112_ab_a_next/retained_resets_cpu_002'
    if folder.exists():raise FileExistsError('Reconcile the existing immutable retained-reset audit')
    original=(TASK/'reports/ab_a_next/input_preparation/reset_encoding_004/PINNED_A_MODULE_SOURCE.txt').read_bytes()
    if sha(original)!='5333858f0577e4e8cd815eab5791d239d74013359c5ebec7bd989c3eeb7e1874':raise ValueError('Original encoder pin differs')
    frozen_path=PROJECT/'.runtime/ab_b_local_20261110/cloud_native_001/FREEZE.json'
    frozen_body=frozen_path.read_bytes()
    if sha(frozen_body)!='16dd8d98029125042d70195487c8a06e18c520d4adfcbb77d9f955c685d4643d':raise ValueError('Original B01 freeze differs')
    forbidden=json.loads(frozen_body)['spec']['forbidden_reset_sha256']
    paths=sorted((PROJECT/'runs/paper_sampler_20261012/initial_states').glob('*.npz'))
    if len(paths)!=100 or len(set(forbidden))!=100:raise ValueError('Exact100 original states and exclusions required')
    states=[];payload={}
    for path in paths:
        body=path.read_bytes()
        if not path.stem.isdigit() or not 0<len(body)<8192:raise ValueError('Bounded original retained state required')
        states.append(dict(name=path.name,bytes=len(body),sha256=sha(body)))
        payload[path.name]=base64.b64encode(body).decode()
    if sum(p['bytes'] for p in states)!=223134:raise ValueError('Original retained state inventory differs')
    packed=zlib.compress(json.dumps(payload,separators=(',',':')).encode(),9)
    sources={n:(TASK/'research/ab_a_next'/n).read_bytes() for n in ('cloud_journal_audit.py','retained_reset_cpu.py')}
    sources['original_A_encoder.py']=original
    pins=dict(run_id=RUN,authority='USER_A_LINE_AUTONOMOUS_CLOUD_AUTHORIZATION_20261112',
        purpose='Rehash all100 existing P1 reset arrays on Kaggle CPU and compare the exact frozen A native-vector encoder and original B01 exclusion set;no simulator,model,new roots or outcomes',
        states=states,B01_original_forbidden_hashes=sorted(forbidden),
        B01_frozen_source=dict(path=frozen_path.relative_to(PROJECT).as_posix(),bytes=len(frozen_body),sha256=sha(frozen_body)),
        original_A_encoder_module=dict(bytes=len(original),sha256=sha(original)),payload_sha256=sha(packed),
        source_hashes={n:sha(b) for n,b in sources.items()},new_native_calls_cap=0,new_model_calls_cap=0)
    pb=json.dumps(pins,separators=(',',':'),allow_nan=False).encode()
    code='''from pathlib import Path
import base64,hashlib,json,os,platform,sys,tarfile,time,zlib
assert Path.cwd().resolve()==Path('/kaggle/working'),'Cloud working directory required'
sys.dont_write_bytecode=True
run_id={run!r};work=Path('/kaggle/working')/run_id;work.mkdir(exist_ok=False)
started=time.monotonic();deadline=started+120
pb=base64.b64decode({pins!r});assert hashlib.sha256(pb).hexdigest()=={pins_sha!r}
pins=json.loads(pb);(work/'INPUTS.json').write_bytes(pb)
source_b64={sources!r};hashes={hashes!r}
for name,encoded in source_b64.items():
    body=base64.b64decode(encoded);assert hashlib.sha256(body).hexdigest()==hashes[name]
    (work/name).write_bytes(body)
sys.path.insert(0,str(work));inventory=[];completed=[];error=None
try:
    packed=base64.b64decode({payload!r});assert hashlib.sha256(packed).hexdigest()==pins['payload_sha256']
    payload=json.loads(zlib.decompress(packed));assert set(payload)==set(p['name'] for p in pins['states'])
    target=work/'original_states';target.mkdir()
    for pin in pins['states']:
        name=pin['name'];assert Path(name).name==name and name.endswith('.npz') and name[:-4].isdigit()
        body=base64.b64decode(payload[name],validate=True)
        assert len(body)==pin['bytes'] and hashlib.sha256(body).hexdigest()==pin['sha256']
        (target/name).write_bytes(body)
    import retained_reset_cpu
    result=retained_reset_cpu.run(work,pins,(work/'original_A_encoder.py').read_bytes(),deadline)
    body=(json.dumps(result,separators=(',',':'),allow_nan=False)+'\\n').encode();assert len(body)<=128*1024
    (work/'RETAINED_RESETS.json').write_bytes(body);(Path('/kaggle/working')/'RETAINED_RESETS.json').write_bytes(body)
    inventory.append(dict(name='RETAINED_RESETS.json',bytes=len(body),sha256=hashlib.sha256(body).hexdigest()))
    completed.append('P1_RETAINED100_ORIGINAL_RESET_ARRAYS');assert time.monotonic()<deadline
except Exception as failure:error=dict(type=type(failure).__name__,message=str(failure)[:300])
final_deadline=time.monotonic()+60
compute=dict(run_id=run_id,active_seconds=time.monotonic()-started,runtime=platform.platform(),python=platform.python_version(),logical_cpus=os.cpu_count(),
    source_sha256=hashes['cloud_journal_audit.py'],pins_sha256={pins_sha!r},code_hashes=hashes,
    native_calls=0,model_loads=0,policy_queries=0,optimizer_updates=0,new_Y_labels=0,automatic_replay=False,
    result_inventory=inventory,completed_sources=completed,remaining_planned_sources=[] if completed else ['P1_RETAINED100_ORIGINAL_RESET_ARRAYS'],error=error,
    status='CPU_COMPUTED_DURABLE_UPLOAD_PENDING' if error is None else 'PARTIAL_OR_FAILED_DURABLE_UPLOAD_PENDING')
(work/'COMPUTE.json').write_text(json.dumps(compute,separators=(',',':'))+'\\n')
manifest=[dict(name=p.relative_to(work).as_posix(),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    for p in sorted(work.rglob('*')) if p.is_file()]
assert len(manifest)<=106 and all(p['bytes']<=512*1024 for p in manifest),'Retained CPU artifact bound exceeded'
(work/'MANIFEST.json').write_text(json.dumps(dict(files=manifest),separators=(',',':'))+'\\n')
pending=Path('/kaggle/working')/(run_id+'.tar.gz')
with tarfile.open(pending,'x:gz') as archive:
    for path in sorted(work.rglob('*')):
        if not path.is_file():continue
        assert not path.is_symlink() and time.monotonic()<final_deadline,'Finalization bound exceeded'
        archive.add(path,arcname=path.relative_to(work).as_posix(),recursive=False)
digest=hashlib.sha256(pending.read_bytes()).hexdigest();archive=pending.with_name('doastra_'+run_id+'_'+digest[:16]+'.tar.gz');pending.rename(archive)
receipt=dict(compute,archive=dict(name=archive.name,bytes=archive.stat().st_size,sha256=digest),durable_accepted=False,full_byte_readback_required=True)
(Path('/kaggle/working')/'AUDIT_COMPUTE_RECEIPT.json').write_text(json.dumps(receipt,separators=(',',':'))+'\\n')
print(json.dumps(dict(status=receipt['status'],error=error,archive=receipt['archive'])))
'''.format(run=RUN,pins=base64.b64encode(pb).decode(),pins_sha=sha(pb),payload=base64.b64encode(packed).decode(),
        sources={n:base64.b64encode(b).decode() for n,b in sources.items()},hashes={n:sha(b) for n,b in sources.items()})
    compile(code,'retained_reset_cpu_notebook','exec')
    nb=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python')),
        cells=[dict(cell_type='code',source=code.splitlines(keepends=True),metadata={},execution_count=None,outputs=[])])
    nb_body=(json.dumps(nb,separators=(',',':'))+'\n').encode();profile=TASK/'research/ab_a_next/a1_ci_transfer.py'
    proposal=dict(schema='ab-a-next-retained-reset-cpu-proposal-v1',status='PREPARED_NOT_SUBMITTED',execution_enabled=False,
        run_id=RUN,ref='lotus30/doastra-ab-a-next-a2-retained-resets-20261113-002',purpose=pins['purpose'],
        enable_gpu=False,enable_tpu=False,enable_internet=False,is_private=True,session_timeout_seconds=300,
        audit_active_wall_seconds_cap=120,finalization_wall_seconds_cap=60,cap_is_measured_completion_estimate=False,kernel_sources=[],
        inputs=dict(pins_sha256=sha(pb),archive_count=0,member_count=100,existing_legacy_input_bytes=223134),
        parser=dict(path='research/ab_a_next/cloud_journal_audit.py',bytes=len(sources['cloud_journal_audit.py']),sha256=sha(sources['cloud_journal_audit.py'])),
        code_pins=[dict(path=(folder/'source'/n).relative_to(TASK).as_posix(),bytes=len(b),sha256=sha(b)) for n,b in sources.items()],
        notebook=dict(name='notebook.ipynb',bytes=len(nb_body),sha256=sha(nb_body)),compact_result_names=['RETAINED_RESETS.json'],
        transfer_worker='research/ab_a_next/retained_v2_ci_transfer.py',
        transfer_support_files=[dict(path='research/ab_a_next/a1_ci_transfer.py',cloud_name='ab_a_profile_base.py',bytes=profile.stat().st_size,sha256=sha(profile.read_bytes()))],
        durable_destination=dict(provider='Google Drive',folder_id='1XWBGBjWPqo_SyZlBAwtydT64SkxUn4am',full_byte_readback_required=True),
        authority=pins['authority'],new_native_calls_cap=0,new_model_loads_cap=0,new_policy_queries_cap=0,new_optimizer_updates_cap=0,
        host_download_bytes_cap=256*1024,new_task_outcomes_created=False,native_qualified=False,automatic_replay=False)
    folder.mkdir(parents=True);(folder/'source').mkdir()
    for name,data in sources.items():(folder/'source'/name).write_bytes(data)
    for name,data in [('INPUTS.json',pb),('notebook.ipynb',nb_body),('PROPOSAL.json',(json.dumps(proposal,indent=2)+'\n').encode())]:(folder/name).write_bytes(data)
    return dict(status=proposal['status'],run_id=RUN,notebook_bytes=len(nb_body),legacy_input_bytes=223134,new_GPU=False,new_native_calls=0)


if __name__=='__main__':print(json.dumps(prepare()))
