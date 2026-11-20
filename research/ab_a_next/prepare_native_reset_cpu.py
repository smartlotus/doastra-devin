"""Prepare real native-reset CPU qualification,without policy or rendering."""
import base64
import hashlib
import json
from pathlib import Path

TASK=Path(__file__).resolve().parents[2];PROJECT=TASK.parents[1]
RUN='ab_a_next_a2_native_reset_20261113_002'
REF='lotus30/doastra-ab-a-next-a2-native-reset-20261113-002'
DATASETS=['lotus30/doastra-original-cp313-environment-20261024-v2/1','lotus30/doastra-mx-native-environment-20261025-v1/1','lotus30/doastra-smol-native-qual-input-20261101-028/1']


def sha(body):return hashlib.sha256(body).hexdigest()


def prepare():
    folder=TASK/'plans/20261112_ab_a_next/native_reset_cpu_002'
    if folder.exists():raise FileExistsError('Reconcile theexisting native-reset CPU proposal')
    sources={n:(TASK/'research/ab_a_next'/n).read_bytes() for n in ('cloud_journal_audit.py','frozen_rng_cpu.py','frozen_rng_worker.py','native_reset_cpu.py','native_reset_worker.py')}
    sources['NATIVE_MANIFEST.json']=(PROJECT/'.runtime/ab_a_native_env/reports/ab_a/A02/NATIVE_CLOUD_INPUT_MANIFEST.json').read_bytes()
    runtime=json.loads((TASK/'plans/20261112_ab_a_next/native_qualification_002/SPEC.json').read_bytes())['runtime']
    assert sha(sources['NATIVE_MANIFEST.json'])==runtime['native_packet']['manifest_sha256']
    training=(TASK/'reports/ab_a_next/input_preparation/reset_generator_009/ORIGINAL_ENV_STACK_MANIFEST.json').read_bytes()
    assert sha(training)==runtime['environment_manifest_sha256']
    accepted={}
    for key,location in [('configuration','config_bridge_cloud_001'),('source','rng_source_cloud_001')]:
        r=json.loads((TASK/'reports/ab_a_next'/location/'AB_A_DRIVE_RECEIPT.json').read_bytes())
        assert r['status']=='FULL_BYTE_SHA256_PASS' and r['uploaded']['provider_readback']=='FULL_BYTE_SHA256_PASS';accepted[key]=r
    table,=[r for r in accepted['configuration']['archive']['files'] if r['name']=='CONFIG_BRIDGE_RECORDS.json']
    source_result,=[r for r in accepted['source']['archive']['files'] if r['name']=='FROZEN_RNG_SOURCES.json']
    pins=dict(run_id=RUN,authority='USER_A_LINE_AUTONOMOUS_CLOUD_AUTHORIZATION_20261112',workload='retained_home_native_reset_only',
        purpose='Execute104original seeded reset/forward operations with the exact frozen MuJoCo/NumPy/source packet on Kaggle CPU; compare accepted home configurations; no policy,render,physicsstep,newroot oroutcome',
        training_manifest=dict(bytes=len(training),sha256=sha(training)),native_overlay=runtime['native_environment'],native_packet=runtime['native_packet'],
        native_packet_manifest=dict(name='NATIVE_MANIFEST.json',bytes=len(sources['NATIVE_MANIFEST.json']),sha256=sha(sources['NATIVE_MANIFEST.json'])),
        native_lock_function=runtime['native_lock_function'],dataset_sources=DATASETS,
        configuration_parent=dict(run_id=accepted['configuration']['run_id'],table=table,durable=accepted['configuration']['uploaded']),
        source_parent=dict(run_id=accepted['source']['run_id'],result=source_result,durable=accepted['source']['uploaded']),
        library_sha256=runtime['mujoco_library_sha256'],environment_sha256=runtime['native_paths']['env']['sha256'],scene_sha256=runtime['native_paths']['scene']['sha256'],
        numpy_version='2.2.6',mujoco_version='3.3.7',expected_states=104,native_api_calls_cap=256,
        native_reset_calls_cap=104,native_forward_calls_cap=104,native_model_compilations_cap=1,
        source_hashes={n:sha(b) for n,b in sources.items()},max_cpu_seconds=180,isolated_worker_seconds=90,
        new_roots_selected=False,new_Y_labels=0,physics_steps_cap=0,renders_cap=0,policy_queries_cap=0,optimizer_updates_cap=0,
        native_GPU_qualification_changed=False,automatic_replay=False)
    pb=json.dumps(pins,separators=(',',':')).encode()
    code='''from pathlib import Path
import base64,hashlib,json,os,platform,sys,tarfile,time
assert Path.cwd().resolve()==Path('/kaggle/working'),'Cloud working directory required'
sys.dont_write_bytecode=True
run_id={run!r};work=Path('/kaggle/working')/run_id;work.mkdir(exist_ok=False)
started=time.monotonic();deadline=started+180
pb=base64.b64decode({pins!r});assert hashlib.sha256(pb).hexdigest()=={pins_sha!r}
pins=json.loads(pb);(work/'INPUTS.json').write_bytes(pb)
hashes={hashes!r}
for name,encoded in {sources!r}.items():
    body=base64.b64decode(encoded);assert hashlib.sha256(body).hexdigest()==hashes[name]
    (work/name).write_bytes(body)
sys.path.insert(0,str(work));inventory=[];completed=[];error=None
try:
    import native_reset_cpu
    result=native_reset_cpu.run(work,pins,deadline)
    body=(json.dumps(result,separators=(',',':'),allow_nan=False)+'\\n').encode();assert len(body)<=128*1024
    (work/'NATIVE_RESET_AUDIT.json').write_bytes(body);(Path('/kaggle/working')/'NATIVE_RESET_AUDIT.json').write_bytes(body)
    if result.get('status')!='NATIVE_RESET_RETAINED_HOME_CONFIGURATIONS_QUALIFIED':raise ValueError('Native reset failed or partial; preserve the same run and charged API intents')
    completed.append('REAL_NATIVE_RETAINED_HOME_RESET_QUALIFICATION');assert time.monotonic()<deadline
except Exception as failure:error=dict(type=type(failure).__name__,message=str(failure)[:400])
progress=dict(native_calls=0,native_api_completed=0)
if (work/'NATIVE_RESET_PROGRESS.json').exists():
    raw=(work/'NATIVE_RESET_PROGRESS.json').read_bytes();progress=json.loads(raw)
    (Path('/kaggle/working')/'NATIVE_RESET_PROGRESS.json').write_bytes(raw)
for name in ('NATIVE_RESET_AUDIT.json','NATIVE_RESET_PROGRESS.json','NATIVE_RESET_RECORDS.json'):
    path=work/name
    if path.exists():inventory.append(dict(name=name,bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
final_deadline=time.monotonic()+60
compute=dict(run_id=run_id,active_seconds=time.monotonic()-started,runtime=platform.platform(),python=platform.python_version(),logical_cpus=os.cpu_count(),
    source_sha256=hashes['cloud_journal_audit.py'],pins_sha256={pins_sha!r},code_hashes=hashes,
    native_calls=progress['native_calls'],native_api_completed=progress['native_api_completed'],
    native_cost_definition='Charged explicit public native API attempts,completed calls reported separately',
    native_api_calls_cap=256,model_loads=0,policy_queries=0,optimizer_updates=0,new_Y_labels=0,physics_steps=0,renders=0,automatic_replay=False,
    result_inventory=inventory,completed_sources=completed,remaining_planned_sources=[] if completed else ['REAL_NATIVE_RETAINED_HOME_RESET_QUALIFICATION'],error=error,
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
'''.format(run=RUN,pins=base64.b64encode(pb).decode(),pins_sha=sha(pb),hashes=pins['source_hashes'],sources={n:base64.b64encode(b).decode() for n,b in sources.items()})
    compile(code,'real_native_reset_cpu_notebook','exec')
    nb=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python')),
        cells=[dict(cell_type='code',source=code.splitlines(keepends=True),metadata={},execution_count=None,outputs=[])])
    nb_body=(json.dumps(nb,separators=(',',':'))+'\n').encode();profile=TASK/'research/ab_a_next/a1_ci_transfer.py'
    proposal=dict(schema='ab-a-next-real-native-reset-cpu-proposal-v1',status='PREPARED_NOT_SUBMITTED',execution_enabled=False,
        run_id=RUN,ref=REF,purpose=pins['purpose'],enable_gpu=False,enable_tpu=False,enable_internet=False,is_private=True,session_timeout_seconds=300,
        audit_active_wall_seconds_cap=180,finalization_wall_seconds_cap=60,cap_is_measured_completion_estimate=False,
        kernel_sources=[accepted['configuration']['compute']['ref']+'/1',accepted['source']['compute']['ref']+'/1'],dataset_sources=DATASETS,
        inputs=dict(pins_sha256=sha(pb),archive_count=2,member_count=104,input_cloud_bytes=runtime['native_environment']['bytes']+runtime['native_packet']['bytes']),
        parser=dict(path='research/ab_a_next/cloud_journal_audit.py',bytes=len(sources['cloud_journal_audit.py']),sha256=sha(sources['cloud_journal_audit.py'])),
        code_pins=[dict(path=(folder/'source'/n).relative_to(TASK).as_posix(),bytes=len(b),sha256=sha(b)) for n,b in sources.items()],
        notebook=dict(name='notebook.ipynb',bytes=len(nb_body),sha256=sha(nb_body)),compact_result_names=['NATIVE_RESET_AUDIT.json','NATIVE_RESET_PROGRESS.json'],
        transfer_worker='research/ab_a_next/native_reset_ci_transfer_002.py',
        transfer_support_files=[dict(path='research/ab_a_next/a1_ci_transfer.py',cloud_name='ab_a_profile_base.py',bytes=profile.stat().st_size,sha256=sha(profile.read_bytes()))],
        durable_destination=dict(provider='Google Drive',folder_id='1XWBGBjWPqo_SyZlBAwtydT64SkxUn4am',full_byte_readback_required=True),
        authority=pins['authority'],new_native_calls_cap=256,new_model_loads_cap=0,new_policy_queries_cap=0,new_optimizer_updates_cap=0,
        host_download_bytes_cap=256*1024,new_task_outcomes_created=False,native_qualified=False,automatic_replay=False)
    folder.mkdir(parents=True);(folder/'source').mkdir()
    for name,body in sources.items():(folder/'source'/name).write_bytes(body)
    (folder/'INPUTS.json').write_bytes(pb);(folder/'notebook.ipynb').write_bytes(nb_body)
    (folder/'PROPOSAL.json').write_bytes((json.dumps(proposal,indent=2)+'\n').encode())
    return dict(status=proposal['status'],run_id=RUN,notebook_bytes=len(nb_body),native_api_calls_cap=256,zero_policy_render_physicssteps=True)


if __name__=='__main__':print(json.dumps(prepare()))
