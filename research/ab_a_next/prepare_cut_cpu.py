"""Prepare a new, finite cloud CPU packet audit; never submit from preparation."""
import ast
import base64
import hashlib
import json
from pathlib import Path

TASK=Path(__file__).resolve().parents[2]
RUN='ab_a_next_a2_packets_20261113_003'


def sha(body):return hashlib.sha256(body).hexdigest()


def prepare():
    folder=TASK/'plans/20261112_ab_a_next/packets_cpu_003'
    if folder.exists():raise FileExistsError('Reconcile the existing prepared CPU run')
    old=json.loads((TASK/'plans/20261112_ab_a_next/cloud_audit_002/INPUTS.json').read_bytes())
    entry,=[e for e in old['archives'] if e['run_id']=='ab_a_a04_pair_20261111_002']
    nb=TASK.parents[1]/'.runtime/ab_a_cloud'/entry['run_id']/'notebook.ipynb'
    dictionaries=[]
    for cell in json.loads(nb.read_bytes())['cells']:
        if cell['cell_type']!='code':continue
        for node in ast.walk(ast.parse(''.join(cell['source']))):
            if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='modules' for t in node.targets):
                dictionaries.append(ast.literal_eval(node.value))
    modules,=dictionaries
    sources={name:(TASK/'research/ab_a_next'/name).read_bytes() for name in ['cloud_journal_audit.py','native_cut_archive_check.py']}
    sources.update(serving_original=modules['_shared/serving.py'],native_codec_original=modules['_shared/native_state.py'])
    sources={k if k.endswith('.py') else k+'.py':v for k,v in sources.items()}
    assert sha(sources['native_codec_original.py'])=='5a58830010b41de6f5e3964855e73cb4e7e22d9535a6a1de64f5832cababd93d'
    pins=dict(run_id=RUN,source_archive=entry,authority='USER_A_LINE_AUTONOMOUS_CLOUD_AUTHORIZATION_20261112',
        purpose='Inspect every30archived NPZ packets and preserve2missing slots; produce2original-source admissions without native restore or inference',
        source_extraction=dict(notebook_bytes=nb.stat().st_size,notebook_sha256=sha(nb.read_bytes()),method='AST literal_eval modules assignment; never execute notebook'),
        source_hashes={name:sha(body) for name,body in sources.items()},new_native_calls_cap=0,new_model_calls_cap=0)
    pb=json.dumps(pins,separators=(',',':'),allow_nan=False).encode()
    code='''from pathlib import Path
import base64,hashlib,json,os,platform,sys,tarfile,time
assert Path.cwd().resolve()==Path('/kaggle/working'),'Cloud working directory required'
sys.dont_write_bytecode=True
os.environ['OMP_NUM_THREADS']='1'
run_id={run!r}; work=Path('/kaggle/working')/run_id;work.mkdir(exist_ok=False)
started=time.monotonic();deadline=started+240
pb=base64.b64decode({pins!r});assert hashlib.sha256(pb).hexdigest()=={pins_sha!r}
pins=json.loads(pb);entry=pins['source_archive'];(work/'INPUTS.json').write_bytes(pb)
source_b64={sources!r}; hashes={hashes!r}
for name,encoded in source_b64.items():
    body=base64.b64decode(encoded);assert hashlib.sha256(body).hexdigest()==hashes[name]
    (work/name).write_bytes(body)
sys.path.insert(0,str(work))
inventory=[];completed=[];error=None;report=None
try:
    import native_cut_archive_check,serving_original
    candidates=list(Path('/kaggle/input').rglob(entry['uploaded']['name']))
    assert len(candidates)==1,'Exact pinned archive missing or ambiguous'
    report,admission=native_cut_archive_check.check(candidates[0],entry,deadline,serving_original)
    for name,value in [('PACKET_CHECK.json',report),('SOURCE_ADMISSION.json',admission)]:
        body=(json.dumps(value,separators=(',',':'),allow_nan=False)+'\\n').encode()
        assert len(body)<=128*1024,'Compact result bound exceeded'
        (work/name).write_bytes(body);(Path('/kaggle/working')/name).write_bytes(body)
        inventory.append(dict(name=name,bytes=len(body),sha256=hashlib.sha256(body).hexdigest()))
    completed.append(entry['run_id']);assert time.monotonic()<deadline
except Exception as failure:
    error=dict(type=type(failure).__name__,message=str(failure)[:300])
final_deadline=time.monotonic()+60
compute=dict(run_id=run_id,active_seconds=time.monotonic()-started,runtime=platform.platform(),logical_cpus=os.cpu_count(),
    source_sha256=hashes['cloud_journal_audit.py'],pins_sha256={pins_sha!r},code_hashes=hashes,
    native_calls=0,model_loads=0,policy_queries=0,optimizer_updates=0,new_Y_labels=0,automatic_replay=False,
    result_inventory=inventory,completed_sources=completed,remaining_planned_sources=[] if completed else [entry['run_id']],
    error=error,status='CPU_COMPUTED_DURABLE_UPLOAD_PENDING' if error is None else 'PARTIAL_OR_FAILED_DURABLE_UPLOAD_PENDING')
(work/'COMPUTE.json').write_text(json.dumps(compute,separators=(',',':'))+'\\n')
(Path('/kaggle/working')/'AUDIT_COMPUTE_RECEIPT.json').write_text(json.dumps(compute,separators=(',',':'))+'\\n')
manifest=[dict(name=p.name,bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(work.iterdir())]
(work/'MANIFEST.json').write_text(json.dumps(dict(files=manifest),separators=(',',':'))+'\\n')
pending=Path('/kaggle/working')/(run_id+'.tar.gz')
with tarfile.open(pending,'x:gz') as archive:
    for path in sorted(work.iterdir()):
        assert time.monotonic()<final_deadline,'Finalization deadline reached'
        archive.add(path,arcname=path.name,recursive=False)
digest=hashlib.sha256(pending.read_bytes()).hexdigest();archive=pending.with_name('doastra_'+run_id+'_'+digest[:16]+'.tar.gz');pending.rename(archive)
receipt=dict(compute,archive=dict(name=archive.name,bytes=archive.stat().st_size,sha256=digest),durable_accepted=False,full_byte_readback_required=True)
(Path('/kaggle/working')/'AUDIT_COMPUTE_RECEIPT.json').write_text(json.dumps(receipt,separators=(',',':'))+'\\n')
print(json.dumps(dict(status=receipt['status'],error=error,archive=receipt['archive'],materialized_cuts=report['materialized_cuts'] if report else None)))
'''.format(run=RUN,pins=base64.b64encode(pb).decode(),pins_sha=sha(pb),
        sources={n:base64.b64encode(b).decode() for n,b in sources.items()},hashes={n:sha(b) for n,b in sources.items()})
    compile(code,'packets_cpu_notebook','exec')
    notebook=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python')),
        cells=[dict(cell_type='code',source=code.splitlines(keepends=True),metadata={},execution_count=None,outputs=[])])
    body=(json.dumps(notebook,separators=(',',':'))+'\n').encode()
    profile=TASK/'research/ab_a_next/a1_ci_transfer.py'
    proposal=dict(schema='ab-a-next-cpu-packets-proposal-v1',status='PREPARED_NOT_SUBMITTED',execution_enabled=False,
        run_id=RUN,ref='lotus30/doastra-ab-a-next-a2-packets-20261113-003',purpose=pins['purpose'],
        supersedes='packets_cpu_002 closed failed Save144754789v1 after4.254s and0decoded packets; native byte blobs now stream-hashed without allocating them. No native/model/scientific work repeated.',
        enable_gpu=False,enable_tpu=False,enable_internet=False,is_private=True,session_timeout_seconds=420,
        audit_active_wall_seconds_cap=240,finalization_wall_seconds_cap=60,cap_is_measured_completion_estimate=False,
        kernel_sources=[entry['compute']['ref']+'/1'],inputs=dict(pins_sha256=sha(pb),archive_count=1,member_count=171),
        parser=dict(path='research/ab_a_next/cloud_journal_audit.py',bytes=len(sources['cloud_journal_audit.py']),sha256=sha(sources['cloud_journal_audit.py'])),
        code_pins=[dict(path=(folder/'source'/n).relative_to(TASK).as_posix(),bytes=len(sources[n]),sha256=sha(sources[n]))
            for n in ('cloud_journal_audit.py','native_cut_archive_check.py')],
        notebook=dict(name='notebook.ipynb',bytes=len(body),sha256=sha(body)),compact_result_names=['PACKET_CHECK.json','SOURCE_ADMISSION.json'],
        transfer_worker='research/ab_a_next/packets_ci_transfer.py',
        transfer_support_files=[dict(path='research/ab_a_next/a1_ci_transfer.py',cloud_name='ab_a_profile_base.py',bytes=profile.stat().st_size,sha256=sha(profile.read_bytes()))],
        durable_destination=dict(provider='Google Drive',folder_id='1XWBGBjWPqo_SyZlBAwtydT64SkxUn4am',full_byte_readback_required=True),
        authority=pins['authority'],new_native_calls_cap=0,new_model_loads_cap=0,new_policy_queries_cap=0,new_optimizer_updates_cap=0,
        host_download_bytes_cap=384*1024,new_task_outcomes_created=False,native_qualified=False,automatic_replay=False)
    folder.mkdir(parents=True)
    (folder/'source').mkdir()
    for name,data in sources.items():(folder/'source'/name).write_bytes(data)
    for name,data in [('INPUTS.json',pb),('notebook.ipynb',body),('PROPOSAL.json',(json.dumps(proposal,indent=2)+'\n').encode())]:
        (folder/name).write_bytes(data)
    return dict(status=proposal['status'],run_id=RUN,notebook_bytes=len(body),new_GPU=False,new_native_calls=0)


if __name__=='__main__':print(json.dumps(prepare()))
