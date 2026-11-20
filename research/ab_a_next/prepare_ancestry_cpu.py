"""Freeze a small-input cloud CPU ancestry reconciliation andsource capsule."""
import base64
import hashlib
import json
from pathlib import Path
import lzma

TASK=Path(__file__).resolve().parents[2];PROJECT=TASK.parents[1]
RUN='ab_a_next_a2_ancestry_20261113_001'


def sha(body):return hashlib.sha256(body).hexdigest()


def prepare():
    folder=TASK/'plans/20261112_ab_a_next/ancestry_cpu_001'
    if folder.exists():raise FileExistsError('Reconcile the existing ancestry CPU proposal')
    proof=json.loads((TASK/'reports/ab_a_next/input_preparation/ancestry_008/VERIFICATION.json').read_bytes())
    if not proof['enumerated_contract_reference_closure_complete'] or len(proof['sources'])!=36:raise ValueError('Exact36-source closure required')
    files={};pins=[]
    for row in proof['sources']:
        body=(PROJECT/row['path']).read_bytes()
        if len(body)!=row['bytes'] or sha(body)!=row['sha256']:raise ValueError('Original contract source differs')
        files[row['path']]=body.decode('utf8');pins.append({k:row[k] for k in ('path','bytes','sha256')})
    for name in ('ROOT_EXCLUSION_UNION_002.json','SHARED_POOL_RESERVATIONS_003.json'):
        path=TASK/'reports/ab_a_next/input_preparation'/name;body=path.read_bytes();rel=path.relative_to(PROJECT).as_posix()
        files[rel]=body.decode('utf8');pins.append(dict(path=rel,bytes=len(body),sha256=sha(body)))
    packed=lzma.compress(json.dumps(files,separators=(',',':')).encode(),preset=6)
    if len(packed)>512*1024:raise ValueError('Compressed complete identity source capsule exceeds512KiB')
    sources={name:(TASK/'research/ab_a_next'/name).read_bytes() for name in
        ('cloud_journal_audit.py','root_exclusion_collector.py','ancestry_exclusions.py','prospective_strata.py')}
    inputs=dict(run_id=RUN,authority='USER_A_LINE_AUTONOMOUS_CLOUD_AUTHORIZATION_20261112',
        purpose='Actual cloud CPU closure of36explicit byte-pinned historical contracts;preserve alloriginal metadata inonecompressed capsule;verify fixed time/age rules without selectingroots or outcomes',
        origin_project=PROJECT.as_posix(),task_relative=TASK.relative_to(PROJECT).as_posix(),documents=pins,
        capsule=dict(name='IDENTITY_INPUTS.xz',bytes=len(packed),sha256=sha(packed)),source_hashes={n:sha(b) for n,b in sources.items()},
        max_source_bytes=1024**2,max_expanded_document_bytes=8*1024**2,max_source_contracts=64)
    pb=json.dumps(inputs,separators=(',',':')).encode()
    code='''from pathlib import Path
import base64,hashlib,json,os,platform,sys,tarfile,tempfile,time,lzma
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
packed=base64.b64decode({payload!r});assert len(packed)==pins['capsule']['bytes'] and hashlib.sha256(packed).hexdigest()==pins['capsule']['sha256']
(work/'IDENTITY_INPUTS.xz').write_bytes(packed)
sys.path.insert(0,str(work));inventory=[];completed=[];error=None
try:
    import ancestry_exclusions,prospective_strata
    payload=json.loads(lzma.decompress(packed));assert set(payload)==set(r['path'] for r in pins['documents'])
    assert sum(r['bytes'] for r in pins['documents'])<=pins['max_expanded_document_bytes']
    with tempfile.TemporaryDirectory(prefix='ancestry-metadata-') as temp:
        project=Path(temp)/'project';project.mkdir()
        for row in pins['documents']:
            target=project/row['path'];assert target.resolve().is_relative_to(project.resolve()) and not target.is_symlink()
            body=payload[row['path']].encode('utf8')
            assert len(body)==row['bytes']<=pins['max_source_bytes'] and hashlib.sha256(body).hexdigest()==row['sha256']
            target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(body)
        result=ancestry_exclusions.collect(project/pins['task_relative'],origin_project=pins['origin_project'])
        assert result['enumerated_contract_reference_closure_complete'] and len(result['sources'])==36
        assert result['newly_added_root_family_seeds']==[20292005] and len(result['identity_records'])==10
    rule=prospective_strata.rules()
    fixture=[f'DISPOSABLE_DESIGN_FIXTURE_{{i:03d}}' for i in range(64)]
    schedule=prospective_strata.assign(fixture);assert schedule==prospective_strata.assign(list(reversed(fixture)))
    for epoch in prospective_strata.EPOCHS:
        for age in prospective_strata.AGES:
            group=[r for r in schedule if r['nominal_time_epoch']==epoch and r['old_age']==age];assert len(group)==8
            assert sum(r['head_order'][0]==6101 for r in group)==4
            for arm in prospective_strata.ARMS:
                for position in range(4):assert sum(r['branch_order'][position]==arm for r in group)==2
    for name,value in [('ANCESTRY_EXCLUSIONS.json',result),('SELECTION_RULES.json',rule)]:
        body=(json.dumps(value,separators=(',',':'),allow_nan=False)+'\\n').encode();assert len(body)<=256*1024
        (work/name).write_bytes(body);(Path('/kaggle/working')/name).write_bytes(body)
        inventory.append(dict(name=name,bytes=len(body),sha256=hashlib.sha256(body).hexdigest()))
    completed.append('EXPLICIT36_CONTRACT_ANCESTRY_AND_PROSPECTIVE_DESIGN');assert time.monotonic()<deadline
except Exception as failure:error=dict(type=type(failure).__name__,message=str(failure)[:300])
final_deadline=time.monotonic()+60
compute=dict(run_id=run_id,active_seconds=time.monotonic()-started,runtime=platform.platform(),python=platform.python_version(),logical_cpus=os.cpu_count(),
    source_sha256=hashes['cloud_journal_audit.py'],pins_sha256={pins_sha!r},code_hashes=hashes,
    native_calls=0,model_loads=0,policy_queries=0,optimizer_updates=0,new_Y_labels=0,automatic_replay=False,
    result_inventory=inventory,completed_sources=completed,remaining_planned_sources=[] if completed else ['EXPLICIT36_CONTRACT_ANCESTRY_AND_PROSPECTIVE_DESIGN'],error=error,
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
'''.format(run=RUN,pins=base64.b64encode(pb).decode(),pins_sha=sha(pb),hashes={n:sha(b) for n,b in sources.items()},
        sources={n:base64.b64encode(b).decode() for n,b in sources.items()},payload=base64.b64encode(packed).decode())
    compile(code,'ancestry_cpu_notebook','exec')
    nb=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python')),
        cells=[dict(cell_type='code',source=code.splitlines(keepends=True),metadata={},execution_count=None,outputs=[])])
    nb_body=(json.dumps(nb,separators=(',',':'))+'\n').encode();profile=TASK/'research/ab_a_next/a1_ci_transfer.py'
    proposal=dict(schema='ab-a-next-ancestry-cpu-proposal-v1',status='PREPARED_NOT_SUBMITTED',execution_enabled=False,
        run_id=RUN,ref='lotus30/doastra-ab-a-next-a2-ancestry-20261113-001',purpose=inputs['purpose'],
        enable_gpu=False,enable_tpu=False,enable_internet=False,is_private=True,session_timeout_seconds=300,
        audit_active_wall_seconds_cap=120,finalization_wall_seconds_cap=60,cap_is_measured_completion_estimate=False,kernel_sources=[],
        inputs=dict(pins_sha256=sha(pb),archive_count=0,member_count=len(pins),original_document_bytes=sum(r['bytes'] for r in pins),capsule_bytes=len(packed)),
        parser=dict(path='research/ab_a_next/cloud_journal_audit.py',bytes=len(sources['cloud_journal_audit.py']),sha256=sha(sources['cloud_journal_audit.py'])),
        code_pins=[dict(path=(folder/'source'/n).relative_to(TASK).as_posix(),bytes=len(b),sha256=sha(b)) for n,b in sources.items()],
        notebook=dict(name='notebook.ipynb',bytes=len(nb_body),sha256=sha(nb_body)),compact_result_names=['ANCESTRY_EXCLUSIONS.json','SELECTION_RULES.json'],
        transfer_worker='research/ab_a_next/ancestry_ci_transfer.py',
        transfer_support_files=[dict(path='research/ab_a_next/a1_ci_transfer.py',cloud_name='ab_a_profile_base.py',bytes=profile.stat().st_size,sha256=sha(profile.read_bytes()))],
        durable_destination=dict(provider='Google Drive',folder_id='1XWBGBjWPqo_SyZlBAwtydT64SkxUn4am',full_byte_readback_required=True),
        authority=inputs['authority'],new_native_calls_cap=0,new_model_loads_cap=0,new_policy_queries_cap=0,new_optimizer_updates_cap=0,
        host_download_bytes_cap=384*1024,new_task_outcomes_created=False,native_qualified=False,automatic_replay=False)
    if len(nb_body)>512*1024:raise ValueError('Code/input notebook exceeds512KiB')
    folder.mkdir(parents=True);(folder/'source').mkdir()
    for name,body in sources.items():(folder/'source'/name).write_bytes(body)
    (folder/'INPUTS.json').write_bytes(pb);(folder/'notebook.ipynb').write_bytes(nb_body)
    (folder/'PROPOSAL.json').write_bytes((json.dumps(proposal,indent=2)+'\n').encode())
    return dict(status=proposal['status'],run_id=RUN,notebook_bytes=len(nb_body),original_metadata_bytes=proposal['inputs']['original_document_bytes'],capsule_bytes=len(packed))


if __name__=='__main__':print(json.dumps(prepare()))
