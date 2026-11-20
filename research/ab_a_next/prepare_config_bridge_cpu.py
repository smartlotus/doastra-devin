"""Freeze the104original-array cloudCPU bridge;new derived arrays never visit host."""
import base64
import hashlib
import json
import lzma
from pathlib import Path

TASK=Path(__file__).resolve().parents[2];PROJECT=TASK.parents[1]
RUN='ab_a_next_a2_config_bridge_20261113_001'
REF='lotus30/doastra-ab-a-next-a2-config-bridge-20261113-001'
P1_RUN='ab_a_next_a2_retained_resets_20261113_002'
SOURCE_RUN='ab_a_next_a2_reset_sources_20261113_001'


def sha(body):return hashlib.sha256(body).hexdigest()


def accepted_result(folder,name):
    receipt=json.loads((folder/'AB_A_DRIVE_RECEIPT.json').read_bytes())
    assert receipt['status']=='FULL_BYTE_SHA256_PASS' and receipt['uploaded']['provider_readback']=='FULL_BYTE_SHA256_PASS'
    pin,=[r for r in receipt['archive']['files'] if r['name']==name]
    body=(folder/name).read_bytes();assert len(body)==pin['bytes'] and sha(body)==pin['sha256']
    return json.loads(body),pin,receipt['uploaded']


def prepare():
    folder=TASK/'plans/20261112_ab_a_next/config_bridge_cpu_001'
    if folder.exists():raise FileExistsError('Reconcile theexisting frozen configuration bridge')
    retained,_,p1_archive=accepted_result(TASK/'reports/ab_a_next/retained_resets_cloud_002','RETAINED_RESETS.json')
    _,source_result_pin,source_archive=accepted_result(TASK/'reports/ab_a_next/reset_sources_cloud_001','RESET_ENV_SOURCES.json')
    p1_pins=json.loads((TASK/'plans/20261112_ab_a_next/retained_resets_cpu_002/INPUTS.json').read_bytes())['states']
    rows={r['reset_seed']:r for r in retained['rows']};states=[]
    for pin in p1_pins:
        seed=int(Path(pin['name']).stem);row=rows[seed]
        assert pin['sha256']==row['file_sha256'] and pin['bytes']==row['file_bytes']
        states.append(dict(pin,reset_seed=seed,logical_array_sha256=row['logical_array_sha256'],array_prefix='',group='P1'))
    descriptor=json.loads((TASK/'reports/ab_a_next/input_preparation/reset_generator_009/VERIFICATION.json').read_bytes())
    capsule={};legacy_receipts=[]
    for row in descriptor['legacy_state_inputs']:
        seed=row['reset_seed'];raw=(PROJECT/row['path']).read_bytes();receipt=(PROJECT/row['receipt']['path']).read_bytes()
        assert len(raw)==row['bytes'] and sha(raw)==row['sha256']
        assert len(receipt)==row['receipt']['bytes'] and sha(receipt)==row['receipt']['sha256']
        r=json.loads(receipt)
        assert r['key']==str(seed) and r['arrays_sha256']==row['sha256'] and r['row']['initial_state_sha256']==row['declared_initial_vector_sha256']
        capsule[str(seed)+'.npz']=base64.b64encode(raw).decode();capsule[str(seed)+'.json']=base64.b64encode(receipt).decode()
        states.append(dict(name=str(seed)+'.npz',reset_seed=seed,bytes=len(raw),sha256=sha(raw),
            logical_array_sha256=row['declared_initial_vector_sha256'],array_prefix='initial_',group='LEGACY'))
        legacy_receipts.append(dict(name=str(seed)+'.json',bytes=len(receipt),sha256=sha(receipt)))
    assert len(states)==104 and len(rows)==100 and len({r['reset_seed'] for r in states})==104
    sources={n:(TASK/'research/ab_a_next'/n).read_bytes() for n in ('cloud_journal_audit.py','reset_configuration_cpu.py')}
    sources['original_old_encoder.py']=(TASK/'reports/ab_a_next/input_preparation/reset_generator_009/sources/research/fte_followup/recovery_validation.py').read_bytes()
    sources['original_A_encoder.py']=(TASK/'reports/ab_a_next/input_preparation/reset_encoding_004/PINNED_A_MODULE_SOURCE.txt').read_bytes()
    assert sha(sources['original_old_encoder.py'])=='c2ea674cef447901229771095aa615ecac712875b23554c3729220fe3c12ac55'
    assert sha(sources['original_A_encoder.py'])=='5333858f0577e4e8cd815eab5791d239d74013359c5ebec7bd989c3eeb7e1874'
    sources['RESET_INPUTS.xz']=lzma.compress(json.dumps(capsule,separators=(',',':')).encode())
    pins=dict(run_id=RUN,authority='USER_A_LINE_AUTONOMOUS_CLOUD_AUTHORIZATION_20261112',
        purpose='Verify104retained originalreset vectors againstbothpinned encoders;deriveclock-free state/configuration records andnumeric duplicatechecks;no newroots/native/model/outcomes',
        states=states,legacy_receipts=legacy_receipts,legacy_capsule_decompressed_bytes_cap=128*1024,
        P1_parent=dict(run_id=P1_RUN,source='lotus30/doastra-ab-a-next-a2-retained-resets-20261113-002/1',durable=p1_archive),
        source_parent=dict(run_id=SOURCE_RUN,source='lotus30/doastra-ab-a-next-a2-reset-sources-20261113-001/1',result_sha256=source_result_pin['sha256'],durable=source_archive),
        encoders=dict(legacy=sha(sources['original_old_encoder.py']),A=sha(sources['original_A_encoder.py'])),
        scene_sha256='bc51a5c52f53c5544fa700af6bb14244e98c5b7596c8dbd70cba981ae5dda77a',
        configuration_context=dict(task='PushT',environment_sha256='142a110df4dc6f30428bbe696123ead50c1c5cc2f60cfe4a4781dd9bc21a9284',
            scene_sha256='bc51a5c52f53c5544fa700af6bb14244e98c5b7596c8dbd70cba981ae5dda77a',native_packet_sha256='5cba33ae4118d741bd732335be5f6ea88a48045dc55852ef8c9928d3a774d863',
            comparable_context_required=True,native_runtime_qualified=False),source_hashes={n:sha(b) for n,b in sources.items()})
    pb=json.dumps(pins,separators=(',',':')).encode()
    code='''from pathlib import Path
import base64,hashlib,json,lzma,os,platform,sys,tarfile,tempfile,time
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
    import reset_configuration_cpu
    with tempfile.TemporaryDirectory(prefix='retained-originals-') as temporary:
        decoder=lzma.LZMADecompressor();raw=decoder.decompress((work/'RESET_INPUTS.xz').read_bytes(),max_length=pins['legacy_capsule_decompressed_bytes_cap']+1)
        assert len(raw)<=pins['legacy_capsule_decompressed_bytes_cap'] and decoder.eof and not decoder.unused_data
        members=json.loads(raw);expected=dict((r['name'],r) for r in pins['states'] if r['group']=='LEGACY')
        expected.update(dict((r['name'],r) for r in pins['legacy_receipts']));assert set(members)==set(expected)
        for name,encoded in members.items():
            body=base64.b64decode(encoded,validate=True);pin=expected[name]
            assert len(body)==pin['bytes'] and hashlib.sha256(body).hexdigest()==pin['sha256']
            (Path(temporary)/name).write_bytes(body)
        result,table=reset_configuration_cpu.run(work,pins,temporary,deadline)
    for name,value in [('RESET_CONFIG_BRIDGE.json',result),('CONFIG_BRIDGE_RECORDS.json',table)]:
        body=(json.dumps(value,separators=(',',':'),allow_nan=False)+'\\n').encode();assert len(body)<=512*1024
        (work/name).write_bytes(body)
        if name=='RESET_CONFIG_BRIDGE.json':(Path('/kaggle/working')/name).write_bytes(body)
        inventory.append(dict(name=name,bytes=len(body),sha256=hashlib.sha256(body).hexdigest()))
    completed.append('ALL104_RETAINED_RESET_CONFIGURATION_BRIDGE');assert time.monotonic()<deadline
except Exception as failure:error=dict(type=type(failure).__name__,message=str(failure)[:300])
final_deadline=time.monotonic()+60
compute=dict(run_id=run_id,active_seconds=time.monotonic()-started,runtime=platform.platform(),python=platform.python_version(),logical_cpus=os.cpu_count(),
    source_sha256=hashes['cloud_journal_audit.py'],pins_sha256={pins_sha!r},code_hashes=hashes,
    native_calls=0,model_loads=0,policy_queries=0,optimizer_updates=0,new_Y_labels=0,automatic_replay=False,
    result_inventory=inventory,completed_sources=completed,remaining_planned_sources=[] if completed else ['ALL104_RETAINED_RESET_CONFIGURATION_BRIDGE'],error=error,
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
    compile(code,'config_bridge_cpu_notebook','exec')
    nb=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python')),
        cells=[dict(cell_type='code',source=code.splitlines(keepends=True),metadata={},execution_count=None,outputs=[])])
    nb_body=(json.dumps(nb,separators=(',',':'))+'\n').encode();profile=TASK/'research/ab_a_next/a1_ci_transfer.py'
    proposal=dict(schema='ab-a-next-retained-configuration-cpu-proposal-v1',status='PREPARED_NOT_SUBMITTED',execution_enabled=False,
        run_id=RUN,ref=REF,purpose=pins['purpose'],enable_gpu=False,enable_tpu=False,enable_internet=False,is_private=True,session_timeout_seconds=300,
        audit_active_wall_seconds_cap=120,finalization_wall_seconds_cap=60,cap_is_measured_completion_estimate=False,
        kernel_sources=[pins['P1_parent']['source'],pins['source_parent']['source']],dataset_sources=[],
        inputs=dict(pins_sha256=sha(pb),archive_count=2,member_count=104,input_cloud_bytes=sum(r['bytes'] for r in states)),
        parser=dict(path='research/ab_a_next/cloud_journal_audit.py',bytes=len(sources['cloud_journal_audit.py']),sha256=sha(sources['cloud_journal_audit.py'])),
        code_pins=[dict(path=(folder/'source'/n).relative_to(TASK).as_posix(),bytes=len(b),sha256=sha(b)) for n,b in sources.items()],
        notebook=dict(name='notebook.ipynb',bytes=len(nb_body),sha256=sha(nb_body)),compact_result_names=['RESET_CONFIG_BRIDGE.json'],
        transfer_worker='research/ab_a_next/config_bridge_ci_transfer.py',
        transfer_support_files=[dict(path='research/ab_a_next/a1_ci_transfer.py',cloud_name='ab_a_profile_base.py',bytes=profile.stat().st_size,sha256=sha(profile.read_bytes()))],
        durable_destination=dict(provider='Google Drive',folder_id='1XWBGBjWPqo_SyZlBAwtydT64SkxUn4am',full_byte_readback_required=True),
        authority=pins['authority'],new_native_calls_cap=0,new_model_loads_cap=0,new_policy_queries_cap=0,new_optimizer_updates_cap=0,
        host_download_bytes_cap=256*1024,new_task_outcomes_created=False,native_qualified=False,automatic_replay=False)
    folder.mkdir(parents=True);(folder/'source').mkdir()
    for name,body in sources.items():(folder/'source'/name).write_bytes(body)
    (folder/'INPUTS.json').write_bytes(pb);(folder/'notebook.ipynb').write_bytes(nb_body)
    (folder/'PROPOSAL.json').write_bytes((json.dumps(proposal,indent=2)+'\n').encode())
    return dict(status=proposal['status'],run_id=RUN,notebook_bytes=len(nb_body),retained_states=len(states),legacy_original_input_bytes=sum(r['bytes'] for r in states if r['group']=='LEGACY'),
        full_derived_records_cloud_only=True)


if __name__=='__main__':print(json.dumps(prepare()))
