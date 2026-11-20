"""Prepare original-source native qualification, without GPU/provider effects."""
import ast
import base64
import copy
import hashlib
import json
import lzma
from pathlib import Path
import zlib

from native_qualification_cloud import LIMITS,validate_spec

TASK=Path(__file__).resolve().parents[2]
RUN='ab_a_next_a2_native_20261113_002'
ORIGINAL_FREEZE_SHA='97737c2f740482a4a276b00c54616da47219ff11c656bec77dcfc789ea7d290b'
NEW_MODULES=('sequence_protocol.py','native_checkpoint.py','native_branch_adapter.py','historical_source_bridge.py',
    'native_qualification.py','qualification_process.py','native_qualification_worker.py','native_qualification_cloud.py','cloud_journal_audit.py')


def sha(body):return hashlib.sha256(body).hexdigest()


def prepare():
    folder=TASK/'plans/20261112_ab_a_next/native_qualification_002'
    if folder.exists():raise FileExistsError('Reconcile the existing prepared native qualification')
    origin=TASK.parents[1]/'.runtime/ab_a_cloud/ab_a_a04_pair_20261111_002'
    frozen_body=(origin/'FREEZE.json').read_bytes();assert sha(frozen_body)==ORIGINAL_FREEZE_SHA
    original=json.loads(frozen_body);old=original['spec'];original_modules=[]
    for cell in json.loads((origin/'notebook.ipynb').read_bytes())['cells']:
        if cell['cell_type']!='code':continue
        for node in ast.walk(ast.parse(''.join(cell['source']))):
            if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='modules' for t in node.targets):
                original_modules.append(ast.literal_eval(node.value))
    modules,=original_modules
    assert {n:sha(b) for n,b in modules.items()}==old['modules']
    added={n:(TASK/'research/ab_a_next'/n).read_bytes() for n in NEW_MODULES}
    assert not (added.keys()&modules.keys());modules.update(added)
    encoded={n:base64.b64encode(b).decode() for n,b in sorted(modules.items())}
    bundle=lzma.compress(json.dumps(encoded,separators=(',',':')).encode(),preset=6)
    bundle_pin=dict(name=RUN+'_source.json.xz',bytes=len(bundle),sha256=sha(bundle))
    admission_path=TASK/'plans/20261112_ab_a_next/NATIVE_SOURCE_ADMISSION_001.json'
    admission=json.loads(admission_path.read_bytes());accepted=json.loads((TASK/'reports/ab_a_next/packets_cloud_003/VERIFICATION.json').read_bytes())
    assert sha(admission_path.read_bytes())==accepted['source_admission_sha256'] and accepted['status']=='ARCHIVED_NATIVE_PACKET_AUDIT_AND_DURABILITY_PASS'
    proposal=json.loads((TASK/'plans/20261112_ab_a_next/A2_NATIVE_QUALIFICATION_PROPOSAL_001.json').read_bytes())
    archives=json.loads((TASK/'plans/20261112_ab_a_next/cloud_audit_002/INPUTS.json').read_bytes())['archives']
    entry,=[e for e in archives if e['run_id']=='ab_a_a04_pair_20261111_002']
    spec={k:copy.deepcopy(old[k]) for k in ('runtime','input_archive','heads_manifest','processor_pins','head_pins',
        'render_settings','device','render_vendor','source_hashes','action_bounds_m')}
    spec.update(schema='ab-a-next-native-prefix-qualification-v1',run_id=RUN,mode='A2_NATIVE_QUALIFICATION',
        qualification=proposal,source_admission=admission,source_archive_entry=entry,active_seconds=1500,
        min_free_bytes=12*1024**3,evidence_cap_bytes=512*1024**2,limits=LIMITS,
        source_bundle=bundle_pin,modules={n:sha(b) for n,b in modules.items()},
        authority='USER_A_LINE_AUTONOMOUS_CLOUD_AUTHORIZATION_20261112',automatic_replay=False,
        constraints=dict(new_roots=0,new_Y_labels=0,optimizer_updates=0,teacher_queries=0,
            fresh_OS_workers=40,historical_source_mutation=False,formal_hold_admission=False))
    spec['binding']=sha(json.dumps(spec,sort_keys=True,separators=(',',':'),allow_nan=False).encode());validate_spec(spec)
    sb=json.dumps(spec,separators=(',',':'),allow_nan=False).encode()
    code='''from pathlib import Path,PurePosixPath
import base64,hashlib,json,lzma,sys,zlib
assert Path.cwd().resolve()==Path('/kaggle/working'),'Cloud working directory required'
sys.dont_write_bytecode=True
body=zlib.decompress(base64.b64decode({spec!r}));assert hashlib.sha256(body).hexdigest()=={spec_sha!r}
spec=json.loads(body)
bundle=base64.b64decode({bundle!r});assert len(bundle)==spec['source_bundle']['bytes'] and hashlib.sha256(bundle).hexdigest()==spec['source_bundle']['sha256']
working=Path('/kaggle/working');(working/spec['source_bundle']['name']).write_bytes(bundle)
source=working/(spec['run_id']+'_source');source.mkdir(exist_ok=False)
encoded=json.loads(lzma.decompress(bundle));assert encoded.keys()==spec['modules'].keys()
for name,value in encoded.items():
    relative=PurePosixPath(name);assert not relative.is_absolute() and '..' not in relative.parts and '\\\\' not in name
    body=base64.b64decode(value);assert hashlib.sha256(body).hexdigest()==spec['modules'][name]
    path=source.joinpath(*relative.parts);path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(body)
sys.path.insert(0,str(source))
from native_qualification_cloud import cloud_job
result=cloud_job(spec,source)
print(json.dumps(dict(run_id=spec['run_id'],status=result['status'],active_seconds=result['active_seconds'],native_qualified=False)))
'''.format(spec=base64.b64encode(zlib.compress(sb,9)).decode(),spec_sha=sha(sb),bundle=base64.b64encode(bundle).decode())
    compile(code,'native_qualification_notebook','exec')
    notebook=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python')),
        cells=[dict(cell_type='code',source=code.splitlines(keepends=True),metadata={},execution_count=None,outputs=[])])
    nb=(json.dumps(notebook,separators=(',',':'))+'\n').encode()
    assert len(nb)<256*1024,f'Prepared source notebook exceeds lightweight code checkpoint bound: notebook={len(nb)},bundle={len(bundle)},spec={len(sb)}'
    prepared=dict(status='PREPARED_NOT_RESOURCE_BOUND_NOT_SUBMITTED',execution_enabled=False,run_id=RUN,
        ref='lotus30/doastra-ab-a-next-a2-native-20261113-002',binding=spec['binding'],
        supersedes='native_qualification_001 unsubmitted draft97c62e7a;current comparison also pins query nonce/input/feature and terminal policy/ambient RNG identities. No provider effect or native work replay.',
        notebook=dict(name='notebook.ipynb',bytes=len(nb),sha256=sha(nb)),spec=dict(name='SPEC.json',bytes=len(sb),sha256=sha(sb)),
        enable_gpu=True,enable_tpu=False,enable_internet=False,is_private=True,session_timeout_seconds=1560,
        dataset_sources=original['dataset_sources'],kernel_sources=original['kernel_sources']+[entry['compute']['ref']+'/1'],
        limits=LIMITS,active_seconds_cap=1500,finalization_seconds_cap=60,resource_bound=False,
        code_pins=[dict(path=(folder/'source'/n).relative_to(TASK).as_posix(),bytes=len(b),sha256=sha(b)) for n,b in added.items()],
        original_source_freeze=dict(sha256=ORIGINAL_FREEZE_SHA,binding=old['binding']),source_admission_sha256=sha(admission_path.read_bytes()),
        durable_destination=dict(provider='Google Drive',folder_id='1XWBGBjWPqo_SyZlBAwtydT64SkxUn4am',full_byte_readback_required=True),
        pending_before_launch=['Accept actual KaggleCPU OS-process rehearsal','Review exact combined source and complete native dispatch/archive validator',
            'Verify actual freeGPU quota and destination,then resource-bind this finite qualification'],
        qualification_only=True,native_qualified=False,new_method_claim=False,automatic_replay=False,
        authority='USER_A_LINE_AUTONOMOUS_CLOUD_AUTHORIZATION_20261112')
    folder.mkdir(parents=True);(folder/'source').mkdir()
    for n,b in added.items():(folder/'source'/n).write_bytes(b)
    for name,b in [('SPEC.json',sb),('notebook.ipynb',nb),('PREPARED.json',(json.dumps(prepared,indent=2)+'\n').encode())]:(folder/name).write_bytes(b)
    return dict(status=prepared['status'],run_id=RUN,binding=spec['binding'],notebook_bytes=len(nb),source_bundle_bytes=len(bundle),provider_effects=0)


if __name__=='__main__':print(json.dumps(prepare()))
