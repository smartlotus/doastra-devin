"""New native qualification identity;only head source staging changes from002."""
import base64
import copy
import hashlib
import json
import lzma
from pathlib import Path
import zlib

from build_native_input_staging import frozen_modules
from native_qualification_cloud import validate_spec

TASK=Path(__file__).resolve().parents[2]
RUN='ab_a_next_a2_native_20261114_003'


def sha(body):return hashlib.sha256(body).hexdigest()


def prepare():
    folder=TASK/'plans/20261112_ab_a_next/native_qualification_003'
    if folder.exists():raise FileExistsError('Reconcile existing native003package')
    prior=TASK/'plans/20261112_ab_a_next/native_qualification_002'
    old=json.loads((prior/'SPEC.json').read_bytes());prepared=json.loads((prior/'PREPARED.json').read_bytes())
    old_notebook=(prior/'notebook.ipynb').read_bytes();assert sha(old_notebook)==prepared['notebook']['sha256']
    failure=json.loads((TASK/'reports/ab_a_next/native_gpu_002/VERIFICATION.json').read_bytes())
    assert failure['native_qualified'] is False and failure['not_run_units']==24 and all(v==0 for v in failure['budget']['counts'].values())
    assert failure['durable_archive']['provider_readback']=='FULL_BYTE_SHA256_PASS'
    accepted=json.loads((TASK/'reports/ab_a_next/input_staging_cloud_001/VERIFICATION.json').read_bytes())
    assert accepted['status']=='CLOUD_REAL_SOURCE_BOUND_INPUT_STAGING_AND_DURABILITY_PASS' and accepted['staged_file_count']==14
    cpu=TASK/'plans/20261112_ab_a_next/input_staging_cpu_001/source'
    modules=frozen_modules(old_notebook,old)
    added={n:(cpu/n).read_bytes() for n in ('native_input_staging.py','native_manifest_resolver.py')}
    assert sha(added['native_input_staging.py'])==accepted['derivative_sha256']
    cloud=modules['native_qualification_cloud.py']
    original=b'from a02_interface_cloud import stage_inputs,verify_modules,archive_evidence,compact'
    replacement=b'from a02_interface_cloud import verify_modules,archive_evidence,compact\n    from native_input_staging import stage_inputs'
    assert cloud.count(original)==1
    modules['native_qualification_cloud.py']=cloud.replace(original,replacement)
    modules.update(added)
    encoded={n:base64.b64encode(b).decode() for n,b in sorted(modules.items())}
    bundle=lzma.compress(json.dumps(encoded,separators=(',',':')).encode(),preset=6)
    spec=copy.deepcopy(old);spec.pop('binding');spec['run_id']=RUN
    spec['input_source_contexts']=json.loads((cpu/'STAGING_SPEC.json').read_bytes())['input_source_contexts']
    spec['input_staging_qualification']=dict(run_id=accepted['run_id'],kernel_id=accepted['kernel_id'],version=1,
        derivative_sha256=accepted['derivative_sha256'],durable_archive=accepted['durable_archive'])
    spec['predecessor_failure']=dict(run_id=old['run_id'],binding=old['binding'],archive=failure['durable_archive'],
        active_seconds=failure['active_seconds'],completed_scientific_units=0,automatic_replay=False)
    spec['source_bundle']=dict(name=RUN+'_source.json.xz',bytes=len(bundle),sha256=sha(bundle))
    spec['modules']={n:sha(b) for n,b in modules.items()}
    spec['binding']=sha(json.dumps(spec,sort_keys=True,separators=(',',':'),allow_nan=False).encode());validate_spec(spec)
    unchanged=['runtime','input_archive','heads_manifest','processor_pins','head_pins','render_settings','device','render_vendor','source_hashes',
        'action_bounds_m','qualification','source_admission','source_archive_entry','active_seconds','min_free_bytes','evidence_cap_bytes','limits','constraints']
    assert all(spec[k]==old[k] for k in unchanged),'No scientific input,query order,cut,limit orclock change allowed'
    sb=json.dumps(spec,separators=(',',':'),allow_nan=False).encode()
    nb=json.loads(old_notebook)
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
    compile(code,'native003notebook','exec');nb['cells']=[dict(cell_type='code',source=code.splitlines(keepends=True),metadata={},execution_count=None,outputs=[])]
    notebook=(json.dumps(nb,separators=(',',':'))+'\n').encode();assert len(notebook)<256*1024
    proposal=copy.deepcopy(prepared);proposal.update(run_id=RUN,ref='lotus30/doastra-ab-a-next-a2-native-20261114-003',binding=spec['binding'],
        notebook=dict(name='notebook.ipynb',bytes=len(notebook),sha256=sha(notebook)),spec=dict(name='SPEC.json',bytes=len(sb),sha256=sha(sb)),
        supersedes='Terminal002inputfailure only;24NOT_RUN/0scientificbudget. No completed scientific work replayed. Originalcost retained.',
        input_staging_qualification=spec['input_staging_qualification'],pending_before_launch=['Verify new003operator identity andoriginalscience/budgetequivalence','ActualfreshGPUquota andexistingDrive destination admission'],
        code_pins=[dict(path=(folder/'source'/n).relative_to(TASK).as_posix(),bytes=len(b),sha256=sha(b)) for n,b in modules.items()])
    folder.mkdir(parents=True);(folder/'source').mkdir()
    for n,b in modules.items():
        path=folder/'source'/n;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b)
    for n,b in [('SPEC.json',sb),('notebook.ipynb',notebook),('PREPARED.json',(json.dumps(proposal,indent=2)+'\n').encode())]:(folder/n).write_bytes(b)
    return dict(status=proposal['status'],run_id=RUN,binding=spec['binding'],notebook_bytes=len(notebook),unchanged_scientific_fields=unchanged,provider_effects=0)


if __name__=='__main__':print(json.dumps(prepare()))
