"""Freeze a CPU analysis of all eight accepted original shard archives."""

import argparse
import base64
import json
import lzma
from xml.etree import ElementTree

import operate_cloud_audit as audit
from prepare_capture_projection_cpu import PLANS,pin,original_folder
from scoped_analysis_ci_transfer import RUN,REF,PROBE_RUN,PROBE_REF


FOLDER=PLANS/'scoped_analysis_cpu_001'
NAMES=('scoped_pilot_analysis.py','scoped_pilot_audit.py','full_prefix_analysis.py','prospective_strata.py')


def pose_geometry():
    runtime=audit.read(PLANS/'native_live_004/SPEC.json')['runtime']
    report=audit.TASK/'reports/ab_a_next/native_reset_cloud_002'
    evidence=report/'NATIVE_RESET_AUDIT.json'
    compiled=audit.read(evidence)
    accepted=audit.read(report/'VERIFICATION.json')
    if (accepted['status']!='CLOUD_REAL_NATIVE_RETAINED_HOME_GENERATOR_AND_DURABILITY_PASS'
            or compiled['library_sha256']!=runtime['mujoco_library_sha256']
            or compiled['block_qpos_address']!=6):
        raise ValueError('Original compiled native geometry receipt required')
    members={x['name']:x for x in compiled['input_verification']['packet_members']}
    # Read already retained source files only. Check each against its independently accepted packet member.
    scene=audit.PROJECT/('deliverables/paper-evidence-20261020/evidence/reports/act_time_20261021/'
        'local_formal_package003_relocated/qualification_source/fixture_package/scene/human_env.xml')
    env=audit.PROJECT/('reports/three_lines_completion_20261031/smolvla/recovery029/verification029c/'
        'candidate/inputs/source/work/pushT-so100/src/env_gym_ee.py')
    helper=env.with_name('helper.py')
    source_proofs=[]
    for path,member in ((scene,'environment/model/human_env.xml'),(env,'environment/src/env_gym_ee.py'),
                        (helper,'environment/src/helper.py')):
        raw=path.read_bytes();expected=members[member]
        if len(raw)!=expected['bytes'] or audit.sha(raw)!=expected['sha256']:
            raise ValueError('Geometry source differs from accepted native packet')
        source_proofs.append(dict(path=path.relative_to(audit.PROJECT).as_posix(),
                                  member=member,bytes=len(raw),sha256=audit.sha(raw)))
    root=ElementTree.fromstring(scene.read_bytes())
    block=root.find("worldbody/body[@name='T_block']")
    goal=root.find("worldbody/body[@name='T_sign']")
    if (block is None or goal is None or block.find("freejoint[@name='object_joint']") is None
        or block.find("site[@name='T_block_anchor']").get('pos')!='0 0 0'
        or goal.find("site[@name='T_sign_anchor']").get('pos')!='0 0 0'
        or set(goal.attrib)!={'name','pos'} or goal.find('joint') is not None
        or goal.find('freejoint') is not None or goal.get('pos')!='0.25 0 0.001'):
        raise ValueError('Home anchors must be body origins and the goal unrotated and fixed')
    width=len(root.find('keyframe/key').get('qpos').split())
    if width!=13 or len(helper.read_bytes())!=7589:
        raise ValueError('Original free-joint and native predicate scope required')
    return dict(native_paths=runtime['native_paths'],block_qpos_address=compiled['block_qpos_address'],
        qpos_width=width,target_home_xy_m=[.25,0.],geometry_sources=source_proofs,
        compiled_receipt=pin(evidence),durable_compiled_verification=pin(report/'VERIFICATION.json'),
        sample_clock='Post-step qpos at the recorded native control boundary',
        limitation='Native step reads cached site/body transforms. Projection does not relabel native success.')


CODE='''from pathlib import Path
import base64,hashlib,json,lzma,platform,signal,sys,tarfile,time
root=Path('/kaggle/working')
assert Path.cwd().resolve()==root
sys.dont_write_bytecode=True
raw=base64.b64decode({raw!r},validate=True)
assert hashlib.sha256(raw).hexdigest()=={raw_sha!r}
pins=json.loads(raw);run_id=pins['run_id'];work=root/run_id
work.mkdir(exist_ok=False);source=work/'source';source.mkdir()
(work/'INPUTS.json').write_bytes(raw)
bundle=base64.b64decode({bundle!r},validate=True)
assert len(bundle)==pins['source_bundle']['bytes'] and hashlib.sha256(bundle).hexdigest()==pins['source_bundle']['sha256']
(work/'SOURCES.xz').write_bytes(bundle)
modules=json.loads(lzma.decompress(bundle));assert modules.keys()==pins['modules'].keys()
for name,encoded in modules.items():
    assert '/' not in name and name.endswith('.py')
    body=base64.b64decode(encoded,validate=True)
    assert hashlib.sha256(body).hexdigest()==pins['modules'][name]
    (source/name).write_bytes(body)
(work/'scoped_pilot_analysis.py').write_bytes((source/'scoped_pilot_analysis.py').read_bytes())
sys.path.insert(0,str(source))
def write(path,value):
    with path.open('x',encoding='utf-8') as stream:stream.write(json.dumps(value,separators=(',',':'),allow_nan=False)+'\\n')
def pin(path):
    return dict(name=path.name,bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
def expired(*unused):raise TimeoutError('Frozen CPU analysis deadline reached')
started=time.monotonic();error=None;result=None
signal.signal(signal.SIGALRM,expired);signal.alarm(pins['active_seconds_cap'])
try:
    from scoped_pilot_analysis import run
    result=run(work,pins,started+pins['active_seconds_cap'])
except Exception as failure:error=dict(type=type(failure).__name__,message=str(failure)[:280])
finally:signal.alarm(0)
active=time.monotonic()-started;signal.alarm(pins['finalization_seconds_cap'])
outputs=['PROBE_RESULT.json','FINAL_ANALYSIS.json','COST_REPORT.json','ROOT_LEDGER.json','SECONDARY_ENDPOINTS.json','FEATURE_LABELS.xz']
for name in ('PROBE_RESULT.json','FINAL_ANALYSIS.json','COST_REPORT.json'):
    if (work/name).exists():(root/name).write_bytes((work/name).read_bytes())
compute=dict(run_id=run_id,source_sha256=pins['modules']['scoped_pilot_analysis.py'],pins_sha256={raw_sha!r},
    python=platform.python_version(),active_seconds=active,native_calls=0,model_loads=0,policy_queries=0,
    optimizer_updates=0,new_Y_labels=0,automatic_replay=False,error=error,
    completed_sources=[p['run_id'] for p in pins['parents']] if error is None else [],
    status='CPU_COMPUTED_DURABLE_UPLOAD_PENDING' if error is None else 'PARTIAL_OR_FAILED_DURABLE_UPLOAD_PENDING')
write(work/'COMPUTE.json',compute)
names=['INPUTS.json','SOURCES.xz','scoped_pilot_analysis.py','COMPUTE.json']+[n for n in outputs if (work/n).is_file()]
members=[pin(work/n) for n in names]
assert all(0<r['bytes']<=512*1024 for r in members)
write(work/'MANIFEST.json',dict(files=members))
pending=root/(run_id+'.tar.gz')
with tarfile.open(pending,'x:gz') as archive:
    for name in [*names,'MANIFEST.json']:archive.add(work/name,arcname=name,recursive=False)
digest=hashlib.sha256(pending.read_bytes()).hexdigest();final=root/('doastra_'+run_id+'_'+digest[:16]+'.tar.gz')
pending.rename(final)
write(root/'AUDIT_COMPUTE_RECEIPT.json',dict(compute,archive=pin(final),durable_accepted=False))
signal.alarm(0)
print(json.dumps(dict(status=compute['status'],error=error)))
'''


def prepare(*,qualification=False):
    audit.guard()
    folder=PLANS/'scoped_analysis_probe_cpu_001' if qualification else FOLDER
    run_id,ref=(PROBE_RUN,PROBE_REF) if qualification else (RUN,REF)
    if folder.exists():raise FileExistsError('Reconcile the same prepared analysis')
    plan=audit.read(PLANS/'A2_SCOPED_PILOT_PROTOCOL_001.json');parents=[]
    for number in range(1,2 if qualification else 9):
        p=audit.TASK/f'reports/ab_a_next/scoped_pilot_s{number:02d}/VERIFICATION.json'
        v=audit.read(p);proposal=PLANS/f'scoped_pilot_s{number:02d}_dispatch002'
        source=audit.read(proposal/'INPUTS.json')
        if (v['status'] not in ('SCOPED_SCIENTIFIC_SHARD_AND_DURABILITY_PASS','SCOPED_SCIENTIFIC_SHARD_PARTIAL_DURABLY_RETAINED')
            or v['durable']['provider_readback']!='FULL_BYTE_SHA256_PASS'
            or source['scientific_plan']!=plan or v['run_id']!=source['run_id']):
            raise ValueError('Every original shard must first be durably reconciled')
        parents.append(dict(shard=number,run_id=v['run_id'],archive=v['durable'],binding=source['binding'],
                            compute=v['compute'],verification=pin(p)))
    modules=audit.TASK/'research/ab_a_next';sources=[pin(modules/name) for name in NAMES]
    bundle=lzma.compress(json.dumps({n:base64.b64encode((modules/n).read_bytes()).decode() for n in NAMES},separators=(',',':')).encode())
    geometry=pose_geometry()
    inputs=dict(run_id=run_id,scope_id=plan['scope_id'],scientific_plan=plan,parents=parents,pose_geometry=geometry,
        mode='CPU_ANALYSIS_TRANSPORT_QUALIFICATION' if qualification else 'CPU_SCOPED_ROOT_ANALYSIS',
        source_bundle=dict(name='SOURCES.xz',bytes=len(bundle),sha256=audit.sha(bundle)),
        modules={n:audit.sha((modules/n).read_bytes()) for n in NAMES},active_seconds_cap=180 if qualification else 900,
        finalization_seconds_cap=120,automatic_replay=False,authority=plan['authority'])
    raw=json.dumps(inputs,separators=(',',':')).encode()
    code=CODE.format(raw=base64.b64encode(raw).decode(),raw_sha=audit.sha(raw),bundle=base64.b64encode(bundle).decode())
    compile(code,'scoped_analysis_notebook','exec')
    nb=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python')),
        cells=[dict(cell_type='code',id='scoped-root-analysis',metadata={},execution_count=None,outputs=[],source=code.splitlines(keepends=True))])
    body=(json.dumps(nb,separators=(',',':'))+'\n').encode();worker=pin(modules/'scoped_analysis_ci_transfer.py')
    proposal=dict(schema='ab-a-next-scoped-analysis-cpu-proposal-v1',run_id=run_id,ref=ref,status='PREPARED_NOT_SUBMITTED',
        execution_enabled=False,is_private=True,enable_gpu=False,enable_tpu=False,enable_internet=False,
        session_timeout_seconds=360 if qualification else 1200,dataset_sources=[],kernel_sources=[f"{p['compute']['ref']}/1" for p in parents],
        parser=sources[0],code_pins=[*sources,worker,pin(PLANS/'A2_SCOPED_PILOT_PROTOCOL_001.json'),
            pin(modules/'prepare_scoped_analysis.py'),geometry['compiled_receipt'],geometry['durable_compiled_verification']],
        inputs=dict(pins_sha256=audit.sha(raw)),notebook=dict(bytes=len(body),sha256=audit.sha(body)),
        compact_result_names=['PROBE_RESULT.json'] if qualification else ['FINAL_ANALYSIS.json','COST_REPORT.json'],
        host_download_bytes_cap=128*1024,
        transfer_worker=worker['path'],transfer_support_files=[dict(pin(modules/'a1_ci_transfer.py'),cloud_name='ab_a_profile_base.py'),
            *[dict(p,cloud_name=(audit.TASK/p['path']).name) for p in sources]],
        durable_destination=dict(provider='Google Drive',folder_id=original_folder(),full_byte_readback_required=True),
        native_calls_cap=0,new_Y_labels=0,authority=plan['authority'],automatic_replay=False)
    folder.mkdir();(folder/'INPUTS.json').write_bytes(raw);(folder/'notebook.ipynb').write_bytes(body)
    audit.write(folder/'PROPOSAL.json',proposal)
    return dict(status=proposal['status'],run_id=run_id,notebook_bytes=len(body),source_archives=len(parents))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--qualify',action='store_true')
    print(json.dumps(prepare(qualification=parser.parse_args().qualify)))
