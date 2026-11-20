"""Prepare a reviewable scientific package; no runtime allocation or native calls."""
from pathlib import Path
from hashlib import sha256
import json
import os
import shutil
import subprocess
import sys
import tarfile

ROOT=Path(__file__).resolve().parents[2]
PLAN=ROOT/'plans/pusht_data_extension_20261022'
REPORT=ROOT/'reports/pusht_data_extension_20261022'


def read(path):return json.loads(path.read_text(encoding='utf8'))
def digest(path):return sha256(path.read_bytes()).hexdigest()


def run(revision=1):
    registry=read(PLAN/'REGISTRY_PROPOSAL.json');scan=read(REPORT/'ROOT_DEDUP_SCAN.json')
    if (scan['status']!='NO_COLLISION_IN_KNOWN_INDEXED_HISTORY' or scan['candidate_metadata_hits']
            or scan['candidate_path_hits'] or scan['maximum_indexed_file_bytes'] is not None):
        raise ValueError('Complete recorded known-history deconfliction required')
    old=read(ROOT/'plans/pusht_m2_collect_v3_20261021/EXECUTION_CONTRACT.json')
    observation=old['observation_contract']
    archive=ROOT/'.runtime/pusht_pool_a160_20261021_v1/saved_timing_revision003.tar'
    if digest(archive)!=old['science_ref']['sha256']:raise ValueError('Original science archive differs')
    if type(revision) is not int or revision<1:raise ValueError('Positive preparation revision required')
    destination=ROOT/'.runtime/pusht_data_extension_20261022'/f'prepared{revision:03d}'
    if destination.exists():raise FileExistsError('Keep the prepared package immutable')
    if shutil.disk_usage(ROOT).free<8*1024**3+archive.stat().st_size*2:raise RuntimeError('Insufficient preparation space')
    destination.mkdir(parents=True)
    with tarfile.open(archive) as tf:
        for member in tf:
            name=Path(member.name)
            if name.is_absolute() or '..' in name.parts or not member.isfile():raise ValueError('Unsafe science member')
            target=destination/name;target.parent.mkdir(parents=True,exist_ok=True)
            with tf.extractfile(member) as source,target.open('xb') as out:shutil.copyfileobj(source,out)
    for relative,expected in observation['production_assets'].items():
        if digest(destination/'fixture_package'/relative)!=expected:raise ValueError('Production asset differs: '+relative)
    sources={
        'extension_gate.py':'research/pusht_observation_m2_20261021/gate.py',
        'extension_raw_audit.py':'research/pusht_round2_20261020_v1/admission_audit.py'}
    expected={'extension_gate.py':observation['gate_sha256'],'extension_raw_audit.py':old['auditor_sha256']}
    for name,path in sources.items():
        if digest(ROOT/path)!=expected[name]:raise ValueError('Original scientific helper changed: '+path)
        shutil.copyfile(ROOT/path,destination/name)
    helper=destination/'scripts/colab_cli_20261020/saved_timing_native.py'
    if digest(helper)!=observation['M1_worker_sha256']:raise ValueError('Original fixture loader differs')
    # A new child process resolves every project module from the clean package.
    # It actually decodes the frozen arrays, without importing MuJoCo or World.
    code="""import json,sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'fixture_package'))
import extension_gate,extension_raw_audit
from scripts.colab_cli_20261020 import saved_timing_native as loader
root=Path.cwd().resolve()
initial,trace,frames=loader.load_fixture(root/'fixture_package/qualification_fixture.tar',sys.argv[1])
loaded={name:str(Path(module.__file__).resolve()) for name,module in sys.modules.items() if getattr(module,'__file__',None) and (name.startswith('research.') or name.startswith('scripts.'))}
for path in loaded.values():Path(path).relative_to(root)
if 'mujoco' in sys.modules:raise RuntimeError('Preparation unexpectedly imported native backend')
print(json.dumps(dict(status='CLEAN_PACKAGE_REAL_FIXTURE_DECODE_PASS',actions=len(trace['actions']),states=len(trace['states']),frames=sorted(frames),project_modules=loaded,native_calls=0,VM_requests=0)))
"""
    env=dict(os.environ);env.pop('PYTHONPATH',None)
    child=subprocess.run([sys.executable,'-E','-B','-c',code,observation['fixture_sha256']],cwd=destination,
                         env=env,capture_output=True,text=True,encoding='utf8',timeout=60)
    if child.returncode:
        (REPORT/'CLEAN_PACKAGE_ERROR.txt').write_text(child.stderr,encoding='utf8')
        raise RuntimeError('Clean package fixture decoding failed; no native execution')
    proof=json.loads(child.stdout)
    (REPORT/'CLEAN_PACKAGE_PREFLIGHT.json').write_text(json.dumps(proof,indent=2)+'\n',encoding='utf8')
    native=dict(old['native_config'])
    legacy_resource_fields={key:native.pop(key) for key in ('collection_active_wall_s','session_wall_s')}
    native['qualification_wall_s']=observation['native_wall_seconds_max']
    proposal=dict(schema='pusht-new-fixed32-science-proposal.v1',status='PREPARED_FOR_R0_SCIENTIFIC_REVIEW',
        execution_authorized=False,cloud_collection_authorized=False,owner_thread=registry['owner_thread'],
        registry=registry,root_scan=dict(path='reports/pusht_data_extension_20261022/ROOT_DEDUP_SCAN.json',sha256=digest(REPORT/'ROOT_DEDUP_SCAN.json')),
        native_config=native,old_inactive_resource_fields=legacy_resource_fields,
        root_limits=old['root_limits'],observation_contract=observation,
        science_ref=old['science_ref'],environment_ref=old['environment_ref'],
        previous_M1='reports/pusht_pool_a160_20261021_v1/attempt002/m1_transport_v2/FINAL_ACCEPTANCE.json',
        T1=old['T1'],T1_status='REQUIRED_ON_NEW_VM_NOT_YET_RUN',
        credential_writer='Existing designated S service; access-only on VM; no login or master copied to VM',
        provider_order=old['provider_order'],capacity=old['capacity'],
        user_time_cap='NO_USER_CAP',user_CU_cap='NO_USER_CAP',purchase=False,
        runtime_binding_status='NEW_CPU_CONTROLLER_AND_S_REFRESH_INTERFACE_TO_BE_FROZEN_AFTER_SCOPE_REVIEW',
        native_qualification_status='NOT_RUN',new_native_calls=0,new_VM_requests=0,
        label_definition=old['native_config']['label'],selection=registry['selection'],early_stop_after_48=False,
        full_denominator_if_approved=192,scientific_scope=old['native_config']['statistical_scope'],
        clean_package_proof_sha256=digest(REPORT/'CLEAN_PACKAGE_PREFLIGHT.json'),
        source_sha256={path:digest(ROOT/path) for path in sources.values()},
        old_resource_contracts='Retained as history; not reused for new admission',
        no_claims=['M1 is not collection admission','Engineering ACT recovery is not data admission or student learning'])
    proposal['proposal_id']=sha256(json.dumps(proposal,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    (PLAN/'SCIENCE_PROPOSAL.json').write_text(json.dumps(proposal,indent=2)+'\n',encoding='utf8')
    (destination/'REGISTRY_PROPOSAL.json').write_bytes((PLAN/'REGISTRY_PROPOSAL.json').read_bytes())
    (destination/'SCIENCE_PROPOSAL.json').write_bytes((PLAN/'SCIENCE_PROPOSAL.json').read_bytes())
    files={p.relative_to(destination).as_posix():dict(bytes=p.stat().st_size,sha256=digest(p)) for p in destination.rglob('*') if p.is_file()}
    (REPORT/'PACKAGE_MANIFEST.json').write_text(json.dumps(dict(root=str(destination),members=files,
        native_calls=0,VM_requests=0,cloud_collection_authorized=False),indent=2)+'\n',encoding='utf8')
    print(json.dumps(dict(status=proposal['status'],proposal_id=proposal['proposal_id'],members=len(files),
                         fixture_actions=proof['actions'],fixture_states=proof['states'],native_calls=0,VM_requests=0)))


if __name__=='__main__':run(int(sys.argv[1]) if len(sys.argv)>1 else 1)
