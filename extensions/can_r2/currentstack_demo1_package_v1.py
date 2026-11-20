"""Pure exact-allowlist package builder; never freezes resources or launches."""
from pathlib import Path
import hashlib,io,json,tarfile
ROOT=Path(__file__).resolve().parents[2]
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def build_archive(contract,raw,archive):
    if json.loads(raw)!=contract or contract['job']!='CAN_CURRENTSTACK_DEMO1_EPISODE_V1':raise ValueError('Exact candidate/contract required')
    if contract['call_caps']['state_get']!=2 or contract['call_caps']['model_state_get']!=2:raise ValueError('One canonical reset requires2/2 integration/model reads')
    if contract['controls']!=118 or contract['call_caps']['physics']!=2950 or contract['call_caps']['render']!=240:raise ValueError('Bounded C2 workload differs')
    members=[]
    for rel,h in contract['source_files'].items():
        path=(ROOT/rel).resolve();path.relative_to(ROOT)
        if path.suffix!='.py' or '.runtime' in path.parts or sha(path)!=h:raise ValueError('Public source drift')
        members.append((path,'source/'+rel))
    for rel,item in contract['reference_files'].items():
        path=(ROOT/rel).resolve();path.relative_to(ROOT)
        if path.name not in ('QUALIFIED_C2_BASELINE.json','QUALIFIED_C2_X_NEGATIVE.json','QUALIFIED_C2_MODEL_REFERENCE.json','QUALIFIED_C2_AUDIT.json','QUALIFIED_C2_RECOVERY.json','PARTIAL_VISUAL14_AUDIT.json','PARTIAL_VISUAL14_RELEASE.json','PARTIAL_VISUAL14_READBACK.json','INPUT_IDENTITY.json','QUALIFIED_GRIPPER_TAIL_AUDIT.json','QUALIFIED_GRIPPER_TAIL_ACCEPTANCE.json','QUALIFIED_GRIPPER_TAIL_RELEASE.json') or '.runtime' in path.parts or sha(path)!=item['sha256'] or path.stat().st_size!=item['bytes']:raise ValueError('Exact closed baseline reference required')
        members.append((path,'source/'+rel))
    for name,item in contract['auxiliary_files'].items():
        if name not in ('DRIVE_NAMESPACE_CAN.json','PUBLIC_T0_ADMISSION.json'):raise ValueError('Only original public auxiliary allowed')
        path=(ROOT/item['path']).resolve();path.relative_to(ROOT)
        if '.runtime' in path.parts or sha(path)!=item['sha256']:raise ValueError('Public auxiliary drift')
        members.append((path,name))
    if len({name for _,name in members})!=len(members):raise ValueError('Duplicate archive name')
    with tarfile.open(archive,'x:gz') as tf:
        for path,name in members:tf.add(path,arcname=name)
        info=tarfile.TarInfo('NATIVE_CONTRACT.json');info.size=len(raw);tf.addfile(info,io.BytesIO(raw))
    return dict(bytes=Path(archive).stat().st_size,sha256=sha(archive),members=len(members)+1)
