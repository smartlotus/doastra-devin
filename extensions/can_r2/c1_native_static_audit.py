"""Read-only XML/assets and call-budget feasibility; never imports MuJoCo."""
from pathlib import Path
import hashlib
import json
import posixpath
import sys
import xml.etree.ElementTree as ET
import zipfile

ROOT=Path(__file__).resolve().parents[2]
REPORT=ROOT/'reports/branch3_can_r2_20261020/c1_native_prepare_v1'


def main():
    assert 'mujoco' not in sys.modules
    source=ROOT/'.runtime/can_r2_c1_raw_inputs'
    raw=(source/'demo_1/MODEL_ORIGINAL.xml').read_bytes()
    assert raw==(source/'demo_2/MODEL_ORIGINAL.xml').read_bytes()
    xml_sha=hashlib.sha256(raw).hexdigest()
    assert xml_sha=='38ab4b1c15e8d4c69f1bbe17382a1023eb77bebe0f415b1e9a949f45594055cf'
    tree=ET.fromstring(raw);world=tree.find('worldbody')
    joints=[];nq=nv=0
    for joint in world.iter():
        if joint.tag not in ('joint','freejoint'):continue
        kind=joint.get('type','free' if joint.tag=='freejoint' else 'hinge')
        dq,dv={'hinge':(1,1),'slide':(1,1),'ball':(4,3),'free':(7,6)}[kind]
        joints.append(dict(name=joint.get('name'),type=kind,qpos_start=nq,qpos_dim=dq,qvel_start=nv,qvel_dim=dv))
        nq+=dq;nv+=dv
    assert (nq,nv)==(37,33) and 1+nq+nv==71
    wheel=ROOT/'.runtime/branch3_can_envprep_transfer_20261020_v2/wheelhouse/robosuite-1.5.0-py3-none-any.whl'
    assert hashlib.sha256(wheel.read_bytes()).hexdigest()=='8386e09e84146ec0f17276a12ea54548193e45759af03d356db19036d77ebba2'
    assets=[]
    with zipfile.ZipFile(wheel) as z:
        for asset in tree.find('asset'):
            path=asset.get('file')
            if path is None:continue
            assert '/robosuite/models/assets/' in path
            relative=posixpath.normpath('robosuite/'+path.rsplit('/robosuite/',1)[1])
            assert relative.startswith('robosuite/models/assets/') and '..' not in relative.split('/')
            data=z.read(relative)
            assets.append(dict(name=asset.get('name'),type=asset.tag,wheel_path=relative,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
            asset.set('file','wheel://'+relative)
    def canonical(node):
        return [node.tag,sorted(node.attrib.items()),(node.text or '').strip(),[canonical(x) for x in node]]
    normalized=json.dumps(canonical(tree),separators=(',',':'),ensure_ascii=True).encode()
    rows=[]
    for episode,n in (('demo_1',118),('demo_2',113)):
        indices=[i*(n-2)//5 for i in range(6)]
        rows.append(dict(episode=episode,raw_actions=n,teacher_indices=indices,prefix_controls_if_replayed_separately=sum(indices)))
    prefix=sum(row['prefix_controls_if_replayed_separately'] for row in rows)
    assert prefix==677
    result=dict(status='STATIC_XML_ASSET_AND_BUDGET_FACTS_NOT_NATIVE_QUALIFICATION',raw_xml_sha256=xml_sha,
                normalized_xml_identity_sha256=hashlib.sha256(normalized).hexdigest(),normalization='Only file paths replaced by canonical wheel identity; no geometry/physics/camera/controller values changed',
                declared_joints=joints,inferred_nq=nq,inferred_nv=nv,native_model_dimensions_verified=False,
                declared_camera_names=[x.get('name') for x in world.iter('camera')],camera_runtime_verified=False,
                assets=assets,all_referenced_asset_bytes_available_in_exact_wheel=True,
                direct_copy_policy_input_whitelist=[x['name'] for x in joints if x['name'].startswith(('robot0_joint','gripper0_right_finger_joint'))],
                audit_only_remaining_state=True,teacher_schedule=rows,
                naive_history_prefix_replay_extra_controls=prefix,
                naive_total_controls=231+24+14+prefix,naive_nominal_physics=(231+24+14+prefix)*25,
                proposed_interleaved_snapshot_controls=269,proposed_interleaved_snapshot_physics=6725,
                proposed_schedule_not_yet_approved=True,
                native_calls=0,physics=0,renders=0)
    (REPORT/'XML_ASSET_AND_PREFIX_AUDIT.json').open('x',encoding='utf8').write(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('assets','declared_joints')},indent=2))


if __name__=='__main__':main()
