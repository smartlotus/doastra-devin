"""Exact-source CPU demonstration of gripper history omitted by the 71D state."""
from pathlib import Path
import ast
import copy
import hashlib
import json
import sys
import time
from types import SimpleNamespace

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
REPORT=ROOT/'reports/branch3_can_r2_20261020/c1_native_prepare_v1'
SOURCE=REPORT/'source_snapshot/robosuite'


def main():
    start=time.monotonic()
    assert 'mujoco' not in sys.modules
    manifest=json.loads((REPORT/'SOURCE_MANIFEST.json').read_text())
    for rel,row in manifest['files'].items():
        assert hashlib.sha256((REPORT/'source_snapshot'/rel).read_bytes()).hexdigest()==row['sha256']
    panda_tree=ast.parse((SOURCE/'models/grippers/panda_gripper.py').read_text())
    panda=next(n for n in panda_tree.body if isinstance(n,ast.ClassDef) and n.name=='PandaGripper')
    panda=copy.deepcopy(panda);panda.bases=[];panda.decorator_list=[]
    panda.body=[n for n in panda.body if isinstance(n,ast.FunctionDef) and n.name in ('format_action','speed','dof')]
    assert len(panda.body)==3
    binding=ast.parse((SOURCE/'utils/binding_utils.py').read_text())
    state=next(n for n in binding.body if isinstance(n,ast.ClassDef) and n.name=='MjSimState')
    sim=next(n for n in binding.body if isinstance(n,ast.ClassDef) and n.name=='MjSim')
    setter=copy.deepcopy(next(n for n in sim.body if isinstance(n,ast.FunctionDef) and n.name=='set_state_from_flattened'))
    namespace={'np':np}
    module=ast.fix_missing_locations(ast.Module(body=[panda,state,setter],type_ignores=[]))
    exec(compile(module,'accepted_robosuite_wheel_selected_pure_methods','exec'),namespace)
    Gripper=namespace['PandaGripper'];set_state=namespace['set_state_from_flattened']
    input_manifest=json.loads((ROOT/'reports/branch3_can_r2_20261020/c1_prepare_v1/INPUT_MANIFEST.json').read_text())
    inp=ROOT/'.runtime/can_r2_c1_raw_inputs'
    for rel,row in input_manifest['files'].items():assert hashlib.sha256((inp/rel).read_bytes()).hexdigest()==row['sha256']
    raw=np.load(inp/'demo_1/raw_state_audit_only.npy',allow_pickle=False)[0]
    assert raw.shape==(71,) and raw.dtype==np.float64
    # nq/nv are an explicit fixture here, not a native-model dimension claim.
    a=SimpleNamespace(model=SimpleNamespace(nq=37,nv=33,na=0),data=SimpleNamespace(time=0.,qpos=np.zeros(37),qvel=np.zeros(33)))
    b=SimpleNamespace(model=a.model,data=SimpleNamespace(time=0.,qpos=np.zeros(37),qvel=np.zeros(33)))
    ga=Gripper();ga.current_action=np.zeros(ga.dof)
    gb=Gripper();gb.current_action=np.zeros(gb.dof)
    for _ in range(4):gb.format_action(np.array([1.]))
    before_a=ga.current_action.copy();before_b=gb.current_action.copy()
    set_state(a,raw);set_state(b,raw)
    flat_a=np.concatenate([[a.data.time],a.data.qpos,a.data.qvel])
    flat_b=np.concatenate([[b.data.time],b.data.qpos,b.data.qvel])
    assert flat_a.tobytes()==flat_b.tobytes()==raw.tobytes()
    out_a=ga.format_action(np.array([1.]));out_b=gb.format_action(np.array([1.]))
    assert not np.array_equal(out_a,out_b)
    assert np.allclose(out_a,[-.2,.2],atol=0,rtol=0) and np.array_equal(out_b,[-1.,1.])
    conditional=[]
    for episode in ('demo_1','demo_2'):
        actions=np.load(inp/episode/'raw_action.npy',allow_pickle=False)
        g=Gripper();g.current_action=np.zeros(g.dof)
        indices=sorted({(i*(len(actions)-2))//5 for i in range(6)})
        rows=[]
        for i,action in enumerate(actions):
            if i in indices:rows.append(dict(index=i,before_action=g.current_action.tolist()))
            g.format_action(action[-1:])
        conditional.append(dict(episode=episode,raw_actions=len(actions),fixed_teacher_indices=indices,
                                gripper_prefix_memory=rows,initial_zero_is_assumption_not_original_collector_proof=True))
    assert 'mujoco' not in sys.modules and time.monotonic()-start<30
    result=dict(status='EXACT_SOURCE_CPU_HIDDEN_GRIPPER_MEMORY_DEMONSTRATED',elapsed_seconds=time.monotonic()-start,
                same_raw_state_bytes=True,fixture_nq=37,fixture_nv=33,native_dimensions_verified=False,
                gripper_before_a=before_a.tolist(),gripper_before_b=before_b.tolist(),same_next_action=[1.],
                gripper_formatted_output_a=out_a.tolist(),gripper_formatted_output_b=out_b.tolist(),
                conditional_prefix_reconstruction=conditional,native_calls=0,physics=0,renders=0,
                scientific_scope='Software counterexample only: original71D state does not encode Panda gripper.current_action. No measured physical replay error or historical initial-memory identity.')
    (REPORT/'GRIPPER_MEMORY_PROOF.json').open('x',encoding='utf8').write(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
