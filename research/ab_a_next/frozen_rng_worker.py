"""Fresh isolated process using the byte-pinned NumPy wheel and exact AST methods."""
import ast
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import xml.etree.ElementTree as ET


def compiled(nodes,scope):
    future=ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0)
    tree=ast.fix_missing_locations(ast.Module(body=[future,*nodes],type_ignores=[]))
    exec(compile(tree,'exact_frozen_source_methods','exec'),scope)


def original_classes(witness,np):
    seeding=ast.parse(witness['gymnasium_sources']['gymnasium/utils/seeding.py'])
    functions=[n for n in seeding.body if isinstance(n,ast.FunctionDef) and n.name=='np_random']
    if len(functions)!=1:raise ValueError('One original Gym seeding function required')
    aliases=[]
    for node in seeding.body:
        targets=node.targets if isinstance(node,ast.Assign) else [node.target] if isinstance(node,ast.AnnAssign) else []
        if any(isinstance(n,ast.Name) and n.id in ('RNG','RandomNumberGenerator') for n in targets):
            if ast.unparse(node.value) not in ('np.random.Generator','RNG'):raise ValueError('Frozen Gym RNG alias differs')
            aliases.append(node)
    scope=dict(np=np,error=NS(Error=ValueError))
    compiled([*aliases,*functions],scope);seed_fn=scope['np_random']
    core=ast.parse(witness['gymnasium_sources']['gymnasium/core.py'])
    env,=[n for n in core.body if isinstance(n,ast.ClassDef) and n.name=='Env']
    methods=[n for n in env.body if isinstance(n,ast.FunctionDef) and n.name in ('reset','np_random')]
    if not any(n.name=='reset' for n in methods) or not any(n.name=='np_random' for n in methods):raise ValueError('Original Gym Env reset/property required')
    scope.update(seeding=NS(np_random=seed_fn))
    compiled([ast.ClassDef(name='FrozenEnv',bases=[],keywords=[],body=methods,decorator_list=[])],scope)
    source=ast.parse(witness['PushT_source']);pusht,=[n for n in source.body if isinstance(n,ast.ClassDef) and n.name=='PushT']
    if len(pusht.bases)!=1 or ast.unparse(pusht.bases[0])!='gym.Env':raise ValueError('Frozen PushT inheritance differs')
    reset,=[n for n in pusht.body if isinstance(n,ast.FunctionDef) and n.name=='reset']
    xml=ET.fromstring(witness['scene_xml']);key=xml.find('keyframe/key');sign=xml.find("worldbody/body[@name='T_sign']")
    qpos=np.asarray([float(x) for x in key.attrib['qpos'].split()],dtype=np.float64)
    target=np.asarray([float(x) for x in sign.attrib['pos'].split()],dtype=np.float64);calls=[]
    def reset_key(model,data,key_id):
        if key_id!=0:raise ValueError('Original keyframe identity differs')
        data.qpos[:]=qpos;data.time=float(key.attrib['time']);calls.append('reset_keyframe_stub')
    def forward(model,data):calls.append('forward_stub')
    scope['mujoco']=NS(mj_resetDataKeyframe=reset_key,mj_forward=forward)
    compiled([ast.ClassDef(name='FrozenPushT',bases=[ast.Name(id='FrozenEnv',ctx=ast.Load())],keywords=[],body=[reset],decorator_list=[])],scope)
    def instance():
        obj=scope['FrozenPushT']();obj._np_random=None;obj._np_random_seed=None
        obj.model=NS(body_pos=target[None,:].copy());obj.data=NS(qpos=qpos.copy(),time=0.)
        obj.key_id=0;obj.t_qpos_adr=6;obj.pos_random_range=.05;obj.sign_body=0;obj.sign_home_xy=target[:2].copy();obj.target_xy=None
        obj.get_observation=lambda:dict(qpos=obj.data.qpos.copy(),target_body_position=obj.model.body_pos[0].copy())
        return obj
    return instance,seed_fn,calls


def run(numpy_path,witness,table):
    sys.path.insert(0,str(numpy_path));import numpy as np
    if not Path(np.__file__).resolve().is_relative_to(numpy_path.resolve()):raise ValueError('Pinned isolated NumPy import required')
    instance,seed_fn,calls=original_classes(witness,np);env=instance();records=[];maximum=0.
    if len(table['rows'])!=104 or len({r['reset_seed'] for r in table['rows']})!=104:raise ValueError('Exact104 retained records required')
    for row in table['rows']:
        obs,info=env.reset(seed=row['reset_seed']);error=max(float(np.max(np.abs(obs[k]-np.asarray(row['configuration'][k])))) for k in ('qpos','target_body_position'))
        maximum=max(maximum,error)
        if info!={} or env.current_step!=0 or env.data.time!=76.026:raise ValueError('Original reset boundary changed')
        records.append(dict(reset_seed=row['reset_seed'],max_abs_error=error,original_vector_sha256=row['original_vector_sha256']))
    repeat=True
    for row in (table['rows'][0],table['rows'][-1]):
        env.model.body_pos[0,:2]=[.3,.03];obs,_=env.reset(seed=row['reset_seed']);fresh,_=instance().reset(seed=row['reset_seed'])
        repeat=repeat and all(np.array_equal(obs[k],fresh[k]) for k in obs)
        repeat=repeat and all(np.max(np.abs(obs[k]-np.asarray(row['configuration'][k])))<=1e-12 for k in obs)
    generator=env.np_random;state=json.loads(json.dumps(generator.bit_generator.state));env.reset(seed=None)
    expected=np.random.Generator(np.random.PCG64());expected.bit_generator.state=state
    expected.uniform(.2,.3);expected.uniform(-.05,.05);expected.uniform(-.5,.5)
    seed_none=env.np_random is generator and env.np_random.bit_generator.state==expected.bit_generator.state
    rejected=[]
    for invalid in (-1,1.5,'1'):
        try:seed_fn(invalid)
        except ValueError:rejected.append(type(invalid).__name__)
    if not repeat or not seed_none or len(rejected)!=3:raise ValueError('Original RNG reset lifecycle check failed')
    return dict(count=104,numpy_version=np.__version__,numpy_import_from_pinned_wheel=True,max_abs_error=maximum,
        tolerance=1e-12,all_original_configurations_match=maximum<=1e-12,reused_and_fresh_instances_match=repeat,
        home_target_restored_after_probe=repeat,seed_none_continues_same_generator=seed_none,invalid_seed_types_rejected=rejected,
        original_reset_source_invocations=len(calls)//2,stub_calls=len(calls),records=records)


if __name__=='__main__':
    numpy_path,witness,table,result=map(Path,sys.argv[1:])
    value=run(numpy_path,json.loads(witness.read_bytes()),json.loads(table.read_bytes()))
    result.write_text(json.dumps(value,separators=(',',':'))+'\n')
