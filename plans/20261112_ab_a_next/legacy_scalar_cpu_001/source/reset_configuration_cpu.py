"""Derived retained-reset configuration bridge;no model,renderer orsimulator."""
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as NS
import time
import xml.etree.ElementTree as ET

import numpy as np

SHAPES=dict(act=(0,),ctrl=(6,),mocap_pos=(1,3),mocap_quat=(1,4),qacc_warmstart=(12,),qpos=(13,),qvel=(12,),target_body_position=(3,),time=(),wrapper_step=())
FIELDS=tuple(sorted(SHAPES))
NO_CLOCK=tuple(k for k in FIELDS if k not in ('time','wrapper_step'))
CONFIG=('qpos','target_body_position')
TOLERANCES=dict(robot_joint_native_units=1e-9,block_position_m=1e-6,target_position_m=1e-6,block_rotation_rad=1e-6)


def require(value,message):
    if not value:raise ValueError(message)


def sha(body):return hashlib.sha256(body).hexdigest()


def field_hash(values,fields,namespace=None):
    digest=hashlib.sha256()
    if namespace is not None:digest.update(namespace.encode()+b'\0')
    for key in sorted(fields):
        value=values[key]
        for text in (key,str(value.dtype),repr(value.shape)):digest.update(text.encode())
        digest.update(np.ascontiguousarray(value).tobytes())
    return digest.hexdigest()


def pure_encoder(source,name):
    functions=[n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==name]
    require(len(functions)==1 and not functions[0].decorator_list,'Exact pure original encoder required')
    scope=dict(np=np,hashlib=hashlib)
    exec(compile(ast.Module(body=functions,type_ignores=[]),'pinned_original_reset_encoder','exec'),scope)
    return scope[name]


def environment(values):
    data=NS(**{k:values[k] for k in ('act','ctrl','mocap_pos','mocap_quat','qacc_warmstart','qpos','qvel')},time=values['time'].item())
    return NS(data=data,model=NS(body_pos=values['target_body_position'][None,:]),sign_body=0,current_step=int(values['wrapper_step'].item()))


def read_values(path,pin):
    body=Path(path).read_bytes();require(len(body)==pin['bytes'] and sha(body)==pin['sha256'],'Original retained container differs')
    prefix=pin['array_prefix']
    with np.load(Path(path),allow_pickle=False,max_header_size=65536) as packet:
        expected={prefix+k for k in FIELDS}
        require(expected<=set(packet.files),'Retained numeric reset fields missing')
        if prefix=='':require(set(packet.files)==expected,'P1 original fields differ')
        else:require(set(packet.files)==expected|{'cam_top','cam_side'},'Legacy original fields differ')
        values={name:packet[prefix+name] for name in FIELDS}
    for name,value in values.items():
        require(value.shape==SHAPES[name] and value.dtype==np.dtype('int64' if name=='wrapper_step' else 'float64')
            and np.isfinite(value).all(),'Retained reset dtype/shape/finite requirement differs')
    require(values['wrapper_step'].item()==0 and values['time'].item()==76.026,'Expected frozen initial keyframe clocks differ')
    return values


def same_configuration(left,right):
    """Conservative numeric comparison;digest inequality never admits novelty."""
    a,b=np.asarray(left['qpos']),np.asarray(right['qpos'])
    ta,tb=np.asarray(left['target_body_position']),np.asarray(right['target_body_position'])
    require(a.shape==b.shape==(13,) and ta.shape==tb.shape==(3,),'Comparable SO100 configuration shape required')
    qa,qb=a[9:13],b[9:13];na,nb=np.linalg.norm(qa),np.linalg.norm(qb)
    require(np.isfinite(a).all() and np.isfinite(b).all() and np.isfinite(ta).all() and np.isfinite(tb).all()
        and na>0 and nb>0,'Invalid comparable configuration')
    qa,qb=qa/na,qb/nb
    rotation=4*np.arcsin(min(1.,min(np.linalg.norm(qa-qb),np.linalg.norm(qa+qb))/2))
    return bool(np.max(np.abs(a[:6]-b[:6]))<=TOLERANCES['robot_joint_native_units']
        and np.max(np.abs(a[6:9]-b[6:9]))<=TOLERANCES['block_position_m']
        and np.max(np.abs(ta-tb))<=TOLERANCES['target_position_m'] and rotation<=TOLERANCES['block_rotation_rad'])


def projection(seed,xml):
    """Explicit PCG64 pose hypothesis,checked numerically butnot RNG qualification."""
    root=ET.fromstring(xml);key=root.find('keyframe/key');sign=root.find("worldbody/body[@name='T_sign']")
    require(key is not None and sign is not None,'Exact frozen source keyframe/target required')
    qpos=np.array([float(x) for x in key.attrib['qpos'].split()],dtype=np.float64)
    target=np.array([float(x) for x in sign.attrib['pos'].split()],dtype=np.float64)
    require(qpos.shape==(13,) and target.shape==(3,),'Frozen pose layout differs')
    rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed)))
    qpos[6:9]=[rng.uniform(.25-.05,.25+.05),rng.uniform(-.05,.05),.01]
    rad=rng.uniform(-.5,.5);qpos[9:13]=[np.cos(rad),0.,0.,np.sin(rad)]
    return dict(qpos=qpos,target_body_position=target)


def locate(name,parent_run):
    matches=[p for p in Path('/kaggle/input').rglob(name) if p.parts[-2]==parent_run]
    require(len(matches)==1,'One exact mounted parent output required')
    return matches[0]


def run(work,pins,legacy_directory,deadline):
    work=Path(work);old_body=(work/'original_old_encoder.py').read_bytes();a_body=(work/'original_A_encoder.py').read_bytes()
    require(sha(old_body)==pins['encoders']['legacy'] and sha(a_body)==pins['encoders']['A'],'Original source encoder differs')
    old=pure_encoder(old_body,'physical_initial_state');native=pure_encoder(a_body,'physical_reset_sha')
    parent=locate('RESET_ENV_SOURCES.json',pins['source_parent']['run_id']);source_body=parent.read_bytes()
    require(sha(source_body)==pins['source_parent']['result_sha256'],'Accepted source parent output differs')
    source=json.loads(source_body);xmlrow=source['selected_sources']['environment/model/human_env.xml'];xml=xmlrow['source_utf8']
    require(sha(xml.encode())==pins['scene_sha256'],'Exact model source differs')
    rows=[];values_by_seed={};maximum_projection_error=0.
    for pin in pins['states']:
        require(time.monotonic()<deadline,'Retained configuration CPU deadline')
        if pin['array_prefix']=='':
            hits=[p for p in Path('/kaggle/input').rglob(pin['name']) if p.parts[-3]==pins['P1_parent']['run_id'] and p.parts[-2]=='original_states']
            require(len(hits)==1,'Exact original P1 parent member required');path=hits[0]
        else:path=Path(legacy_directory)/(str(pin['reset_seed'])+'.npz')
        values=read_values(path,pin);env=environment(values);old_hash,_=old(NS(env=env));a_hash=native(env)
        require(old_hash==a_hash==field_hash(values,FIELDS)==pin['logical_array_sha256'],'Original legacy/A/reset-vector identity differs')
        config={name:values[name] for name in CONFIG};projected=projection(pin['reset_seed'],xml)
        projection_error=max(float(np.max(np.abs(config[name]-projected[name]))) for name in CONFIG)
        maximum_projection_error=max(maximum_projection_error,projection_error)
        rows.append(dict(reset_seed=pin['reset_seed'],group=pin['group'],file_sha256=pin['sha256'],file_bytes=pin['bytes'],
            original_vector_sha256=old_hash,clock_free_dynamic_sha256=field_hash(values,NO_CLOCK,'SO100_CLOCK_FREE_DYNAMIC_STATE_V1'),
            qpos_target_sha256=field_hash(values,CONFIG,'SO100_QPOS_TARGET_CONFIGURATION_V1'),
            time=float(values['time'].item()),wrapper_step=int(values['wrapper_step'].item()),
            configuration={name:values[name].tolist() for name in CONFIG},PCG64_projection_max_abs_error=projection_error))
        values_by_seed[pin['reset_seed']]=config
    require(len(rows)==104 and len(values_by_seed)==104,'All104original retained reset identities required')
    duplicates=[]
    for index,left in enumerate(rows):
        for right in rows[index+1:]:
            if same_configuration(values_by_seed[left['reset_seed']],values_by_seed[right['reset_seed']]):
                duplicates.append([left['reset_seed'],right['reset_seed']])
    table=dict(schema='ab-a-next-retained-configuration-records-v1',context=pins['configuration_context'],rows=rows,
        tolerances=TOLERANCES,configuration_duplicate_pairs=duplicates,original_inputs_preserved=True,automatic_replay=False)
    summary=dict(schema='ab-a-next-retained-configuration-CPU-v1',status='ALL104_ORIGINAL_IDENTITIES_VERIFIED_CONFIGURATIONS_DERIVED',
        count=104,P1_count=100,legacy_count=4,unique_original_vectors=len({r['original_vector_sha256'] for r in rows}),
        unique_clock_free_dynamic_digests=len({r['clock_free_dynamic_sha256'] for r in rows}),unique_qpos_target_digests=len({r['qpos_target_sha256'] for r in rows}),
        numerical_configuration_duplicate_pairs=duplicates,tolerances=TOLERANCES,
        original_clock_values=sorted(set(r['time'] for r in rows)),original_wrapper_values=sorted(set(r['wrapper_step'] for r in rows)),
        PCG64_projection=dict(hypothesis='ExplicitPCG64/SeedSequence thenfrozen3draw pose formula',tested_original_states=104,
            max_abs_error=maximum_projection_error,all_within_fixed_1e_minus12=(maximum_projection_error<=1e-12),
            frozen_Gym_RNG_source_loaded=False,generator_qualified_for_candidate_admission=False),
        verified_legacy_identities=[dict(reset_seed=r['reset_seed'],sha256=r['original_vector_sha256']) for r in rows if r['group']=='LEGACY'],
        context=pins['configuration_context'],native_calls=0,model_loads=0,renders=0,policy_queries=0,optimizer_updates=0,new_Y_labels=0,
        physical_independence_of_new_candidates_proven=False,inputs_pinned=False,automatic_replay=False,
        limitations=['Clock-free8fields retainvelocities/controls/warmstart;they arenot geometryonly','Qpos/target digest inequality isnot physical novelty;numeric tolerances andcompatible contextrequired',
            '104retained states arecalibration/exclusions,notnewscientificroots','PCG64projectionagreement isnot universal frozenRNG/runtime qualification','Otherdeclared historicalroots andactualnewcandidates stillneed coverage'])
    return summary,table
