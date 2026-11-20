"""Cloud CPU rehash of existing retained reset arrays;no simulator or model."""
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as NS
import time

import numpy as np

FIELDS={'act','ctrl','mocap_pos','mocap_quat','qacc_warmstart','qpos','qvel','target_body_position','time','wrapper_step'}
SHAPES=dict(act=(0,),ctrl=(6,),mocap_pos=(1,3),mocap_quat=(1,4),qacc_warmstart=(12,),qpos=(13,),qvel=(12,),target_body_position=(3,),time=(),wrapper_step=())


def require(value,message):
    if not value:raise ValueError(message)


def sha(body):return hashlib.sha256(body).hexdigest()


def encoder(source):
    tree=ast.parse(source);functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='physical_reset_sha']
    require(len(functions)==1,'One byte-pinned original encoder required')
    scope=dict(np=np,hashlib=hashlib)
    exec(compile(ast.Module(body=functions,type_ignores=[]),'pinned_pure_reset_encoder','exec'),scope)
    return scope['physical_reset_sha']


def inspect(path,pin,physical):
    body=Path(path).read_bytes();require(len(body)==pin['bytes'] and sha(body)==pin['sha256'],'Original retained NPZ bytes differ')
    with np.load(Path(path),allow_pickle=False,max_header_size=65536) as packet:
        require(len(packet.files)==10 and set(packet.files)==FIELDS,'Retained reset fields differ')
        values={name:packet[name] for name in packet.files}
    for name,value in values.items():
        require(value.shape==SHAPES[name] and value.dtype==np.dtype('int64' if name=='wrapper_step' else 'float64')
            and np.isfinite(value).all(),'Retained reset field dtype/shape differs')
    # The frozen XML keyframe carries time76.026;this is not reset work elapsed.
    # Preserve both original clocks;never rewrite them to zero or infer steps.
    require(values['wrapper_step'].item()>=0 and values['time'].item()>=0.,'Invalid retained snapshot clock')
    digest=hashlib.sha256()
    for key,value in sorted(values.items()):
        for text in (key,str(value.dtype),repr(value.shape)):digest.update(text.encode())
        digest.update(np.ascontiguousarray(value).tobytes())
    logical=digest.hexdigest()
    data=NS(**{name:values[name] for name in ('act','ctrl','mocap_pos','mocap_quat','qacc_warmstart','qpos','qvel')},time=values['time'].item())
    env=NS(data=data,model=NS(body_pos=values['target_body_position'][None,:]),sign_body=0,current_step=int(values['wrapper_step'].item()))
    require(physical(env)==logical,'Original array-dictionary and frozen native reset encoding differ')
    return dict(reset_seed=int(Path(path).stem),file_sha256=pin['sha256'],file_bytes=pin['bytes'],
        logical_array_sha256=logical,native_reset_vector_sha256=logical,numeric_fields=10,native_calls=0,
        original_native_time=float(values['time'].item()),original_wrapper_step=int(values['wrapper_step'].item()))


def run(work,pins,source,deadline):
    require(sha(source)==pins['original_A_encoder_module']['sha256'],'Exact original A source differs')
    physical=encoder(source);rows=[]
    require(len(pins['states'])==100 and len({p['name'] for p in pins['states']})==100,'All100original retained states required')
    for pin in pins['states']:
        require(time.monotonic()<deadline,'Retained-state CPU deadline reached')
        path=Path(work)/'original_states'/pin['name'];require(path.name==pin['name'] and path.suffix=='.npz' and path.stem.isdigit(),'Explicit original reset identity required')
        rows.append(inspect(path,pin,physical))
    values={r['logical_array_sha256'] for r in rows}
    require(len(values)==100 and values==set(pins['B01_original_forbidden_hashes']),'Actual original retained arrays differ from frozen B01 exclusion set')
    require(all(r['file_sha256']!=r['logical_array_sha256'] for r in rows),'File and logical array digest namespace unexpectedly equal')
    return dict(schema='ab-a-next-retained-state-CPU-v1',status='ALL100_RETAINED_RESET_ARRAYS_AND_NATIVE_ENCODING_MATCH',
        count=100,source_compressed_bytes=sum(r['file_bytes'] for r in rows),rows=rows,native_calls=0,model_loads=0,policy_queries=0,optimizer_updates=0,new_Y_labels=0,
        previously_named_namespace='P1_ORIGINAL_RESET_NPZ_SHA256',verified_namespace='SO100_SORTED_NATIVE_RESET_VECTOR_V1',
        clarification='These100historicalvalueshashsortedarrayfields,notNPZfilebytes;bothnamespacesareexplicitlypreserved',
        physical_independence_of_new_candidates_proven=False,inputs_pinned=False,automatic_replay=False)
