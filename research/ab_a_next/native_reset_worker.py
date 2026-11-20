"""Cloud-only real reset qualification; importing this module invokes no native API."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace as NS

LIBRARY_SHA256='23841520ecf60ad648405674a757f260949f7cf6b44deb284398b9851b3f061d'
EXPECTED={'compile_model':1,'MjData':1,'mj_name2id':2,'mj_resetDataKeyframe':104,'mj_forward':104}
FIELDS=('act','ctrl','mocap_pos','mocap_quat','qacc_warmstart','qpos','qvel','target_body_position','time','wrapper_step')


def require(value,message):
    if not value:raise ValueError(message)


def sha(body):return hashlib.sha256(body).hexdigest()


def publish(path,value):
    """Replace only this new workload's latest progress/partial-record snapshot."""
    path=Path(path);pending=path.with_name(path.name+'.pending')
    body=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    with pending.open('wb') as stream:
        stream.write(body);stream.flush();os.fsync(stream.fileno())
    os.replace(pending,path)


class CallLedger:
    def __init__(self,work,deadline,method_caps=None):
        self.work=Path(work);self.deadline=deadline;self.rows=[]
        self.method_caps=EXPECTED if method_caps is None else method_caps
        self.total_cap=256 if method_caps is None else sum(self.method_caps.values())
        self.value=dict(schema='ab-a-next-native-reset-progress-v1',status='INITIALIZED',stage='before_import',
            method_counts={k:dict(attempted=0,completed=0) for k in self.method_caps},
            original_reset_attempted=0,original_reset_completed=0,rows_completed=0,matched_rows=0,
            current_seed=None,error=None,native_calls=0,native_api_completed=0,
            model_loads=0,policy_model_loads=0,policy_queries=0,optimizer_updates=0,mj_step=0,physics_steps=0,renders=0,new_Y_labels=0,
            observation_rendering_stubbed=True,Gym_error_type_stubbed=True,
            prospective_candidate_admission_complete=False,inputs_pinned=False,automatic_replay=False)
        self.flush(records=True)

    def flush(self,*,records=False):
        self.value['rows_completed']=len(self.rows)
        self.value['matched_rows']=sum(bool(r['configuration_matches']) for r in self.rows)
        if records:publish(self.work/'NATIVE_RESET_RECORDS.json',dict(schema='ab-a-next-native-reset-records-v1',rows=self.rows,
            observation_rendering_stubbed=True,automatic_replay=False))
        publish(self.work/'NATIVE_RESET_PROGRESS.json',self.value)

    def call(self,name,function,*args):
        require(time.monotonic()<self.deadline,'Native reset active deadline exceeded before API charge')
        require(name in self.method_caps and self.value['native_calls']<self.total_cap,'Explicit native API cap exceeded')
        counts=self.value['method_counts'][name]
        require(counts['attempted']<self.method_caps[name],'Explicit native method cap exceeded')
        counts['attempted']+=1;self.value['native_calls']+=1
        self.value['stage']='native_api:'+name;self.flush()
        result=function(*args)
        counts['completed']+=1;self.value['native_api_completed']+=1;self.flush()
        return result

    def fail(self,error):
        self.value.update(status='NATIVE_RESET_FAILED_OR_PARTIAL',error=dict(type=type(error).__name__,message=str(error)[:400]),
            attempted_incomplete_calls=self.value['native_calls']-self.value['native_api_completed'])
        self.flush(records=True)


def state_values(env,np):
    values={k:np.asarray(getattr(env.data,k)).copy() for k in FIELDS if k not in ('target_body_position','time','wrapper_step')}
    values.update(target_body_position=np.asarray(env.model.body_pos[env.sign_body]).copy(),
        time=np.asarray(env.data.time,dtype=np.float64),wrapper_step=np.asarray(env.current_step,dtype=np.int64))
    return values


def state_digest(values,np):
    digest=hashlib.sha256()
    for key in sorted(values):
        value=values[key]
        for text in (key,str(value.dtype),repr(value.shape)):digest.update(text.encode())
        digest.update(np.ascontiguousarray(value).tobytes())
    return digest.hexdigest()


def qualify(env,table,np,ledger):
    rows=table['rows']
    require(len(rows)==104 and len({r['reset_seed'] for r in rows})==104,'Exact104 distinct retained configurations required')
    require(all(type(r['reset_seed']) is int and r['reset_seed']>=0 for r in rows),'Retained integer seeds required')
    for row in rows:
        require(time.monotonic()<ledger.deadline,'Retained native reset deadline exceeded')
        ledger.value.update(current_seed=row['reset_seed'],stage='original_reset')
        ledger.value['original_reset_attempted']+=1;ledger.flush()
        _,info=env.reset(seed=row['reset_seed'])
        ledger.value['original_reset_completed']+=1
        values=state_values(env,np);differences={}
        for name,shape in (('qpos',(13,)),('target_body_position',(3,))):
            expected=np.asarray(row['configuration'][name],dtype=np.float64)
            require(expected.shape==values[name].shape==shape and np.isfinite(expected).all() and np.isfinite(values[name]).all(),
                'Native/retained configuration shape or finite requirement differs')
            differences[name]=float(np.max(np.abs(values[name]-expected)))
        clocks=bool(info=={} and env.current_step==0 and env.data.time==76.026)
        digest=state_digest(values,np);matches=bool(max(differences.values())<=1e-12 and clocks)
        ledger.rows.append(dict(reset_seed=row['reset_seed'],group=row.get('group'),configuration_matches=matches,
            per_configuration_field_max_abs_error=differences,time=float(env.data.time),wrapper_step=int(env.current_step),
            reset_info_empty=(info=={}),original_vector_sha256=row['original_vector_sha256'],native_vector_sha256=digest,
            full_state_digest_equal=(digest==row['original_vector_sha256']),
            full_state_equality_is_descriptive=True,retained_full_field_differences_available=False,
            native_fields={k:v.tolist() for k,v in values.items()}))
        ledger.flush(records=True)
        require(matches,'Real native retained qpos/target or clocks differ from fixed qualification criterion')
    require(ledger.value['method_counts']=={k:dict(attempted=v,completed=v) for k,v in EXPECTED.items()},
        'Exact native API count differs')
    ledger.value.update(status='NATIVE_RESET_RETAINED_HOME_CONFIGURATIONS_QUALIFIED',stage='complete',current_seed=None,
        count=104,tolerance=1e-12,max_abs_error=max(max(r['per_configuration_field_max_abs_error'].values()) for r in ledger.rows),
        all_original_configurations_match=True,full_state_digest_equal_count=sum(r['full_state_digest_equal'] for r in ledger.rows),
        qualified_scope='Exact104 retained home resets using real pinned MuJoCo keyframe/forward; observation rendering stubbed',
        actual_initial_state_generator_qualified_for_retained_home_context=True,actual_native_restore_qualified=False,
        full_state_equality_is_descriptive=True,attempted_incomplete_calls=0)
    ledger.flush(records=True)
    return ledger.value.copy()


def run(site,witness,table,scene,work,deadline,library_sha256,*,evaluate=qualify,method_caps=None):
    ledger=CallLedger(work,deadline,method_caps)
    try:
        site=Path(site).resolve();scene=Path(scene).resolve()
        require(sys.version_info[:2]==(3,13),'Frozen CP313 native workload requires Python3.13')
        require(library_sha256==LIBRARY_SHA256,'Fixed library pin differs')
        sys.path.insert(0,str(site));os.environ['MUJOCO_GL']='disable'
        import numpy as np
        import mujoco
        require(np.__version__=='2.2.6' and mujoco.__version__=='3.3.7','Frozen native dependency versions differ')
        require(all(Path(m.__file__).resolve().is_relative_to(site) for m in (np,mujoco)),'Pinned temporary wheel imports required')
        library=site/'mujoco/libmujoco.so.3.3.7'
        require(library.is_file() and sha(library.read_bytes())==LIBRARY_SHA256,'Bundled native library byte identity differs')
        maps=Path('/proc/self/maps')
        require(maps.is_file(),'Linux loaded-library identity witness required')
        loaded={Path(line.split()[-1]).resolve() for line in maps.read_text().splitlines() if 'libmujoco.so' in line}
        require(loaded=={library.resolve()},'Loaded MuJoCo library differs from staged pinned library')
        ledger.value.update(numpy_version=np.__version__,mujoco_version=mujoco.__version__,
            numpy_import_from_pinned_wheel=True,mujoco_import_from_pinned_wheel=True,
            library_sha256=LIBRARY_SHA256,loaded_library_from_pinned_wheel=True)
        # Only source AST methods are compiled; no original env import/renderer construction.
        sys.path.insert(0,str(Path(__file__).resolve().parent))
        from frozen_rng_worker import original_classes
        factory,_,stub_calls=original_classes(witness,np);env=factory()
        env.model=ledger.call('compile_model',mujoco.MjModel.from_xml_path,str(scene))
        env.data=ledger.call('MjData',mujoco.MjData,env.model)
        block=ledger.call('mj_name2id',mujoco.mj_name2id,env.model,mujoco.mjtObj.mjOBJ_BODY,'T_block')
        require(block>=0,'Original T_block body missing')
        joint=int(env.model.body_jntadr[block]);require(joint>=0,'Original T_block joint missing')
        env.t_qpos_adr=int(env.model.jnt_qposadr[joint]);require(env.t_qpos_adr==6,'Frozen block qpos address differs')
        env.sign_body=ledger.call('mj_name2id',mujoco.mj_name2id,env.model,mujoco.mjtObj.mjOBJ_BODY,'T_sign')
        require(env.sign_body>=0,'Original T_sign body missing')
        env.sign_home_xy=env.model.body_pos[env.sign_body][:2].astype(np.float64).copy()
        env.key_id=0;env.pos_random_range=.05;env.target_xy=None;env.current_step=0;env._obs=None;env._closed=False
        env.get_observation=lambda:{}
        env.reset.__func__.__globals__['mujoco']=NS(
            mj_resetDataKeyframe=lambda *args:ledger.call('mj_resetDataKeyframe',mujoco.mj_resetDataKeyframe,*args),
            mj_forward=lambda *args:ledger.call('mj_forward',mujoco.mj_forward,*args))
        ledger.value.update(original_reset_AST_unchanged=True,reset_native_functions_stubbed=False,
            body_ids=dict(T_block=int(block),T_sign=int(env.sign_body)),block_qpos_address=env.t_qpos_adr)
        result=evaluate(env,table,np,ledger)
        require(not stub_calls,'Native reset unexpectedly invoked old native stubs')
        return result
    except Exception as error:
        ledger.fail(error);return ledger.value.copy()


if __name__=='__main__':
    site,witness,table,scene,work,deadline,library_sha256=sys.argv[1:]
    result=run(Path(site),json.loads(Path(witness).read_bytes()),json.loads(Path(table).read_bytes()),
        Path(scene),Path(work),float(deadline),library_sha256)
    publish(Path(work)/'NATIVE_RESET_AUDIT.json',result)
