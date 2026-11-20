"""Reconstruct and restore three byte-linked near-goal native histories."""
import argparse
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
import torch

from matched_worker import archive_member, load_cache, mounted_archive
from .bottleneck_cloud import file_proof
from .matched_native_worker import checked_model, verified_history
from .native_calibration_worker import NativeLedger
from .native_policy import FTE6
from .native_state import capture, integration, load, restore, save
from .qualification import array_sha, commit, physical_reset_sha
from .serving import prepare_history


def require(ok, message):
    if not ok:
        raise ValueError(message)


def source_trace(source, case, guard):
    guard()
    raw = mounted_archive(Path('/kaggle/input'), source['archive'])
    pin = source['trace']
    body = archive_member(raw, pin['path'], {k: pin[k] for k in ('bytes','sha256')})
    require(len(body) <= 2*1024**2, 'compressed trace exceeds capacity')
    with gzip.GzipFile(fileobj=io.BytesIO(body)) as stream:
        data = stream.read(8*1024**2+1)
    require(len(data) <= 8*1024**2 and sha256(data).hexdigest() == source['raw_trace']['sha256']
            and len(data) == source['raw_trace']['bytes'], 'source raw trace differs')
    records = list(map(json.loads, data.splitlines()))
    states = [row for row in records if row['kind'] in ('reset','control')]
    query = [row for row in records if row['kind']=='query' and row['step']==case['cut_control']]
    require([row['step'] for row in states] == list(range(len(states))) and len(query)==1
            and states[0]['physical_root_sha256']==case['physical_root_sha256'], 'source trace identity differs')
    return states[:case['cut_control']+1], query[0]


def compare(expected, actual, stream):
    common={'kind','step','observation_sha256','integration_sha256','dxy_m','yaw_deg'}
    required=common|({'physical_root_sha256','initially_successful'} if expected['kind']=='reset'
                     else {'action','success','truncated'})
    require(required <= set(expected) and required <= set(actual),'required replay identity field missing')
    exact = {key: type(actual[key]) is type(expected[key]) and actual[key]==expected[key]
             for key in required-{'dxy_m','yaw_deg'}}
    scalars = {key: abs(actual[key]-expected[key]) for key in ('dxy_m','yaw_deg')}
    row = dict(step=expected['step'], expected=expected, observed=actual,
               exact_fields=exact, scalar_abs_errors=scalars)
    stream.write(json.dumps(row,allow_nan=False)+'\n')
    stream.flush()
    require(all(exact.values()) and scalars['dxy_m'] <= 1e-12 and scalars['yaw_deg'] <= 1e-10,
            f"original replay differs at step {expected['step']}")


def replay(env, mj, pose_match, ledger, case, states, output):
    ledger.reserve(case['id']+' reset',resets=1)
    frame, _ = env.reset(seed=case['reset_seed'])
    history, digest = prepare_history(frame, frame, previous_step=0, current_step=0)
    success, dxy, yaw = pose_match(env.model,env.data,'T_sign_anchor','T_block_anchor',pos_tol=.015,yaw_tol_deg=5.)
    actual = dict(kind='reset',step=0,physical_root_sha256=physical_reset_sha(env),
                  observation_sha256=digest,integration_sha256=array_sha(integration(env,mj)),
                  initially_successful=bool(success),dxy_m=float(dxy),yaw_deg=float(yaw))
    with (output/(case['id']+'_REPLAY.jsonl')).open('x',encoding='utf-8') as stream:
        compare(states[0],actual,stream)
        ledger.finish()
        for expected in states[1:]:
            action = np.asarray(expected['action'],dtype=np.float32)
            ledger.reserve(case['id']+' original control',controls=1,physics_steps=50)
            frame, _, term, trunc, info = env.step(action)
            step = expected['step']
            history, digest = prepare_history(history[-1],frame,previous_step=step-1,current_step=step)
            actual=dict(kind='control',step=int(env.current_step),action=action.tolist(),
                        observation_sha256=digest,integration_sha256=array_sha(integration(env,mj)),
                        success=bool(term),truncated=bool(trunc),dxy_m=float(info['dxy']),yaw_deg=float(info['dyaw']))
            require(np.array_equal(action,env.data.mocap_pos[env.mocap_id,:2].astype(np.float32)),
                    'delivered action differs from original command')
            compare(expected,actual,stream)
            ledger.finish()
    return history


def run(spec, output, env_source, scene, teacher, heads, deadline):
    import mujoco as mj
    sys.path.insert(0,str(env_source))
    from env_gym_ee import PushT
    from helper import check_xy_pose_match
    ledger=NativeLedger(output,1,spec,deadline)
    result=dict(contract_id=spec['contract_id'],shard=1,status='INCOMPLETE',cases=[],episodes=[],samples=[],
                failure=None,automatic_replay=False)
    env=None
    def persist():
        result.update(counts=dict(ledger.counts),pending=ledger.pending)
        commit(output/'SHARD_RESULT.json',result)
    persist()
    try:
        require(torch.cuda.is_available() and torch.cuda.get_device_name(0)=='Tesla T4', 'qualified T4 required')
        require(mj.__version__=='3.3.7' and file_proof(Path(mj.__file__).parent/'libmujoco.so.3.3.7')['sha256']
                ==spec['mujoco_library_sha256'], 'native library differs')
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False
        data,*_=load_cache(mounted_archive(Path('/kaggle/input'),spec['cache']['archive']),spec)
        model_archive=mounted_archive(Path('/kaggle/input'),spec['fit_archive'])
        historical=verified_history(spec,data)
        reference=FTE6(teacher,heads,spec['teacher_files'],spec['head_files'],6101,'cuda:0',
                       teacher_encoder_tensor_sha=spec['encoder_tensor_sha256'])
        env=PushT(scene,max_steps=1000)
        require(env.model.opt.timestep==.002 and env.max_steps==1000,'native clock/horizon differs')
        env.renderer._gl_context.make_current()
        from OpenGL import GL
        vendor=GL.glGetString(GL.GL_VENDOR).decode()
        require(spec['render_vendor'] in vendor,'renderer differs')
        result['render_vendor']=vendor
        for case in spec['cases']:
            ledger.guard()
            states,original_query=source_trace(case['source'],case,ledger.guard)
            history=replay(env,mj,check_xy_pose_match,ledger,case,states,output)
            binding=dict(contract_id=spec['contract_id'],case=case['id'],source=case['source']['compute'])
            packet=capture(env,mj,history,np.empty((0,2),np.float32),binding=binding,
                           query_rng=None,counters=dict(ledger.counts))
            snapshot=output/(case['id']+'_CUT.npz')
            digest=save(snapshot,packet,max_bytes=2*1024**2)
            ledger.reserve(case['id']+' exact restore',restores=1)
            committed=load(snapshot,digest)
            restored,pending,metadata=restore(env,mj,committed,binding=binding)
            require(not len(pending) and metadata['step']==case['cut_control'],'restored queue or clock differs')
            ledger.finish()
            vectors=[]
            for role,index in (('original',case['failing_endpoint']),('sibling',case['sibling_endpoint'])):
                endpoint=spec['endpoints'][index]
                parity=checked_model(reference,endpoint,spec,model_archive,data,historical,ledger)
                before=array_sha(integration(env,mj))
                ledger.reserve(case['id']+' '+role+' same-state query',fte_queries=1)
                block=reference.chunk(restored)
                require(array_sha(integration(env,mj))==before,'policy query changed physics')
                if role=='original':
                    require(array_sha(block)==original_query['raw_sha256']==original_query['served_sha256']
                            and np.array_equal(block,np.asarray(original_query['raw'],np.float32)),
                            'original head does not reproduce archived cut block')
                ledger.finish()
                vectors.append(dict(role=role,endpoint_id=parity['id'],head_checkpoint=endpoint['checkpoint'],
                                    historical_parity=parity,block_m=block.tolist(),block_sha256=array_sha(block)))
            success,dxy,yaw=check_xy_pose_match(env.model,env.data,'T_sign_anchor','T_block_anchor',pos_tol=.015,yaw_tol_deg=5.)
            require(not success,'cut is already successful')
            record=dict(id=case['id'],source=case['source']['compute'],root_sha256=case['physical_root_sha256'],
                        cut_control=case['cut_control'],history_sha256=metadata['input_sha256'],
                        integration_sha256=array_sha(packet['integration']),snapshot=dict(path=snapshot.name,sha256=digest,bytes=snapshot.stat().st_size),
                        native_distance_error_m=float(dxy),native_yaw_error_deg=float(yaw),queries=vectors,
                        model_difference_mm=float(np.linalg.norm(np.asarray(vectors[0]['block_m'])-np.asarray(vectors[1]['block_m']),axis=1).mean()*1000))
            result['cases'].append(record);commit(output/(case['id']+'_CASE.json'),record);persist()
        require(ledger.counts==spec['shards'][0]['limits'] and ledger.pending is None,'qualification dose differs')
        result['status']='NEAR_GOAL_STATE_QUALIFICATION_PASS'
    except Exception as error:
        result['failure']=dict(type=type(error).__name__,message=str(error)[:300])
        result['status']='INCOMPLETE'
    finally:
        if env is not None:env.close()
        persist()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('spec','output','env_source','scene','teacher','heads'):p.add_argument(name,type=Path)
    p.add_argument('deadline',type=float)
    args=p.parse_args()
    spec=json.loads(args.spec.read_bytes());args.output.mkdir()
    run(spec,args.output,args.env_source,args.scene,args.teacher,args.heads,args.deadline)
