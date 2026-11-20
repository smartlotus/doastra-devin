"""Restore the three qualified cuts and compare one sibling block with the original."""
import argparse
from collections import deque
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import gzip

import numpy as np
import torch

from matched_worker import archive_member,load_cache,mounted_archive
from .near_goal_worker import compare
from .matched_native_worker import checked_model,verified_history
from .native_calibration_worker import NativeLedger
from .native_policy import FTE6
from .native_state import integration,restore
from .qualification import array_sha,commit
from .serving import prepare_history


def require(ok,message):
    if not ok:
        raise ValueError(message)


def source_records(case,guard):
    guard()
    source=case['source'];raw=mounted_archive(Path('/kaggle/input'),source['archive'])
    trace=source['trace']
    compressed=archive_member(raw,trace['path'],{key:trace[key] for key in ('bytes','sha256')})
    body=gzip.decompress(compressed)
    require(len(body)==source['raw_trace']['bytes'] and sha256(body).hexdigest()==source['raw_trace']['sha256'],
            'original trace bytes differ')
    rows=list(map(json.loads,body.splitlines()))
    return {r['step']:r for r in rows if r['kind'] in ('reset','control')}, {
        r['step']:r for r in rows if r['kind']=='query'}


def load_head(reference,index,spec,archive,data,historical,ledger):
    return checked_model(reference,spec['endpoints'][index],spec,archive,data,historical,ledger)


def query(reference,history,ledger,label):
    before=array_sha(integration(ledger.env,ledger.mj))
    ledger.reserve(label,fte_queries=1)
    block=reference.chunk(history)
    require(block.shape==(6,2) and block.dtype==np.float32 and np.isfinite(block).all()
            and array_sha(integration(ledger.env,ledger.mj))==before,'cut query changed state or output ABI')
    ledger.finish()
    return block


def trial(spec,case,arm,packet,source_states,source_queries,reference,model_archive,data,historical,ledger,env,mj,pose_match,output):
    tag=case['id']+'_'+arm
    ledger.reserve(tag+' restore',restores=1)
    history,pending,metadata=restore(env,mj,packet,binding=case['snapshot_binding'])
    require(not len(pending) and metadata['step']==case['cut_control'],'exact cut restore required')
    ledger.finish()
    load_head(reference,case['failing_endpoint'],spec,model_archive,data,historical,ledger)
    original=query(reference,history,ledger,tag+' original cut query')
    require(array_sha(original)==case['queries'][0]['block_sha256'],'original cut query differs from qualification')
    if arm=='SIBLING_BLOCK':
        load_head(reference,case['sibling_endpoint'],spec,model_archive,data,historical,ledger)
        pending=query(reference,history,ledger,tag+' sibling cut query')
        require(array_sha(pending)==case['queries'][1]['block_sha256'],'sibling cut query differs from qualification')
        load_head(reference,case['failing_endpoint'],spec,model_archive,data,historical,ledger)
    else:
        pending=original
    lower,upper=map(np.asarray,spec['action_bounds_m'])
    trace=output/(tag+'_TRACE.jsonl')
    comparisons=output/(tag+'_ORIGINAL_COMPARISONS.jsonl')
    status='TECHNICAL_UNKNOWN';controls=0;queries=1
    with trace.open('x',encoding='utf-8') as log,comparisons.open('x',encoding='utf-8') as comparison:
        def record(row):
            log.write(json.dumps(row,allow_nan=False)+'\n');log.flush()
        record(dict(kind='cut',step=env.current_step,history_sha256=metadata['input_sha256'],
                    integration_sha256=array_sha(integration(env,mj)),arm=arm))
        def query_record(block,step):
            if arm=='ORIGINAL':
                saved=source_queries[step]
                require(array_sha(block)==saved['raw_sha256']==saved['served_sha256']
                        and np.array_equal(block,np.asarray(saved['raw'],np.float32)),'original suffix query differs')
            record(dict(kind='query',step=step,raw=block.tolist(),raw_sha256=array_sha(block)))
        query_record(pending,env.current_step)
        queue=deque(pending)
        while env.current_step<1000:
            ledger.guard()
            if not queue:
                block=query(reference,history,ledger,tag+' suffix query')
                queries+=1;query_record(block,env.current_step);queue.extend(block)
            action=queue.popleft()
            if not np.all((action>=lower)&(action<=upper)):
                record(dict(kind='envelope_refusal',step=env.current_step+1,action=action.tolist()))
                status='ACTION_OUT_OF_ENVELOPE';break
            ledger.reserve(tag+' control',controls=1,physics_steps=50)
            frame,_,term,trunc,info=env.step(action)
            step=int(env.current_step)
            history,digest=prepare_history(history[-1],frame,previous_step=step-1,current_step=step)
            actual=dict(kind='control',step=step,action=action.tolist(),observation_sha256=digest,
                        integration_sha256=array_sha(integration(env,mj)),success=bool(term),truncated=bool(trunc),
                        dxy_m=float(info['dxy']),yaw_deg=float(info['dyaw']))
            require(term==(info['dxy']<=.015 and abs(info['dyaw'])<=5.)
                    and (not trunc or step==1000)
                    and np.array_equal(action,env.data.mocap_pos[env.mocap_id,:2].astype(np.float32)),
                    'native command, horizon or terminal predicate differs')
            if arm=='ORIGINAL':compare(source_states[step],actual,comparison)
            record(actual);controls+=1;ledger.finish()
            if term or trunc:
                status='SUCCESS' if term else 'TIMEOUT';break
        require(status in ('SUCCESS','TIMEOUT','ACTION_OUT_OF_ENVELOPE'),'missing suffix outcome')
        if arm=='ORIGINAL':require(status=='TIMEOUT' and controls==1000-case['cut_control'],'original suffix endpoint differs')
        record(dict(kind='terminal',status=status,absolute_step=env.current_step))
    result=dict(id=tag,case=case['id'],arm=arm,status=status,controls=controls,policy_chunks=queries,
                absolute_terminal_control=int(env.current_step),native_dxy_m=float(info['dxy']) if controls else None,
                native_yaw_deg=float(info['dyaw']) if controls else None)
    commit(output/(tag+'_RESULT.json'),result)
    return result


def run(spec,output,env_source,scene,teacher,heads,deadline):
    import mujoco as mj
    from .bottleneck_cloud import file_proof
    sys.path.insert(0,str(env_source))
    from env_gym_ee import PushT
    from helper import check_xy_pose_match
    ledger=NativeLedger(output,1,spec,deadline)
    result=dict(contract_id=spec['contract_id'],shard=1,status='INCOMPLETE',trials=[],episodes=[],samples=[],
                failure=None,automatic_replay=False)
    env=None
    def persist():
        result.update(counts=dict(ledger.counts),pending=ledger.pending);commit(output/'SHARD_RESULT.json',result)
    persist()
    try:
        require(torch.cuda.is_available() and torch.cuda.get_device_name(0)=='Tesla T4','qualified T4 required')
        require(mj.__version__=='3.3.7' and file_proof(Path(mj.__file__).parent/'libmujoco.so.3.3.7')['sha256']
                ==spec['mujoco_library_sha256'],'native MuJoCo library differs')
        torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
        root=Path('/kaggle/input');data,*_=load_cache(mounted_archive(root,spec['cache']['archive']),spec)
        model_archive=mounted_archive(root,spec['fit_archive'])
        snapshots=mounted_archive(root,spec['snapshot_archive'])
        historical=verified_history(spec,data)
        reference=FTE6(teacher,heads,spec['teacher_files'],spec['head_files'],6101,'cuda:0',
                       teacher_encoder_tensor_sha=spec['encoder_tensor_sha256'])
        env=PushT(scene,max_steps=1000)
        require(env.model.opt.timestep==.002 and env.max_steps==1000,'native clock/horizon differs')
        env.renderer._gl_context.make_current()
        from OpenGL import GL
        require(spec['render_vendor'] in GL.glGetString(GL.GL_VENDOR).decode(),'native renderer differs')
        ledger.env,ledger.mj=env,mj
        for case in spec['cases']:
            pin=case['snapshot'];body=archive_member(snapshots,pin['path'],{k:pin[k] for k in ('bytes','sha256')})
            with np.load(io.BytesIO(body),allow_pickle=False) as packet:
                packet={key:packet[key] for key in packet.files}
            source_states,source_queries=source_records(case,ledger.guard)
            for arm in ('ORIGINAL','SIBLING_BLOCK'):
                row=trial(spec,case,arm,packet,source_states,source_queries,reference,model_archive,
                          data,historical,ledger,env,mj,check_xy_pose_match,output)
                result['trials'].append(row);persist()
        require(len(result['trials'])==6 and ledger.pending is None,'incomplete controlled intervention')
        successes=sum(row['status']=='SUCCESS' and row['arm']=='SIBLING_BLOCK' for row in result['trials'])
        result.update(status='COMPLETE',decision='LOCAL_SIBLING_BLOCK_EFFECT' if successes else 'CLOSE_ONE_SIBLING_BLOCK_RECIPE',
                      sibling_successes=successes)
    except Exception as error:
        result['failure']=dict(type=type(error).__name__,message=str(error)[:300])
    finally:
        if env is not None:env.close()
        persist()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('spec','output','env_source','scene','teacher','heads'):p.add_argument(name,type=Path)
    p.add_argument('deadline',type=float);args=p.parse_args();spec=json.loads(args.spec.read_bytes());args.output.mkdir()
    run(spec,args.output,args.env_source,args.scene,args.teacher,args.heads,args.deadline)
