"""Two real ACT updates and exact saved-state replay; no simulator or training endpoints."""
import copy
import gc
import time

import numpy as np
import torch

from research import short01_act_model_20261017 as act
from research.deployment_efficiency.g05_train import admit_or_wait
from spatial.runtime import ProjectLock
from . import recovery_runtime as rt
from .source_dataset import SourceDataset

QUAL = rt.ROOT/'runs/state_robust_p2_qualification_v3_20261018'


def run():
    if QUAL.exists():raise FileExistsError('Qualification lineage already exists; never replay')
    plan=rt.read(rt.PLAN/'QUALIFICATION_CONTRACT.json')
    QUAL.mkdir(parents=True)
    started=time.monotonic();b=dict(status='RUNNING',updates=0,queries=0,model_constructions=0)
    def persist():
        b['elapsed_s']=time.monotonic()-started;rt.atomic(QUAL/'BUDGET.json',b)
    def guard():
        if time.monotonic()-started>=plan['activity_cap_s']:raise RuntimeError('Qualification activity cap')
        if (rt.ROOT/'STOP').exists():raise RuntimeError('Project STOP')
    try:
        for p,h in plan['source_hashes'].items():
            if rt.sha(p)!=h:raise ValueError('Qualification source drift: '+p)
        with ProjectLock(QUAL):
            rt.atomic(QUAL/'ADMISSION.json',admit_or_wait(0))
            torch.set_num_threads(2);b['model_constructions']+=1;persist()
            policy=act.make_model(7101);opt,sched=act.optimizer_and_scheduler(policy,updates=5000)
            bundle=rt.read(rt.ROOT/plan['source_bundle']);ds=SourceDataset(bundle,'train','FULL')
            stream=rt.sampler([r['steps'] for r in ds.rows],7101,'FULL')
            cp=plan['checkpoint']
            old=rt.restore(rt.ROOT/cp['path'],policy,opt,sched,stream,cp['sha256'],4830)
            initial_identity=rt.fingerprint({k:old[k] for k in ('model','optimizer','scheduler','sampler','rng')})
            del old
            guard();saved=rt.save_checkpoint(QUAL/'qualification_state.pt',rt.payload(4830,policy,opt,sched,stream,'qualification','qualification'))
            # First continuation and its complete optimizer/sampler/RNG state.
            b['updates']+=1;persist();one=act.update(policy,opt,sched,ds,stream,guard=guard)
            expected=rt.fingerprint(rt.payload(4831,policy,opt,sched,stream,'qualification','qualification'))
            restored=rt.restore(QUAL/'qualification_state.pt',policy,opt,sched,stream,saved['sha256'],4830);del restored
            b['updates']+=1;persist();two=act.update(policy,opt,sched,ds,stream,guard=guard)
            actual=rt.fingerprint(rt.payload(4831,policy,opt,sched,stream,'qualification','qualification'))
            if one['stochastic_cvae_loss']!=two['stochastic_cvae_loss'] or expected!=actual:
                raise ValueError('Real CUDA resume does not reproduce full state/loss')
            # Actual deterministic serving calls on the saved input, both arms,
            # plus exact same normalized input contract as training batches.
            a=ds.arrays[0];obs={k:np.asarray(a[k][0]).copy() for k in ('cam_top','cam_side')}
            obs.update(dict(zip(('Rotation','Pitch','Elbow','Wrist_Pitch','Wrist_Roll'),a['joint_state'][0])))
            served=[]
            for arm in ('FULL','MASK'):
                server=rt.Server(policy,bundle['stats'],arm,guard=guard)
                b['queries']+=1;persist();value=server.chunk([obs])
                x=SourceDataset(bundle,'train',arm).batch_numpy([(0,0)])
                if any(server.inputs[0][k]!=rt.sha_array(x[k][0]) for k in server.inputs[0]):
                    raise ValueError('CUDA serving input differs from corresponding train batch')
                served.append(dict(arm=arm,shape=list(value.shape),finite=bool(np.isfinite(value).all()),
                                   normalized_state_zero=bool(np.count_nonzero(rt.observation(obs,bundle['stats'],arm)['observation.state'])==0),
                                   input_hashes=server.inputs[0]))
            guard();result=dict(status='PASS_REAL_CUDA_RESTORE_AND_SERVING',
                checkpoint=cp,restored_initial_identity=initial_identity,one_loss=one['stochastic_cvae_loss'],
                two_loss=two['stochastic_cvae_loss'],resumed_full_state_bitwise_equal=True,
                served=served,model_constructions=1,optimizer_updates=2,policy_queries=2,
                physics_steps=0,scientific_endpoints_created=0,peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                elapsed_s=time.monotonic()-started,qualification_does_not_change_formal_checkpoint=True)
            rt.atomic(QUAL/'RESULT.json',result);b['status']='COMPLETE';persist()
            rt.atomic(rt.REPORT/'P2_RECOVERY_REAL_QUALIFICATION.json',result)
            policy.cpu();del policy,opt,sched;gc.collect();torch.cuda.empty_cache()
    except BaseException as exc:
        b['status']='INCOMPLETE';b['error']=repr(exc);persist();raise
    return result


if __name__=='__main__':
    import json
    print(json.dumps(run(),indent=2))
