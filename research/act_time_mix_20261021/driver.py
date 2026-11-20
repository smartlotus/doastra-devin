"""Two matched native-ACT arms; three updates plus independent-process step3 replay."""
import argparse
import json
import os
from pathlib import Path
import time
from research.pusht_act_pool_20261021.portable_unit.manifest import read, sha, digest, verify, inside, atomic
from research.pusht_act_pool_20261021.portable_unit.dataset_adapter import Dataset
from . import core


class FixedPairs:
    def __init__(self, case): self.case=case; self.calls=0
    def draw(self):
        if self.calls >= 3: raise ValueError('Three logical updates only')
        self.calls += 1
        return [(0, t) for t in self.case['anchors']]
    def state(self): return dict(case_id=self.case['case_id'], calls=self.calls)
    def restore(self, value):
        if value['case_id'] != self.case['case_id'] or type(value['calls']) is not int or not 0 <= value['calls'] <= 3:
            raise ValueError('Sampler identity/cursor drift')
        self.calls=value['calls']


def batch_hash(batch):
    import hashlib
    h=hashlib.sha256()
    for k, v in sorted(batch.items()):
        if hasattr(v, 'detach'): v=v.detach().cpu().numpy()
        h.update(k.encode());h.update(str(v.dtype).encode());h.update(str(v.shape).encode());h.update(v.tobytes())
    return h.hexdigest()


def inputs(root):
    root=Path(root).resolve(); c=read(root/'CASE.json')
    if c['case_id'] != digest({k:v for k,v in c.items() if k != 'case_id'}): raise ValueError('Case drift')
    if c['scope'] != 'MX01_ENGINEERING_TWO_ARMS_3_PLUS_1_NOT_FORMAL': raise ValueError('Wrong scope')
    for a in c['assets']:
        p=inside(root,a['path'])
        if sha(p)!=a['sha256'] or p.stat().st_size!=a['bytes']: raise ValueError('Asset drift: '+a['path'])
    m=verify(root/'data'); row=m['episodes'][0]
    if len(m['episodes'])!=1 or row['root']!=2036103000 or not row['label_qualified'] or row['split']!='train':
        raise ValueError('Pinned real engineering episode required')
    if c['anchors'] != [1,56,111,112] or row['steps']!=113: raise ValueError('Fixed real pair windows required')
    ds=Dataset(root/'data',m,[row['id']]); sampler=FixedPairs(c)
    current,past=paired_numpy(ds,[(0,t) for t in c['anchors']])
    proof=dict(status='REAL_PAIR_INPUT_READY_MODEL_BOUNDARY',case_id=c['case_id'],root=row['root'],
        statistics_scope=m['statistics_scope'],current_sha256=batch_hash(current),past_observation_sha256=batch_hash(past),
        anchors=c['anchors'],past_anchors=[t-1 for t in c['anchors']],
        bc_valid_per_sample=(~current['action_is_pad']).sum(1).tolist(),
        pair_valid_per_sample=(~current['action_is_pad'][:,:15]).sum(1).tolist(),
        model_loads=0,optimizer_updates=0)
    return c,ds,sampler,proof


def paired_numpy(ds,indices):
    if any(not 1<=t<ds.rows[e]['steps'] for e,t in indices): raise ValueError('Past must remain in same episode')
    current=ds.batch_numpy(indices)
    past=ds.batch_numpy([(e,t-1) for e,t in indices])
    past={k:v for k,v in past.items() if k.startswith('observation.')}
    return current,past


def run(root,run_dir,arm,mode):
    c,ds,sampler,proof=inputs(root); root=Path(root).resolve(); run_dir=Path(run_dir).resolve()
    run_dir.mkdir(parents=True,exist_ok=True); out=run_dir/arm;out.mkdir(exist_ok=True)
    atomic(out/(mode+'_INPUT.json'),proof)
    if arm not in ('C0','C1') or mode not in ('A','B'): raise ValueError('Arm/process required')
    if mode=='B' and (not (out/'A_RESULT.json').is_file() or not (out/'step2.pt').is_file()):
        raise FileNotFoundError('Completed first process and full step2 required before model load')
    if (arm,mode)!=('C0','A') and not (run_dir/'ENGINEERING_THETA0.pt').is_file():
        raise FileNotFoundError('Exact engineering theta0 required before model load')
    import torch
    import inspect
    import importlib.metadata as md
    from research.pusht_act_pool_20261021.portable_unit import vendor_act as act,state
    if not torch.cuda.is_available(): raise RuntimeError('Hosted CUDA required; no local model fallback')
    from lerobot.policies.act import modeling_act
    platform=dict(torch=torch.__version__,cuda=torch.version.cuda,device=torch.cuda.get_device_name(0),
        lerobot=md.version('lerobot'),native_source_sha256=sha(inspect.getfile(modeling_act)))
    policy=act.make_model(c['seed'],root/'model_assets/config.json',root/'model_assets/resnet18-f37072fd.pth')
    core.configure(policy)
    initial=run_dir/'ENGINEERING_THETA0.pt'
    if not initial.exists():
        if (arm,mode)!=('C0','A'): raise FileNotFoundError('First C0 must save exact engineering theta0')
        state.save(initial,dict(model=policy.state_dict(),case_id=c['case_id'],scope=c['initialization']))
    init=torch.load(initial,map_location='cpu',weights_only=False)
    if init['case_id']!=c['case_id'] or init['scope']!=c['initialization']: raise ValueError('Initial source identity differs')
    policy.load_state_dict(init['model'],strict=True)
    import copy
    anchor=copy.deepcopy(policy);core.configure(anchor,anchor=True)
    theta0=state.fingerprint(init['model']);del init
    opt,sched=core.optimizer(policy)
    identity=digest(dict(case_id=c['case_id'],arm=arm,theta0=theta0,platform=platform))
    trainable=core.configure(policy)
    atomic(out/(mode+'_MODEL.json'),dict(platform=platform,theta0=theta0,trainable=trainable,
        anchor_sha256=state.fingerprint(anchor.state_dict()),optimizer_initial_state_entries=len(opt.state),
        native_forward='policy.model(observations_only),eval,z0',precision='fp32',AMP=False))
    frozen=lambda:state.fingerprint({n:v for n,v in policy.state_dict().items()
        if n not in trainable})
    fixed_before=frozen();anchor_before=state.fingerprint(anchor.state_dict())
    step=0
    if mode=='B':
        previous=read(out/'A_RESULT.json')
        if previous['pid']==os.getpid(): raise ValueError('Independent process required')
        v=torch.load(out/'step2.pt',map_location='cpu',weights_only=False)
        step=state.restore(v,policy,opt,sched,sampler,identity,platform)
        if step!=2 or sampler.calls!=2 or v['anchor_sha256']!=anchor_before: raise ValueError('Wrong step2/anchor')
        del v
    calls=dict(current_forward=0,anchor_forward=0,backward=0,optimizer_returned=0,zero_latent_verified=0)
    def event(key):
        calls[key]+=1
        with (out/(mode+'_CALLS.jsonl')).open('a') as stream:
            stream.write(json.dumps(dict(event=key,count=calls[key],pid=os.getpid(),utc=time.time()))+'\n');stream.flush();os.fsync(stream.fileno())
    opt.register_step_post_hook(lambda *args:event('optimizer_returned'))
    def check_z(module,args):
        if torch.count_nonzero(args[0]): raise ValueError('Native latent was not zero')
        event('zero_latent_verified')
    def forbid_posterior(*args): raise ValueError('CVAE posterior must never run')
    for model in (policy,anchor):
        model.model.encoder_latent_input_proj.register_forward_pre_hook(check_z)
        model.model.vae_encoder.register_forward_pre_hook(forbid_posterior)
    while step<3:
        indices=sampler.draw();x,y=paired_numpy(ds,indices)
        input_proof=dict(indices=[list(i) for i in indices],current=batch_hash(x),past=batch_hash(y))
        x={k:torch.from_numpy(v).cuda() for k,v in x.items()};y={k:torch.from_numpy(v).cuda() for k,v in y.items()}
        opt.zero_grad(set_to_none=True)
        event('current_forward');p=core.zero_latent_forward(policy,x)
        with torch.no_grad():
            event('anchor_forward');q=core.zero_latent_forward(anchor,y)
        loss,bc,pair=core.losses(p,q,x['action'],x['action_is_pad'],0. if arm=='C0' else .1)
        if not torch.isfinite(loss): raise FloatingPointError('Nonfinite loss')
        if arm=='C0':
            # Same graph scalar and exact prediction gradients; replay verifies resulting update.
            if loss is not bc: raise ValueError('Lambda0 must be exactly pureBC')
        before=state.fingerprint({n:p for n,p in policy.named_parameters() if p.requires_grad})
        event('backward');loss.backward()
        grads={n:p.grad for n,p in policy.named_parameters() if p.requires_grad and p.grad is not None}
        if not grads or not all(torch.isfinite(g).all() for g in grads.values()) or not any(torch.count_nonzero(g) for g in grads.values()):
            raise ValueError('Missing nonzero finite realACT gradients')
        if any(p.grad is not None for p in anchor.parameters()) or any(p.grad is not None for n,p in policy.named_parameters() if not p.requires_grad):
            raise ValueError('Frozen parameter received gradients')
        norm=torch.nn.utils.clip_grad_norm_(policy.parameters(),10.,error_if_nonfinite=True)
        opt.step();sched.step();torch.cuda.synchronize();step+=1
        physical=step if mode=='A' else step-2
        if calls!={'current_forward':physical,'anchor_forward':physical,'backward':physical,
                   'optimizer_returned':physical,'zero_latent_verified':2*physical}:
            raise ValueError('Actual forward/backward/optimizer/z0 call counts differ')
        after=state.fingerprint({n:p for n,p in policy.named_parameters() if p.requires_grad})
        if before==after or frozen()!=fixed_before or state.fingerprint(anchor.state_dict())!=anchor_before:
            raise ValueError('No learning update or frozen/anchor drift')
        metric=dict(step=step,input=input_proof,loss=float(loss.detach()),Lbc=float(bc.detach()),Lpair=float(pair.detach()),
            gradient_norm=float(norm),nonzero_gradient_tensors=sum(bool(torch.count_nonzero(g)) for g in grads.values()),
            frozen_unchanged=True,anchor_unchanged=True,calls=dict(calls))
        atomic(out/(mode+'_STEP_'+str(step)+'.json'),metric)
        if mode=='A' and step==2:
            v=state.payload(step,policy,opt,sched,sampler,identity,0.,platform)
            v.update(sampled_windows=step*4,anchor_sha256=anchor_before,anchor_file='../ENGINEERING_THETA0.pt',
                anchor_file_sha256=sha(initial),statistics_scope=proof['statistics_scope'],counts=dict(calls),case_id=c['case_id'])
            state.save(out/'step2.pt',v)
    v=dict(model=policy.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),sampler=sampler.state(),rng=state.rng())
    result=dict(pid=os.getpid(),identity=identity,theta0=theta0,step=step,calls=calls,
        fingerprints={k:state.fingerprint(val) for k,val in v.items()},third_step={k:v for k,v in metric.items() if k!='calls'},formal_updates=0)
    atomic(out/(mode+'_RESULT.json'),result)
    if mode=='B':
        expected=read(out/'A_RESULT.json')
        if expected['fingerprints']!=result['fingerprints'] or expected['third_step']!=result['third_step']:
            raise ValueError('Exact sameVM third-step replay differs; tolerance not adjustable')
        atomic(out/'REPLAY_PASS.json',dict(status='SAME_VM_EXACT_STEP3_PASS',actual_optimizer_updates=4,
            current_forward=4,anchor_forward=4,backward=4,formal_updates=0))


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['preflight','A','B','summary']);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--run',type=Path);p.add_argument('--arm',choices=['C0','C1']);a=p.parse_args()
    if a.mode=='preflight': print(json.dumps(inputs(a.root)[3]));return
    if a.mode=='summary':
        vals=[read(a.run/x/'REPLAY_PASS.json') for x in ('C0','C1')]
        r=[read(a.run/x/'A_RESULT.json') for x in ('C0','C1')]
        if r[0]['theta0']!=r[1]['theta0']: raise ValueError('Arm initialization differs')
        executed=[read(a.run/x/(mode+'_RESULT.json')) for x in ('C0','C1') for mode in ('A','B')]
        counts={k:sum(v['calls'][k] for v in executed) for k in executed[0]['calls']}
        if counts!={'current_forward':8,'anchor_forward':8,'backward':8,'optimizer_returned':8,'zero_latent_verified':16}:
            raise ValueError('Observed two-arm physical counts differ')
        value=dict(status='LOCAL_MINIMAL_LOOP_PASS_PENDING_PROVIDER_AND_RELEASE',actual_optimizer_updates=counts['optimizer_returned'],
            current_forward=counts['current_forward'],anchor_forward=counts['anchor_forward'],backward=counts['backward'],
            actual_call_counts=counts,model_loads=len(executed),model_instances=2*len(executed),
            formal_updates=0,native_rollouts=0,theta0=r[0]['theta0'],arms=vals)
        atomic(a.run/'FINAL.json',value);print(json.dumps(value));return
    run(a.root,a.run,a.arm,a.mode)


if __name__=='__main__': main()
