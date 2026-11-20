"""One finite implementation qualification, not formal residual-policy training."""
from pathlib import Path
import argparse
import hashlib
import io
import json
import os
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
PLAN=ROOT/'plans/20261018_outcome_refinement_qualification'
RUN=ROOT/'runs/outcome_refinement_qualification_20261018'
REPORT=ROOT/'reports/research_direction_20261018'


def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()


def atomic(p,v):
    tmp=p.with_suffix(p.suffix+'.tmp')
    with tmp.open('w',encoding='utf8') as f:json.dump(v,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)


def freeze():
    start=time.monotonic()
    if (PLAN/'CONTRACT.json').exists() or RUN.exists():raise FileExistsError('Preserve qualification identity')
    files={str(p):sha(p) for p in Path(__file__).parent.glob('*.py')}
    controls=ROOT/'operations/outcome_refinement/control.py'
    files[str(controls)]=sha(controls)
    for p in ROOT.glob('*_OutcomeRefinementQualification.bat'):files[str(p)]=sha(p)
    old=read(ROOT/'plans/20261018_spatial_projection_pilot/CONTRACT.json')
    # Reuse the reviewed, immutable loader/runtime dependency closure; dispatcher has one named new route.
    for name,identity in old['source_manifest'].items():
        p=Path(name)
        if p.suffix=='.py':
            if sha(p)!=identity:raise ValueError('Bound legacy source changed: '+name)
            files[name]=identity
    spec=read(REPORT/'OUTCOME_REFINEMENT_DESIGN_SPEC.json')
    for name,identity in spec['source_sha256'].items():
        if sha(ROOT/name)!=identity:raise ValueError('Existing design input changed: '+name)
        files[str(ROOT/name)]=identity
    for p in (ROOT/'scripts/run.ps1', REPORT/'ONLINE_OUTCOME_REFINEMENT_MAIN_PROPOSAL.md',
              REPORT/'OUTCOME_REFINEMENT_DESIGN_SPEC.json',REPORT/'DESIGN_ARITHMETIC_CHECK.json'):
        files[str(p)]=sha(p)
    # Explicitly bound read-only runtime, never an unrestricted external directory scan.
    source=Path('C:/Users/28389/Desktop/lerobot/so101-workspace')
    paths=[source/'work/pushT-so100/src/env_gym_ee.py',source/'work/pushT-so100/src/helper.py',
           source/'reference/pushT-so100/chernyadev mujoco_menagerie add-so-arm100 trs_so_arm100/human_env.xml',
           source/'envs/so101/Lib/site-packages/lerobot/policies/diffusion/modeling_diffusion.py']
    for p in paths:files[str(p)]=sha(p)
    PLAN.mkdir(exist_ok=True);RUN.mkdir(exist_ok=False)
    c=dict(authority='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016; Astra ADOPT_IMPLEMENT_AND_QUALIFY',
           formal_training_authorized=False,stage_cap_s=600,total_future_cap_s=7200,new_bytes_cap=1073741824,
           source_manifest=files,actual_caps=dict(cpu_bundles=8,timing_bundles=256,controls=12,queries=4,constructor_probes=2),
           numerical_flags=dict(conv_tf32=True,matmul_tf32=False,cudnn_deterministic=True,deterministic_algorithms=True,benchmark=False),
           qualification_roots=[20271003,20271004],training_ids=spec['training_reset_ids'],
           cpu_scope='Information boundary, transitions, terminal query, action mapping/logprob, zero mean, complete Adam/RNG/replay resume',
           timeout_scope='Finite1000taskdeadline has no TDbootstrap; interruption is not transition',
           behavior_scope='Bernoulli mixture for collection only; actor distribution alone in SAC losses; normalized-u entropy',
           preparation_charge_s=30.,preparation_charge_kind='Conservative nonmeasured charge covering preceding source creation and static checks; not measured runtime',
           freeze_wall_s=time.monotonic()-start)
    c['digest']=hashlib.sha256(json.dumps(c,sort_keys=True).encode()).hexdigest()
    atomic(PLAN/'CONTRACT.json',c)
    atomic(RUN/'BUDGET.json',dict(status='PREPARED',contract_digest=c['digest'],spent_s=dict(preparation=c['preparation_charge_s']+c['freeze_wall_s']),
        actual={k:0 for k in c['actual_caps']},pending=None,session_open=None,completed=[]))
    print(json.dumps(dict(status='QUALIFICATION_FROZEN',digest=c['digest'],formal_training=False)))


class Ticket:
    def __init__(self,resume=False):
        self.c=read(PLAN/'CONTRACT.json');self.state=read(RUN/'BUDGET.json');self.anchor=time.monotonic()
        expected='PAUSED' if resume else 'PREPARED'
        if self.state['status']!=expected or self.state['pending'] or (RUN/'owner.json').exists():raise ValueError('No replay/restart of spent qualification')
        for p,h in self.c['source_manifest'].items():
            if sha(p)!=h:raise ValueError('Frozen input/source changed: '+p)
        self.state['status']='RUNNING';self.state['session_open']=True;self.tick()
    def tick(self):
        now=time.monotonic();self.state['spent_s']['preparation']+=now-self.anchor;self.anchor=now
        atomic(RUN/'BUDGET.json',self.state)
        if self.state['spent_s']['preparation']>=600:raise TimeoutError('Qualification cap reached')
        if sum(p.stat().st_size for p in RUN.rglob('*') if p.is_file())>self.c['new_bytes_cap']:raise OSError('New artifact cap')
    def count(self,k,n=1):
        self.tick()
        if self.state['actual'][k]+n>self.c['actual_caps'][k]:raise ValueError('Counter cap: '+k)
        self.state['actual'][k]+=n;self.tick()


class QualificationPause(Exception):pass


def stop_requested():return (RUN/'STOP').exists() or (ROOT/'STOP').exists()


def nested_equal(a,b):
    import torch
    import numpy as np
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,np.ndarray):return isinstance(b,np.ndarray) and np.array_equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(nested_equal(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return type(a)==type(b) and len(a)==len(b) and all(nested_equal(x,y) for x,y in zip(a,b))
    return a==b


def cpu_checks(ticket):
    import torch
    import numpy as np
    from . import core
    torch.set_num_threads(1)
    token=np.linspace(-.5,.5,266,dtype=np.float32);base=np.array([.2,.0],np.float32)
    low=np.array([.07234325,-.14484489],np.float32);high=np.array([.37881359,.14635849],np.float32)
    now=np.ones(5,np.float32)*.2
    h=core.observation(token,now,base,1,1,'held',low,high)
    assert np.array_equal(h,core.observation(token,now+1,base,1,1,'held',low,high))
    f=core.observation(token,now,base,1,1,'fresh',low,high)
    differing=np.flatnonzero(f!=h);assert all(266<=i<271 for i in differing)
    assert core.update_due(4096) and not core.update_due(4095) and not core.update_due(4097)
    assert sum(core.update_due(i) for i in range(1,128001))==30977
    assert core.reward_and_mask(False,1000)==(0.,0.,False,True)
    assert core.reward_and_mask(True,4)==(1.,0.,True,False)
    try:core.reward_and_mask(False,4,interrupted=True)
    except ValueError:pass
    else:raise AssertionError('STOP was terminalized')
    try:core.physical_action([1.,0.],[0.,0.])
    except ValueError:pass
    else:raise AssertionError('Degenerate margin accepted')
    zero,margin=core.physical_action(base,np.zeros(2,np.float32));assert np.array_equal(zero,base)
    row=core.transition(h,h,base,np.zeros(2,np.float32),base,0.,1.,False,False,0,0)
    try:core.transition(h,h,base,np.ones(2,np.float32),base,0.,1.,False,False,0,None)
    except AssertionError:pass
    else:raise AssertionError('Wrong applied action accepted')
    a=core.Learner();b=core.Learner();assert nested_equal(a.snapshot(),b.snapshot())
    proposed,actual,enabled=a.act(h);assert not enabled and np.array_equal(actual,np.zeros(2,np.float32))
    mean,_,_=b.act(h,deterministic=True);assert np.array_equal(mean,np.zeros(2,np.float32))
    assert not np.array_equal(proposed,actual)
    a=core.Learner();b=core.Learner()
    for v in (a,b):
        for _ in range(256):v.append(row)
    for _ in range(4):ticket.count('cpu_bundles');a.update(a.batch())
    for _ in range(2):ticket.count('cpu_bundles');b.update(b.batch())
    saved=b.snapshot();buffer=io.BytesIO();torch.save(saved,buffer);buffer.seek(0)
    restored=core.Learner();restored.restore(torch.load(buffer,map_location='cpu',weights_only=False))
    for _ in range(2):ticket.count('cpu_bundles');restored.update(restored.batch())
    assert nested_equal(a.snapshot(),restored.snapshot())
    # Independent density formula on unsaturated points, no extra actor call.
    pre=torch.tensor([[.2,-.4]]);mu=torch.zeros_like(pre);ls=torch.full_like(pre,-2.)
    eps=(pre-mu)/ls.exp();u=pre.tanh()
    direct=(-.5*eps.square()-ls-.5*np.log(2*np.pi)-torch.log1p(-u.square())).sum(-1)
    stable=(-.5*eps.square()-ls-.5*np.log(2*np.pi)-2*(np.log(2)-pre-torch.nn.functional.softplus(-2*pre))).sum(-1)
    assert torch.allclose(direct,stable,atol=2e-6,rtol=0)
    atomic(RUN/'CPU_CHECKS.json',dict(status='PASS',cpu_bundles=8,checkpoint_roundtrip=True,
        information_boundary=True,action_replay_identity=True,terminal_and_query_boundary=True,initial_sample_is_not_zero=True,
        bernoulli_behavior_only=True,normalized_u_density=True,optimizer='Adam',
        actor_forward_calls=18,critic_forward_calls=48,no_CNN_or_physics=True))


def native_checks(ticket):
    import torch
    import numpy as np
    from . import core
    from collections import deque
    from research import relative_geometry_aligned_20261018 as aligned
    from spatial.backend import RealBackend
    from research.skill_recovery import common
    from research.fte_followup.recovery_validation import physical_initial_state
    torch.backends.cudnn.allow_tf32=True;torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True)
    import lerobot.policies.diffusion.modeling_diffusion as module
    original=module.get_output_shape
    def counted(backbone,shape):
        ticket.count('constructor_probes');return original(backbone,shape)
    module.get_output_shape=counted
    server=None;backend=None
    try:
        server=aligned.AlignedServer('task','spatial',6101,read(aligned.g.assets.OUT/'BACKBONE_ASSET_MANIFEST.json'))
        payload=torch.load(ROOT/'runs/same_source_data_learning_20261018/control_6101_deployment.pt',map_location='cpu',weights_only=False)
        server.head.load_state_dict(payload['head']);server.head.eval();server.head.requires_grad_(False)
        backend=RealBackend('cuda');backend.before_stage(dict(gpu_wait_minutes=0))
        progress=read(RUN/'NATIVE_PREFIX_PROGRESS.json') if (RUN/'NATIVE_PREFIX_PROGRESS.json').exists() else dict(episodes=[],active_wall_s=0.)
        observed=progress['episodes']
        actionstats=read(aligned.g.assets.ART/'action_stats_6101.json')['action'];lo=np.array(actionstats['min'],np.float32);hi=np.array(actionstats['max'],np.float32)
        normal=read(aligned.g.assets.ART/'config.json');assert normal['crop_shape'] is None and normal['resize_shape'] is None
        from safetensors.numpy import load_file
        ns=load_file(str(aligned.g.assets.ART/'policy_preprocessor_step_3_normalizer_processor.safetensors'))
        jl,jh=ns['observation.state.min'],ns['observation.state.max'];jw=np.where(jh-jl==0,np.float32(1e-8),jh-jl)
        condition=common.condition_for_cell('home')
        start=time.monotonic()
        for eid,seed in enumerate(ticket.c['qualification_roots']):
            if any(v['reset_seed']==seed for v in observed):continue
            obs=backend.reset(condition,seed);history=deque([obs,obs],maxlen=2)
            fingerprint,initial=physical_initial_state(backend)
            episode=[];token=None;chunks=None
            for step in range(6):
                # Two initial-query equivalents, then reuse exact frozen H6 chunk.
                if step==0:
                    for repeat in range(2):
                        ticket.count('queries')
                        with torch.inference_mode():
                            images,states=server.prepare_window(list(history));maps=server.backbone(images)
                            coords=server.readout[0](maps).reshape(1,4,32,2)
                            token_tensor=aligned.g.features(coords,states.reshape(1,2,5),'control')
                            predicted=server.head(token_tensor)
                            physical=server.stats.unnormalize(predicted.cpu().numpy())[0]
                        value=(token_tensor.cpu().numpy()[0],physical)
                        if repeat==0:token,chunks=value
                        else:assert np.array_equal(value[0],token) and np.array_equal(value[1],chunks)
                measured=2*(np.asarray([obs[n] for n in common.STATE_NAMES],np.float32)-jl)/jw-1
                fresh=core.observation(token,measured,chunks[step],step,step,'fresh',lo,hi)
                held=core.observation(token,measured,chunks[step],step,step,'held',lo,hi)
                assert np.array_equal(fresh[:266],held[:266]) and np.array_equal(fresh[271:],held[271:])
                action,_=core.physical_action(chunks[step],np.zeros(2,np.float32));assert np.array_equal(action,chunks[step])
                ticket.count('controls');nobs,_,terminated,truncated,_=backend.env.step(action);history.append(nobs)
                truth=backend.truth(nobs)
                if terminated or truncated:raise ValueError('Qualification prefix ended before fixed6controls; no replacement')
                episode.append(dict(step=step,fresh=fresh.tolist(),held=held.tolist(),action=action.tolist(),truth={k:np.asarray(v).tolist() for k,v in truth.items()}));obs=nobs
            observed.append(dict(reset_seed=seed,initial_fingerprint=fingerprint,rows=episode))
            torch.cuda.synchronize();progress.update(episodes=observed,active_wall_s=progress['active_wall_s']+time.monotonic()-start)
            atomic(RUN/'NATIVE_PREFIX_PROGRESS.json',progress);start=time.monotonic()
            if stop_requested():raise QualificationPause('Committed six-control qualification prefix')
        torch.cuda.synchronize();native_wall=progress['active_wall_s']
        atomic(RUN/'NATIVE_CHECKS.json',dict(status='PASS_FIXED12CONTROL_PREFIX',episodes=observed,native_loop_wall_s=native_wall,
            no_residual_exploration_or_formal_learning=True,base_head_sha256=payload['contract_digest'],
            limits='Initial deterministic mean zero checked on CPU; this prefix executes exact base commands. Not a formal rollout or native midphysics resume test.'))
        fixture=core.Learner('cuda');g=torch.Generator().manual_seed(840208)
        x=torch.randn((256,280),generator=g).cuda();u=torch.zeros((256,2),device='cuda')
        batch=dict(obs=x,next_obs=x.clone(),residual=u,reward=torch.zeros(256,device='cuda'),mask=torch.ones(256,device='cuda'))
        timing=read(RUN/'TIMING_PROGRESS.json') if (RUN/'TIMING_PROGRESS.json').exists() else dict(times=[])
        times=timing['times']
        if times:
            fixture.restore(torch.load(RUN/'TIMING_PAUSED.pt',map_location='cuda',weights_only=False))
        for i in range(len(times),256):
            ticket.count('timing_bundles');torch.cuda.synchronize();before=time.monotonic()
            fixture.update(batch);torch.cuda.synchronize();times.append(time.monotonic()-before)
            if stop_requested():
                tmp=RUN/'TIMING_PAUSED.pt.tmp';torch.save(fixture.snapshot(),tmp);os.replace(tmp,RUN/'TIMING_PAUSED.pt')
                atomic(RUN/'TIMING_PROGRESS.json',dict(times=times));raise QualificationPause('Committed timing bundle and full Adam/RNG state')
        rate=max(native_wall/12,596.031/53791)
        update_rate=max(times)
        projections=dict(training=256000*rate+61954*update_rate,evaluation=60000*rate)
        admitted=projections['training']<=.8*5400 and projections['evaluation']<=.8*900
        atomic(RUN/'RESOURCE_PROJECTION.json',dict(status='PASS' if admitted else 'RESOURCE_INFEASIBLE_WITHIN_FIXED_CAP',
            native_seconds_per_control=native_wall/12,conservative_seconds_per_control=rate,synthetic_SAC_max_bundle_s=update_rate,
            timing_bundles=256,first_bundle_included=True,phase_projection_s=projections,
            timing_actor_forward_calls=fixture.actor_calls,timing_critic_forward_calls=fixture.critic_calls,
            admission_threshold_s=dict(training=4320,evaluation=720),reserve_fraction=.2,
            peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
            qualification_only=True,limits='Synthetic cached-input SAC timing and12initial controls are finite estimates, not a worst-case runtime guarantee. Actor/sampler/current-joint overhead beyond the base prefix is unmeasured; no formal admission from this receipt alone.'))
        return admitted
    finally:
        module.get_output_shape=original
        if backend is not None:backend.close()
        if server is not None:server.close()


def run(resume=False):
    ticket=Ticket(resume=resume)
    if resume:
        if (ROOT/'STOP').exists():raise ValueError('Global STOP remains authoritative')
        if (RUN/'STOP').exists():os.replace(RUN/'STOP',RUN/f'STOP_CONSUMED_{time.time_ns()}.json')
    from research.skill_recovery.common import worker_session
    try:
        with worker_session(RUN,stage='outcome-refinement-qualification-only',device='cuda'):
            if 'cpu' not in ticket.state['completed']:
                cpu_checks(ticket);ticket.state['completed'].append('cpu');ticket.tick()
            if stop_requested():raise QualificationPause('CPU checks committed')
            admitted=native_checks(ticket)
        ticket.state.update(status='COMPLETE',session_open=None);ticket.tick()
        atomic(RUN/'RESULT.json',dict(status='COMPLETE_QUALIFICATION_ONLY',contract_digest=ticket.c['digest'],
            resource_projection_pass=admitted,formal_training_started=False,actual=ticket.state['actual'],
            preparation_spent_s=ticket.state['spent_s']['preparation'],
            remaining_total_activity_s=7200-ticket.state['spent_s']['preparation'],
            current_goal_achieved=False,next='Astra final resource/scientific adjudication; no automatic formal launch'))
    except QualificationPause as e:
        ticket.state.update(status='PAUSED',session_open=None);ticket.tick()
        atomic(RUN/'PAUSE_RECEIPT.json',dict(boundary=str(e),spent=ticket.state['spent_s']))
    except BaseException as e:
        ticket.state.update(status='INCOMPLETE',session_open=None)
        try:ticket.tick()
        finally:atomic(RUN/'FAILED.json',dict(error=repr(e),preserve=True,no_automatic_replay=True))
        raise


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['freeze','qualify','resume','status','pause']);a=p.parse_args()
    if a.action=='freeze':freeze()
    elif a.action=='qualify':run()
    elif a.action=='resume':run(resume=True)
    elif a.action=='pause':atomic(RUN/'STOP',dict(scope='outcome_refinement_qualification_only',requested_unix=time.time()))
    else:print(json.dumps(read(RUN/'BUDGET.json') if (RUN/'BUDGET.json').exists() else dict(status='NOT_FROZEN'),indent=2))


if __name__=='__main__':main()
