"""One prospective once/steady resource measurement; no formal campaign entry."""
from pathlib import Path
from collections import deque
import argparse
import hashlib
import json
import os
import sys
import time
import numpy as np
from . import journal
from research.outcome_refinement_20261018 import core

ROOT=Path(__file__).resolve().parents[2]
PLAN=ROOT/'plans/20261018_outcome_resource_measurement'
RUN=ROOT/'runs/outcome_resource_measurement_20261018'
OUT=ROOT/'reports/research_direction_20261018'


def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def atomic(p,obj):
    tmp=Path(str(p)+'.tmp')
    with tmp.open('w',encoding='utf8') as f:json.dump(obj,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)


def prepare():
    start=time.perf_counter()
    if RUN.exists() or PLAN.exists():raise FileExistsError('Preserve independent measurement identity')
    old=read(ROOT/'plans/20261018_outcome_refinement_qualification_recovery/CONTRACT.json')
    sources={}
    for name,h in old['source_manifest'].items():
        if Path(name)==ROOT/'scripts/run.ps1':continue
        if journal.sha(name)!=h:raise ValueError('Existing source/input drift: '+name)
        sources[name]=h
    for p in [*Path(__file__).parent.glob('*.py'),ROOT/'operations/outcome_resource/control.py',ROOT/'scripts/run.ps1',
              OUT/'RESOURCE_MEASUREMENT_REDESIGN.md',OUT/'REPLAY_STORAGE_FEASIBILITY.json']:
        sources[str(p)]=journal.sha(p)
    for p in ROOT.glob('*_OutcomeResourceMeasurement.bat'):sources[str(p)]=journal.sha(p)
    c=dict(authority='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016; Astra ADOPT_NEW_BOUNDED_RESOURCE_MEASUREMENT',
        scope='Independent new resource contract; old95.328s retained, not charged against old balance',
        activity_cap_s=600,persistent_bytes_cap=256*1024**2,
        source_manifest=sources,roots=dict(fresh=20271003,held=20271004),
        caps=dict(controls=120,queries=20,updates=30,constructor_probes=1),
        controls_each=60,priming_controls_each=12,block_controls=12,
        fixture_start_controls=4096,fixture_repeated_samples=4096,
        behavior='Actual core.Learner.act Bernoulli recipe n/20000; no BASEoverride',
        tail='At step59->60 nonterminal next query forbidden by20cap. Preserve pending record, no replay/TD target for this transition; tail update samples earlier complete fixture rows.',
        projection='Maximum of all8measured12control blocks; no component-time subtraction. Startup separately, full-capacity8MiBcheckpoint and journal-rebuild CPU costs conservatively included. Stage80%lines4320/720.',
        stop='Live worker pauses at12control block boundaries; explicit resume marker continues same resident objects. Crash is UNKNOWN, no restart/replay under one-probe ceiling.',
        formal_training=False,old_charge_s=95.328,preparation_charge_s=30.,
        preparation_charge_kind='Conservative nonmeasured source/static preparation charge; actual freeze/worker/audit wall separate',
        prepare_wall_s=time.perf_counter()-start)
    c['digest']=hashlib.sha256(json.dumps(c,sort_keys=True).encode()).hexdigest()
    PLAN.mkdir();RUN.mkdir();atomic(PLAN/'CONTRACT.json',c)
    atomic(RUN/'BUDGET.json',dict(status='PREPARED',contract_digest=c['digest'],spent_s=dict(preparation=30.+c['prepare_wall_s']),
        actual={k:0 for k in c['caps']},pending=None,session_open=None,completed=[]))
    print(json.dumps(dict(status='FROZEN_NEW_MEASUREMENT',digest=c['digest'],old_cost_retained_s=95.328)))


class Meter:
    def __init__(self):
        self.c=read(PLAN/'CONTRACT.json');self.state=read(RUN/'BUDGET.json');self.anchor=time.perf_counter()
        if self.state['status']!='PREPARED' or (RUN/'owner.json').exists():raise ValueError('No repeat of spent measurement')
        for p,h in self.c['source_manifest'].items():
            if journal.sha(p)!=h:raise ValueError('Frozen source/input changed: '+p)
        self.state.update(status='RUNNING',session_open=True);self.tick()
    def tick(self):
        now=time.perf_counter();self.state['spent_s']['preparation']+=now-self.anchor;self.anchor=now
        atomic(RUN/'BUDGET.json',self.state)
        if self.state['spent_s']['preparation']>=600:raise TimeoutError('Independent600s cap reached')
        if sum(p.stat().st_size for p in RUN.rglob('*') if p.is_file())>256*1024**2:raise OSError('Independent256MiB cap reached')
    def count(self,k,n=1):
        self.state['actual'][k]+=n
        if self.state['actual'][k]>self.c['caps'][k]:raise ValueError('Counter cap '+k)
    def pause_boundary(self):
        if not (RUN/'STOP').exists() and not (ROOT/'STOP').exists():return
        self.tick();self.state['status']='PAUSED_LIVE';atomic(RUN/'BUDGET.json',self.state)
        while not (RUN/'RESUME').exists() or (ROOT/'STOP').exists():time.sleep(.2)
        (RUN/'RESUME').unlink();(RUN/'STOP').unlink(missing_ok=True)
        self.anchor=time.perf_counter();self.state['status']='RUNNING';self.tick()


def measure(meter,storage):
    import torch
    from research import relative_geometry_aligned_20261018 as aligned
    from research.skill_recovery import common
    from spatial.backend import RealBackend
    from research.outcome_refinement_20261018.qualification import nested_equal
    from safetensors.numpy import load_file
    torch.set_num_threads(2);torch.backends.cudnn.allow_tf32=True;torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True)
    import lerobot.policies.diffusion.modeling_diffusion as module
    original=module.get_output_shape;server=None;backend=None;steps=[];blocks=[];cold=[];resets=[];commits=[]
    def counted(model,shape):meter.count('constructor_probes');return original(model,shape)
    module.get_output_shape=counted
    before=time.perf_counter()
    try:
        server=aligned.AlignedServer('task','spatial',6101,read(aligned.g.assets.OUT/'BACKBONE_ASSET_MANIFEST.json'))
        head=torch.load(ROOT/'runs/same_source_data_learning_20261018/control_6101_deployment.pt',map_location='cpu',weights_only=False)['head']
        server.head.load_state_dict(head);server.head.requires_grad_(False);server.head.eval()
        backend=RealBackend('cuda')  # shared worker lock and current capacity admission already held; no legacy duplicate guard
        torch.cuda.synchronize();cold.append(dict(component='base_world_once',wall_s=time.perf_counter()-before))
        ns=load_file(str(aligned.g.assets.ART/'policy_preprocessor_step_3_normalizer_processor.safetensors'))
        jl,jh=ns['observation.state.min'],ns['observation.state.max'];jw=np.where(jh-jl==0,np.float32(1e-8),jh-jl)
        lo,hi=server.stats.minimum,server.stats.maximum
        def joints(obs):return 2*(np.array([obs[n] for n in common.STATE_NAMES],np.float32)-jl)/jw-1
        for arm,seed in meter.c['roots'].items():
            before=time.perf_counter();learner=core.Learner('cuda');learner.controls=4096
            torch.cuda.synchronize();cold.append(dict(component=arm+'_learner_once',wall_s=time.perf_counter()-before))
            j=journal.Journal(RUN/arm,arm,lo,hi);replay=journal.IndexedReplay(j);learner.replay=replay
            before=time.perf_counter();obs=backend.reset(common.condition_for_cell('home'),seed);history=deque([obs,obs],maxlen=2)
            torch.cuda.synchronize();resets.append(time.perf_counter()-before)
            def query(step):
                meter.count('queries')
                with torch.inference_mode():
                    images,states=server.prepare_window(list(history));maps=server.backbone(images)
                    coord=server.readout[0](maps).reshape(1,4,32,2);x=aligned.g.features(coord,states.reshape(1,2,5),'control')
                    physical=server.stats.unnormalize(server.head(x).cpu().numpy())[0]
                token=x.cpu().numpy()[0]
                hashes=np.array([[list(hashlib.sha256(np.ascontiguousarray(frame[cam]).tobytes()).digest()) for cam in ('cam_top','cam_side')] for frame in history],np.uint8).reshape(4,32)
                q=j.add_query(token,physical,step,hashes)
                # Preserve actual existing render output consumed by every query, uncompressed and counted on disk.
                with (RUN/arm/f'query_{step:03d}_rgb.npy').open('xb') as f:np.save(f,np.stack([np.stack([frame[cam] for cam in ('cam_top','cam_side')]) for frame in history]),allow_pickle=False)
                return q
            before=time.perf_counter();qid=query(0);torch.cuda.synchronize()
            cold.append(dict(component=arm+'_initial_query_once_per_episode',wall_s=time.perf_counter()-before))
            arm_steps=[];block_start=None
            for step in range(60):
                torch.cuda.synchronize();start=time.perf_counter()
                if step%12==0:block_start=start
                q=j.queries[qid];base=q['chunks'][step%6];cur_joint=joints(obs)
                x=core.observation(q['token'],cur_joint,base,step%6,step,arm,lo,hi)
                t=time.perf_counter();proposed,u,enabled=learner.act(x);action,_=core.physical_action(base,u)
                torch.cuda.synchronize();act_s=time.perf_counter()-t
                meter.count('controls');t=time.perf_counter();next_obs,_,term,trunc,_=backend.env.step(action);history.append(next_obs)
                truth=backend.truth(next_obs);physical_s=time.perf_counter()-t
                if term or trunc or truth['dxy']<=.015 and truth['yaw_error_deg']<=5:
                    raise ValueError('Early success/termination invalidates fixed8blocks; no replacement or extension')
                nj=joints(next_obs);next_qid=qid;query_s=0.;pending=step==59
                if (step+1)%6==0 and not pending:
                    t=time.perf_counter();next_qid=query(step+1);torch.cuda.synchronize();query_s=time.perf_counter()-t
                t=time.perf_counter()
                if not pending:
                    reward,mask,terminated,truncated=core.reward_and_mask(False,step+1)
                    idx=j.append(query=qid,next_query=next_qid,joint=cur_joint,next_joint=nj,u=u,physical=action,proposed=proposed,
                                 reward=reward,mask=mask,step=step,active=enabled,terminated=terminated,truncated=truncated)
                    if not len(replay):replay.prime_fixture(idx)
                    replay.append(idx)
                else:
                    atomic(RUN/arm/'PENDING_TAIL.json',dict(step=59,next_step=60,physical_terminal=False,measurement_cut=True,
                        query=qid,next_query_required=60,committed=False,applied_u=u.tolist(),physical=action.tolist(),
                        next_joint=nj.tolist(),no_fake_terminal_mask=True))
                learner.controls+=1;replay_s=time.perf_counter()-t
                update_s=0.;batch_s=0.
                if core.update_due(learner.controls):
                    t=time.perf_counter();batch=learner.batch();torch.cuda.synchronize();batch_s=time.perf_counter()-t
                    t=time.perf_counter();meter.count('updates');learner.update(batch);torch.cuda.synchronize();update_s=time.perf_counter()-t
                torch.cuda.synchronize();wall=time.perf_counter()-start
                row=dict(arm=arm,step=step,wall_s=wall,actor_s=act_s,physics_render_s=physical_s,query_s=query_s,
                         replay_journal_s=replay_s,batch_transfer_s=batch_s,update_s=update_s,query_next=bool(query_s),
                         updated=bool(update_s),priming=step<12,pending_transition=pending,elapsed_control=learner.controls,
                         measured_wall_start=start,measured_wall_end=start+wall)
                # Timing sample persistence is part of the entire block wall; no subtraction.
                with (RUN/'STEP_TIMINGS.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(row)+'\n');f.flush();os.fsync(f.fileno())
                steps.append(row);arm_steps.append(row);obs=next_obs;qid=next_qid
                if step%12==11:
                    meter.tick()  # Include the real periodic ledger flush in the whole-block measurement.
                    torch.cuda.synchronize();block_wall=time.perf_counter()-block_start
                    block=dict(arm=arm,begin=step-11,end=step,wall_s=block_wall,priming=step<12)
                    blocks.append(block);atomic(RUN/'BLOCK_TIMINGS.json',blocks);meter.pause_boundary()
            assert learner.updates==15 and len(j.rows)==59 and len(j.queries)==10
            # Actual model/Adam/generator/index/prefix restoration without another model or forward.
            t=time.perf_counter();state=journal.compact_state(learner,replay);path=RUN/arm/'compact_final.pt'
            torch.save(state,path);journal.restore_compact(learner,replay,torch.load(path,map_location='cpu',weights_only=False))
            assert nested_equal(state,journal.compact_state(learner,replay))
            if path.stat().st_size>8*1024**2:raise ValueError('Actual compact state exceeds fixed8MiB generation bound')
            torch.cuda.synchronize();commits.append(time.perf_counter()-t)
            atomic(RUN/arm/'FIXTURE_ACCOUNTING.json',dict(real_complete_transitions=59,pending_tail=1,repeated_fixture_indices=4096,
                   logical_replay_indices=len(replay),fixture_control_offset=4096,actual_controls=60,isolated_update_bundles=15,
                   actor_calls=learner.actor_calls,critic_calls=learner.critic_calls,models_not_formal_policy=True,
                   state_roundtrip=True,journal_reference=j.reference()))
            j.close();meter.tick()
        measured=[b['wall_s'] for b in blocks if not b['priming']]
        assert len(measured)==8 and len(steps)==120
        once=sum(v['wall_s'] for v in cold if 'initial_query' not in v['component'])+sum(b['wall_s'] for b in blocks if b['priming'])
        initial_query=max(v['wall_s'] for v in cold if 'initial_query' in v['component'])
        episode_bound=max(resets)+initial_query+max(max(commits),storage['triple_checkpoint8MiB_write_s'])+storage['full_capacity_read_rehash_s']
        training=256*84*max(measured)+256*episode_bound+once
        evaluation=60*84*max(measured)+60*episode_bound+once
        audit=storage['audit_cost_bound_s']
        ok=training<=4320 and evaluation<=720 and audit<=240 and storage['storage_under1GiB']
        projection=dict(status='PASS_RESOURCE_ESTIMATE_ONLY' if ok else 'RESOURCE_SCREEN_FAIL',
            train_s=training,eval_s=evaluation,audit_s=audit,training_line_s=4320,evaluation_line_s=720,audit_line_s=240,
            maximum_complete_measured_block_s=max(measured),measured_blocks=8,once_only_and_priming_s=once,
            per_episode_reset_initial_query_checkpoint_rehash_bound_s=episode_bound,
            original_measurement_cost_retained_s=95.328,individual_timings_saved=True,
            full_capacity_checkpoint_bound='Three uncompressed8MiB generations measured; both arms and temporary peak analytically bounded; actual fixture state restored and checked<=8MiB',
            limitations='Only finite short prefixes measured. Eval conservatively uses update-bearing train blocks. Host contention and long-run data-dependent variation remain unknown; no formal run or method effectiveness follows.')
        atomic(RUN/'PROJECTION.json',projection);return projection
    finally:
        module.get_output_shape=original
        if backend is not None:backend.close()
        if server is not None:server.close()


def run():
    from research.skill_recovery.common import worker_session
    meter=Meter()
    try:
        with worker_session(RUN,stage='independent-outcome-resource-measurement',device='cuda'):
            from .storage_checks import run as check_storage
            storage=check_storage(RUN/'storage_fixture');atomic(RUN/'STORAGE_CHECKS.json',storage);meter.tick()
            projection=measure(meter,storage)
        meter.state.update(status='COMPLETE',session_open=None);meter.tick()
        atomic(RUN/'RESULT.json',dict(status='COMPLETE',contract_digest=meter.c['digest'],reading=projection['status'],
               formal_training=False,counters=meter.state['actual'],new_activity_s=meter.state['spent_s']['preparation'],
               old_cost_s=95.328,total_retained_activity_s=95.328+meter.state['spent_s']['preparation']))
    except BaseException as e:
        meter.state.update(status='INCOMPLETE',session_open=None)
        try:meter.tick()
        finally:atomic(RUN/'FAILED.json',dict(error=repr(e),preserved=True,no_automatic_retry=True))
        raise


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run','status','pause']);a=p.parse_args()
    if a.action=='prepare':prepare()
    elif a.action=='run':run()
    elif a.action=='pause':atomic(RUN/'STOP',dict(scope='outcome-resource-only',requested_unix=time.time()))
    else:print(json.dumps(read(RUN/'BUDGET.json') if (RUN/'BUDGET.json').exists() else dict(status='NOT_PREPARED'),indent=2))


if __name__=='__main__':main()
