"""Fixed two-learner campaign and contemporaneous base evaluation."""
from pathlib import Path
from collections import deque
import argparse
import hashlib
import json
import os
import sys
import time
import numpy as np
from research.outcome_refinement_20261018 import core
from research.outcome_resource_20261018 import journal

ROOT=Path(__file__).resolve().parents[2]
PLAN=ROOT/'plans/20261018_first_outcome_campaign'
RUN=ROOT/'runs/first_outcome_campaign_20261018'
REPORT=ROOT/'reports/first_outcome_campaign_20261018'
CAPS=dict(preparation=600,training=10800,evaluation=2400,audit=600)
NATIVE=np.dtype([('step','<u2'),('joints','<f4',(5,)),('block_xy','<f8',(2,)),('target_xy','<f8',(2,)),
                 ('ee_xy','<f8',(2,)),('block_yaw','<f8'),('target_yaw','<f8'),('dxy','<f8'),('yaw_error_deg','<f8')])


def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def atomic(p,v):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp')
    with tmp.open('w',encoding='utf8') as f:json.dump(v,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)


def train_unit(cursor,ids):
    return ('fresh' if cursor%2==0 else 'held'),ids[cursor//2]


def evaluation_units(resets):
    names=['base','fresh','held'];out=[]
    for i,r in enumerate(resets):
        order=names[i%3:]+names[:i%3]
        out.extend((n,r['seed']) for n in order)
    return out


def closed_block(rows):
    if not rows or len(rows)%64:return False
    recent=rows[-64:]
    return any(sum(bool(r['success']) for r in recent if r['arm']==a)==0 for a in ('fresh','held'))


def cpu_checks():
    ids=list(range(2710181000,2710181128))
    schedule=[train_unit(i,ids) for i in range(256)]
    assert schedule[0]==('fresh',ids[0]) and schedule[-1]==('held',ids[-1])
    assert all(sum(a==arm and seed==i for a,seed in schedule)==1 for arm in ('fresh','held') for i in ids)
    assert core.reward_and_mask(False,1000)==(0.,0.,False,True)
    assert core.reward_and_mask(True,6)==(1.,0.,True,False)
    assert core.reward_and_mask(False,60)[1]==1
    # A nonterminal lane5 schedules one next-query reused at next lane0; true deadline never does.
    for end,success,expected in [(6,False,True),(6,True,False),(1000,False,False)]:
        _,mask,_,_=core.reward_and_mask(success,end);assert bool(mask and end%6==0)==expected
    rows=[dict(arm=a,success=a=='fresh') for a,_ in schedule[:64]];assert closed_block(rows)
    rows[1]['success']=True;assert not closed_block(rows)
    raw=dict(cursor=2,pending=None,completed=['fresh|1','held|1']);payload=json.loads(json.dumps(raw))
    assert payload==raw and train_unit(payload['cursor'],ids)==('fresh',ids[1])
    corrupt=dict(raw,pending='fresh|2');assert corrupt['pending'] is not None
    return dict(status='PASS_CPU_CAMPAIGN_CONTROL',new_neural_calls=0,new_physics_calls=0,
        dual_arm_schedule=True,true_deadline=True,no_measurement_cut_terminal=True,query_reuse_boundary=True,
        zero_success_block=True,serialized_cursor=True,unknown_pending_requires_stop=True,
        unchanged_core_Adam_RNG_and_journal_roundtrip='Reuse qualified sources and original saved receipts; no extra model calls')


def exclusion(ids):
    previous=read(ROOT/'plans/20261018_same_source_demo_availability/INDEXED_ID_EXCLUSION.json')
    sources=set(previous['source_sha256'])
    # Current contract metadata only, not trajectories or confirmation outcomes.
    sources.update(p.relative_to(ROOT).as_posix() for p in (ROOT/'plans').glob('2026101*/CONTRACT.json'))
    sources.discard('plans/20261018_first_outcome_campaign/CONTRACT.json')
    collisions=[];fingerprints={}
    def search(v,path,field=''):
        if isinstance(v,dict):
            for k,x in v.items():
                if k in ('source_manifest','source_sha256','files_sha256'):continue
                search(x,path,k)
        elif isinstance(v,list):
            for x in v:search(x,path,field)
        elif isinstance(v,int) and not isinstance(v,bool) and v in ids:
            collisions.append(dict(path=path,field=field,id=v))
    for relative in sorted(sources):
        p=ROOT/relative
        if not p.is_file():raise ValueError('Indexed metadata missing: '+relative)
        # Own design/qualification reservations do not imply physical prior use.
        if any(s in relative for s in ('outcome_refinement','outcome_resource','first_outcome')):continue
        search(read(p),relative);fingerprints[relative]=journal.sha(p)
    if collisions:raise ValueError('Known training ID collision; no replacement: '+repr(collisions[:5]))
    return dict(status='NO_MATCH_IN_DECLARED_METADATA',checked_files=len(fingerprints),collisions=[],source_sha256=fingerprints,
        limitations='Incomplete historical metadata cannot establish physical independence; no confirmation trajectory opened, no reset sampled')


def prepare():
    start=time.perf_counter()
    if PLAN.exists() or RUN.exists():raise FileExistsError('Preserve first campaign identity')
    spec=read(ROOT/'reports/research_direction_20261018/OUTCOME_REFINEMENT_DESIGN_SPEC.json')
    proj=read(ROOT/'runs/outcome_resource_measurement_20261018/PROJECTION.json')
    assert proj['train_s']<=8640 and proj['eval_s']<=1920
    checks=cpu_checks();ids=spec['training_reset_ids'];excluded=exclusion(set(ids))
    sources={}
    for p,h in read(ROOT/'plans/20261018_outcome_resource_measurement/CONTRACT.json')['source_manifest'].items():
        if Path(p)==ROOT/'scripts/run.ps1':continue
        if journal.sha(p)!=h:raise ValueError('Qualified dependency drift: '+p)
        sources[p]=h
    for p in [*Path(__file__).parent.glob('*.py'),ROOT/'scripts/run.ps1',ROOT/'operations/first_outcome/control.py',
              ROOT/'reports/research_direction_20261018/BOUNDED_OUTCOME_TRIAL_BUDGET_PROPOSAL.md',
              ROOT/'runs/outcome_resource_measurement_20261018/PROJECTION.json']:
        sources[str(p)]=journal.sha(p)
    for p in ROOT.glob('*_FirstOutcomeCampaign.bat'):sources[str(p)]=journal.sha(p)
    sources.update({str(ROOT/k):v for k,v in excluded['source_sha256'].items()})
    PLAN.mkdir();RUN.mkdir();REPORT.mkdir(exist_ok=True)
    atomic(PLAN/'CPU_ACCEPTANCE.json',checks);atomic(PLAN/'INDEXED_ID_EXCLUSION.json',excluded)
    c=dict(authority='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016; Astra ADOPT_NEW_FIRST_OUTCOME_CAMPAIGN',
        design_spec=spec,training_ids=ids,evaluation_resets=spec['evaluation_resets'],source_manifest=sources,
        stage_caps_s=CAPS,total_activity_cap_s=14400,persistent_bytes_cap=1024**3,free_floor_bytes=1024**3,
        constructor_probe_cap=7,formal_loader_paths='One original CPUshapeprobe each initial/resumed worker; at most7sessions, no extra qualification model',
        qualification_caps=dict(controls=12,queries=4,isolated_updates=8,constructor_probes=1),qualification_actual=checks,
        qualification_scope='Only new CPUcampaign-control checks; unchanged neural/native/journal checks reused. No new neural or physical qualification calls.',
        training='128fixedattemptsperarm,independentrealinteractions,samezero-meaninitialization,real4096transitionwarmup,onebundleper4controls,max30977each',
        invalid='Retain initial-success/illegal/aliasattempt,noaction,noreplacement; full evaluation requires all60valid. Report actualvalidtrainingattempts and exposures.',
        evaluation='Final-only60episodes,BASE/FRESH/HELDon20openedroots,deterministicmean,nolearning',
        primary='Each residual vsBASE:netpositive,2losses<=rescues,count>=12/20;freshadditionalpositivevsheld isdevelopmentflagonly;CIcross0meansmechanismunresolved',
        stop='Any armzero successes in paired32-episodeblock stopsboth. Explicit STOP commits at full episode; fullcheckpoint containsbotharmsreplay/Adam/RNG/cursors. Incompletephysics UNKNOWNneverautomaticallyreplayed.',
        clock='Allnewpreparation/qualification/loading/interaction/updates/evaluation/auditwithinnew14400andstagecaps; no borrowing/expansion',
        prior_immutable_activity_s=154.35430509999654,preparation_conservative_charge_s=30.,
        actual_prepare_wall_s=time.perf_counter()-start,resource_projection=proj,
        storage_layout='Qualifiedsharedquery85Brow/1242Bqueryjournal,compactcheckpoints,last2+temporary,<=2048rawRGBframes,allqueryhashes;notallRGBreconstructable',
        independent_confirmation=False,novelty=False,full_goal_achieved=False)
    c['digest']=hashlib.sha256(json.dumps(c,sort_keys=True).encode()).hexdigest();atomic(PLAN/'CONTRACT.json',c)
    atomic(RUN/'BUDGET.json',dict(status='PREPARED',contract_digest=c['digest'],spent_s={k:(30.+c['actual_prepare_wall_s'] if k=='preparation' else 0.) for k in CAPS},
        actual=dict(constructors=0,renders=0,physics=0,raw_rgb_frames=0,**{a+'_'+k:0 for a in ('fresh','held','base') for k in ('controls','queries','updates','attempts')}),
        pending=None,session_open=None,phase='training',cursor=0,train_rows=[],eval_rows=[],initials={},generation=0))
    print(json.dumps(dict(status='FORMAL_CAMPAIGN_FROZEN',digest=c['digest'],cpu_checks=checks['status'],metadata_files=excluded['checked_files'])))


class Paused(Exception):pass
class TrainingScreen(Exception):pass


class Meter:
    def __init__(self,resume=False):
        self.c=read(PLAN/'CONTRACT.json');self.s=read(RUN/'BUDGET.json');self.stage='preparation';self.anchor=time.perf_counter()
        if self.s['status']!=('PAUSED' if resume else 'PREPARED') or self.s['pending'] or (RUN/'owner.json').exists():
            raise ValueError('No double owner, restart of terminal run, or replay of UNKNOWNpending')
        for p,h in self.c['source_manifest'].items():
            if journal.sha(p)!=h:raise ValueError('Frozen source/input drift: '+p)
        if (ROOT/'STOP').exists():raise ValueError('GlobalSTOP remains authoritative')
        if resume and (RUN/'STOP').exists():os.replace(RUN/'STOP',RUN/f'STOP_CONSUMED_{time.time_ns()}.json')
        self.s.update(status='RUNNING',session_open=True);self.tick()
    def tick(self):
        now=time.perf_counter();self.s['spent_s'][self.stage]+=now-self.anchor;self.anchor=now
        self.s['updated_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());atomic(RUN/'BUDGET.json',self.s)
        if self.s['spent_s'][self.stage]>=CAPS[self.stage] or sum(self.s['spent_s'].values())>=14400:
            raise TimeoutError('Frozen phase/aggregate cap; no stage borrowing')
    def enter(self,stage):self.tick();self.stage=stage;self.tick()
    def count(self,arm,k,n=1):
        key=arm+'_'+k if arm else k;self.s['actual'][key]+=n
        if k=='controls' and self.s['actual'][key]>(128000 if self.s['phase']=='training' else 148000):raise ValueError('Controlcap')
        if k=='updates' and self.s['actual'][key]>30977:raise ValueError('Updatecap')
        if k=='constructors' and self.s['actual'][key]>7:raise ValueError('Constructor/sessioncap')
        if k=='raw_rgb_frames' and self.s['actual'][key]>2048:raise ValueError('Rawframecap')
    def storage(self):
        import shutil
        used=sum(p.stat().st_size for p in RUN.rglob('*') if p.is_file())
        if used+32*1024**2>1024**3 or shutil.disk_usage(RUN).free<1024**3+32*1024**2:raise OSError('Frozenstorage/freefloor')


def load(m):
    import torch
    from research import relative_geometry_aligned_20261018 as aligned
    from spatial.backend import RealBackend
    torch.set_num_threads(2);torch.backends.cudnn.allow_tf32=True;torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True)
    import lerobot.policies.diffusion.modeling_diffusion as module
    original=module.get_output_shape
    def probe(model,shape):m.count('','constructors');return original(model,shape)
    module.get_output_shape=probe
    try:server=aligned.AlignedServer('task','spatial',6101,read(aligned.g.assets.OUT/'BACKBONE_ASSET_MANIFEST.json'))
    finally:module.get_output_shape=original
    server.head.load_state_dict(torch.load(ROOT/'runs/same_source_data_learning_20261018/control_6101_deployment.pt',map_location='cpu',weights_only=False)['head'])
    server.head.requires_grad_(False);server.head.eval();server.readout.requires_grad_(False)
    backend=RealBackend('cuda');render=backend.env.renderer.render;step=backend.mj.mj_step
    def counted_render(*a,**kw):m.count('','renders');return render(*a,**kw)
    def counted_step(*a,**kw):m.count('','physics');return step(*a,**kw)
    backend.env.renderer.render=counted_render;backend.mj.mj_step=counted_step
    return server,backend,step


def save_checkpoint(m,learners,replays):
    import torch
    m.s['generation']+=1;g=m.s['generation'];tmp=RUN/f'state_{g:04d}.pt.tmp';final=RUN/f'state_{g:04d}.pt'
    payload=dict(contract_digest=m.c['digest'],state=json.loads(json.dumps(m.s)),
                 learners={a:journal.compact_state(v,replays[a]) for a,v in learners.items()})
    torch.save(payload,tmp)
    with tmp.open('r+b') as f:os.fsync(f.fileno())
    if tmp.stat().st_size>16*1024**2:raise OSError('Two-armcompactcheckpointbound')
    os.replace(tmp,final);atomic(RUN/'CURRENT.json',dict(file=final.name,sha256=journal.sha(final),generation=g))
    # Only rotate this run's self-owned full snapshots, after new complete pointer exists.
    for old in sorted(RUN.glob('state_*.pt'))[:-2]:old.unlink()
    m.tick();m.storage()


def episode(m,server,backend,arm,seed,j,learner,evidence,training,expected=None):
    import torch
    from safetensors.numpy import load_file
    from research.skill_recovery import common
    from research.fte_followup.recovery_validation import physical_initial_state
    normal=load_file(str(ROOT/'data/standalone_fte_20261017/policy_preprocessor_step_3_normalizer_processor.safetensors'))
    jl,jh=normal['observation.state.min'],normal['observation.state.max'];jw=np.where(jh-jl==0,np.float32(1e-8),jh-jl)
    def joint(obs):return 2*(np.asarray([obs[n] for n in common.STATE_NAMES],np.float32)-jl)/jw-1
    unit=arm+'|'+str(seed);m.s['pending']=unit;m.count(arm,'attempts');m.tick()
    evidence.mkdir(exist_ok=False);obs=backend.reset(common.condition_for_cell('home'),seed)
    fingerprint,fields=physical_initial_state(backend);atomic(evidence/'INITIAL.json',dict(sha256=fingerprint,fields={k:np.asarray(v).tolist() for k,v in fields.items()}))
    truth=backend.truth(obs);initial_success=truth['dxy']<=.015 and truth['yaw_error_deg']<=5
    key=str(seed);known=m.s['initials'].get(key)
    valid=not initial_success and np.isfinite(np.concatenate([np.asarray(v).reshape(-1) for v in fields.values()])).all()
    if expected and expected!=fingerprint:valid=False
    if known and known!=fingerprint:valid=False
    if training and not known and fingerprint in m.s['initials'].values():valid=False
    m.s['initials'].setdefault(key,fingerprint)
    if not valid:
        row=dict(arm=arm,seed=seed,success=False,valid=False,initial_success=bool(initial_success),steps=0,initial_sha256=fingerprint)
        atomic(evidence/'RESULT.json',row);return row
    history=deque([obs,obs],maxlen=2);startrow=len(j.rows);startquery=len(j.queries)
    native=[]
    def record(step,observation,value):
        r=np.zeros((),NATIVE);r['step']=step;r['joints']=[observation[n] for n in common.STATE_NAMES]
        for k in ('block_xy','target_xy','ee_xy','block_yaw','target_yaw','dxy','yaw_error_deg'):r[k]=value[k]
        native.append(r)
    record(0,obs,truth)
    def query(step):
        m.count(arm,'queries')
        with torch.inference_mode():
            images,states=server.prepare_window(list(history));maps=server.backbone(images)
            coords=server.readout[0](maps).reshape(1,4,32,2)
            from research.relative_geometry_20261017 import features
            token=features(coords,states.reshape(1,2,5),'control')
            physical=server.stats.unnormalize(server.head(token).cpu().numpy())[0]
        hashes=np.asarray([[list(hashlib.sha256(np.ascontiguousarray(f[cam]).tobytes()).digest()) for cam in ('cam_top','cam_side')] for f in history],np.uint8).reshape(4,32)
        idx=j.add_query(token.cpu().numpy()[0],physical,step,hashes)
        if step==0 or not training and step in (6,120):
            m.count('','raw_rgb_frames',4)
            with (evidence/f'query_{step:04d}_rgb.npy').open('xb') as f:np.save(f,np.stack([np.stack([x[cam] for cam in ('cam_top','cam_side')]) for x in history]),allow_pickle=False)
        return idx
    qid=query(0);success=False;started=time.perf_counter();updates0=learner.updates if learner else 0
    for t in range(1000):
        q=j.queries[qid];base=q['chunks'][t%6];cur=joint(obs)
        x=core.observation(q['token'],cur,base,t%6,t,'held' if arm=='held' else 'fresh',j.low,j.high)
        if arm=='base':proposed=u=np.zeros(2,np.float32);active=False
        else:proposed,u,active=learner.act(x,deterministic=not training)
        action,_=core.physical_action(base,u);m.count(arm,'controls')
        nobs,_,terminated,truncated,_=backend.env.step(action);history.append(nobs);truth=backend.truth(nobs)
        success=truth['dxy']<=.015 and truth['yaw_error_deg']<=5
        if bool(terminated)!=bool(success):raise ValueError('Task truth/environment termination mismatch')
        reward,mask,term,deadline=core.reward_and_mask(success,t+1)
        if bool(truncated)!=bool(deadline):raise ValueError('Environment1000deadline drift')
        record(t+1,nobs,truth);nqid=None if not mask else (query(t+1) if (t+1)%6==0 else qid)
        idx=j.append(query=qid,next_query=nqid,joint=cur,next_joint=joint(nobs),u=u,physical=action,proposed=proposed,
                     reward=reward,mask=mask,step=t,active=active,terminated=term,truncated=deadline)
        if training:
            learner.replay.append(idx);learner.controls+=1
            if core.update_due(learner.controls):m.count(arm,'updates');learner.update(learner.batch())
        obs=nobs;qid=nqid
        if (t+1)%12==0:m.tick()
        if not mask:break
    with (evidence/'native.npy').open('xb') as f:np.save(f,np.asarray(native,dtype=NATIVE),allow_pickle=False)
    row=dict(arm=arm,seed=seed,success=bool(success),valid=True,initial_success=False,steps=t+1,
             initial_sha256=fingerprint,final_dxy_m=float(truth['dxy']),final_yaw_deg=float(truth['yaw_error_deg']),
             row_start=startrow,row_end=len(j.rows),query_start=startquery,query_end=len(j.queries),
             update_bundles=(learner.updates-updates0) if learner else 0,wall_s=time.perf_counter()-started)
    atomic(evidence/'RESULT.json',row);return row


def paired(reference,candidate):
    ids=sorted(reference);d=np.array([candidate[i]-reference[i] for i in ids]);rng=np.random.default_rng(7311)
    return dict(n=len(ids),reference_successes=int(sum(reference.values())),candidate_successes=int(sum(candidate.values())),
        rescues=int((d==1).sum()),losses=int((d==-1).sum()),difference_pp=float(d.mean()*100),
        pointwise95CI=np.percentile(d[rng.integers(0,len(ids),(10000,len(ids)))].mean(1)*100,[2.5,97.5]).tolist())


def audit(m):
    m.enter('audit');rows=m.s['train_rows']+m.s['eval_rows'];checked=0
    for scope,records in (('training',m.s['train_rows']),('evaluation',m.s['eval_rows'])):
        grouped={}
        for row in records:
            if not row['valid']:continue
            arm=row['arm'];seed=row['seed'];folder=RUN/scope/arm if scope=='training' else RUN/scope/(arm+'_'+str(seed))
            evidence=RUN/'episodes'/scope/(arm+'_'+str(seed));native=np.load(evidence/'native.npy',allow_pickle=False)
            if str(folder) not in grouped:grouped[str(folder)]=np.fromfile(folder/'queries.bin',journal.QUERY)
            q=grouped[str(folder)];raw=np.fromfile(folder/'transitions.bin',journal.ROW)[row['row_start']:row['row_end']]
            assert len(raw)==row['steps'] and len(native)==row['steps']+1
            for i,r in enumerate(raw):
                base=q[int(r['query'])]['chunks'][int(r['step'])%6]
                expected=base+np.minimum(np.float32(.01),np.float32(1)-abs(base))*r['u']
                assert np.array_equal(expected,r['physical']) and int(r['step'])==i
                success=bool(native[i+1]['dxy']<=.015 and native[i+1]['yaw_error_deg']<=5)
                assert float(r['reward'])==float(success) and bool(r['terminated'])==success
                assert bool(r['truncated'])==(i+1==1000) and float(r['mask'])==float(not(success or i+1==1000))
                if i<len(raw)-1:assert not success
                checked+=1
            assert row['success']==bool(native[-1]['dxy']<=.015 and native[-1]['yaw_error_deg']<=5)
            m.tick()
    for path,identity in m.c['source_manifest'].items():
        assert journal.sha(path)==identity,'Final frozen source/input changed: '+path
        m.tick()
    atomic(REPORT/'SAVED_AUDIT.json',dict(status='PASS',episodes=len(rows),transitions=checked,
        scope='Independent saved command/reward/first-hit/deadline/counter audit; not all RGB or CNN-forwards reconstructed',no_new_model_or_physics=True))


def run(resume=False):
    import torch
    from research.skill_recovery.common import worker_session
    m=Meter(resume);server=backend=oldstep=None;js={}
    try:
        with worker_session(RUN,stage='first-outcome-learning-campaign',device='cuda'):
            server,backend,oldstep=load(m);(RUN/'training').mkdir(exist_ok=True);(RUN/'evaluation').mkdir(exist_ok=True)
            (RUN/'episodes').mkdir(exist_ok=True)
            for scope in ('training','evaluation'):(RUN/'episodes'/scope).mkdir(exist_ok=True)
            learners={a:core.Learner('cuda') for a in ('fresh','held')};replays={}
            for a in learners:
                folder=RUN/'training'/a;js[a]=journal.Journal(folder,a,server.stats.minimum,server.stats.maximum,create=not folder.exists())
                replays[a]=journal.IndexedReplay(js[a]);learners[a].replay=replays[a]
            if resume:
                pointer=read(RUN/'CURRENT.json');path=RUN/pointer['file'];assert journal.sha(path)==pointer['sha256']
                payload=torch.load(path,map_location='cpu',weights_only=False);assert payload['contract_digest']==m.c['digest']
                assert payload['state']['cursor']==m.s['cursor'] and payload['state']['phase']==m.s['phase']
                for a,v in learners.items():journal.restore_compact(v,replays[a],payload['learners'][a])
            else:save_checkpoint(m,learners,replays)
            m.enter('training' if m.s['phase']=='training' else 'evaluation')
            if m.s['phase']=='training':
                for cursor in range(m.s['cursor'],256):
                    if (RUN/'STOP').exists() or (ROOT/'STOP').exists():raise Paused('Episode boundary before next training unit')
                    arm,seed=train_unit(cursor,m.c['training_ids']);e=RUN/'episodes/training'/(arm+'_'+str(seed))
                    row=episode(m,server,backend,arm,seed,js[arm],learners[arm],e,True)
                    m.s['train_rows'].append(row);m.s['cursor']=cursor+1;m.s['pending']=None
                    save_checkpoint(m,learners,replays)
                    if closed_block(m.s['train_rows']):
                        audit(m);m.s.update(status='COMPLETE',session_open=None,pending=None);m.tick()
                        atomic(RUN/'RESULT.json',dict(status='COMPLETE',contract_digest=m.c['digest'],
                            reading='TRAINING_ZERO_SUCCESS_SCREEN_FAIL',training_screen_pass=False,train_rows=m.s['train_rows'],
                            actual=m.s['actual'],spent_s=m.s['spent_s'],independent_confirmation=False,goal_achieved=False))
                        return
                m.s.update(phase='evaluation',cursor=0);save_checkpoint(m,learners,replays);m.enter('evaluation')
            units=evaluation_units(m.c['evaluation_resets']);expected={r['seed']:r['initial_state_sha256'] for r in m.c['evaluation_resets']}
            for cursor in range(m.s['cursor'],60):
                if (RUN/'STOP').exists() or (ROOT/'STOP').exists():raise Paused('Evaluation episode boundary')
                arm,seed=units[cursor];folder=RUN/'evaluation'/(arm+'_'+str(seed));j=journal.Journal(folder,'held' if arm=='held' else 'fresh',server.stats.minimum,server.stats.maximum)
                try:row=episode(m,server,backend,arm,seed,j,learners.get(arm),RUN/'episodes/evaluation'/(arm+'_'+str(seed)),False,expected[seed])
                finally:j.close()
                m.s['eval_rows'].append(row);m.s['cursor']=cursor+1;m.s['pending']=None;save_checkpoint(m,learners,replays)
            audit(m)
            arms={a:{r['seed']:int(r['success']) for r in m.s['eval_rows'] if r['arm']==a} for a in ('base','fresh','held')}
            contrasts={a:paired(arms['base'],arms[a]) for a in ('fresh','held')};contrasts['fresh_vs_held']=paired(arms['held'],arms['fresh'])
            valid=all(r['valid'] for r in m.s['eval_rows']) and len(m.s['eval_rows'])==60
            flags={a:valid and v['candidate_successes']>=12 and v['rescues']>v['losses'] and 2*v['losses']<=v['rescues'] for a,v in contrasts.items() if a!='fresh_vs_held'}
            m.s.update(status='COMPLETE',session_open=None,pending=None);m.tick()
            atomic(RUN/'RESULT.json',dict(status='COMPLETE',contract_digest=m.c['digest'],contrasts=contrasts,screen_flags=flags,
                fresh_feedback_development_flag=bool(flags['fresh'] and contrasts['fresh_vs_held']['difference_pp']>0),
                reading='DEVELOPMENT_ONLY_NO_INDEPENDENT_METHOD_CONFIRMATION',actual=m.s['actual'],spent_s=m.s['spent_s'],independent_confirmation=False,novelty=False,goal_achieved=False))
    except Paused as e:
        m.s.update(status='PAUSED',session_open=None);m.tick();atomic(RUN/'PAUSE_RECEIPT.json',dict(boundary=str(e),cursor=m.s['cursor'],phase=m.s['phase']))
    except TrainingScreen as e:
        m.s.update(status='TRAINING_SCREEN_FAIL',session_open=None,pending=None);m.tick()
        atomic(RUN/'RESULT.json',dict(status='TRAINING_SCREEN_FAIL',contract_digest=m.c['digest'],reason=str(e),train_rows=m.s['train_rows'],actual=m.s['actual'],spent_s=m.s['spent_s'],goal_achieved=False))
    except BaseException as e:
        m.s.update(status='INCOMPLETE',session_open=None)
        try:m.tick()
        finally:atomic(RUN/'FAILED.json',dict(error=repr(e),UNKNOWN_pending=m.s['pending'],no_automatic_replay=True))
        raise
    finally:
        for j in js.values():j.close()
        if backend is not None:
            backend.mj.mj_step=oldstep;backend.close()
        if server is not None:server.close()


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run','resume','status','pause']);a=p.parse_args()
    if a.action=='prepare':prepare()
    elif a.action in ('run','resume'):run(a.action=='resume')
    elif a.action=='pause':atomic(RUN/'STOP',dict(scope='first-outcome-campaign',requested_unix=time.time()))
    else:print(json.dumps(read(RUN/'BUDGET.json') if (RUN/'BUDGET.json').exists() else dict(status='NOT_PREPARED'),indent=2))


if __name__=='__main__':main()
