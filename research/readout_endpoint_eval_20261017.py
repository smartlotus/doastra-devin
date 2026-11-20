"""Independent fixed-endpoint evaluation rebuild; never changes the old run."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import os
import io
import sys
import time
from datetime import datetime, timezone

ENTRY_MONOTONIC=time.monotonic()
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
RUN=ROOT/'runs/readout_endpoint_eval_rebuild_20261017'
PLAN=ROOT/'plans/20261017_readout_endpoint_eval_rebuild'
OLD=ROOT/'runs/readout_formal_pilot_20261017'
AUDIT=ROOT/'reports/readout_recovery_audit_20261017'
from research.readout_recovery_controls_20261017 import sha,verify_sources,require_storage,Incomplete,PauseRequested
from research.readout_recovery_20261017 import VerifiedServer
from research.skill_recovery.common import write_json

ZERO=dict(attempts=0,actions=0,queries=0,physics=0,renders=0)
CAPS=dict(attempts=162,actions=160024,queries=26724,physics=8001200,renders=320696)

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def now():return datetime.now(timezone.utc).isoformat()
def accepted_sources(c):
    mapping=dict(c['source_manifest'])
    for p in sorted((PLAN/'runtime_revisions').glob('*.json')):
        revision=read(p)
        if revision['contract_sha256']!=sha(PLAN/'CONTRACT.json'):raise ValueError('runtime revision contract')
        for path,item in revision['changes'].items():
            if mapping.get(path)!=item['old']:raise ValueError('runtime revision parent')
            mapping[path]=item['new']
        for path,h in revision.get('extra_sources',{}).items():
            if path in mapping and mapping[path]!=h:raise ValueError('extra dependency conflicts')
            mapping[path]=h
    return mapping

def admission_bundle(c):
    files={str(p.relative_to(PLAN)):sha(p) for folder in ('runtime_revisions','activity_adjustments') for p in sorted((PLAN/folder).glob('*.json'))}
    value=dict(contract_sha256=sha(PLAN/'CONTRACT.json'),resolved_sources=accepted_sources(c),revision_and_activity_files=files)
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def verify_approval(c,budget):
    review=read(PLAN/'CODE_REVIEW_ACCEPTANCE.json')
    if not review['accepted'] or review['source_sha256']!=sha(Path(__file__)) or review['admission_bundle_sha256']!=admission_bundle(c):raise ValueError('complete admitted source/revision/activity bundle changed')
    names={p.name for p in (PLAN/'activity_adjustments').glob('*.json')}
    required={'001_conservative_prelude.json','002_repair_verification.json'}
    if names!=required or not required.issubset(set(budget.state.get('applied_activity_adjustments',[]))) or budget.state['spent_s']['preparation']<1050.:raise ValueError('mandatory conservative preparation debit missing')

def admit_bytes(c,count):
    # Exact prospective new bytes; no duplicated fixed 32MiB claim of measured peak.
    return require_storage(storage_roots(),c['persistent_bytes'],c['free_floor_bytes'],count)

def storage_roots():
    return [RUN,PLAN,ROOT/'reports/readout_endpoint_eval_rebuild_20261017',
        ROOT/'webhelp/chatgpt_review/c021_endpoint_rebuild_review_20261017_v1',
        ROOT/'webhelp/chatgpt_review/c022_endpoint_rebuild_fix_review_20261017_v1',Path(__file__)]

def engineering_invariants(c,state):
    for m in c['engineering_models']:
        unit=state['units'].get('engineering|'+m['name'])
        if not unit or unit['status']!='COMMITTED':raise ValueError('missing engineering committed unit')
        row=unit['row'];n=row['steps']
        if not row['engineering'] or not row['valid'] or row['model']!=m['name'] or row['reset_seed']!=c['resets'][0]['seed'] or row['initial_state_sha256']!=c['resets'][0]['initial_state_sha256'] or not 0<n<=12:raise ValueError('engineering identity')
        if unit['actual']!=dict(attempts=1,actions=n,queries=math.ceil(n/6),physics=n*50,renders=n*2+4):raise ValueError('engineering counters')
    if any(u['status']=='RESERVED_UNKNOWN' for u in state['units'].values()):raise ValueError('unresolved engineering attempt')
    if not (RUN/'ENGINEERING_PAUSE_ACKNOWLEDGED.json').exists():raise ValueError('real pause/resume acknowledgement missing')

def write_episode(c,key,row,arrays,engineering):
    from research.skill_recovery.common import atomic_replace
    folder=RUN/'units'/('engineering' if engineering else 'evaluation');folder.mkdir(parents=True,exist_ok=True)
    stem=hashlib.sha256(key.encode()).hexdigest();data=folder/(stem+'.npz');receipt=folder/(stem+'.json')
    if data.exists() or receipt.exists():raise ValueError('write-once episode conflict')
    buffer=io.BytesIO();np.savez_compressed(buffer,**arrays);raw=buffer.getvalue()
    payload=dict(key=key,row=row,arrays_sha256=hashlib.sha256(raw).hexdigest());receipt_bytes=len(json.dumps(payload,ensure_ascii=False).encode())+1024
    admit_bytes(c,len(raw)+receipt_bytes)
    tmp=data.with_suffix('.npz.tmp')
    with tmp.open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    atomic_replace(tmp,data);write_json(receipt,payload)
def sources():
    import lerobot.policies.diffusion.modeling_diffusion as diffusion
    from spatial.core import source_files
    paths=[Path(__file__),ROOT/'research/readout_recovery_20261017.py',ROOT/'research/readout_recovery_controls_20261017.py',
        ROOT/'research/readout_full_cost_20261017.py',ROOT/'research/skill_recovery/teacher_feature_bridge.py',
        ROOT/'research/skill_recovery/rollout.py',ROOT/'research/skill_recovery/common.py',ROOT/'src/spatial/backend.py',
        ROOT/'src/spatial/core.py',ROOT/'src/spatial/runtime.py',ROOT/'research/fte_followup/recovery_validation.py',
        ROOT/'scripts/run.ps1',Path(diffusion.__file__),source_files()['env_source']/'env_gym_ee.py']
    paths += list((ROOT/'data/standalone_fte_20261017').glob('*.json'))
    paths += list((ROOT/'data/standalone_fte_20261017').glob('*.safetensors'))
    paths += [AUDIT/'BACKBONE_ASSET_MANIFEST.json',AUDIT/'NUMERICAL_IDENTITY.json']
    paths += list((AUDIT/'verified_backbones').glob('*.safetensors'))
    paths += list(OLD.glob('CONTRACT_FROZEN.json'))
    for ptr in (OLD/'models').glob('*/CHECKPOINT.json'):
        paths.extend([ptr,ptr.parent/read(ptr)['current']])
    # Include transitive local implementation and the original simulator assets.
    paths += list((ROOT/'research/skill_recovery').glob('*.py'))
    paths += list((ROOT/'research/fte_followup').glob('*.py'))
    paths += list(source_files()['xml'].parent.rglob('*.xml'))
    paths += list(source_files()['env_source'].glob('*.py'))
    return {str(p.resolve()):sha(p) for p in sorted(set(paths))}

def prepare():
    if (PLAN/'CONTRACT.json').exists():raise FileExistsError('preserve frozen rebuild contract')
    PLAN.mkdir(parents=True,exist_ok=True);RUN.mkdir(parents=True,exist_ok=True)
    resets_path=ROOT/'runs/p1_closeout_20261008/evaluation/final_states/RESETS_MATERIALIZED.json'
    resets=sorted(read(resets_path)['resets'],key=lambda x:x['seed'])[:20]
    models=[dict(origin=origin,kind=kind,seed=seed,name=f'{origin}_{kind}_seed{seed}') for origin in ('task','random42001') for kind in ('GAP','spatial') for seed in (6101,6102)]
    unit_order=[dict(id=f"{r['seed']}|{m['name']}",reset=r,model=m,actions_cap=1000) for r in resets for m in models]
    deps=sources();deps[str(resets_path)]=sha(resets_path)
    c=dict(schema='fixed-eight-endpoint-evaluation-rebuild-v1',authority='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016; Astra new budget adjudication 2026-10-17',
        execution_enabled=True,prior_run=str(OLD),old_STOP_retained=True,old_results_in_primary=False,training_allowed=False,
        stage_caps_s=dict(preparation=1200,evaluation=4800),total_activity_s=6000,persistent_bytes=2*1024**3,free_floor_bytes=1024**3,
        simultaneous_temp_reserve_bytes=32*1024**2,counter_caps=CAPS,substeps_per_action=50,
        unit_order=unit_order,models=models,resets=resets,engineering_models=[models[0],models[4]],engineering_actions_each=12,
        source_manifest=deps,analysis=dict(interaction='(TaskSpatial-TaskGAP)-(RandomSpatial-RandomGAP)',paired_seedwise=True,bootstrap_draws=10000,bootstrap_seed=7301,roots_resampled_jointly=True),
        pause_semantics='episode-safe boundary only; no claimed arbitrary simulator-state resume; UNKNOWN unit never automatically replayed',
        historical_cost=read(AUDIT/'BUDGET_RECONSTRUCTION.json'),scope='20 opened development roots, eight fixed saved endpoints; not historical training replication or independent confirmation',created_utc=now())
    write_json(PLAN/'CONTRACT.json',c)
    print(json.dumps(dict(status='CONTRACT_FROZEN',sha256=sha(PLAN/'CONTRACT.json'),formal_units=len(unit_order),engineering_units=2)))

class Budget:
    def __init__(self,c):
        self.c=c;self.file=RUN/'BUDGET.json';self.anchor=time.monotonic();self.stage=None
        self.state=read(self.file) if self.file.exists() else dict(contract_sha256=sha(PLAN/'CONTRACT.json'),spent_s=dict(preparation=0.,evaluation=0.),reserved=dict(ZERO),actual=dict(ZERO),units={},instances={},status='PREPARED')
        if self.state['contract_sha256']!=sha(PLAN/'CONTRACT.json'):raise ValueError('budget contract drift')
        for path in sorted((PLAN/'activity_adjustments').glob('*.json')):
            charge=read(path)
            if charge['contract_sha256']!=self.state['contract_sha256']:raise ValueError('activity adjustment contract drift')
            applied=self.state.setdefault('applied_activity_adjustments',[])
            if path.name not in applied:
                stage=charge['stage'];floor=charge['conservative_spent_floor_s']
                if floor<0:raise ValueError('negative activity charge')
                self.state['spent_s'][stage]=max(self.state['spent_s'][stage],floor);applied.append(path.name);self.save()
        if self.state.get('session_open'):
            # Unclean session: conservatively consume the whole uncommitted stage remainder; never silently reset time.
            prior_stage=self.state['session_open'];self.state['spent_s'][prior_stage]=c['stage_caps_s'][prior_stage]
            self.state['status']='INCOMPLETE_UNCLEAN_SESSION';self.state['session_open']=None
            self.save();raise Incomplete('unclean previous session; conservative stage time exhausted')
        if any(v['status']=='RESERVED_UNKNOWN' for v in self.state['units'].values()):
            self.state['status']='INCOMPLETE_UNKNOWN_ATTEMPT';self.save();raise Incomplete('uncommitted attempted unit remains UNKNOWN; no auto-retry')
    def save(self):write_json(self.file,self.state)
    def enter(self,stage):
        self.tick()  # Charge the previous interval to its actual stage before switching.
        self.stage=stage;self.state['session_open']=stage;self.state['status']='RUNNING';self.tick()
    def tick(self):
        current=time.monotonic()
        if self.stage:self.state['spent_s'][self.stage]+=max(0,current-self.anchor)
        self.anchor=current;self.save()
        if any(self.state['spent_s'][k]>=v for k,v in self.c['stage_caps_s'].items()) or sum(self.state['spent_s'].values())>=self.c['total_activity_s']:raise Incomplete('new stage or total activity cap')
        require_storage(storage_roots(),self.c['persistent_bytes'],self.c['free_floor_bytes'],self.c['simultaneous_temp_reserve_bytes'])
    def reserve(self,key,steps):
        if key in self.state['units']:raise ValueError('duplicate attempt')
        counts=dict(attempts=1,actions=steps,queries=math.ceil(steps/6),physics=steps*50,renders=steps*2+4)
        for k,n in counts.items():
            if self.state['reserved'][k]+n>self.c['counter_caps'][k]:raise Incomplete('counter cap '+k)
        for k,n in counts.items():self.state['reserved'][k]+=n
        self.state['units'][key]=dict(status='RESERVED_UNKNOWN',reservation=counts,actual=dict(ZERO));self.tick()
    def count(self,key,field,n=1):
        unit=self.state['units'][key]
        if unit['actual'][field]+n>unit['reservation'][field]:raise Incomplete('per-unit counter '+field)
        unit['actual'][field]+=n;self.state['actual'][field]+=n
    def close(self):
        try:self.tick()
        except BaseException:
            self.state['status']='INCOMPLETE_TERMINAL_BUDGET';self.state['session_open']=None;self.save();raise
        self.state['session_open']=None;self.save()

def stop_requested():
    return any(p.exists() for p in (ROOT/'STOP',RUN/'STOP',RUN/'ENGINEERING_PAUSE_REQUEST.json'))

class CountedBackend:
    def __init__(self,budget):
        from spatial.backend import RealBackend
        self.backend=RealBackend('cuda');self.budget=budget;self.key=None
        self.original_step=self.backend.env.step;self.original_reset=self.backend.env.reset
        self.original_render=self.backend.env.renderer.render;self.original_mj=self.backend.mj.mj_step
        if int(.1/self.backend.env.model.opt.timestep)!=50:raise ValueError('substep identity')
        def render(*args,**kwargs):
            if self.key is None:raise ValueError('unaccounted render')
            self.budget.count(self.key,'renders');return self.original_render(*args,**kwargs)
        def mjstep(model,data,*args,**kwargs):
            if model is not self.backend.env.model or data is not self.backend.env.data:raise ValueError('unaccounted simulator instance')
            self.budget.count(self.key,'physics');return self.original_mj(model,data,*args,**kwargs)
        def step(action):
            self.budget.count(self.key,'actions');return self.original_step(action)
        def reset(*args,**kwargs):
            self.budget.count(self.key,'attempts');return self.original_reset(*args,**kwargs)
        self.backend.env.renderer.render=render;self.backend.mj.mj_step=mjstep
        self.backend.env.step=step;self.backend.env.reset=reset
    def __getattr__(self,k):return getattr(self.backend,k)
    def close(self):
        self.backend.mj.mj_step=self.original_mj;self.backend.env.renderer.render=self.original_render
        self.backend.env.step=self.original_step;self.backend.env.reset=self.original_reset;self.backend.close()

class CountedServer:
    def __init__(self,server,budget,instance):self.server=server;self.budget=budget;self.instance=instance;self.key=None
    def chunk(self,window):
        self.budget.count(self.key,'queries');self.budget.tick()
        chunk=self.server.chunk(window)
        event=dict(episode=self.key,instance_id=self.instance,query_index=self.budget.state['units'][self.key]['actual']['queries'],action_offset=self.budget.state['units'][self.key]['actual']['actions'],physical_chunk=np.asarray(chunk).tolist())
        raw=(json.dumps(event,allow_nan=False)+'\n').encode()
        admit_bytes(self.budget.c,len(raw)+4096)
        with (RUN/'QUERY_EVENTS.jsonl').open('ab') as f:f.write(raw);f.flush();os.fsync(f.fileno())
        return chunk
    def synchronize(self):self.server.synchronize()
    def close(self):self.server.close()

def episode(c,budget,backend,server,unit,engineering=False):
    from research.skill_recovery import rollout,common
    from research.fte_followup.recovery_validation import ResetGuard
    if stop_requested():raise PauseRequested('STOP before engineering/formal reservation')
    key=unit['id'];limit=unit['actions_cap'];budget.reserve(key,limit);backend.key=key;server.key=key
    budget.state['units'][key]['instance_id']=server.instance;budget.save()
    guard=ResetGuard(backend,unit['reset']['initial_state_sha256'])
    row,arrays=rollout.trajectory(guard,server,condition=common.condition_for_cell('home'),reset_seed=unit['reset']['seed'],inference_seed=1000000+unit['reset']['seed'],mode='h6',horizon=6,executed_length=6,max_steps=limit,record_images=False)
    actual=budget.state['units'][key]['actual']
    expected=dict(attempts=1,actions=row['steps'],queries=row['generations'],physics=row['steps']*50,renders=row['steps']*2+4)
    if actual!=expected:raise ValueError(f'counter disagreement {actual} != {expected}')
    row.update(model=unit['model']['name'],engineering=engineering,instance_id=server.instance,initial_state_sha256=guard.fingerprint,teacher_queries=0)
    write_episode(c,key,row,arrays,engineering)
    budget.state['units'][key].update(status='COMMITTED',row=row)
    budget.tick()
    print(json.dumps(dict(unit=key,engineering=engineering,steps=row['steps'],success=row['success'],formal_done=sum(u['status']=='COMMITTED' and not u.get('row',{}).get('engineering',True) for u in budget.state['units'].values()))),flush=True)

def load_instances(c,budget):
    manifest=read(AUDIT/'BACKBONE_ASSET_MANIFEST.json');servers={}
    for m in c['models']:
        server=VerifiedServer(m['origin'],m['kind'],m['seed'],manifest)
        expected=next(r['identity'] for r in read(AUDIT/'NUMERICAL_IDENTITY.json')['checks'] if (r['origin'],r['readout'],r['seed'])==(m['origin'],m['kind'],m['seed']))
        if server.identity!=expected:raise ValueError('loaded endpoint identity differs from independently recorded reconstruction')
        instance=m['name']+'|'+str(time.time_ns());servers[m['name']]=CountedServer(server,budget,instance)
        budget.state['instances'][instance]=dict(model=m,identity=server.identity,created_utc=now())
        budget.tick()
    return servers

def run(mode):
    from research.skill_recovery.common import worker_session
    invocation_started=ENTRY_MONOTONIC;c=read(PLAN/'CONTRACT.json')
    budget=None;backend=None;servers={};provisional=None;failure=None
    if not (OLD/'STOP').exists():raise ValueError('old STOP must remain')
    with worker_session(RUN,stage='endpoint-evaluation-rebuild',device='cuda'):
        try:
            budget=Budget(c);budget.stage='preparation';budget.anchor=invocation_started
            budget.enter('preparation');verify_sources(accepted_sources(c));budget.tick()
            import importlib.metadata
            for package,version in read(AUDIT/'BACKBONE_ASSET_MANIFEST.json')['environment'].items():
                if importlib.metadata.version(package)!=version:raise ValueError('pinned runtime version changed: '+package)
            if stop_requested():raise PauseRequested('stop before allocating simulator')
            if mode!='engineering':verify_approval(c,budget)
            backend=CountedBackend(budget);servers=load_instances(c,budget)
            if mode=='engineering':
                for i,m in enumerate(c['engineering_models']):
                    key='engineering|'+m['name'];prior=budget.state['units'].get(key)
                    if prior and prior['status']=='COMMITTED':continue
                    u=dict(id=key,reset=c['resets'][0],model=m,actions_cap=12)
                    episode(c,budget,backend,servers[m['name']],u,True)
                    if i==0:
                        write_json(RUN/'ENGINEERING_PAUSE_REQUEST.json',dict(reason='bounded episode-safe STOP/resume integration check',utc=now()))
                        raise PauseRequested('engineering STOP observed after committed episode; request retained')
                engineering_invariants(c,budget.state)
            else:
                engineering_invariants(c,budget.state)
                verify_approval(c,budget)
                budget.enter('evaluation')
                for unit in c['unit_order']:
                    prior=budget.state['units'].get(unit['id'])
                    if prior and prior['status']=='COMMITTED':continue
                    if stop_requested():raise PauseRequested('episode boundary pause')
                    episode(c,budget,backend,servers[unit['model']['name']],unit)
                provisional=analyze(c,budget)
            budget.state['status']='ENGINEERING_COMPLETE' if mode=='engineering' else 'COMPLETE';budget.tick()
        except PauseRequested as e:
            if budget:budget.state['status']='PAUSED';budget.state['reason']=str(e)
            else:failure=e
        except BaseException as e:
            if budget:budget.state['status']='INCOMPLETE';budget.state['error']=f'{type(e).__name__}: {e}'
            failure=e
        finally:
            try:
                for server in servers.values():server.close()
                if backend:backend.close()
            except BaseException as e:
                failure=e
                if budget:budget.state['status']='INCOMPLETE_TEARDOWN'
            try:
                if budget:
                    # Conservative debit for the small terminal metadata publication tail.
                    if budget.state['status'] in ('COMPLETE','ENGINEERING_COMPLETE'):
                        budget.state['spent_s'][budget.stage]+=5.
                    budget.close()
            except BaseException as e:failure=e
            if budget is None:
                write_json(RUN/'STATUS.json',dict(status='INCOMPLETE',reason=f'{type(failure).__name__}: {failure}',updated_utc=now()))
                raise failure
            # Only publish authoritative acceptance after cleanup and durable ledger closure.
            if not failure and budget.state['status']=='ENGINEERING_COMPLETE':
                engineering_invariants(c,budget.state)
                write_json(RUN/'ENGINEERING_ACCEPTANCE_V2.json',dict(status='PASS',contract_sha256=sha(PLAN/'CONTRACT.json'),source_sha256=sha(Path(__file__)),terminal_budget_sha256=sha(RUN/'BUDGET.json'),episodes=2))
            if not failure and budget.state['status']=='COMPLETE' and provisional is not None:
                publication_start=time.monotonic()
                try:
                    provisional.update(status='COMPLETE',terminal_budget_sha256=sha(RUN/'BUDGET.json'),new_budget=budget.state)
                    admit_bytes(c,len(json.dumps(provisional).encode())+4096)
                    write_json(RUN/'RESULT.json',provisional)
                    if time.monotonic()-publication_start>5.:raise Incomplete('terminal publication exceeded conservatively charged5s tail')
                except BaseException as e:
                    candidate=RUN/'RESULT.json'
                    if candidate.exists():
                        preserved=RUN/('UNACCEPTED_RESULT_'+str(time.time_ns())+'.json')
                        if candidate.resolve().parent!=RUN.resolve() or preserved.resolve().parent!=RUN.resolve():raise ValueError('terminal path containment')
                        os.replace(candidate,preserved)
                    budget.state['status']='INCOMPLETE_PUBLICATION';budget.state['error']=str(e)
                    budget.state['spent_s'][budget.stage]+=max(0,time.monotonic()-publication_start-5.)
                    budget.save();failure=e
            write_json(RUN/'STATUS.json',dict(status=budget.state['status'],reason=budget.state.get('reason'),formal_committed=sum(u.get('row',{}).get('engineering') is False for u in budget.state['units'].values()),updated_utc=now()))
        if failure:raise failure

def resume_engineering():
    from research.skill_recovery.common import owner_alive
    if owner_alive(RUN):raise ValueError('worker still active')
    p=RUN/'ENGINEERING_PAUSE_REQUEST.json'
    if p.exists():
        target=RUN/'ENGINEERING_PAUSE_ACKNOWLEDGED.json'
        if target.exists():raise ValueError('duplicate pause acknowledgement')
        os.replace(p,target)  # Only the new test's internal request; never touches old STOP or user STOP.
    run('engineering')

def analyze(c,budget):
    rows=[u['row'] for u in budget.state['units'].values() if u['status']=='COMMITTED' and not u['row']['engineering']]
    if len(rows)!=160:raise Incomplete('missing formal unit')
    expected={(u['model']['name'],u['reset']['seed']):u['reset']['initial_state_sha256'] for u in c['unit_order']}
    keys=[(r['model'],r['reset_seed']) for r in rows]
    if len(set(keys))!=160 or set(keys)!=set(expected):raise Incomplete('Cartesian model/root coverage differs')
    for r in rows:
        key=(r['model'],r['reset_seed'])
        if not r['valid'] or r['initial_state_sha256']!=expected[key]:raise Incomplete('row validity/physical identity')
        unit=budget.state['units'][f"{r['reset_seed']}|{r['model']}"]
        if unit['actual']!=dict(attempts=1,actions=r['steps'],queries=r['generations'],physics=r['steps']*50,renders=r['steps']*2+4) or r['instance_id']!=unit['instance_id']:raise Incomplete('final counter/instance reconciliation')
        from research.skill_recovery.common import episode_unit
        saved=episode_unit(RUN,'evaluation',f"{r['reset_seed']}|{r['model']}")
        if saved is None or saved[0]!=r:raise Incomplete('final receipt/payload SHA verification')
    # Engineering v1 had no JSONL; only new formal queries belong to this verification.
    sequences={f"{r['reset_seed']}|{r['model']}":[] for r in rows}
    with (RUN/'QUERY_EVENTS.jsonl').open(encoding='utf8') as log:
        for line in log:
            event=json.loads(line)
            if event['episode'] not in sequences:raise Incomplete('unexpected query episode')
            sequences[event['episode']].append(event)
    for key,events in sequences.items():
        unit=budget.state['units'][key];row=unit['row']
        if len(events)!=row['generations']:raise Incomplete('query event count mismatch')
        for index,event in enumerate(events,1):
            chunk=np.asarray(event['physical_chunk'])
            if event['instance_id']!=row['instance_id'] or event['query_index']!=index or event['action_offset']!=(index-1)*6 or chunk.shape!=(6,2) or not np.isfinite(chunk).all():raise Incomplete('query event sequence/instance/shape mismatch')
    lookup={(r['model'],r['reset_seed']):int(r['success']) for r in rows};seeds=[r['seed'] for r in c['resets']];results={}
    for headseed in (6101,6102):
        vectors={m['name']:np.array([lookup[(m['name'],s)] for s in seeds]) for m in c['models'] if m['seed']==headseed}
        tg=vectors[f'task_GAP_seed{headseed}'];ts=vectors[f'task_spatial_seed{headseed}'];rg=vectors[f'random42001_GAP_seed{headseed}'];rs=vectors[f'random42001_spatial_seed{headseed}']
        d=(ts-tg)-(rs-rg);idx=np.random.default_rng(7301).integers(0,20,size=(10000,20));ci=np.quantile(d[idx].mean(axis=1),[.025,.975])*100
        results[str(headseed)]=dict(successes={k:int(v.sum()) for k,v in vectors.items()},denominator_per_model=20,task_spatial_minus_gap_pp=float((ts-tg).mean()*100),random_spatial_minus_gap_pp=float((rs-rg).mean()*100),interaction_pp=float(d.mean()*100),root_bootstrap95_pp=ci.tolist(),paired_gains_losses=dict(task=dict(gains=int(((ts==1)&(tg==0)).sum()),losses=int(((ts==0)&(tg==1)).sum())),random=dict(gains=int(((rs==1)&(rg==0)).sum()),losses=int(((rs==0)&(rg==1)).sum()))))
    return dict(status='PROVISIONAL',contract_sha256=sha(PLAN/'CONTRACT.json'),contract_digest=sha(PLAN/'CONTRACT.json'),rows=rows,seedwise=results,scope=c['scope'],historical_cost=c['historical_cost'],old_results_in_primary=False,query_log_sha256=sha(RUN/'QUERY_EVENTS.jsonl'),uncertainty_scope='paired root bootstrap conditional on fixed endpoints and20 opened development roots')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','engineering','resume-engineering','evaluate']);args=parser.parse_args()
    if args.action=='prepare':prepare()
    elif args.action=='resume-engineering':resume_engineering()
    else:run(args.action)
