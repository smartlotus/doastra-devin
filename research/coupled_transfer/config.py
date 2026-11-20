from pathlib import Path
from copy import deepcopy
from research.skill_recovery import common
from research.p1_closeout.contract import digest
from research.coupled_learning import config as n30
from research.baseline_stability.training import load_checkpoint
from research.matched_terminal.training import optimizer_steps

ROOT=common.ROOT
PLAN=ROOT/'plans/20261012_coupled_transfer'
RUN=ROOT/'runs/coupled_transfer_20261012'
NATIVE=ROOT/'reports/coupled_transfer_20261012/NATIVE_ACCEPTANCE.json'

def sources():
    out=dict(n30.sources())
    out['research/terminal_development/runner.py']=common.sha256_file(ROOT/'research/terminal_development/runner.py')
    for folder in ('research/coupled_transfer','operations/coupled_transfer'):
        for p in (ROOT/folder).glob('*'):
            if p.suffix in ('.py','.ps1'):out[str(p.relative_to(ROOT))]=common.sha256_file(p)
    for p in ROOT.glob('*N31耦合迁移*.bat'):out[p.name]=common.sha256_file(p)
    return out

def inventory():
    paths=set(ROOT.glob('plans/**/CONTRACT.json'))|set(ROOT.glob('runs/*/RESETS_MATERIALIZED.json'))|set(ROOT.glob('runs/*/*/RESETS_MATERIALIZED.json'))
    paths.discard(PLAN/'CONTRACT.json')
    intervals=[(20300001,20300100),(20301001,20301200)]
    collisions=[];pins={}
    def visit(x,path):
        if isinstance(x,list):
            for v in x:visit(v,path)
        elif isinstance(x,dict):
            for k,v in x.items():
                if k in ('seed','reset_seed','base_seed','base','low','high') and isinstance(v,int) and any(lo<=v<=hi for lo,hi in intervals):
                    collisions.append((str(path),k,v))
                visit(v,path)
            # Detect proposed/consumed intervals crossing a new window, even if neither endpoint lies in it.
            for lk,hk in (('low','high'),('base_seed','max_probe'),('base','max_probe')):
                if isinstance(x.get(lk),int) and isinstance(x.get(hk),int):
                    lo=x[lk];hi=x[hk] if hk=='high' else lo+x[hk]-1
                    if any(lo<=b and hi>=a for a,b in intervals):collisions.append((str(path),'interval',[lo,hi]))
            if isinstance(x.get('seed_window'),list) and x['seed_window']:
                lo=min(x['seed_window']);hi=max(x['seed_window'])
                if any(lo<=b and hi>=a for a,b in intervals):collisions.append((str(path),'seed_window',[lo,hi]))
    for p in sorted(paths):
        visit(common.read_json(p),p);pins[str(p)]=common.sha256_file(p)
    if collisions:raise ValueError('N31 seed intervals collide: '+repr(collisions))
    return {'status':'DISJOINT_REGISTERED_INTERVALS','files_checked':len(paths),'pins':pins,'intervals':intervals,
        'scope':'registered mainline contracts plus materialized reset manifests; unknown unrecorded executions not inferred'}

def build():
    prior=n30.load();n30.validate(prior)
    state=common.read_json(n30.RUN/'PIPELINE_STATE.json');audit=common.read_json(ROOT/'reports/coupled_learning_20261012/N30_RAW_AUDIT.json')
    if state['status']!='COMPLETE' or common.owner_alive(n30.RUN) or audit['status']!='PASS' or audit['reading']['reading']!='coupled_local_learning_signal':
        raise ValueError('N31 needs released, audited N30 local signal')
    cfg={k:deepcopy(prior[k]) for k in ('models','seeds','feature_dim','head','action_stats','train','camera_health')}
    fresh=inventory();inputs=dict(prior['inputs']);inputs.update(fresh['pins'])
    for p in (PLAN/'RESEARCH_PLAN.md',PLAN/'LITERATURE.md',ROOT/'reports/coupled_learning_20261012/N30_RAW_AUDIT.json',n30.RUN/'PIPELINE_STATE.json',n30.RUN/'RESULT.json'):
        inputs[str(p)]=common.sha256_file(p)
    endpoints={}
    for model in cfg['models']:
        path=n30.RUN/'training'/model;saved,p=load_checkpoint(path)
        if saved['step']!=200 or optimizer_steps(saved['optimizer'])!=3600:raise ValueError('N31 actual optimizer endpoint mismatch')
        endpoints[model]={'run':str(path),'endpoint_sha256':p['sha256'],'optimizer_steps':3600}
        for f in (path/'RESULT.json',path/'CHECKPOINT.json',path/p['file']):inputs[str(f)]=common.sha256_file(f)
    cfg.update(schema='n31-coupled-transfer-v1',run=str(RUN),sources=sources(),inputs=inputs,endpoints=endpoints,freshness=fresh,
        phases={'screen':{'pool':{'low':20300001,'high':20300100,'count':20},'caps_hours':{'pool':1/30,'evaluation':1/3}},
                'confirmation':{'pool':{'low':20301001,'high':20301200,'count':40},'caps_hours':{'pool':.05,'evaluation':2/3}}},
        max_steps=1000,gate={'minimum_control_rate':.2,'minimum_difference_pp':10.,'bootstrap_seed':7301},
        teacher_action_queries=0,training_updates=0,elapsed_time_policy='advisory',
        scope='fixed N30 endpoints; fresh complete home rollouts; reset generalization only, no spatial OOD/cohort confirmation/novelty')
    return cfg

def phase_cfg(cfg,name):
    c=deepcopy(cfg);c.update(cfg['phases'][name],phase=name);c['episodes']=4*c['pool']['count'];return c

def decide(cfg,summary,effects):
    count=cfg['pool']['count']
    if set(summary)!=set(cfg['models']) or any(v['count']!=count or v['invalid'] for v in summary.values()):raise ValueError('complete valid N31 phase required')
    qualified=all(summary[f'control_{s}']['successes']>=count*cfg['gate']['minimum_control_rate'] for s in cfg['seeds'])
    positive=all(effects[str(s)]['difference_pp']>=cfg['gate']['minimum_difference_pp'] and effects[str(s)]['paired_bootstrap_95_percent_interval_pp'][0]>0 for s in cfg['seeds'])
    label=('transfer_screen_signal' if cfg['phase']=='screen' else 'independent_reset_improvement_supported') if qualified and positive else ('baseline_limited' if not qualified else 'transfer_not_established')
    return {'reading':label,'admit_confirmation':cfg['phase']=='screen' and qualified and positive,'control_qualified':qualified,'both_seed_effects_pass':positive}

def prepare():
    if (RUN/'PIPELINE_STATE.json').exists():raise ValueError('launched N31 immutable')
    cfg=build();proof=common.read_json(NATIVE)
    if proof['status']!='PASS' or proof['runtime_sources']!=cfg['sources']:raise ValueError('N31 acceptance identity mismatch')
    cfg['inputs'][str(NATIVE)]=common.sha256_file(NATIVE);cfg['digest']=digest(cfg);common.write_json(PLAN/'CONTRACT.json',cfg);return cfg
def load():return common.read_json(PLAN/'CONTRACT.json')
def validate(cfg):
    if digest({k:v for k,v in cfg.items() if k!='digest'})!=cfg['digest']:raise ValueError('N31 contract drift')
    if sources()!=cfg['sources']:raise ValueError('N31 source drift')
    for p,sha in cfg['inputs'].items():
        if common.sha256_file(p)!=sha:raise ValueError('N31 input drift:'+p)
