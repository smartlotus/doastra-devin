from pathlib import Path
from copy import deepcopy
import hashlib
from research.skill_recovery import common
from research.p1_closeout.contract import digest
from research.angular_supervision import config as n27
from research.coupled_goal import config as n29

ROOT=common.ROOT;PLAN=ROOT/'plans/20261012_coupled_learning';RUN=ROOT/'runs/coupled_learning_20261012'
NATIVE=ROOT/'reports/coupled_learning_20261012/NATIVE_ACCEPTANCE.json'
SUPERVISION=ROOT/'reports/coupled_goal_20261012/N29_SUPERVISION_AUDIT_V2.json'

def sources():
    out=dict(n29.sources())
    for folder in ('research/coupled_learning','operations/coupled_learning'):
        for p in (ROOT/folder).glob('*'):
            if p.suffix in ('.py','.ps1'):out[str(p.relative_to(ROOT))]=common.sha256_file(p)
    for p in ROOT.glob('*N30耦合学习*.bat'):out[p.name]=common.sha256_file(p)
    return out

def build():
    prior=n27.load();n27.validate(prior);g=n29.load();n29.validate(g)
    audit=common.read_json(SUPERVISION)
    if audit['status']!='PASS_EXECUTED_SUPERVISION' or audit['contexts']!=12 or audit['executed_lanes']!=68 or audit['terminal_valid_lanes']!=2:
        raise ValueError('N30 requires executed68-lane N29 source')
    inputs=dict(g['inputs'])
    for p in (SUPERVISION,PLAN/'RESEARCH_PLAN.md',ROOT/'plans/20261012_angular_supervision/CONTRACT.json',ROOT/'plans/202612_coupled_goal_reachability/CONTRACT.json'):
        inputs[str(p)]=common.sha256_file(p)
    for s in audit['samples']:
        for path,sha in ((s['query_file'],s['query_sha256']),(s['receipt_file'],s['receipt_sha256'])):
            if common.sha256_file(path)!=sha:raise ValueError('coupled source changed')
            inputs[path]=sha
    initial={}
    for seed in prior['seeds']:
        path=n27.RUN/'training'/f'candidate_{seed}';pointer=common.read_json(path/'CHECKPOINT.json')['current']
        initial[str(seed)]={'run':str(path),'sha256':pointer['sha256'],'optimizer_steps':3400}
        for p in (path/'CHECKPOINT.json',path/'RESULT.json',path/pointer['file']):inputs[str(p)]=common.sha256_file(p)
    coupled=deepcopy(g['cell']);coupled.update(id='coupled',bank_run=str(n29.RUN/'bank'),bank_key=g['cell']['bank_key'],continuation_steps=130)
    angular=deepcopy(prior['states'][0]);angular['continuation_steps']=400
    for cell in (coupled,angular):
        for root,stage,key in ((cell['source_run'],cell['source_stage'],cell['source_key']),(cell['bank_run'],'bank',cell['bank_key'])):
            stem=hashlib.sha256(key.encode()).hexdigest()
            for ext in ('.json','.npz'):
                p=Path(root)/'units'/stage/(stem+ext);inputs[str(p)]=common.sha256_file(p)
    for folder in (Path(prior['old_features']),n27.RUN/'features'):
        for p in (folder/'FEATURES.npz',folder/'RESULT.json'):inputs[str(p)]=common.sha256_file(p)
    train=deepcopy(prior['train']);train.update(updates=200,coupled_contexts=48,coupled_rng_offset=300000)
    return dict(schema='n30-coupled-learning-v2',run=str(RUN),sources=sources(),inputs=inputs,
        seeds=[6101,6102],initial=initial,states=[coupled,angular],models=['control_6101','candidate_6101','candidate_6102','control_6102'],
        angular_manifest=str(SUPERVISION),old_features=prior['old_features'],angular_features=str(n27.RUN/'features'),
        dense_cache=prior['dense_cache'],feature_dim=prior['feature_dim'],head=prior['head'],action_stats=prior['action_stats'],
        camera_health=prior['camera_health'],prefix_tolerance=1e-8,train=train,
        caps_hours={'features':1/30,'train_each':1/30,'evaluation':.1},episodes=8,training_updates=800,
        teacher_action_queries=0,new_reset_states=0,elapsed_time_policy='advisory',automatic_downstream=False,
        scope='two previously used cut states of the same reset with different histories; one coupled teacher demonstration; local learning only, no transfer/confirmation/novelty',
        reading_rules={'coupled_local_learning_signal':'both candidates succeed on coupled state, at least one paired control fails, no control-only angular success',
            'coupled_local_gain_not_established':'any other complete healthy matrix; close exact mixture/update recipe'})

def prepare():
    if (RUN/'PIPELINE_STATE.json').exists():raise ValueError('N30 launched identity immutable')
    cfg=build();proof=common.read_json(NATIVE)
    if proof['status']!='PASS' or proof['runtime_sources']!=cfg['sources']:raise ValueError('N30 native acceptance mismatch')
    cfg['inputs'][str(NATIVE)]=common.sha256_file(NATIVE);cfg['digest']=digest(cfg);common.write_json(PLAN/'CONTRACT.json',cfg)
    return cfg
def load():return common.read_json(PLAN/'CONTRACT.json')
def validate(cfg):
    if digest({k:v for k,v in cfg.items() if k!='digest'})!=cfg['digest']:raise ValueError('N30 contract drift')
    if sources()!=cfg['sources']:raise ValueError('N30 source drift')
    for p,sha in cfg['inputs'].items():
        if common.sha256_file(p)!=sha:raise ValueError('N30 input drift:'+p)
def decide(cfg,rows):
    wanted={(s['id'],m) for s in cfg['states'] for m in cfg['models']}
    if len(rows)!=len(wanted) or {(r['state_id'],r['model']) for r in rows}!=wanted or any(not r['valid'] or not r['camera_health_all_valid'] for r in rows):
        raise ValueError('complete healthy N30 matrix required')
    ok={(r['state_id'],r['model']):bool(r['success']) for r in rows}
    gain=all(ok['coupled',f'candidate_{s}'] for s in cfg['seeds']) and any(not ok['coupled',f'control_{s}'] for s in cfg['seeds'])
    loss=any(ok['angular_6101',f'control_{s}'] and not ok['angular_6101',f'candidate_{s}'] for s in cfg['seeds'])
    label='coupled_local_learning_signal' if gain and not loss else 'coupled_local_gain_not_established'
    return {'reading':label,'rule':cfg['reading_rules'][label],'successes':{s['id']:{m:ok[s['id'],m] for m in cfg['models']} for s in cfg['states']}}
