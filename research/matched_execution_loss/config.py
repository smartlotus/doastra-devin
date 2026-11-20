from pathlib import Path
from research.skill_recovery import common
from research.p1_closeout import contract as p1
from research.baseline_stability import config as n8
from research.visual_calibration import config as n10
ROOT=common.ROOT;PLAN=ROOT/'plans/20261011_matched_execution_loss';RUN=ROOT/'runs/matched_execution_loss_20261011'

def sources():
    result=n10.sources()
    for folder in ('research/matched_execution_loss','operations/matched_execution_loss'):
        for path in (ROOT/folder).glob('*'):
            if path.suffix in ('.py','.ps1'):result[path.relative_to(ROOT).as_posix()]=common.sha256_file(path)
    for path in ROOT.glob('*N11匹配初始化学习*.bat'):result[path.relative_to(ROOT).as_posix()]=common.sha256_file(path)
    return result

def prepare():
    if (RUN/'PIPELINE_STATE.json').exists():raise ValueError('cannot prepare a launched N11 identity')
    base=n8.load();n8.validate(base);result=common.read_json(n10.RUN/'RESULT.json')
    if result['reading']['reading']!='baseline_calibrated':raise ValueError('N11 needs the camera-qualified calibration')
    payload=common.read_json(base['pools']['F4']['path']);resets=sorted(payload['resets'],key=lambda e:e['seed'])
    if len(resets)!=20 or len({e['seed'] for e in resets})!=20:raise ValueError('N11 requires the original twenty-state pool')
    controls={}
    for seed in base['seeds']:
        child=n8.RUN/'training'/f'seeded_{seed}';r=common.read_json(child/'RESULT.json');p=common.read_json(child/'CHECKPOINT.json')['current']
        if r['updates']!=3000 or r['endpoint_sha256']!=p['sha256'] or common.sha256_file(child/p['file'])!=p['sha256']:raise ValueError('retained control endpoint drift')
        controls[f'control_{seed}']={'run':str(child),'endpoint_sha256':p['sha256'],'source_contract_digest':base['digest']}
    cfg={'schema':'n11-matched-execution-loss-v1','run':str(RUN),'sources':sources(),'inputs':dict(n10.load()['inputs']),
         'seeds':base['seeds'],'models':['control_6101','candidate_6101','control_6102','candidate_6102'],
         'controls':controls,'dense_cache':base['dense_cache'],'feature_dim':base['feature_dim'],'head':base['head'],'action_stats':base['action_stats'],
         'train':{**base['train'],'decay':.01,'execution_lambda':1.},'caps_hours':{'train_each':.5,'evaluation':1.},
         'pools':{'F4':{'path':base['pools']['F4']['path'],'resets':resets}},'episodes':80,'max_steps':1000,
         'camera_health':n10.load()['camera_health'],'new_training_updates':6000,'teacher_action_queries':0,'new_states':0,
         'control_provenance':'retained N8 uniformly supervised endpoints; pinned seed-before-construction code and identical recipe, initial weights not retrospectively archived',
         'method_difference':'only candidate objective=(ordinary SmoothL1 + real-label common-time ensemble SmoothL1)/2; gradient allocation and scale change are part of this objective',
         'gate':{'minimum_control_successes':4,'candidate_lower_bound_must_exceed_zero_at_both_seeds':True,'bootstrap_seed':7301},
         'reading_rules':{'development_recipe_signal':'both qualified controls >=4/20 and paired bootstrap lower bound >0 at BOTH seeds; motivates separately contracted confirmation, no novelty claim',
                         'no_matched_loss_signal':'qualified controls but either paired lower bound <=0; close this exact matched objective, do not add seeds/lambda/episodes',
                         'baseline_unqualified':'any control <4/20; cannot attribute a clean method effect, retain result and diagnose actual behavior',
                         'technical_failure':'missing identity, unhealthy camera, invalid reset, incomplete evidence or budget violation is not a policy negative'},
         'automatic_downstream':False,'scope':'matched-objective development comparison on twenty reused states, not independent confirmation or novelty'}
    for path in (n10.RUN/'RESULT.json',n10.PLAN/'CONTRACT.json',n8.PLAN/'CONTRACT.json',ROOT/'research/baseline_stability/training.py'):
        cfg['inputs'][str(path)]=common.sha256_file(path)
    cfg['digest']=p1.digest(cfg);common.write_json(PLAN/'CONTRACT.json',cfg)
    common.write_json(PLAN/'READINESS.json',{'status':'PREPARED_NOT_LAUNCHED','digest':cfg['digest'],'candidate_trainings':2,'evaluation_episodes':80});return cfg

def load():return common.read_json(PLAN/'CONTRACT.json')
def validate(cfg):
    if p1.digest({k:v for k,v in cfg.items() if k!='digest'})!=cfg['digest']:raise ValueError('N11 contract drift')
    if sources()!=cfg['sources']:raise ValueError('N11 source drift')
    for path,sha in cfg['inputs'].items():
        if common.sha256_file(path)!=sha:raise ValueError('N11 input drift: '+path)

def decide(cfg,summary,contrasts):
    expected={f'{m}|F4' for m in cfg['models']}
    if set(summary)!=expected or any(v['count']!=20 or v['invalid']!=0 or not v['camera_health_all_valid'] for v in summary.values()):raise ValueError('N11 complete qualified matrix required')
    if any(summary[f'control_{s}|F4']['successes']<cfg['gate']['minimum_control_successes'] for s in cfg['seeds']):label='baseline_unqualified'
    elif all(contrasts[str(s)]['paired_bootstrap_95_percent_interval_pp'][0]>0 for s in cfg['seeds']):label='development_recipe_signal'
    else:label='no_matched_loss_signal'
    return {'reading':label,'rule':cfg['reading_rules'][label],'automatic_downstream':False}
