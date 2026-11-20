from pathlib import Path
from research.skill_recovery import common
from research.p1_closeout import contract as p1
from research.baseline_stability import config as n8
ROOT=common.ROOT;PLAN=ROOT/'plans/20261011_perception_lifecycle';RUN=ROOT/'runs/perception_lifecycle_20261011'
ARMS=('native_close','bound_release');PHASES=('initial','auxiliary_live','auxiliary_closed')

def sources():
    result=n8.source_map()
    for folder in ('research/perception_lifecycle','operations/perception_lifecycle'):
        for p in (ROOT/folder).glob('*'):
            if p.suffix in ('.py','.ps1'):result[p.relative_to(ROOT).as_posix()]=common.sha256_file(p)
    for p in ROOT.glob('*N9视觉生命周期*.bat'):result[p.relative_to(ROOT).as_posix()]=common.sha256_file(p)
    return result

def prepare():
    if (RUN/'PIPELINE_STATE.json').exists():raise ValueError('N9 already launched')
    base=n8.load();n8.validate(base)
    if common.read_json(n8.RUN/'PIPELINE_STATE.json')['status']!='COMPLETE':raise ValueError('N8 is not complete')
    pool=base['pools']['F3'];resets=pool['resets'][:3]
    runtime=Path('C:/Users/28389/Desktop/lerobot/so101-workspace/envs/so101/Lib/site-packages/mujoco')
    inputs=dict(base['inputs'])
    for p in (n8.RUN/'RESULT.json',Path(pool['path']),runtime/'renderer.py',runtime/'glfw/__init__.py'):
        inputs[str(p)]=common.sha256_file(p)
    cfg={'schema':'n9-perception-lifecycle-v1','run':str(RUN),'sources':sources(),'inputs':inputs,
         'arms':list(ARMS),'phases':list(PHASES),'resets':resets,'cap_per_arm_hours':.25,
         'observations':18,'new_training_updates':0,'policy_actions':0,'teacher_action_queries':0,
         'camera_health':{'min_std_uint8':1.0,'max_zero_fraction':.99},
         'question':'Does closing an unused auxiliary RealBackend damage the primary renderer, and does context-bound MjrContext release prevent it?',
         'reading_rules':{'lifecycle_corruption_reproduced':'initial and auxiliary-live frames healthy in both arms; native-close frames unhealthy at >=2/3 resets; all bound-release frames healthy; physical fingerprints equal throughout',
            'not_reproduced':'all frames healthy in both arms; no teardown corruption detected by this probe',
            'unresolved':'any other pattern, failed physical parity, or incomplete unit; no method claim and no automatic budget expansion'},
         'scope':'engineering perception diagnostic on three reused states; not a task-success or learned-method experiment',
         'user_authorization':'Current-thread goal authorizes autonomous PushT bounded follow-ups, result reading and planning',
         'automatic_downstream':False}
    cfg['digest']=p1.digest(cfg);common.write_json(PLAN/'CONTRACT.json',cfg)
    common.write_json(PLAN/'READINESS.json',{'status':'PREPARED_NOT_LAUNCHED','digest':cfg['digest'],'observations':18,'policy_actions':0});return cfg

def load():return common.read_json(PLAN/'CONTRACT.json')
def validate(cfg):
    if p1.digest({k:v for k,v in cfg.items() if k!='digest'})!=cfg['digest']:raise ValueError('N9 contract drift')
    if sources()!=cfg['sources']:raise ValueError('N9 source drift')
    for p,sha in cfg['inputs'].items():
        if common.sha256_file(p)!=sha:raise ValueError('N9 input drift: '+p)

def decide(cfg,results):
    if set(results)!=set(ARMS):raise ValueError('both lifecycle arms required')
    matrix={}
    for arm,result in results.items():
        rows=result['rows'];expected={(p,e['seed']) for p in PHASES for e in cfg['resets']}
        if {(r['phase'],r['reset_seed']) for r in rows}!=expected or len(rows)!=9:raise ValueError('N9 observation matrix incomplete')
        matrix[arm]={(r['phase'],r['reset_seed']):r for r in rows}
    physical_ok=all(matrix[a][(p,e['seed'])]['physical_sha256']==e['initial_state_sha256'] for a in ARMS for p in PHASES for e in cfg['resets'])
    initial_ok=all(matrix[a][(p,e['seed'])]['healthy'] for a in ARMS for p in ('initial','auxiliary_live') for e in cfg['resets'])
    native_bad=sum(not matrix['native_close'][('auxiliary_closed',e['seed'])]['healthy'] for e in cfg['resets'])
    fixed_ok=all(matrix['bound_release'][('auxiliary_closed',e['seed'])]['healthy'] for e in cfg['resets'])
    if physical_ok and initial_ok and native_bad>=2 and fixed_ok:label='lifecycle_corruption_reproduced'
    elif physical_ok and all(r['healthy'] for v in matrix.values() for r in v.values()):label='not_reproduced'
    else:label='unresolved'
    return {'reading':label,'rule':cfg['reading_rules'][label],'physical_parity':physical_ok,'native_post_close_unhealthy':native_bad,'automatic_downstream':False}
