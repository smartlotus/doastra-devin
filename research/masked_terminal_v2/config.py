from pathlib import Path
from research.skill_recovery import common
from research.p1_closeout import contract as p1
from research.known_endgame import config as n18
from research.contact_path import config as n19
ROOT=common.ROOT;PLAN=ROOT/'plans/20261012_masked_terminal_repair';RUN=ROOT/'runs/masked_terminal_20261012_r3'

def sources():
    out=n19.sources()
    for folder in ('research/masked_terminal_v2','operations/masked_terminal_v2'):
        for p in (ROOT/folder).glob('*'):
            if p.suffix in ('.py','.ps1'):out[p.relative_to(ROOT).as_posix()]=common.sha256_file(p)
    for p in ROOT.glob('*N20修正版终止片段监督*.bat'):out[p.name]=common.sha256_file(p)
    return out

def prepare():
    if (RUN/'PIPELINE_STATE.json').exists():raise ValueError('N20 launched identity immutable')
    before=n18.load();n18.validate(before);n19.validate(n19.load())
    parent=common.read_json(n19.RUN/'RESULT.json')
    if parent['reading']['reading']!='contact_rotation_profile':raise ValueError('N20 requires recorded coverage/contact evidence')
    source=ROOT/'runs/late_supervision_20261011/collection';row,a=common.episode_unit(source,'collection','20287007')
    terminal=row['queries'][-1];valid=row['steps']-terminal['step']
    if terminal['eligible'] or terminal['step']!=672 or valid!=5 or not row['success']:raise ValueError('N20 terminal validity differs from fixed five executed actions')
    from research.late_supervision import data
    data.verify_collection_unit(before,source,row,a,before['selection'][0])
    inputs=dict(before['inputs']);path=source/terminal['file'];inputs[str(path)]=terminal['sha256']
    controls={}
    for seed in before['seeds']:
        child=n18.RUN/'training'/f'candidate_{seed}';r=common.read_json(child/'RESULT.json');p=common.read_json(child/'CHECKPOINT.json')['current']
        if r['updates']!=200 or r['endpoint_sha256']!=p['sha256']:raise ValueError('N20 full-window control endpoint mismatch')
        controls[f'control_{seed}']={'run':str(child),'endpoint_sha256':p['sha256'],'contract_digest':before['digest']}
        for file in (child/'CHECKPOINT.json',child/p['file'],child/'RESULT.json'):inputs[str(file)]=common.sha256_file(file)
    for file in (n18.RUN/'features/FEATURES.npz',n18.RUN/'features/RESULT.json',n18.PLAN/'CONTRACT.json',n19.RUN/'RESULT.json',PLAN/'RESEARCH_PLAN.md'):
        inputs[str(file)]=common.sha256_file(file)
    cfg={'schema':'n20-valid-terminal-mask-repair-v1','run':str(RUN),'sources':sources(),'inputs':inputs,'terminal':{**terminal,'path':str(path),'valid_lanes':valid},
        'full_features':str(n18.RUN/'features'),'queries':before['queries'],'initial':before['initial'],'selection':before['selection'],'controls':controls,
        'seed':before['selection'][0]['seed'],'initial_state_sha256':before['selection'][0]['initial_state_sha256'],'late_state_sha256':before['selection'][0]['late_state_sha256'],'late_camera_sha256':before['selection'][0]['late_camera_sha256'],
        'seeds':before['seeds'],'models':before['models'],'dense_cache':before['dense_cache'],'feature_dim':before['feature_dim'],'head':before['head'],'action_stats':before['action_stats'],
        'train':before['train'],'caps_hours':{'features':1/6,'train_each':1/12,'evaluation':1/3},'prefix_steps':600,'max_steps':1000,'prefix_tolerance':1e-8,
        'camera_health':before['camera_health'],'teacher_action_queries':0,'new_reset_states':0,'episodes':4,
        'reading_rules':{'masked_terminal_local_signal':'at least one masked-candidate-only recovery and zero full-control-only recoveries across two fixed seeds on one known training state',
            'masked_terminal_gain_not_established':'complete paired matrix misses rule; close exact target/data version without extending updates, seeds, state retries'},
        'scope':'one known supervised endgame, terminal validity/data inclusion intervention; no fresh-state generalization, confirmation or novelty','automatic_downstream':False}
    cfg['digest']=p1.digest(cfg);common.write_json(PLAN/'CONTRACT.json',cfg);return cfg

def load():return common.read_json(PLAN/'CONTRACT.json')
def validate(cfg):
    if p1.digest({k:v for k,v in cfg.items() if k!='digest'})!=cfg['digest']:raise ValueError('N20 contract drift')
    if sources()!=cfg['sources']:raise ValueError('N20 source drift')
    for p,sha in cfg['inputs'].items():
        if common.sha256_file(p)!=sha:raise ValueError('N20 input drift: '+p)

def decide(cfg,rows):
    if len(rows)!=len(cfg['models']) or {r['model'] for r in rows}!=set(cfg['models']) or any(not r['valid'] or not r['camera_health_all_valid'] for r in rows):raise ValueError('N20 complete healthy paired set required')
    if len({r['late_state_sha256'] for r in rows})!=1 or any(r['late_camera_sha256']!=rows[0]['late_camera_sha256'] for r in rows):raise ValueError('N20 physical/camera pairing mismatch')
    result={r['model']:r['success'] for r in rows};wins=sum(result[f'candidate_{s}'] and not result[f'control_{s}'] for s in cfg['seeds']);losses=sum(result[f'control_{s}'] and not result[f'candidate_{s}'] for s in cfg['seeds'])
    label='masked_terminal_local_signal' if wins>=1 and losses==0 else 'masked_terminal_gain_not_established'
    return {'reading':label,'rule':cfg['reading_rules'][label],'masked_only_wins':wins,'full_only_wins':losses,'successes':result}

