from pathlib import Path
import hashlib
from research.skill_recovery import common
from research.p1_closeout import contract as p1
from research.late_supervision import config as n15,data as qualified_data
from research.renderer_context import config as n17
ROOT=common.ROOT;PLAN=ROOT/'plans/20261011_known_endgame_learning';RUN=ROOT/'runs/known_endgame_learning_20261011'

def sources():
    result=n17.sources()
    for folder in ('research/known_endgame','operations/known_endgame'):
        for p in (ROOT/folder).glob('*'):
            if p.suffix in ('.py','.ps1'):result[p.relative_to(ROOT).as_posix()]=common.sha256_file(p)
    for p in ROOT.glob('*N18已知收尾学习*.bat'):result[p.name]=common.sha256_file(p)
    return result

def pin_unit(inputs,run,stage,key):
    folder=Path(run)/'units'/stage;stem=hashlib.sha256(key.encode()).hexdigest()
    for suffix in ('.json','.npz'):
        p=folder/(stem+suffix);inputs[str(p)]=common.sha256_file(p)

def prepare():
    if (RUN/'PIPELINE_STATE.json').exists():raise ValueError('N18 launched identity immutable')
    parent=n17.load();n17.validate(parent)
    if common.read_json(n17.RUN/'RESULT.json')['reading']['reading']!='context_not_reproduced':raise ValueError('N18 follows closed context version')
    base=n15.load();n15.validate(base);entry=next(e for e in base['selection'] if e['seed']==20287007)
    row,arrays=common.episode_unit(n15.RUN/'collection','collection','20287007');qualified_data.verify_collection_unit(base,n15.RUN/'collection',row,arrays,entry)
    if not row['success'] or not row['valid'] or arrays['dxy'][-1]>.015 or arrays['yaw_error_deg'][-1]>5:raise ValueError('N18 single source physically unqualified')
    eligible=[q for q in row['queries'] if q['eligible']]
    if len(eligible)!=12:raise ValueError('N18 requires exactly twelve complete executed windows')
    inputs=dict(base['inputs']);pin_unit(inputs,n15.RUN/'collection','collection','20287007')
    features=ROOT/'.runtime/n15_native_rehearsal_20261011/features';native_identity=common.read_json(features/'RUNTIME_SOURCE_IDENTITY.json')
    bridge_path='research\\skill_recovery\\teacher_feature_bridge.py'
    if native_identity.get(bridge_path)!=common.sha256_file(ROOT/'research/skill_recovery/teacher_feature_bridge.py'):raise ValueError('N18 cached encoder source identity mismatch')
    queries=[]
    for q in eligible:
        p=n15.RUN/'collection'/q['file'];inputs[str(p)]=q['sha256'];cached=common.episode_unit(features,'features',str(q['attempt']))
        if cached is None or cached[0]['query_sha256']!=q['sha256']:raise ValueError('N18 existing feature inputs do not match')
        pin_unit(inputs,features,'features',str(q['attempt']));queries.append({**q,'path':str(p)})
    for p in (features/'RUNTIME_SOURCE_IDENTITY.json',PLAN/'RESEARCH_PLAN.md',n17.RUN/'RESULT.json',n15.PLAN/'CONTRACT.json'):
        inputs[str(p)]=common.sha256_file(p)
    cfg={'schema':'n18-known-endgame-learning-v1','run':str(RUN),'sources':sources(),'inputs':inputs,'queries':queries,'cached_features':str(features),
        'source_qualification':{'case':20287007,'success':True,'complete_chunks':12,'terminal_partial_excluded':True,'N15_full_source_gate':'DATA_UNQUALIFIED remains unchanged'},
        'selection':[entry],'dense_cache':base['dense_cache'],'feature_dim':base['feature_dim'],'head':base['head'],'action_stats':base['action_stats'],
        'initial':base['initial'],'seeds':base['seeds'],'models':base['models'],'prefix_steps':600,'max_steps':1000,'episodes':4,
        'train':{**base['train'],'updates':200,'checkpoint_every':25},'caps_hours':{'features':1/6,'train_each':1/12,'evaluation':1/3},
        'camera_health':base['camera_health'],'prefix_tolerance':1e-8,'teacher_action_queries':0,'new_reset_states':0,
        'reading_rules':{'known_endgame_learning_signal':'candidate succeeds while matched control fails at BOTH retained seeds on this exactly paired known source state; local training-state evidence only',
            'local_gain_not_established':'any other complete pattern; close exact200-update/50% pilot, retain baseline successes and fit/trajectory evidence'},
        'scope':'one qualified known training endgame, two matched optimizer seeds; no fresh-state generalization, confirmation or novelty','automatic_downstream':False}
    cfg['digest']=p1.digest(cfg);common.write_json(PLAN/'CONTRACT.json',cfg);return cfg

def load():return common.read_json(PLAN/'CONTRACT.json')
def validate(cfg):
    if p1.digest({k:v for k,v in cfg.items() if k!='digest'})!=cfg['digest']:raise ValueError('N18 contract drift')
    if sources()!=cfg['sources']:raise ValueError('N18 source drift')
    for p,sha in cfg['inputs'].items():
        if common.sha256_file(p)!=sha:raise ValueError('N18 input drift: '+p)

def decide(cfg,rows):
    if len(rows)!=len(cfg['models']) or {r['model'] for r in rows}!=set(cfg['models']) or any(not r['valid'] or not r['camera_health_all_valid'] for r in rows):raise ValueError('N18 complete qualified model matrix required')
    if len({r['late_state_sha256'] for r in rows})!=1 or any(r['late_camera_sha256']!=rows[0]['late_camera_sha256'] for r in rows):raise ValueError('N18 paired late state/camera mismatch')
    lookup={r['model']:r for r in rows}
    signal=all(lookup[f'candidate_{s}']['success'] and not lookup[f'control_{s}']['success'] for s in cfg['seeds'])
    label='known_endgame_learning_signal' if signal else 'local_gain_not_established'
    return {'reading':label,'rule':cfg['reading_rules'][label],'successes':{m:r['success'] for m,r in lookup.items()}}
