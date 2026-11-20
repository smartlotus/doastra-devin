from pathlib import Path
import hashlib
from research.skill_recovery import common,teacher_feature_bridge as bridge
from research.p1_closeout import contract
from research.known_endgame import config as n18
from research.fixed_cadence_tail import config as n22

ROOT=common.ROOT;PLAN=ROOT/'plans/20261012_matched_terminal_repair';RUN=ROOT/'runs/matched_terminal_20261012'
NATIVE=ROOT/'reports/matched_terminal_20261012/NATIVE_ACCEPTANCE.json'

def sources():
    out=dict(n22.sources())
    for folder in ('research/matched_terminal','operations/matched_terminal'):
        for p in (ROOT/folder).glob('*'):
            if p.suffix in ('.py','.ps1'):out[str(p.relative_to(ROOT))]=common.sha256_file(p)
    for p in ROOT.glob('*N23匹配终止监督*.bat'):out[p.name]=common.sha256_file(p)
    for name in ('research/late_supervision/training.py','research/f4_learning/dense_cache.py','research/masked_terminal_v2/training.py'):
        out[name]=common.sha256_file(ROOT/name)
    return out

def build():
    before=n18.load();n18.validate(before);previous=n22.load();n22.validate(previous)
    if common.read_json(n22.RUN/'RESULT.json')['reading']['reading']!='fixed_cadence_tail_not_established':raise ValueError('N23 follows closed N22')
    feature_run=ROOT/'runs/masked_terminal_20261012_r3/features'
    cfg={k:before[k] for k in ('models','seeds','initial','selection','dense_cache','feature_dim','head','action_stats','train','camera_health','prefix_tolerance')}
    inputs=dict(before['inputs']);retained={}
    for seed in cfg['seeds']:
        path=n18.RUN/'training'/f'candidate_{seed}'
        receipt=common.read_json(path/'RESULT.json');p=common.read_json(path/'CHECKPOINT.json')['current']
        if receipt['updates']!=200 or receipt['endpoint_sha256']!=p['sha256']:raise ValueError('retained N18 checkpoint mismatch')
        retained[f'control_{seed}']={'run':str(path),'endpoint_sha256':p['sha256'],'initialization':receipt['initialization'],'updates':200}
        for f in (path/'RESULT.json',path/'INITIALIZATION.json',path/'CHECKPOINT.json',path/p['file']):inputs[str(f)]=common.sha256_file(f)
    terminal=ROOT/'runs/masked_terminal_20261011_r2/features/units/terminal_feature'
    stem=hashlib.sha256(b'672').hexdigest()
    for path in (feature_run/'FEATURES.npz',feature_run/'RESULT.json',n18.RUN/'features/FEATURES.npz',n18.RUN/'features/RESULT.json',
                 terminal/(stem+'.json'),terminal/(stem+'.npz'),PLAN/'RESEARCH_PLAN.md',bridge.PROTOCOL_PATH):inputs[str(path)]=common.sha256_file(path)
    source=Path(cfg['selection'][0]['source_run'])/'units/relabel';stem=hashlib.sha256(cfg['selection'][0]['source_key'].encode()).hexdigest()
    for ext in ('.json','.npz'):inputs[str(source/(stem+ext))]=common.sha256_file(source/(stem+ext))
    protocol=bridge.load_protocol()
    for name,pin in protocol['teacher']['files'].items():
        path=Path(protocol['teacher']['weights_path'])/name
        if common.sha256_file(path)!=pin['sha256']:raise ValueError('conditioning encoder changed')
        inputs[str(path)]=pin['sha256']
    for name in ('research/deployment_efficiency/g05_teacher_cache.py','research/deployment_efficiency/g05_contract.py','research/deployment_efficiency/g05_protocol.py'):
        inputs[str(ROOT/name)]=common.sha256_file(ROOT/name)
    # The genuine terminal query identity is already fixed by N20.
    terminal_info=common.read_json(ROOT/'plans/20261012_masked_terminal_repair/CONTRACT.json')['terminal']
    inputs[terminal_info['path']]=terminal_info['sha256']
    cfg.update(schema='n23-matched-terminal-v1',run=str(RUN),sources=sources(),inputs=inputs,retained_controls=retained,
        features_source=str(feature_run),full_features=str(n18.RUN/'features'),terminal_feature_run=str(terminal.parent.parent),terminal=terminal_info,
        prefix_steps=600,max_steps=1000,episodes=4,caps_hours={'qualification':1/60,'train_each':1/30,'evaluation':1/6},
        teacher_action_queries=0,new_reset_states=0,additional_training_updates=400,automatic_downstream=False,
        reading_rules={'matched_terminal_local_signal':'at least one matched-candidate-only recovery and no retained-control-only recovery on the paired known state',
            'matched_terminal_gain_not_established':'any other complete matrix; close exact matched terminal version without extra updates, seeds or episodes'},
        scope='one genuine supervised known state; source model/AdamW/RNG and original sampler restored, N18 controls unchanged; no independent confirmation/generalization/novelty')
    return cfg

def prepare():
    if (RUN/'PIPELINE_STATE.json').exists():raise ValueError('launched N23 cannot be reprepared')
    cfg=build();native=common.read_json(NATIVE)
    if native['status']!='PASS' or native['runtime_sources']!=cfg['sources']:raise ValueError('native acceptance mismatch')
    cfg['inputs'][str(NATIVE)]=common.sha256_file(NATIVE)
    cfg['digest']=contract.digest(cfg);common.write_json(PLAN/'CONTRACT.json',cfg);return cfg

def load():return common.read_json(PLAN/'CONTRACT.json')

def validate(cfg):
    if contract.digest({k:v for k,v in cfg.items() if k!='digest'})!=cfg['digest']:raise ValueError('N23 contract drift')
    if sources()!=cfg['sources']:raise ValueError('N23 source drift')
    for path,sha in cfg['inputs'].items():
        if common.sha256_file(path)!=sha:raise ValueError('N23 input drift: '+path)

def decide(cfg,rows):
    if len(rows)!=4 or {r['model'] for r in rows}!=set(cfg['models']) or any(not r['valid'] or not r['camera_health_all_valid'] for r in rows):raise ValueError('complete healthy N23 matrix required')
    entry=cfg['selection'][0]
    if any(r['late_state_sha256']!=entry['late_state_sha256'] or r['late_camera_sha256']!=entry['late_camera_sha256'] for r in rows):raise ValueError('paired late boundary required')
    success={r['model']:bool(r['success']) for r in rows}
    wins=sum(success[f'candidate_{s}'] and not success[f'control_{s}'] for s in cfg['seeds'])
    losses=sum(success[f'control_{s}'] and not success[f'candidate_{s}'] for s in cfg['seeds'])
    label='matched_terminal_local_signal' if wins>=1 and losses==0 else 'matched_terminal_gain_not_established'
    return {'reading':label,'rule':cfg['reading_rules'][label],'successes':success,'candidate_only':wins,'control_only':losses}
