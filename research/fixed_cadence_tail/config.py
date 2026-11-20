from pathlib import Path
import hashlib
from research.skill_recovery import common
from research.p1_closeout import contract
from research.terminal_horizon_repair import config as prior

ROOT=common.ROOT
PLAN=ROOT/'plans/20261012_fixed_cadence_tail'
RUN=ROOT/'runs/fixed_cadence_tail_20261012'
NATIVE=ROOT/'reports/fixed_cadence_tail_20261012/NATIVE_ACCEPTANCE.json'

def sources():
    paths=['research/skill_recovery/common.py','research/skill_recovery/cycle_control.py',
        'research/skill_recovery/rollout.py','research/skill_recovery/teacher_feature_bridge.py',
        'research/baseline_stability/training.py','research/baseline_stability/compute.py',
        'research/baseline_stability/control.py','research/g2_diagnostic/control.py',
        'research/followup_suite/resources.py','research/perception_lifecycle/probe.py',
        'research/fte_followup/recovery_validation.py','research/lane_provenance.py',
        'research/diagnostics_20261010/chunk_provenance.py','research/p1_closeout/runtime.py',
        'research/p1_closeout/contract.py','research/p1_closeout/monitor.py']
    paths += [str(p.relative_to(ROOT)) for p in (ROOT/'src/spatial').glob('*.py')]
    paths += [str(p.relative_to(ROOT)) for folder in ('research/fixed_cadence_tail','operations/fixed_cadence_tail')
              for p in (ROOT/folder).glob('*') if p.suffix in ('.py','.ps1')]
    paths += [p.name for p in ROOT.glob('*N22固定节奏尾动作*.bat')]
    return {p:common.sha256_file(ROOT/p) for p in paths}

def build():
    parent=prior.load();prior.validate(parent)
    if common.read_json(prior.RUN/'RESULT.json')['reading']['reading']!='terminal_lane_execution_not_resolved':
        raise ValueError('N22 follows the closed N21 execution tradeoff')
    cfg={k:parent[k] for k in ('endpoints','models','seeds','source','initial_state_sha256',
        'late_state_sha256','late_camera_sha256','feature_dim','head','action_stats','train',
        'camera_health','prefix_steps','max_steps','horizon')}
    cfg.update(schema='n22-fixed-cadence-tail-v1',run=str(RUN),sources=sources(),
        inputs=dict(parent['inputs']),variants=['original','repeat_fifth'],cap_hours=.25,
        episodes=8,teacher_action_queries=0,new_reset_states=0,training_updates=0,
        prior_pattern={'control_6101':True,'candidate_6101':False,'control_6102':True,'candidate_6102':True},
        reading_rules={
            'fixed_cadence_tail_local_signal':'same-round H6 reference reproduces all four prior booleans; candidate_6101 is rescued and all three reference successes are retained by substitution',
            'fixed_cadence_tail_not_established':'same-round reference reproduced; substitution does not rescue candidate_6101 without a lost reference success; close this exact intervention',
            'same_round_reference_changed':'at least one reference outcome differs from prior H6; retain all outcomes without a stable reference attribution; no retry'},
        scope='one known development state, four actual fixed endpoints, counterfactual commands only; unmatched N20 controls remain unmatched; no learning, confirmation or novelty claim',
        automatic_downstream=False)
    source=Path(cfg['source']['source_run'])/'units/relabel'
    stem=hashlib.sha256(cfg['source']['source_key'].encode()).hexdigest()
    for p in (source/(stem+'.json'),source/(stem+'.npz'),Path(cfg['action_stats']),PLAN/'RESEARCH_PLAN.md',prior.RUN/'RESULT.json'):
        cfg['inputs'][str(p)]=common.sha256_file(p)
    return cfg

def prepare():
    if (RUN/'PIPELINE_STATE.json').exists():raise ValueError('launched N22 identity immutable')
    if not NATIVE.exists() or common.read_json(NATIVE)['status']!='PASS':raise ValueError('native acceptance required before freeze')
    cfg=build()
    if common.read_json(NATIVE)['runtime_sources']!=cfg['sources']:raise ValueError('native source identity mismatch')
    cfg['inputs'][str(NATIVE)]=common.sha256_file(NATIVE)
    cfg['digest']=contract.digest(cfg);common.write_json(PLAN/'CONTRACT.json',cfg);return cfg

def load():return common.read_json(PLAN/'CONTRACT.json')

def validate(cfg):
    if contract.digest({k:v for k,v in cfg.items() if k!='digest'})!=cfg['digest']:raise ValueError('N22 contract drift')
    if sources()!=cfg['sources']:raise ValueError('N22 source drift')
    for path,sha in cfg['inputs'].items():
        if common.sha256_file(path)!=sha:raise ValueError('N22 input drift: '+path)

def decide(cfg,rows):
    wanted={(m,v) for m in cfg['models'] for v in cfg['variants']}
    if len(rows)!=len(wanted) or {(r['model'],r['variant']) for r in rows}!=wanted or any(not r['valid'] or not r['camera_health_all_valid'] for r in rows):
        raise ValueError('complete healthy paired matrix required')
    if any(r['late_state_sha256']!=cfg['late_state_sha256'] or r['late_camera_sha256']!=cfg['late_camera_sha256'] for r in rows):raise ValueError('paired boundary differs')
    table={v:{r['model']:bool(r['success']) for r in rows if r['variant']==v} for v in cfg['variants']}
    if table['original']!=cfg['prior_pattern']:label='same_round_reference_changed'
    elif table['repeat_fifth']['candidate_6101'] and all(table['repeat_fifth'][m] for m,ok in table['original'].items() if ok):label='fixed_cadence_tail_local_signal'
    else:label='fixed_cadence_tail_not_established'
    return {'reading':label,'rule':cfg['reading_rules'][label],'successes':table}
