from pathlib import Path
from research.skill_recovery import common
from research.p1_closeout import contract
from research.rotation_reference import config as original
from research.terminal_development import config as n24

ROOT=common.ROOT;PLAN=ROOT/'plans/20261012_banked_rotation_reference';RUN=ROOT/'runs/banked_rotation_20261012'
NATIVE=ROOT/'reports/banked_rotation_20261012/NATIVE_ACCEPTANCE.json'

def sources():
    out=dict(original.sources())
    for folder in ('research/banked_rotation','operations/banked_rotation'):
        for p in (ROOT/folder).glob('*'):
            if p.suffix in ('.py','.ps1'):out[str(p.relative_to(ROOT))]=common.sha256_file(p)
    for p in ROOT.glob('*N26配对旋转参考*.bat'):out[p.name]=common.sha256_file(p)
    return out

def build():
    old=original.build();p=n24.load();n24.validate(p)
    cfg={k:old[k] for k in ('cells','inputs','camera_health','prefix_tolerance','teacher_weights_sha256','teacher_scheduler','teacher_nfe','teacher_seed_rule')}
    cfg['inputs']=dict(cfg['inputs'])
    for f in (PLAN/'RESEARCH_PLAN.md',ROOT/'reports/rotation_reference_20261012/N25_ADMISSION_REPORT.md'):
        cfg['inputs'][str(f)]=common.sha256_file(f)
    cfg.update(schema='n26-banked-paired-reference-v1',run=str(RUN),sources=sources(),endpoints=p['endpoints'],
        feature_dim=p['feature_dim'],head=p['head'],action_stats=p['action_stats'],train=p['train'],
        arms=['student','teacher'],episodes=8,continuation_steps=400,max_teacher_calls=288,
        caps_hours={'bank':1/30,'evaluation':1/3},new_reset_states=0,training_updates=0,automatic_downstream=False,
        reading_rules={'bounded_reference_recovery_gap':'each selected reset has at least one teacher-only successful cut under matched bank input and physical admission',
            'bounded_teacher_recovery_not_demonstrated':'all four teacher continuations fail within fixed400-step bounds',
            'both_policies_recoverable':'all eight continuations succeed; no persistent inability at these cuts',
            'mixed_reference_outcomes':'any other complete pattern; retain uncertainty without extra sampling'},
        scope='two reused development states by two cuts and two policies; initial input bank fixed before outcomes; no historical RGB equality, causal yaw isolation, training, confirmation or novelty')
    return cfg

def prepare():
    if (RUN/'PIPELINE_STATE.json').exists():raise ValueError('launched N26 identity immutable')
    cfg=build();proof=common.read_json(NATIVE)
    if proof['status']!='PASS' or proof['runtime_sources']!=cfg['sources']:raise ValueError('N26 native acceptance mismatch')
    cfg['inputs'][str(NATIVE)]=common.sha256_file(NATIVE);cfg['digest']=contract.digest(cfg)
    common.write_json(PLAN/'CONTRACT.json',cfg);return cfg

def load():return common.read_json(PLAN/'CONTRACT.json')

def validate(cfg):
    if contract.digest({k:v for k,v in cfg.items() if k!='digest'})!=cfg['digest']:raise ValueError('N26 contract drift')
    if sources()!=cfg['sources']:raise ValueError('N26 source drift')
    for p,sha in cfg['inputs'].items():
        if common.sha256_file(p)!=sha:raise ValueError('N26 input drift: '+p)

def decide(cfg,rows):
    wanted={(c['id'],a) for c in cfg['cells'] for a in cfg['arms']}
    if len(rows)!=len(wanted) or {(r['cell_id'],r['arm']) for r in rows}!=wanted or any(not r['valid'] or not r['camera_health_all_valid'] for r in rows):raise ValueError('complete healthy N26 paired matrix required')
    table={c['id']:{a:next(bool(r['success']) for r in rows if r['cell_id']==c['id'] and r['arm']==a) for a in cfg['arms']} for c in cfg['cells']}
    if not any(v['teacher'] for v in table.values()):label='bounded_teacher_recovery_not_demonstrated'
    elif all(all(v.values()) for v in table.values()):label='both_policies_recoverable'
    elif all(any(table[c['id']]['teacher'] and not table[c['id']]['student'] for c in cfg['cells'] if c['seed']==s) for s in {c['seed'] for c in cfg['cells']}):label='bounded_reference_recovery_gap'
    else:label='mixed_reference_outcomes'
    return {'reading':label,'rule':cfg['reading_rules'][label],'successes':table}
