from copy import deepcopy
from pathlib import Path
from research.skill_recovery import common
from research.p1_closeout.contract import read, digest

ROOT=common.ROOT
RUN=ROOT/'runs/paper_encoder_control_20261013'
PLAN=ROOT/'plans/20261013_paper_encoder_control'
REPORT=ROOT/'reports/paper_encoder_control_20261013'
REFERENCE=ROOT/'runs/fte_bridge_20261007'
MODEL=REPORT/'UNTRAINED_ENCODER.pt'

def sources():
    files=set(common.runtime_source_identity())
    files.update(p.relative_to(ROOT).as_posix() for p in (ROOT/'research/paper_encoder_control').glob('*.py'))
    files.update(p.relative_to(ROOT).as_posix() for p in (ROOT/'operations/paper_encoder_control').glob('*.ps1'))
    files.update(['research/p1_closeout/pipeline.py','research/p1_closeout/contract.py',
        'research/p1_closeout/runtime.py','research/p1_closeout/evaluation.py','research/p1_closeout/monitor.py',
        'research/deployment_efficiency/g05_teacher_cache.py','research/g2_diagnostic/control.py',
        'research/baseline_stability/control.py','research/angular_supervision/runtime.py',
        'research/followup_suite/resources.py','research/perception_lifecycle/probe.py',
        'src/spatial/backend.py','src/spatial/runtime.py'])
    return {p:common.sha256_file(ROOT/p) for p in sorted(files)}

def build():
    cfg=deepcopy(read(ROOT/'plans/20261008_p1_closeout/CONTRACT.json'))
    cube=ROOT/'extensions/manipulation_lab'
    cfg['inputs']={p:h for p,h in cfg['inputs'].items() if not Path(p).is_relative_to(cube)}
    for p in (PLAN/'RESEARCH_PLAN.md',REFERENCE/'FEATURES_MANIFEST.json',REFERENCE/'BRIDGE_CONFIG.json',
              REFERENCE/'FTE_SPLIT.json',REFERENCE/'ACTION_STATS.json',
              ROOT/'runs/p1_closeout_20261008/evaluation/final_states/RESETS_MATERIALIZED.json'):
        cfg['inputs'][str(p)]=common.sha256_file(p)
    cfg.update(schema='same-graph-encoder-control-v1',sources=sources(),runtime_sources=sources(),
        scope='fixed trained versus untrained visual weights; retained-pool comparison',
        encoder_seed=42001,episodes=200,max_steps=1000,max_eval_calls_per_seed=16900,
        retry_allowance_calls=200,max_train_attempts_per_seed=3016,teacher_denoising_queries=0,
        hard_time_cap=False,resets=read(ROOT/'runs/p1_closeout_20261008/evaluation/final_states/RESETS_MATERIALIZED.json')['resets'])
    cfg.pop('digest',None);cfg['digest']=digest(cfg);return cfg

def validate(cfg):
    if digest({k:v for k,v in cfg.items() if k!='digest'})!=cfg['digest'] or sources()!=cfg['sources']:
        raise ValueError('encoder-control source/contract drift')
    for p,h in cfg['inputs'].items():
        if common.sha256_file(p)!=h:raise ValueError('encoder-control input drift:'+p)

def load():return read(PLAN/'CONTRACT.json')

def prepare():
    if (RUN/'PIPELINE_STATE.json').exists():raise ValueError('existing exact run cannot prepare again')
    cfg=build();proof=read(REPORT/'NATIVE_ACCEPTANCE.json')
    if proof['status']!='PASS' or proof['sources']!=cfg['sources']:raise ValueError('current native qualification required')
    for p in (MODEL,REPORT/'ENCODER_IDENTITY.json',REPORT/'NATIVE_ACCEPTANCE.json',
              REPORT/'cache/FEATURES_MANIFEST.json'):
        cfg['inputs'][str(p)]=common.sha256_file(p)
    for v in read(REPORT/'cache/FEATURES_MANIFEST.json')['episodes'].values():
        if v.get('file'):
            p=REPORT/'cache'/v['file'];cfg['inputs'][str(p)]=common.sha256_file(p)
    cfg['digest']=digest({k:v for k,v in cfg.items() if k!='digest'});validate(cfg)
    common.write_json(PLAN/'CONTRACT.json',cfg);return cfg
