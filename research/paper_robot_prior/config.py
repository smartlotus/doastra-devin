from pathlib import Path
from copy import deepcopy
from research.skill_recovery import common
from research.p1_closeout.contract import read,digest

ROOT=common.ROOT
RUN=ROOT/'runs/paper_robot_prior_20261012'
PLAN=ROOT/'plans/20261012_paper_robot_prior'
REPORT=ROOT/'reports/paper_robot_prior_20261012'
MODEL=ROOT/'.runtime/cache/models/r3m18/convnet.pt'
FULL=MODEL.with_name('model.pt')


def sources():
    out=common.runtime_source_identity()
    paths=sorted((ROOT/'research/paper_robot_prior').glob('*.py'))
    paths += [ROOT/p for p in ['research/p1_closeout/pipeline.py','research/p1_closeout/training.py',
        'research/p1_closeout/model.py','research/p1_closeout/data.py','research/p1_closeout/runtime.py',
        'research/g2_diagnostic/control.py','research/baseline_stability/control.py',
        'research/angular_supervision/runtime.py','research/followup_suite/resources.py',
        'research/perception_lifecycle/probe.py','src/spatial/backend.py','src/spatial/runtime.py']]
    out.update({p.relative_to(ROOT).as_posix():common.sha256_file(p) for p in paths})
    return out


def build():
    old=read(ROOT/'plans/20261008_p1_closeout/CONTRACT.json')
    cfg=deepcopy(old);cube=ROOT/'extensions/manipulation_lab'
    cfg['inputs']={p:h for p,h in old['inputs'].items() if not Path(p).is_relative_to(cube)}
    if common.sha256_file(FULL)!='b4dd6f407416889b864c70af974f416daacae0dd360334b5045861120ae336d2' or common.sha256_file(MODEL)!='4d1a4c80f159452f7578a6247f4df5eac6829b342508700926288a247290a835':
        raise ValueError('official/derived R3M weights differ')
    cfg['inputs'][str(FULL)]=common.sha256_file(FULL);cfg['inputs'][str(MODEL)]=common.sha256_file(MODEL)
    for p in [PLAN/'RESEARCH_PLAN.md',ROOT/'runs/p1_closeout_20261008/evaluation/final_states/RESETS_MATERIALIZED.json']:
        cfg['inputs'][str(p)]=common.sha256_file(p)
    for p,h in cfg['inputs'].items():
        if common.sha256_file(p)!=h:raise ValueError('R3M task input drift:'+p)
    cfg.update(schema='p1-robot-prior-v1',source_p1_digest=old['digest'],backbone_path=str(MODEL),
        runtime_sources=sources(),sources=sources(),scope='two fixed frozen R3M18 compact BC recipes on retained P1 pool; not independent confirmation',
        episodes=200,max_steps=1000,max_eval_calls_per_seed=16900,retry_allowance_calls=200,
        hard_time_cap=False,teacher_denoising_queries=0,
        resets=read(ROOT/'runs/p1_closeout_20261008/evaluation/final_states/RESETS_MATERIALIZED.json')['resets'])
    cfg['caps_hours']=dict(train_per_arm_seed=1.,eval_per_model=1.,cost_per_model=.25)
    cfg.pop('digest',None);cfg['digest']=digest(cfg)
    return cfg


def validate(cfg):
    if digest({k:v for k,v in cfg.items() if k!='digest'})!=cfg['digest'] or sources()!=cfg['sources']:
        raise ValueError('R3M contract/source drift')
    for p,h in cfg['inputs'].items():
        if common.sha256_file(p)!=h:raise ValueError('R3M input drift:'+p)


def load():return read(PLAN/'CONTRACT.json')


def prepare():
    if (RUN/'PIPELINE_STATE.json').exists():raise ValueError('launched R3M identity immutable')
    cfg=build();proof=read(REPORT/'NATIVE_ACCEPTANCE.json')
    if proof['status']!='PASS' or proof['sources']!=cfg['sources']:raise ValueError('native R3M acceptance required')
    cfg['inputs'][str(REPORT/'NATIVE_ACCEPTANCE.json')]=common.sha256_file(REPORT/'NATIVE_ACCEPTANCE.json')
    cfg['inputs'][str(REPORT/'CACHE_MANIFEST.json')]=common.sha256_file(REPORT/'CACHE_MANIFEST.json')
    cache=REPORT/'FEATURES.npz';cfg['inputs'][str(cache)]=common.sha256_file(cache)
    cfg['digest']=digest({k:v for k,v in cfg.items() if k!='digest'})
    common.write_json(PLAN/'CONTRACT.json',cfg);return cfg
