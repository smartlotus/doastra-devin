from pathlib import Path
from research.skill_recovery import common
from research.p1_closeout.contract import digest
from . import data

ROOT=common.ROOT;RUN=ROOT/'runs/nonlinear_geometry_20261013';PLAN=ROOT/'plans/20261013_nonlinear_geometry';REPORT=ROOT/'reports/nonlinear_geometry_20261013'

def sources():
    paths=[p for p in (ROOT/'research/nonlinear_geometry').glob('*.py')]
    paths += [ROOT/p for p in ('research/action_effect/model.py','research/baseline_stability/training.py','research/angular_supervision/runtime.py','research/p1_closeout/runtime.py','research/p1_closeout/pipeline.py')]
    return {p.relative_to(ROOT).as_posix():common.sha256_file(p) for p in paths}|common.runtime_source_identity()

def build():
    material=data.prepare()
    cfg={'schema':'nonlinear-geometry-probe-v1','material':material,'sources':sources(),'seed':6101,'updates':2000,'max_attempted_updates':2020,'checkpoint_every':20,'batch':256,'lr':0.0003,'weight_decay':0,'loss':'MSE over nine training-only standardized targets','architecture':[266,128,128,9],'activations':'LayerNorm/GELU','dtype':'float32','tf32':False,'cuda_deterministic':True,'primary':'equal-reset yaw sin/cos RMSE below fixed ridge and constant;descriptive development signal only','scope':'zero actor/encoder updates,rollouts or teacher queries;stage-one paper stays closed','authorization':'User continuation after stage-one completion on 2026-10-13;bounded saved-data method diagnosis under the publication/research Goal'}
    cfg['digest']=digest(cfg);return cfg

def validate(cfg):
    if cfg['digest']!=digest({k:v for k,v in cfg.items() if k!='digest'}) or cfg['sources']!=sources():raise ValueError('probe source/contract drift')
    data.validate(cfg['material'])

def prepare():
    if (RUN/'PIPELINE_STATE.json').exists():raise ValueError('existing probe run retained')
    cfg=build();proof=common.read_json(REPORT/'NATIVE_ACCEPTANCE.json')
    if proof['status']!='PASS' or proof['sources']!=cfg['sources']:raise ValueError('matching native GPU acceptance required')
    PLAN.mkdir(parents=True,exist_ok=True);common.write_json(PLAN/'CONTRACT.json',cfg)
    return cfg

def load():return common.read_json(PLAN/'CONTRACT.json')
