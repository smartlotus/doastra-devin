from pathlib import Path
from research.skill_recovery import common
from research.p1_closeout.contract import digest, seed_audit

ROOT=common.ROOT;RUN=ROOT/'runs/g1_noise_removal_20261013'
PLAN=ROOT/'plans/20261013_chunk_mixture';REPORT=ROOT/'reports/chunk_mixture_20261013'
BASE=20320001;SPAN=500


def sources():
    old=common.read_json(ROOT/'plans/20261009_g1_generative/CONTRACT.json')
    out=common.runtime_source_identity()
    paths=set(old['runtime_sources'])
    paths.update(p.relative_to(ROOT).as_posix() for p in (ROOT/'research/chunk_mixture').glob('*.py'))
    paths.update(['research/angular_supervision/runtime.py','research/followup_suite/resources.py',
        'research/shared_cut/runner.py','research/shared_cut/gpu.py','research/perception_lifecycle/probe.py',
        'research/lane_provenance.py','research/g2_diagnostic/control.py','research/baseline_stability/control.py',
        'operations/chunk_mixture/entry.ps1'])
    out.update({p:common.sha256_file(ROOT/p) for p in sorted(paths)})
    return out


def base():
    old=common.read_json(ROOT/'plans/20261009_g1_generative/CONTRACT.json')
    expected=old['runtime_sources']['research/p1_closeout/long_term.py']
    if common.sha256_file(ROOT/'research/p1_closeout/long_term.py')!=expected:raise ValueError('G1 source changed')
    inputs={p:h for p,h in old['inputs'].items() if not Path(p).is_relative_to(ROOT/'extensions/manipulation_lab')}
    endpoints={}
    for seed in (6101,6102):
        run=ROOT/f'runs/g1_generative_20261009/long_term/generative_{seed}'
        receipt=common.read_json(run/'RESULT.json');entry=common.read_json(run/'CHECKPOINT.json')['current']
        if receipt['checkpoint_sha256']!=entry['sha256']:raise ValueError('original G1 endpoint identity')
        endpoints[str(seed)]={'file':str(run/entry['file']),'sha256':entry['sha256']}
        for p in (run/'RESULT.json',run/'CHECKPOINT.json',run/entry['file']):inputs[str(p)]=common.sha256_file(p)
    for p in (PLAN/'RESEARCH_PLAN.md',REPORT/'G1_SAVED_DIAGNOSIS.json'):
        inputs[str(p)]=common.sha256_file(p)
    cfg={'schema':'g1-noise-removal-v1','endpoints':endpoints,'inputs':inputs,'sources':sources(),
         'action_stats':str(ROOT/'runs/fte_bridge_20261007/ACTION_STATS.json'),
         'models':[f'{arm}_{s}' for s in (6101,6102) for arm in ('sample','component_center')],
         'max_steps':1000,'episodes':80,'max_forward_attempts':13600,'replay_allowance':240,
         'camera_health':{'min_std_uint8':1.,'max_zero_fraction':.99},'hard_time_cap':False,
         'optimizer_updates':0,'teacher_queries':0,'scope':'fixed G1 weights;within-component noise intervention only'}
    for p,h in inputs.items():
        if common.sha256_file(p)!=h:raise ValueError('frozen input drift:'+p)
    return cfg


def build():
    cfg=base();path=RUN/'states/RESETS_MATERIALIZED.json'
    cfg['resets']=common.read_json(path)['resets'];cfg['inputs'][str(path)]=common.sha256_file(path)
    cfg['seed_audit']=seed_audit(BASE,SPAN,ignore_paths=(PLAN,REPORT,RUN))
    cfg['digest']=digest(cfg);return cfg


def validate(cfg):
    if digest({k:v for k,v in cfg.items() if k!='digest'})!=cfg['digest'] or sources()!=cfg['sources']:
        raise ValueError('G1 noise-removal contract/source drift')
    for p,h in cfg['inputs'].items():
        if common.sha256_file(p)!=h:raise ValueError('G1 noise-removal input drift:'+p)


def load():return common.read_json(PLAN/'CONTRACT.json')


def prepare():
    if (RUN/'PIPELINE_STATE.json').exists():raise ValueError('existing run cannot be re-prepared')
    cfg=build();native=common.read_json(REPORT/'NATIVE_ACCEPTANCE.json')
    if native['status']!='PASS' or native['sources']!=cfg['sources']:raise ValueError('matching native evidence required')
    cfg['inputs'][str(REPORT/'NATIVE_ACCEPTANCE.json')]=common.sha256_file(REPORT/'NATIVE_ACCEPTANCE.json')
    cfg['digest']=digest({k:v for k,v in cfg.items() if k!='digest'});validate(cfg)
    common.write_json(PLAN/'CONTRACT.json',cfg);return cfg
