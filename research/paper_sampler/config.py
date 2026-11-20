from pathlib import Path
from research.skill_recovery import common
from research.p1_closeout.contract import digest, read

ROOT = common.ROOT
PLAN = ROOT/'plans/20261012_paper_sampler'
RUN = ROOT/'runs/paper_sampler_20261012'
NATIVE = ROOT/'reports/paper_sampler_20261012/NATIVE_ACCEPTANCE.json'
P1_PLAN = ROOT/'plans/20261008_p1_closeout/CONTRACT.json'
P1_RUN = ROOT/'runs/p1_closeout_20261008'
POOL = P1_RUN/'evaluation/final_states/RESETS_MATERIALIZED.json'


def sources():
    paths = sorted((ROOT/'research/paper_sampler').glob('*.py'))
    paths += [ROOT/p for p in ['research/p1_closeout/pipeline.py',
        'research/p1_closeout/runtime.py', 'research/p1_closeout/data.py',
        'research/p1_closeout/monitor.py', 'research/g2_diagnostic/control.py',
        'research/baseline_stability/control.py', 'research/angular_supervision/runtime.py',
        'research/followup_suite/resources.py', 'research/fte_followup/recovery_validation.py',
        'research/deployment_efficiency/g04_runner.py', 'research/deployment_efficiency/g05_teacher_cache.py',
        'src/spatial/backend.py', 'src/spatial/runtime.py', 'scripts/run.ps1']]
    paths.append(ROOT/'research/perception_lifecycle/probe.py')
    out = common.runtime_source_identity()
    out.update({p.relative_to(ROOT).as_posix():common.sha256_file(p) for p in paths})
    return out


def build():
    prior = read(P1_PLAN)
    if read(P1_RUN/'PIPELINE_STATE.json')['status'] != 'COMPLETE' or common.owner_alive(P1_RUN):
        raise ValueError('released P1 evidence required')
    pool = read(POOL)
    if len(pool['resets']) != 100 or len({r['seed'] for r in pool['resets']}) != 100:
        raise ValueError('retained P1 pool is incomplete')
    teacher = Path(prior['teacher_prior']['source'])
    inputs = {p:sha for p,sha in prior['inputs'].items()
              if Path(p).is_relative_to(teacher) or 'G05_PROTOCOL' in p or
              Path(p).is_relative_to(ROOT/'runs/fte_bridge_20261007') or
              Path(p).is_relative_to(ROOT/'runs/fte_success_data_20261007')}
    # Pin original comparative rows and the actual training input receipt/split.
    for p in [P1_PLAN,POOL,P1_RUN/'ANALYSIS.json',ROOT/'runs/fte_bridge_20261007/FTE_SPLIT.json',
              PLAN/'RESEARCH_PLAN.md']:
        inputs[str(p)] = common.sha256_file(p)
    for p in inputs:
        if common.sha256_file(p) != inputs[p]:
            raise ValueError('supplement input drift: '+p)
    return {'schema':'p1-ddim25-supplement-v1','sources':sources(),'inputs':inputs,
        'resets':pool['resets'],'prior_contract_digest':prior['digest'],
        'scheduler_override':{'class':'DDIMScheduler','num_inference_steps':25,'eta':0.0},
        'episodes':100,'max_steps':1000,'raw_slice':[1,7],'served_actions':6,
        'success_dxy_m':.015,'success_yaw_deg':5.,'max_teacher_attempts':17011,
        'max_eval_attempts':16900,'nominal_hours':2.,'hard_time_cap':False,
        'retry_allowance_calls':200,'training_updates':0,
        'cost':{'warmup':10,'repeats':100,'precision':'float32','scope':prior['cost']['scope']},
        'inference_seed_rule':'episode torch/NumPy/Python seed 1000000+reset; per-call torch.randint then TeacherChunkServer global reseed, as original P1; different scheduler consumes different RNG draws',
        'cost_seed_rule':'per-call fixed seed 7301000+index',
        'scope':'later sampler-recipe study on retained P1 test states; no new independent confirmation',
        'pause_boundary':'finish current episode (<=1000 controls /167 calls), commit, then stop; requests shown during episode',
        'source_p1_config':str(P1_PLAN)}


def validate(cfg):
    if digest({k:v for k,v in cfg.items() if k!='digest'}) != cfg['digest']:
        raise ValueError('sampler contract digest mismatch')
    accepted=cfg['sources']
    for path in sorted((RUN/'sampler_runtime_revisions').glob('*.json')):
        revision=read(path)
        if (revision['old_sources']!=accepted or revision['original_sources']!=cfg['sources'] or
            revision['contract_digest']!=cfg['digest'] or not revision['user_authorization'] or
            revision['scientific_contract_changed'] or revision['budget_changed']):
            raise ValueError('invalid sampler operational revision')
        proof=Path(revision['verification_file'])
        if common.sha256_file(proof)!=revision['verification_sha256'] or read(proof)['status']!='PASS':
            raise ValueError('operational repair verification drift')
        accepted=revision['new_sources']
    if sources() != accepted:
        raise ValueError('sampler source drift; exact run retained')
    for p,sha in cfg['inputs'].items():
        if common.sha256_file(p) != sha:
            raise ValueError('sampler input drift: '+p)


def prepare():
    if (RUN/'PIPELINE_STATE.json').exists():
        raise ValueError('existing sampler run cannot prepare again')
    cfg=build();proof=read(NATIVE)
    if proof['status']!='PASS' or proof['sources']!=cfg['sources']:
        raise ValueError('actual native acceptance missing or stale')
    cfg['inputs'][str(NATIVE)]=common.sha256_file(NATIVE)
    cfg['digest']=digest(cfg)
    common.write_json(PLAN/'CONTRACT.json',cfg)
    return cfg


def load():
    return read(PLAN/'CONTRACT.json')
