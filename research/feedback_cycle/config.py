import copy
from pathlib import Path
from research.skill_recovery import common
from research.p1_closeout.contract import digest,seed_audit
from research.g2_revalidation import config as previous

ROOT=common.ROOT
PLAN=ROOT/'plans/20261010_feedback_cycle'
RUN=ROOT/'runs/feedback_cycle_20261010'
ARMS=('baseline_h6','baseline_h1','noise_a','anti_a','noise_b','anti_b')
BASE=20278001


def source_map():
    result=previous.source_map()
    paths=[p for p in (ROOT/'research/feedback_cycle').glob('*.py') if p.name!='monitor.py']
    paths+=list((ROOT/'operations/feedback_cycle').glob('*.ps1'))
    paths+=list(ROOT.glob('*F1新初态反馈*.bat'))
    for p in paths:result[str(p.relative_to(ROOT))]=common.sha256_file(p)
    return result


def prepare():
    if (RUN/'PIPELINE_STATE.json').exists():raise ValueError('cannot change launched feedback cycle')
    ref=previous.RUN/'RESULT.json';result=common.read_json(ref)
    if result.get('status')!='COMPLETE' or not result.get('scientific_comparison_qualified'):
        raise ValueError('qualified G2 execution required')
    cfg=copy.deepcopy(previous.load());cfg.pop('digest')
    seed_audit(BASE,500,ignore_paths=(PLAN,RUN))
    cfg.update(schema='fresh-feedback-diagnostic-v1',phase='F1_FRESH_NOISE_AND_FEEDBACK',run=str(RUN),runtime_sources=source_map())
    cfg['diagnostic'].update(arms=list(ARMS),episodes=240,states=20)
    cfg['feedback']={'fresh_base_seed':BASE,'max_probe':500,'states':20,
                     'preflight_resets':cfg['diagnostic']['reset_payload'],
                     'reference_result':str(ref),'reference_sha256':common.sha256_file(ref),
                     'comparison':'H6 unchanged vs H1 real new observation after every action; four fixed X-noise/sign arms at H6',
                     'noise_primary':'average all four fixed draw/sign outcomes per physical reset versus H6; no best-arm selection',
                     'feedback_primary':'paired H1 minus H6 by physical reset, separately at each fixed model seed',
                     'new_trainings':0,'automatic_next_stage':False,'independent_confirmation':False,
                     'decision':'replication and execution-mechanism development evidence; original G2 directional gate remains unchanged'}
    cfg['digest']=digest(cfg)
    target=PLAN/'CONTRACT.json'
    if target.exists() and common.read_json(target)!=cfg:
        old=common.read_json(target);common.write_json(PLAN/'preparation_history'/f'{old["digest"]}.json',old)
    common.write_json(target,cfg)
    common.write_json(PLAN/'READINESS.json',{'status':'PREPARED_NOT_LAUNCHED','digest':cfg['digest'],'episodes':240,
                      'new_simulation_started':False,'resets':'late materialization on authorized launch; no invented physical hashes'})
    return cfg


def load():return common.read_json(PLAN/'CONTRACT.json')


def accepted_sources(cfg,revisions=None):
    """Walk the run's append-only repair chain; only orchestration may drift.

    The contract chain lives apart from RUN/'runtime_revisions', which common.worker_session reads with a
    different identity root; sharing one directory would make either reader reject the other's entries.
    """
    accepted=cfg['runtime_sources']
    allowed={'research/feedback_cycle/config.py','research/feedback_cycle/control.py'}
    paths=sorted((RUN/'contract_runtime_revisions').glob('*.json')) if revisions is None else revisions
    for path in paths:
        revision=common.read_json(path)
        if (revision['contract_digest']!=cfg['digest'] or revision['old_sources']!=accepted
                or not revision['user_authorization'] or revision['budget_changed']
                or revision['scientific_inputs_changed']):
            raise ValueError('invalid append-only runtime revision')
        if common.sha256_file(revision['verification_file'])!=revision['verification_sha256']:
            raise ValueError('runtime revision verification changed')
        changes={p.replace('\\','/') for p in set(accepted)|set(revision['new_sources'])
                 if accepted.get(p)!=revision['new_sources'].get(p)}
        if not changes<=allowed:raise ValueError('runtime revision touches scientific or foreign sources')
        accepted=revision['new_sources']
    return accepted


def validate(cfg):
    if digest({k:v for k,v in cfg.items() if k!='digest'})!=cfg['digest']:raise ValueError('feedback contract drift')
    if source_map()!=accepted_sources(cfg):raise ValueError('feedback source drift; verified append-only repair required')
    if common.sha256_file(cfg['feedback']['reference_result'])!=cfg['feedback']['reference_sha256']:raise ValueError('upstream result drift')
    for p,h in {**cfg['inputs'],**cfg['revalidation']['upstream_manifest']}.items():
        if common.sha256_file(ROOT/p if not Path(p).is_absolute() else p)!=h:raise ValueError('input/upstream drift: '+p)


def effective_cfg(cfg,payload=None):
    payload=payload or common.read_json(RUN/'RESETS_MATERIALIZED.json')
    if payload['base_seed']!=BASE or len(payload['resets'])!=20:raise ValueError('fresh reset identity mismatch')
    result=copy.deepcopy(cfg);result.pop('digest',None);result['diagnostic']['reset_payload']=payload
    result['diagnostic']['registered_initial_hashes']={str(e['seed']):e['initial_state_sha256'] for e in payload['resets']}
    result['digest']=digest(result)
    return result


def model_cfg(cfg,seed):
    if seed not in (6101,6102):raise ValueError('unregistered model')
    result=copy.deepcopy(cfg);result.pop('digest')
    result['diagnostic'].update(train_seeds=[seed],episodes=len(ARMS)*result['diagnostic']['states'],
                                cap_hours=result['revalidation']['budget_per_model_hours'])
    result['digest']=digest(result);return result
