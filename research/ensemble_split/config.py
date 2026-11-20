"""F3: at equal freshness, does temporally ensembling the plan tail recover the plan-following arm?

Three arms, all existing rollout modes, on a brand-new disjoint development pool, with the predicted chunk
captured for the first time:

  baseline_h6  one query per six executed actions, then follow the plan's lanes 0..5   (deployment anchor)
  baseline_h1  a fresh query every step, execute only lane 0                            (F1's feedback arm)
  baseline_te  a fresh query every step, execute the ACT-style temporal ensemble over
               every stored prediction covering the absolute step                        (existing code,
               never measured against the two above at these weights)
"""
import copy
from pathlib import Path
from research.skill_recovery import common
from research.p1_closeout.contract import digest, seed_audit
from research.execution_split import config as previous

ROOT = common.ROOT
PLAN = ROOT / 'plans/20261010_ensemble_split'
RUN = ROOT / 'runs/ensemble_split_20261010'
ARMS = ('baseline_h6', 'baseline_h1', 'baseline_te')
MODES = {'baseline_h6': 'h6', 'baseline_h1': 'h1', 'baseline_te': 'h1_te'}
BASE = 20285001
MAX_PROBE = 900
STATES = 40
BLOCK = 6


def source_map():
    result = previous.source_map()
    paths = [p for p in (ROOT / 'research/ensemble_split').glob('*.py') if p.name != 'monitor.py']
    paths += list((ROOT / 'operations/ensemble_split').glob('*.ps1'))
    paths += list(ROOT.glob('*F3时间集成与计划尾*.bat'))
    for path in paths: result[str(path.relative_to(ROOT))] = common.sha256_file(path)
    return result


def prepare():
    if (RUN / 'PIPELINE_STATE.json').exists(): raise ValueError('cannot change a launched F3 run')
    f2 = previous.load()
    cfg = copy.deepcopy(f2); cfg.pop('digest')
    audit = seed_audit(BASE, MAX_PROBE, ignore_paths=(PLAN, RUN))
    cfg.update(schema='ensemble-split-v1', phase='F3_ENSEMBLE_VS_PLAN_TAIL', run=str(RUN),
               runtime_sources=source_map())
    cfg['diagnostic'].update(arms=list(ARMS), episodes=len(ARMS) * STATES, states=STATES, cap_hours=1.5)
    cfg['revalidation']['budget_per_model_hours'] = 1.5
    cfg.pop('split', None)
    cfg['ensemble'] = {
        'question': 'F2 showed that always executing lane 0 costs -60/-35 pp and that fresher frames add '
                    'nothing (+5 pp). Because a one-step queue can only ever expose lane 0, query cadence '
                    'and lane index are not independent in this stack, so the plan tail can only re-enter '
                    'through aggregation. Does the existing temporal ensemble recover the plan-following arm?',
        'arms': {arm: {'mode': MODES[arm],
                       'conditioning': 'the two newest frames at the current step' if arm != 'baseline_h6'
                                       else 'the two newest frames at the block start, held for six actions',
                       'executed': 'the exp(-0.01*age)-weighted mean over every stored prediction covering '
                                   'the absolute step' if arm == 'baseline_te' else
                                   ('lane 0 of the freshly generated chunk' if arm == 'baseline_h1'
                                    else 'lanes 0..5 of the chunk in order')} for arm in ARMS},
        'block': BLOCK, 'new_base_seed': BASE, 'max_probe': MAX_PROBE, 'states': STATES,
        'seed_audit': audit,
        'pool_provenance': 'a brand-new interval, disjoint from the G2 20274xxx pool and the consumed F1/F2 '
                           '20278001-20278025 pool; physical hashes are produced only after you launch',
        'first_time_instrument': {'predicted_chunks_committed': True,
                                  'arrays': ['captured_replan_steps', 'captured_predicted_chunks'],
                                  'reason': 'no earlier run on this stack stored generated chunks, so the lane '
                                            'source of an executed action was unrecoverable by measurement'},
        'primary': 'baseline_te minus baseline_h6 per fixed model, paired on the same physical states',
        'secondary': 'baseline_te minus baseline_h1 per fixed model',
        'reference': 'baseline_h1 minus baseline_h6 per fixed model, the F1 contrast re-measured on a new pool',
        'lane_telemetry': 'from the committed chunks: head-lane versus later-lane displacement, the fraction '
                          'of a chunk mean motion contributed by lanes 1..5, and per-arm lane accounting',
        'new_trainings': 0, 'teacher_action_queries': 0, 'automatic_next_stage': False,
        'independent_confirmation': False, 'fresh_state_claim': 'development pool, newly sampled; still not '
                                                                'an independent confirmation set',
        'decision': {
            'ensembling_recovers': 'baseline_te minus baseline_h6 within +/-5 pp at both fixed models and '
                                   'baseline_te minus baseline_h1 at or above +10 pp -> the deficit is '
                                   'committing to a single un-aggregated head lane; ensembling is then a '
                                   'deployment-side fix to test for learning, not a new method claim',
            'ensembling_partial': 'baseline_te beats baseline_h1 by at least +10 pp but still sits at or below '
                                  '-15 pp against baseline_h6 at both models -> aggregation recovers part of '
                                  'the tail but cannot substitute for following the plan; the next contract '
                                  'must target receding-horizon consistency in training',
            'tail_carries_nothing': 'baseline_te within +/-5 pp of baseline_h1 at both models -> the predicted '
                                    'tail adds nothing usable at these weights; close the plan-progression '
                                    'deployment line and turn to rotation/endgame supervision',
            'unresolved': 'any other pattern, or an incomplete window, or a model that never reaches the '
                          'ensemble stage -> keep the evidence, name the confound, spend no further budget '
                          'on this version'}}
    cfg['inputs'].update({str(previous.PLAN / 'CONTRACT.json'): common.sha256_file(previous.PLAN / 'CONTRACT.json')})
    cfg['digest'] = digest(cfg)
    target = PLAN / 'CONTRACT.json'
    if target.exists() and common.read_json(target) != cfg:
        prior = common.read_json(target)
        common.write_json(PLAN / 'preparation_history' / (prior['digest'] + '.json'), prior)
    common.write_json(target, cfg)
    common.write_json(PLAN / 'READINESS.json', {'status': 'PREPARED_NOT_LAUNCHED', 'digest': cfg['digest'],
                      'episodes': len(ARMS) * STATES * len(cfg['diagnostic']['train_seeds']),
                      'new_states_to_materialize_on_launch': STATES, 'new_training_updates': 0,
                      'predicted_chunks_will_be_committed': True})
    return cfg


def load(): return common.read_json(PLAN / 'CONTRACT.json')


def decision_gate(cfg):
    """The reading table, tolerating the shape the launched contract archived.

    This file used to end the ensemble assignment with a stray comma, so the
    launched F3 contract holds a single-element list while a repaired prepare
    writes a dict. Both are readable; neither may silently lose the rules.
    """
    ensemble = cfg['ensemble']
    if not isinstance(ensemble, dict):
        ensemble = ensemble[0]
    gate = ensemble['decision']
    if set(gate) != {'ensembling_recovers', 'ensembling_partial', 'tail_carries_nothing', 'unresolved'}:
        raise ValueError('F3 decision table is not the four registered readings')
    return gate


def accepted_sources(cfg, revisions=None):
    accepted = cfg['runtime_sources']
    allowed = {f'research/ensemble_split/{name}.py' for name in ('config', 'control', 'worker')}
    paths = sorted((RUN / 'contract_runtime_revisions').glob('*.json')) if revisions is None else revisions
    for path in paths:
        revision = common.read_json(path)
        if (revision['contract_digest'] != cfg['digest'] or revision['old_sources'] != accepted
                or not revision['user_authorization'] or revision['budget_changed']
                or revision['scientific_inputs_changed']):
            raise ValueError('invalid append-only runtime revision')
        if common.sha256_file(revision['verification_file']) != revision['verification_sha256']:
            raise ValueError('runtime revision verification changed')
        changes = {p.replace('\\', '/') for p in set(accepted) | set(revision['new_sources'])
                   if accepted.get(p) != revision['new_sources'].get(p)}
        if not changes <= allowed: raise ValueError('revision touches scientific or foreign sources')
        accepted = revision['new_sources']
    return accepted


def validate(cfg):
    if digest({k: v for k, v in cfg.items() if k != 'digest'}) != cfg['digest']:
        raise ValueError('F3 contract drift')
    if source_map() != accepted_sources(cfg): raise ValueError('F3 source drift; verified append-only repair required')
    if common.sha256_file(cfg['feedback']['reference_result']) != cfg['feedback']['reference_sha256']:
        raise ValueError('upstream G2 result drift')
    for name, sha in cfg['revalidation']['upstream_manifest'].items():
        if common.sha256_file(ROOT / name if not Path(name).is_absolute() else name) != sha:
            raise ValueError('upstream receipt drift: ' + name)
    for path, expected in cfg['inputs'].items():
        if common.sha256_file(path if Path(path).is_absolute() else ROOT / path) != expected:
            raise ValueError('input drift: ' + path)
    if (RUN / 'RESETS_MATERIALIZED.json').exists():
        payload = common.read_json(RUN / 'RESETS_MATERIALIZED.json')
        if payload['base_seed'] != BASE or len(payload['resets']) != STATES:
            raise ValueError('materialized F3 pool identity mismatch')


def load_cfg():
    """The launched pool bound onto the contract, for use once materialization exists."""
    cfg = load()
    return effective_cfg(cfg, common.read_json(RUN / 'RESETS_MATERIALIZED.json'))


def effective_cfg(cfg, payload):
    if payload['base_seed'] != BASE or len(payload['resets']) != STATES:
        raise ValueError('F3 reset identity mismatch')
    result = copy.deepcopy(cfg); result.pop('digest', None)
    result['diagnostic'].update(reset_payload=payload,
                               registered_initial_hashes={str(e['seed']): e['initial_state_sha256']
                                                          for e in payload['resets']})
    result['digest'] = digest(result)
    return result


def model_cfg(cfg, seed):
    if seed not in cfg['diagnostic']['train_seeds']: raise ValueError('unregistered model')
    result = copy.deepcopy(cfg); result.pop('digest')
    result['diagnostic'].update(train_seeds=[seed], episodes=len(ARMS) * result['diagnostic']['states'],
                                cap_hours=result['revalidation']['budget_per_model_hours'])
    result['digest'] = digest(result); return result
