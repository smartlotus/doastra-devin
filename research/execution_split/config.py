"""F2 contract: one new control arm, paired against F1's already committed anchors.

h6 and h1 are not re-run. Their committed units are re-verified against F1's own child identity and
used as the two other corners of a three-corner decomposition:

  lane0_frozen_window - baseline_h6 -> queued-tail truncation alone (same within-block staleness)
  baseline_h1 - lane0_frozen_window -> conditioning recency alone (same horizon, same query count)
"""
import copy
from pathlib import Path
from research.skill_recovery import common
from research.p1_closeout.contract import digest
from research.feedback_cycle import config as previous

ROOT = common.ROOT
PLAN = ROOT / 'plans/20261010_execution_split'
RUN = ROOT / 'runs/execution_split_20261010'
ARM = 'baseline_lane0_frozen'
ARMS = (ARM,)
BLOCK = 6
ANCHOR_ARMS = ('baseline_h6', 'baseline_h1')


def source_map():
    result = previous.source_map()
    paths = [p for p in (ROOT / 'research/execution_split').glob('*.py') if p.name != 'monitor.py']
    paths += list((ROOT / 'operations/execution_split').glob('*.ps1'))
    paths += list(ROOT.glob('*F2队列截断与观察时效*.bat'))
    for path in paths: result[str(path.relative_to(ROOT))] = common.sha256_file(path)
    return result


def anchor_identity(seed):
    """Rebuild F1's child identity so its committed units are verified, not trusted."""
    f1_cfg = previous.load()
    payload = common.read_json(previous.RUN / 'RESETS_MATERIALIZED.json')
    return f1_cfg, payload, previous.model_cfg(previous.effective_cfg(f1_cfg, payload), seed)


def anchor_rows(seed):
    """Read F1's two anchor arms for one model through F1's own verification path."""
    from research.g2_diagnostic.runner import verified_unit
    f1_cfg, payload, child_cfg = anchor_identity(seed)
    run = previous.RUN / f'model_{seed}'
    rows = {}
    for arm in ANCHOR_ARMS:
        collected = []
        for entry in payload['resets']:
            key = f'{seed}|{arm}|{entry["seed"]}'
            saved = verified_unit(run, key, child_cfg)
            if saved is None or not saved[0]['valid'] or saved[0]['initial_state_sha256'] != entry['initial_state_sha256']:
                raise ValueError(f'F1 anchor unit unavailable or changed: {key}')
            row = saved[0]
            collected.append({'key': key, 'reset_seed': int(entry['seed']),
                              'initial_state_sha256': row['initial_state_sha256'], 'success': bool(row['success']),
                              'valid': bool(row['valid']),
                              'stage': row.get('stage'), 'generations': row.get('generations'),
                              'wall_s': row.get('wall_s'), 'steps': row.get('steps'),
                              'contract_digest': row['contract_digest']})
        if len(collected) != 20: raise ValueError('F1 anchor arm is incomplete')
        rows[arm] = collected
    return rows



def prepare():
    if (RUN / 'PIPELINE_STATE.json').exists(): raise ValueError('cannot change a launched F2 run')
    f1_cfg, payload, _ = anchor_identity(6101)
    if payload['base_seed'] != previous.BASE or len(payload['resets']) != 20:
        raise ValueError('F1 materialized reset identity mismatch')
    seeds = [entry['seed'] for entry in payload['resets']]
    if len(set(seeds)) != 20: raise ValueError('F1 reset pool is not 20 distinct states')
    cfg = copy.deepcopy(f1_cfg); cfg.pop('digest')
    cfg.update(schema='execution-split-v1', phase='F2_QUEUE_TAIL_VS_RECENCY', run=str(RUN),
               runtime_sources=source_map())
    cfg['diagnostic'].update(arms=list(ARMS), episodes=len(ARMS) * 20, states=20, cap_hours=0.5)
    cfg['revalidation']['budget_per_model_hours'] = 0.5
    cfg['split'] = {
        'question': 'is the F1 one-action-then-observe penalty caused by discarding the queued action tail, '
                    'or by feeding the model more recent frames? h1 changes both at once.',
        'new_arm': {'id': ARM, 'horizon': 1, 'conditioning': f'the window captured at the first step of each '
                      f'{BLOCK}-step block is reused for all {BLOCK} calls in that block',
                    'executed_lane': 0,
                    'same_as': 'baseline_h1 in horizon, per-step replanning and query count; same within-block '
                               'staleness schedule as baseline_h6'},
        'block': BLOCK,
        'rollout_payload': payload,
        'input_check_pool': 'diagnostic.reset_payload stays the inherited preflight pool so the camera and '
                            'first-action parity check keeps its registered golden actions; only the rollout '
                            'pool is the F1 fresh-state set',
        'anchors': {'source_run': str(previous.RUN), 'arms': list(ANCHOR_ARMS),
                    'source_contract_digest': f1_cfg['digest'],
                    'source_result_sha256': common.sha256_file(previous.RUN / 'RESULT.json'),
                    'resets_sha256': common.sha256_file(previous.RUN / 'RESETS_MATERIALIZED.json'),
                    'episodes_per_arm_per_model': 20},
        'primary': f'{ARM} minus baseline_h6 per model, paired on the same physical initial states',
        'secondary': f'baseline_h1 minus {ARM} per model',
        'total_for_additivity': 'baseline_h1 minus baseline_h6 (already measured in F1)',
        'pool_reuse': {'fresh_states': False,
                       'reused_from': str(previous.RUN / 'RESETS_MATERIALIZED.json'),
                       'base_seed': payload['base_seed'], 'states': 20,
                       'note': 'these 20 development states were consumed by F1; pairing is the point, and no '
                               'fresh-state or generalization claim may be made from this cycle'},
        'next_confirmation_pool': 'a further disjoint interval must be chosen for any confirmation stage; '
                                  '20278001-20278025 may not be called new again',
        'new_training_updates': 0, 'teacher_action_queries': 0, 'automatic_next_stage': False,
        'independent_confirmation': False,
        'decision': {
            'truncation_dominant': 'primary at or below -15 pp at both fixed seeds and secondary within +/-5 pp '
                                   '-> the loss is plan execution, not feedback frequency; any method contract '
                                   'must fix executed-horizon/plan progression, not raise query rate',
            'recency_dominant': 'primary within +/-5 pp and secondary at or below -15 pp -> the loss is '
                                'conditioning recency; study observation history and temporal ensembling',
            'both_contribute': 'primary and secondary both at or below -10 pp -> ablate each factor separately '
                              'before any method claim',
            'unresolved': 'neither contrast is negative -> the F1 penalty is closed-loop path divergence that '
                          'this decomposition cannot reach; retain and stop this route'},
        'technical_admission': 'all 40 units valid, each physical initial-state hash equal to the F1 anchor row '
                              'for the same reset seed, and every anchor unit re-verified against F1 identity'}
    anchor_file = PLAN / 'ANCHORS.json'
    common.write_json(anchor_file, {'schema': 'f2-anchor-receipt-v1', 'source_run': str(previous.RUN),
                       'source_contract_digest': f1_cfg['digest'], 'arms': list(ANCHOR_ARMS),
                       'models': {str(seed): anchor_rows(seed) for seed in cfg['diagnostic']['train_seeds']}})
    cfg['split']['anchors']['file'] = str(anchor_file)
    cfg['inputs'].update({str(previous.RUN / 'RESETS_MATERIALIZED.json'):
                          common.sha256_file(previous.RUN / 'RESETS_MATERIALIZED.json'),
                          str(previous.RUN / 'RESULT.json'): common.sha256_file(previous.RUN / 'RESULT.json'),
                          str(anchor_file): common.sha256_file(anchor_file)})
    cfg['digest'] = digest(cfg)
    target = PLAN / 'CONTRACT.json'
    if target.exists() and common.read_json(target) != cfg:
        prior = common.read_json(target)
        common.write_json(PLAN / 'preparation_history' / (prior['digest'] + '.json'), prior)
    common.write_json(target, cfg)
    common.write_json(PLAN / 'READINESS.json', {'status': 'PREPARED_NOT_LAUNCHED', 'digest': cfg['digest'],
                      'episodes': 40, 'new_simulation_states': 0, 'reused_states': 20,
                      'anchor_units_rerun': 0, 'new_gpu_rehearsal_performed': False})
    return cfg


def load(): return common.read_json(PLAN / 'CONTRACT.json')


def accepted_sources(cfg, revisions=None):
    """Append-only admission for orchestrator repairs; mirrors the F1 lesson on directory separation."""
    accepted = cfg['runtime_sources']
    allowed = {f'research/execution_split/{name}.py' for name in ('config', 'control', 'worker')}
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
        raise ValueError('F2 contract drift')
    if source_map() != accepted_sources(cfg): raise ValueError('F2 source drift; verified append-only repair required')
    if common.sha256_file(cfg['feedback']['reference_result']) != cfg['feedback']['reference_sha256']:
        raise ValueError('upstream G2 result drift')
    for name, sha in cfg['revalidation']['upstream_manifest'].items():
        if common.sha256_file(ROOT / name if not Path(name).is_absolute() else name) != sha:
            raise ValueError('upstream receipt drift: ' + name)
    split = cfg['split']
    for name in (str(previous.RUN / 'RESETS_MATERIALIZED.json'), str(previous.RUN / 'RESULT.json')):
        if common.sha256_file(name) != cfg['inputs'][name]: raise ValueError('anchor source drift: ' + name)
    if common.sha256_file(previous.RUN / 'RESETS_MATERIALIZED.json') != split['anchors']['resets_sha256']:
        raise ValueError('anchor reset pool changed')
    if previous.load()['digest'] != split['anchors']['source_contract_digest']:
        raise ValueError('F1 anchor contract changed')
    for path, expected in cfg['inputs'].items():
        if expected and common.sha256_file(path if Path(path).is_absolute() else ROOT / path) != expected:
            raise ValueError('input drift: ' + path)


def model_cfg(cfg, seed):
    if seed not in cfg['diagnostic']['train_seeds']: raise ValueError('unregistered model')
    result = copy.deepcopy(cfg); result.pop('digest')
    result['diagnostic'].update(train_seeds=[seed], episodes=len(ARMS) * result['diagnostic']['states'],
                                cap_hours=result['revalidation']['budget_per_model_hours'])
    result['digest'] = digest(result); return result


def rollout_cfg(cfg):
    """Bind the F1 fresh-state pool onto the episodes, leaving the parity-check pool untouched."""
    payload = cfg['split']['rollout_payload']
    source = Path(cfg['split']['anchors']['source_run']) / 'RESETS_MATERIALIZED.json'
    if common.sha256_file(source) != cfg['split']['anchors']['resets_sha256']:
        raise ValueError('F2 rollout pool file changed since preparation')
    if payload != common.read_json(source): raise ValueError('F2 rollout pool differs from the pinned file')
    result = copy.deepcopy(cfg); result.pop('digest', None)
    result['diagnostic'].update(reset_payload=payload,
                                registered_initial_hashes={str(e['seed']): e['initial_state_sha256']
                                                           for e in payload['resets']})
    result['digest'] = digest(result); return result

