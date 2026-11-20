"""Step 3: is F4's negative result about the loss term, or about an under-trained recipe?

F4's control arm itself scored 0/20 at seed 6102, so "candidate loses to control" was measured on a recipe
that may have been too weak to express any difference. This stage repeats F4's two arms on the identical
dense cache and the identical 20 evaluation states at three times the update budget, using F4's own
unmodified train and serving code, with the reading frozen here before anything runs.
"""
from pathlib import Path
import json
from research.skill_recovery import common
from research.p1_closeout.contract import digest
from research.f4_learning import config as f4

ROOT = common.ROOT
PLAN = ROOT / 'plans/20261011_recipe_stability'
RUN = ROOT / 'runs/recipe_stability_20261011'
UPDATES = 9000
ARMS = ('uniform_dense', 'execution_aligned')
SEEDS = (6101, 6102)
TRAIN_CAP_HOURS = 1.0
EVAL_CAP_HOURS = 1.0
MACHINE_FILES = ('research/f4_learning/config.py', 'research/f4_learning/train.py',
                 'research/f4_learning/loss.py', 'research/f4_learning/dense_cache.py',
                 'research/f4_learning/evaluate.py')


def _closure_entry(sources, relative):
    for key, value in sources.items():
        if key.replace('\\', '/') == relative:
            return value
    raise ValueError('F4 closure entry missing: ' + relative)


def f4_baseline():
    """F4's committed 3000-update H6 outcomes on the same states, read only."""
    table = {}
    for arm in ARMS:
        for seed in SEEDS:
            model = '%s_%d' % (arm, seed)
            path = f4.RUN / 'evaluation' / model / 'units/evaluation'
            rows = [json.loads(receipt.read_text(encoding='utf-8'))['row']
                    for receipt in sorted(path.glob('*.json'))]
            if len(rows) != f4.load()['evaluation']['states']:
                raise ValueError('F4 reference model %s has %d units, expected %d'
                                 % (model, len(rows), f4.load()['evaluation']['states']))
            table[model] = {'successes': sum(1 for row in rows if row['success']), 'states': len(rows),
                            'states_sha': sorted(row['initial_state_sha256'] for row in rows)}
    return table


def pinned():
    f4_cfg = f4.load()
    return {
        'f4_contract_digest': f4_cfg['digest'],
        'f4_contract_file_sha256': common.sha256_file(f4.PLAN / 'CONTRACT.json'),
        'f4_machine_as_run': {rel: _closure_entry(f4_cfg['runtime_sources'], rel) for rel in MACHINE_FILES},
        'f4_machine_on_disk': {rel: common.sha256_file(ROOT / rel) for rel in MACHINE_FILES},
        'dense_cache_manifest_sha256': common.sha256_file(Path(f4_cfg['dense_cache']) / 'MANIFEST.json'),
        'f4_resets_sha256': common.sha256_file(f4.RUN / 'evaluation/RESETS_MATERIALIZED.json'),
        'f4_evaluation_result_sha256': common.sha256_file(f4.RUN / 'evaluation/RESULT.json'),
        'f4_train_updates': f4_cfg['train']['updates'],
    }


def prepare():
    if (RUN / 'PIPELINE_STATE.json').exists():
        raise ValueError('cannot prepare an already launched stage')
    f4_cfg = f4.load()
    hashes = pinned()
    for rel, value in hashes['f4_machine_as_run'].items():
        if hashes['f4_machine_on_disk'][rel] != value:
            raise ValueError('F4 machine file changed after F4 ran, cannot reuse it as the same recipe: ' + rel)
    for key in ('fte_bridge', 'dense_cache', 'action_stats'):
        if key not in f4_cfg:
            raise ValueError('F4 contract has no %s block to reuse' % key)
    baseline = f4_baseline()
    state_sets = {tuple(value['states_sha']) for value in baseline.values()}
    if len(state_sets) != 1:
        raise ValueError('F4 reference arms did not share one physical state set')
    cfg = {
        'schema': 'recipe-stability-v1', 'phase': 'P6_RECIPE_STABILITY_AT_3X_BUDGET', 'run': str(RUN),
        'question': 'does tripling the update budget change the F4 arm verdict, or was F4 measuring an '
                    'under-trained recipe',
        'train': dict(f4_cfg['train'], updates=UPDATES),
        'fte_bridge': f4_cfg['fte_bridge'],
        'arms': list(ARMS), 'seeds': list(SEEDS),
        'dense_cache': str(f4_cfg['dense_cache']),
        'action_stats': f4_cfg['action_stats'],
        'feature_dim': int(common.read_json(Path(f4_cfg['dense_cache']) / 'MANIFEST.json')['feature_dim']),
        'evaluation': {'states': f4_cfg['evaluation']['states'], 'modes': ['h6'],
                       'resets': str(f4.RUN / 'evaluation/RESETS_MATERIALIZED.json'),
                       'inference_seed_rule': '1000000 + reset_seed, as F4 used'},
        'caps': {'train_hours': TRAIN_CAP_HOURS, 'evaluation_hours': EVAL_CAP_HOURS},
        'episodes': len(ARMS) * len(SEEDS) * f4_cfg['evaluation']['states'],
        'f4_baseline_at_3000_updates': {model: {'successes': item['successes'], 'states': item['states']}
                                        for model, item in baseline.items()},
        'unchanged_vs_f4': ['batch', 'head_lr', 'beta', 'decay', 'execution_lambda', 'conditioning features',
                            'dense cache contents', 'evaluation states', 'success rule', 'serving code',
                            'checkpoint selection = fixed endpoint'],
        'changed_vs_f4': ['train updates 3000 -> %d' % UPDATES],
        'hashes': hashes,
        'reading_rule': {
            'recipe_was_the_confound': 'candidate beats control at both seeds here while it did not at 3000 '
                                       'updates -> F4 falsified this budget, not execution-aligned supervision',
            'negative_robust_to_budget': 'candidate does not beat control at at least one seed here -> the '
                                         'execution-aligned learning line closes on evidence that survived a '
                                         '3x budget',
            'control_still_at_floor': 'the control arm is still 0 at a seed here -> this stage cannot resolve '
                                      'the question; report it and stop, do not keep raising budget'},
        'independent_confirmation': False, 'new_states_materialized': 0, 'teacher_action_queries': 0,
        'scientific_scope': 'development-pool replication of an arm contrast at a larger budget; not an '
                            'independent confirmation and not a method claim',
    }
    cfg['digest'] = digest(cfg)
    PLAN.mkdir(parents=True, exist_ok=True)
    common.write_json(PLAN / 'CONTRACT.json', cfg)
    common.write_json(PLAN / 'READINESS.json', {'status': 'PREPARED_NOT_LAUNCHED', 'digest': cfg['digest'],
                                                'trainings': len(ARMS) * len(SEEDS), 'episodes': cfg['episodes']})
    return cfg


def load():
    return common.read_json(PLAN / 'CONTRACT.json')


def validate(cfg):
    if digest({k: v for k, v in cfg.items() if k != 'digest'}) != cfg['digest']:
        raise ValueError('recipe contract drift')
    current = pinned()
    for rel, value in cfg['hashes']['f4_machine_as_run'].items():
        if current['f4_machine_on_disk'][rel] != value:
            raise ValueError('F4 machine drift: ' + rel)
    for key in ('f4_contract_digest', 'f4_contract_file_sha256', 'dense_cache_manifest_sha256',
                'f4_resets_sha256', 'f4_evaluation_result_sha256'):
        if cfg['hashes'][key] != current[key]:
            raise ValueError('recipe input drift: ' + key)
    if cfg['f4_baseline_at_3000_updates'] != {model: {'successes': item['successes'], 'states': item['states']}
                                              for model, item in f4_baseline().items()}:
        raise ValueError('F4 reference outcomes changed underneath this stage')
    if Path(cfg['dense_cache']) != Path(f4.load()['dense_cache']):
        raise ValueError('dense cache pointer moved')
    return current


def reading(results, cfg):
    """Apply the frozen reading table. 'beats' means strictly more successes at both seeds."""
    here = {'%s_%d' % (arm, seed): results['%s_%d' % (arm, seed)]['successes']
            for arm in ARMS for seed in SEEDS}
    base = {model: item['successes'] for model, item in cfg['f4_baseline_at_3000_updates'].items()}
    beats = all(here['execution_aligned_%d' % seed] > here['uniform_dense_%d' % seed] for seed in SEEDS)
    beat_before = all(base['execution_aligned_%d' % seed] > base['uniform_dense_%d' % seed] for seed in SEEDS)
    control_floor = any(here['uniform_dense_%d' % seed] == 0 for seed in SEEDS)
    if control_floor:
        label = 'control_still_at_floor'
    elif beats and not beat_before:
        label = 'recipe_was_the_confound'
    else:
        label = 'negative_robust_to_budget'
    return {'reading': label, 'rule': cfg['reading_rule'][label], 'successes_at_9000': here,
            'successes_at_3000': base, 'candidate_beats_control_at_9000': beats,
            'candidate_beat_control_at_3000': beat_before}
