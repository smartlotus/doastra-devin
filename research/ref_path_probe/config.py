"""Cross-path reference probe: does F4's evaluation path reproduce F3's own outcomes?

F4's `old_fte_*` references scored 0/20 while the byte-identical FTE endpoints scored 18/40 and 21/40
under F3. Only one of those can describe the same weights in the same environment, so this probe replays
a pre-registered stratified subset of F3's own materialized states through the F4 serving sequence.
No F3 or F4 file is modified and no new state is materialized.
"""
from pathlib import Path
import json
from research.skill_recovery import common
from research.p1_closeout.contract import digest
from research.ensemble_split import config as f3
from research.f4_learning import config as f4

ROOT = common.ROOT
PLAN = ROOT / 'plans/20261011_ref_path_probe'
RUN = ROOT / 'runs/ref_path_probe_20261011'
F3_UNITS = f3.RUN / 'model_6101/units/diagnostic'
MAX_STEPS = 1000
CAPS_HOURS = 0.25  # 15 minutes; measured cost of this probe is about 4 minutes
EVALUATE_REL = 'research/f4_learning/evaluate.py'
ROLLOUT_REL = 'research/skill_recovery/rollout.py'


def f3_outcomes():
    """Every committed F3 seed-6101 baseline_h6 outcome, keyed by reset seed."""
    table = {}
    for receipt in sorted(F3_UNITS.glob('*.json')):
        row = json.loads(receipt.read_text(encoding='utf-8'))['row']
        if row['arm'] != 'baseline_h6':
            continue
        table[row['reset_seed']] = {'success': bool(row['success']), 'steps': row['steps'],
                                    'stage': row.get('stage'), 'final_dxy': row.get('final_dxy'),
                                    'initial_state_sha256': row['initial_state_sha256'],
                                    'receipt_sha256': common.sha256_file(receipt)}
    if len(table) < 20:
        raise ValueError('too few F3 baseline_h6 receipts to stratify against: %d' % len(table))
    return table


def selection(outcomes):
    """Frozen rule: every F3 success, plus the first 10 F3 failures ordered by reset seed."""
    wins = sorted(seed for seed, item in outcomes.items() if item['success'])
    losses = sorted(seed for seed, item in outcomes.items() if not item['success'])[:10]
    if len(wins) < 10 or len(losses) != 10:
        raise ValueError('F3 strata too small: %d successes, %d failures sampled' % (len(wins), len(losses)))
    return wins, losses


def _entry(sources, relative):
    """Look a closure entry up regardless of separator style.

    This repo's hashed closures genuinely mix separators: stage-local files are recorded with backslashes
    while the shared skill_recovery modules were inherited with forward slashes.
    """
    for key, value in sources.items():
        if key.replace('\\', '/') == relative:
            return value
    raise ValueError('closure entry missing: ' + relative)


def pinned():
    """Hashes that decide whether the two paths are comparable at all."""
    f4_cfg = f4.load()
    from research.p1_closeout import contract as p1
    fte_run = p1.FTE_RUNS[0]
    pointer = common.read_json(fte_run / 'HEAD_POINTER.json')
    return {
        'f3_contract': common.sha256_file(f3.PLAN / 'CONTRACT.json'),
        'f3_resets': common.sha256_file(f3.RUN / 'RESETS_MATERIALIZED.json'),
        'f4_contract_digest': f4_cfg['digest'],
        'f4_evaluate_py_as_run_by_f4': _entry(f4_cfg['runtime_sources'], EVALUATE_REL),
        'f4_evaluate_py_on_disk': common.sha256_file(ROOT / EVALUATE_REL),
        'rollout_py_as_run_by_f3': _entry(f3.load()['runtime_sources'], ROLLOUT_REL),
        'rollout_py_on_disk': common.sha256_file(ROOT / ROLLOUT_REL),
        'fte_bridge_config': common.sha256_file(fte_run / 'BRIDGE_CONFIG.json'),
        'fte_action_stats': common.sha256_file(fte_run / 'ACTION_STATS.json'),
        'fte_head_pointer': common.sha256_file(fte_run / 'HEAD_POINTER.json'),
        'fte_endpoint_sha256': pointer['sha256'],
        'fte_endpoint_file': Path(pointer['checkpoint']).name,
    }


def prepare():
    if (RUN / 'PIPELINE_STATE.json').exists():
        raise ValueError('cannot prepare an already launched probe')
    outcomes = f3_outcomes()
    wins, losses = selection(outcomes)
    hashes = pinned()
    if hashes['f4_evaluate_py_as_run_by_f4'] != hashes['f4_evaluate_py_on_disk']:
        raise ValueError('F4 evaluate.py changed after F4 ran; the path under test is no longer the one used')
    if hashes['rollout_py_as_run_by_f3'] != hashes['rollout_py_on_disk']:
        raise ValueError('rollout.py is not the version F3 ran')
    resets = common.read_json(f3.RUN / 'RESETS_MATERIALIZED.json')
    known = {entry['seed']: entry['initial_state_sha256'] for entry in resets['resets']}
    for seed in wins + losses:
        if known.get(seed) != outcomes[seed]['initial_state_sha256']:
            raise ValueError('F3 receipt and F3 reset manifest disagree about state %d' % seed)
    cfg = {
        'schema': 'ref-path-probe-v1', 'phase': 'P5_CROSS_PATH_REFERENCE_PROBE', 'run': str(RUN),
        'episodes': len(wins) + len(losses), 'mode': 'h6', 'max_steps': MAX_STEPS,
        'inference_seed_rule': '1000000 + reset_seed, the F4 evaluate convention, deliberately not F3\'s',
        'strata': {'f3_successes': wins, 'f3_failures_sampled': losses},
        'pinned_receipt_sha256': {str(seed): outcomes[seed]['receipt_sha256'] for seed in wins + losses},
        'pinned_initial_hashes': {str(seed): outcomes[seed]['initial_state_sha256'] for seed in wins + losses},
        'f3_reference_rate': round(sum(1 for v in outcomes.values() if v['success']) / len(outcomes), 4),
        'f3_reference_states': len(outcomes),
        'hashes': hashes, 'resets_source': str(f3.RUN / 'RESETS_MATERIALIZED.json'),
        'caps_hours': CAPS_HOURS,
        'verdict_rule': {
            'path_divergence_confirmed': 'reproduced <= 2 of the %d F3 successes -> the F4 evaluation path '
                                         'cannot express what F3 proved these weights can do, so F4\'s '
                                         'contrast must be re-run in the F3 path before its negative stands'
                                         % len(wins),
            'path_equivalent': 'reproduced >= 8 of the %d F3 successes -> the path is faithful and the F4 '
                               'reference floor belongs to the 20287001 pool, so F4\'s negative stands as '
                               'reported' % len(wins),
            'ambiguous': 'anything in between -> report both columns, draw no conclusion, escalate to the '
                         'full re-run'},
        'new_training_updates': 0, 'teacher_action_queries': 0, 'new_states_materialized': 0,
        'scientific_scope': 'instrument-comparability probe over already committed states; it is not an '
                            'independent confirmation of any policy result',
    }
    cfg['digest'] = digest(cfg)
    PLAN.mkdir(parents=True, exist_ok=True)
    common.write_json(PLAN / 'CONTRACT.json', cfg)
    common.write_json(PLAN / 'READINESS.json', {'status': 'PREPARED_NOT_LAUNCHED', 'digest': cfg['digest'],
                                                'episodes': cfg['episodes'], 'new_training_updates': 0})
    return cfg


def load():
    return common.read_json(PLAN / 'CONTRACT.json')


def validate(cfg):
    """Refuses to run if any pinned input moved, including each F3 receipt."""
    if digest({k: v for k, v in cfg.items() if k != 'digest'}) != cfg['digest']:
        raise ValueError('probe contract drift')
    current = pinned()
    for key, value in cfg['hashes'].items():
        if current[key] != value:
            raise ValueError('probe input drift: ' + key)
    outcomes = f3_outcomes()
    for seed, expected in cfg['pinned_receipt_sha256'].items():
        seed = int(seed)
        if seed not in outcomes:
            raise ValueError('F3 receipt disappeared: %d' % seed)
        if outcomes[seed]['receipt_sha256'] != expected:
            raise ValueError('F3 receipt changed underneath the probe: %d' % seed)
        if outcomes[seed]['initial_state_sha256'] != cfg['pinned_initial_hashes'][str(seed)]:
            raise ValueError('F3 initial state identity changed: %d' % seed)
    return outcomes


def verdict(reproduced_wins, successes_in_failure_stratum, planned_wins, rules):
    """Apply the frozen reading table handed in by the caller's contract."""
    if reproduced_wins <= 2:
        label = 'path_divergence_confirmed'
    elif reproduced_wins >= 8:
        label = 'path_equivalent'
    else:
        label = 'ambiguous'
    return {'reading': label, 'f3_success_states_reproduced': reproduced_wins,
            'f3_success_states_planned': planned_wins,
            'f3_failure_states_that_succeeded_here': successes_in_failure_stratum,
            'rule': rules[label]}
