"""Step 4: independent confirmation of the F3 arm pattern on a pool disjoint from every prior pool.

F3 read `ensembling_recovers` on a development pool. Step 1 then showed that a student's success rate can
move from 45% to 0% between two pools the manifests record as equivalent, so a confirmation pool can also
land at the floor and be unable to express the contrast; that outcome is pre-registered as its own reading
instead of being discovered afterwards.
"""
from pathlib import Path
import json
from research.skill_recovery import common
from research.p1_closeout.contract import digest
from research.ensemble_split import config as f3
from research.execution_split import config as f2
from research.feedback_cycle import config as f1
from research.f4_learning import config as f4

ROOT = common.ROOT
PLAN = ROOT / 'plans/20261011_pool_confirmation'
RUN = ROOT / 'runs/pool_confirmation_20261011'
# Resolved at import so a scratch test that repoints PLAN/RUN still recognises which pool this stage
# itself wrote.
OWN_CONTRACT = PLAN / 'CONTRACT.json'


def _own_digest():
    return common.read_json(OWN_CONTRACT)['digest'] if OWN_CONTRACT.exists() else None
BASE = 20289001
MAX_PROBE = 900
STATES = 40
ARMS = ('baseline_h6', 'baseline_h1', 'baseline_te')
MODES = {'baseline_h6': 'h6', 'baseline_h1': 'h1', 'baseline_te': 'h1_te'}
SEEDS = (6101, 6102)
CAP_PER_MODEL_HOURS = 1.5
MAX_STEPS = 1000


def prior_pools():
    """Every reset seed already consumed by any development run in this lineage."""
    own_dir = str(RUN.resolve())
    own_digest = _own_digest()
    paths = sorted(set(ROOT.glob('runs/*/RESETS_MATERIALIZED.json')) |
                   set(ROOT.glob('runs/*/*/RESETS_MATERIALIZED.json')))
    # A confirmation stage must not measure itself as a prior pool: without this, the pool this run has
    # just materialized makes every one of its own seeds look reused.
    paths = [path for path in paths if str(path.resolve().parent) != own_dir]
    used = {}
    unreadable = []
    for path in paths:
        payload = common.read_json(path)
        if own_digest and payload.get('contract_digest') == own_digest:
            continue
        name = str(path.parent.relative_to(ROOT))
        if 'resets' in payload:
            used[name] = sorted(entry['seed'] for entry in payload['resets'])
        elif 'seed_window' in payload:
            # the G-series schema records only the scanned window; treat the whole window as consumed
            window = payload['seed_window']
            low, high = min(window), max(window)
            used[name] = list(range(low, high + 1))
        else:
            unreadable.append(name)
    if unreadable:
        raise ValueError('pool manifest shape not understood, refusing to assume disjointness: %s'
                         % unreadable)
    embedded = common.read_json(f2.PLAN / 'CONTRACT.json')['split']['rollout_payload']
    used['F2 embedded in its contract'] = sorted(entry['seed'] for entry in embedded['resets'])
    return used


def window_free():
    """True when no consumed seed lies anywhere in the probe window, not just in the accepted 40."""
    flat = {seed for seeds in prior_pools().values() for seed in seeds}
    return not any(BASE <= seed < BASE + MAX_PROBE for seed in flat)


def pinned():
    from research.p1_closeout import contract as p1
    from research import lane_provenance
    f3_cfg = f3.load()
    endpoints = {}
    for seed, run in zip(SEEDS, p1.FTE_RUNS):
        pointer = common.read_json(run / 'HEAD_POINTER.json')
        endpoints[str(seed)] = {'endpoint_sha256': pointer['sha256'],
                               'bridge_config': common.sha256_file(run / 'BRIDGE_CONFIG.json'),
                               'action_stats': common.sha256_file(run / 'ACTION_STATS.json')}
    return {
        'f3_contract': common.sha256_file(f3.PLAN / 'CONTRACT.json'),
        'f3_resets': common.sha256_file(f3.RUN / 'RESETS_MATERIALIZED.json'),
        'rollout_py': common.sha256_file(ROOT / 'research/skill_recovery/rollout.py'),
        'rollout_py_as_run_by_f3': next(value for key, value in f3_cfg['runtime_sources'].items()
                                        if key.replace('\\', '/') == 'research/skill_recovery/rollout.py'),
        'lane_provenance_py': common.sha256_file(ROOT / 'research/lane_provenance.py'),
        'fte_endpoints': endpoints,
        # F2 has no pool file of its own; it reused F1's pool and embedded it in its contract, so the
        # contract is what has to be pinned for that stage.
        'prior_pool_sha256': {name: common.sha256_file(path) for name, path in (
            ('F1', f1.RUN / 'RESETS_MATERIALIZED.json'), ('F2 contract', f2.PLAN / 'CONTRACT.json'),
            ('F3', f3.RUN / 'RESETS_MATERIALIZED.json'), ('F4', f4.RUN / 'evaluation/RESETS_MATERIALIZED.json'))},
    }


def disjointness(pool_seeds):
    used = prior_pools()
    flat = {seed for seeds in used.values() for seed in seeds}
    overlap = sorted(set(pool_seeds) & flat)
    return {'pool_base_seed': BASE, 'pool_states': len(pool_seeds), 'overlap_with_prior_pools': overlap,
            'prior_pool_count': len(used), 'probe_window_free': window_free(),
            'prior_pool_ranges': {name: [min(seeds), max(seeds)] for name, seeds in used.items() if seeds},
            'disjoint': not overlap and window_free()}


def load():
    return common.read_json(PLAN / 'CONTRACT.json')


def validate(cfg):
    if digest({k: v for k, v in cfg.items() if k != 'digest'}) != cfg['digest']:
        raise ValueError('confirmation contract drift')
    current = pinned()
    for key in ('f3_contract', 'f3_resets', 'rollout_py', 'lane_provenance_py', 'prior_pool_sha256'):
        if cfg['hashes'][key] != current[key]:
            raise ValueError('confirmation input drift: ' + key)
    if current['rollout_py'] != current['rollout_py_as_run_by_f3']:
        raise ValueError('rollout.py is no longer the version F3 ran, so the arms would not be comparable')
    materialized = RUN / 'RESETS_MATERIALIZED.json'
    if materialized.exists():
        payload = common.read_json(materialized)
        if payload['base_seed'] != BASE or len(payload['resets']) != STATES:
            raise ValueError('materialized confirmation pool identity mismatch')
        if not disjointness([entry['seed'] for entry in payload['resets']])['disjoint']:
            raise ValueError('confirmation pool overlaps an earlier pool')
    return current


def reading(contrasts, rates, rules):
    """Apply the frozen table handed in by the contract. Floor check first, because a pool that cannot
    express the contrast confirms nothing in either direction."""
    h6 = [rates[model]['baseline_h6'] for model in rates]
    if all(value <= 1 for value in h6):
        label = 'pool_at_floor'
    elif all(abs(contrasts[model]['te_minus_h6']['difference_pp']) <= 5
             and contrasts[model]['te_minus_h1']['difference_pp'] >= 10 for model in contrasts):
        label = 'confirmed'
    else:
        label = 'not_confirmed'
    return {'reading': label, 'rule': rules[label]}


def prepare():
    if (RUN / 'PIPELINE_STATE.json').exists():
        raise ValueError('cannot prepare an already launched confirmation')
    hashes = pinned()
    if hashes['rollout_py'] != hashes['rollout_py_as_run_by_f3']:
        raise ValueError('rollout.py changed after F3 ran')
    if not window_free():
        raise ValueError('probe window %d..%d already contains consumed seeds; choose a clean window first'
                         % (BASE, BASE + MAX_PROBE))
    cfg = {
        'schema': 'pool-confirmation-v1', 'phase': 'P7_INDEPENDENT_POOL_CONFIRMATION', 'run': str(RUN),
        'question': 'does the F3 arm pattern survive on a state pool disjoint from G2, F1, F2, F3 and F4',
        'arms': list(ARMS), 'modes': MODES, 'models': list(SEEDS), 'states': STATES,
        'base_seed': BASE, 'max_probe': MAX_PROBE, 'max_steps': MAX_STEPS,
        'inference_seed_rule': '1000000 + reset_seed, as F3 used',
        'condition': 'home', 'episodes': len(ARMS) * STATES * len(SEEDS),
        'success_rule': 'unchanged 15 mm / 5 degree criterion inherited from the rollout layer',
        'noise': 'none. F3 baseline arms ran through a Probe whose noise term is exact zeros for arms named '
                 'baseline*, so the raw serving path is the same action sequence',
        'chunk_instrument': 'attached for every arm, so lane accounting and ensemble replay are verifiable',
        'caps_per_model_hours': CAP_PER_MODEL_HOURS,
        'hashes': hashes,
        'reading_rule': {
            'confirmed': 'te minus h6 within +/-5 pp AND te minus h1 at or above +10 pp at both fixed models '
                         'on the disjoint pool -> the F3 reading replicates outside its own pool',
            'not_confirmed': 'either threshold fails on the disjoint pool -> the F3 reading is pool-bound and '
                             'must be reported as such',
            'pool_at_floor': 'h6 scores at most 1 of %d at both models -> this pool cannot express the '
                             'contrast, so nothing is confirmed either way; report it and spend no further '
                             'budget chasing a pool that works' % STATES},
        'independent_confirmation_target': 'F3 ensembling_recovers', 'teacher_action_queries': 0,
        'new_training_updates': 0,
        'scientific_scope': 'first disjoint-pool replication attempt on the mainline; still a development '
                            'simulator, no robot, no novelty claim',
    }
    cfg['digest'] = digest(cfg)
    PLAN.mkdir(parents=True, exist_ok=True)
    common.write_json(PLAN / 'CONTRACT.json', cfg)
    common.write_json(PLAN / 'READINESS.json', {'status': 'PREPARED_NOT_LAUNCHED', 'digest': cfg['digest'],
                                                'episodes': cfg['episodes'],
                                                'new_states_to_materialize_on_launch': STATES,
                                                'new_training_updates': 0})
    return cfg
