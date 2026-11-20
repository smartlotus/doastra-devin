"""Run the disjoint-pool confirmation: three F3 arms on 40 new states at the two fixed old models."""
from pathlib import Path
import json

import numpy as np

from research.skill_recovery import common, rollout, teacher_feature_bridge as bridge
from research.fte_followup.recovery_validation import ResetGuard, paired_effect, physical_initial_state
from research.p1_closeout import contract as p1_contract
from research.p1_closeout.runtime import Budget, Paused, progress
from research import lane_provenance as lp
from . import config


def materialize(cfg, root, backend, meter):
    """Take 40 fresh resets and prove they touch no earlier pool."""
    path = root / 'RESETS_MATERIALIZED.json'
    if path.exists():
        payload = common.read_json(path)
    else:
        class ResetBudgetGuard:
            def __getattr__(self, name):
                return getattr(backend, name)

            def reset(self, *args, **kwargs):
                meter.tick()
                return backend.reset(*args, **kwargs)

        payload = rollout.materialize_dev_resets(ResetBudgetGuard(), count=config.STATES,
                                                 base_seed=config.BASE, max_probe=config.MAX_PROBE)
        for entry in payload['resets']:
            backend.reset(common.condition_for_cell('home'), entry['seed'])
            entry['initial_state_sha256'] = physical_initial_state(backend)[0]
        payload.update(purpose='disjoint confirmation pool; no pool reuse', contract_digest=cfg['digest'])
        common.write_json(path, payload)
    proof = config.disjointness([entry['seed'] for entry in payload['resets']])
    if not proof['disjoint']:
        raise ValueError('confirmation pool overlaps an earlier pool: %s' % proof['overlap_with_prior_pools'])
    return payload, proof


def _server(seed):
    index = config.SEEDS.index(seed)
    run = p1_contract.FTE_RUNS[index]
    return bridge.FTE6Server(common.read_json(run / 'BRIDGE_CONFIG.json'),
                             bridge.selected_head_checkpoint(run), device='cuda', run_dir=run)


def run(cfg, root):
    from spatial.backend import RealBackend
    root = Path(root)
    backend = RealBackend('cuda')
    try:
        setup_meter = Budget(root, config.CAP_PER_MODEL_HOURS)
        payload, proof = materialize(cfg, root, backend, setup_meter)
        successes = {}
        counts = {}
        contrasts = {}
        for seed in config.SEEDS:
            child = root / ('model_%d' % seed)
            meter = Budget(child, config.CAP_PER_MODEL_HOURS)
            server = None
            rows = {}
            try:
                server = _server(seed)
                for arm in config.ARMS:
                    collected = []
                    for index, entry in enumerate(payload['resets']):
                        meter.tick()
                        key = '%d|%s|%d' % (seed, arm, entry['seed'])
                        saved = common.episode_unit(child, 'diagnostic', key)
                        if saved:
                            collected.append(saved[0])
                            continue
                        if (root / 'STOP').exists() or (config.ROOT / 'STOP').exists():
                            raise Paused('confirmation pause requested')

                        forwarded, capture = lp.instrument(None, horizon=6, action_dim=2)

                        def callback(event, done=len(collected), state=child, name=arm, reset=entry['seed']):
                            meter.tick()
                            progress(state, name, episodes_done=done, episodes_planned=config.STATES,
                                     seed=reset, episode_step=event['step'])

                        guard = ResetGuard(backend, entry['initial_state_sha256'])
                        row, arrays = rollout.trajectory(guard, server,
                                                         condition=common.condition_for_cell('home'),
                                                         reset_seed=entry['seed'],
                                                         inference_seed=1000000 + entry['seed'],
                                                         mode=config.MODES[arm], horizon=6, executed_length=6,
                                                         max_steps=config.MAX_STEPS, record_images=False,
                                                         on_replan=forwarded)
                        report = capture.compare_to_executed(np.asarray(arrays['action_xy'], dtype=np.float64))
                        if arm != 'baseline_te' and not report['matches']:
                            raise ValueError('lane accounting failed for %s at %d: max abs error %.3e'
                                             % (arm, entry['seed'], report['max_abs_error']))
                        arrays.update(capture.arrays())
                        row.update(lane_accounting_matches=bool(report['matches']),
                                   lane_accounting_segments=report.get('segments'),
                                   lane_accounting_max_abs_error=report['max_abs_error'],
                                   arm=arm, initial_state_sha256=entry['initial_state_sha256'],
                                   contract_digest=cfg['digest'])
                        common.episode_unit(child, 'diagnostic', key, row=row, arrays=arrays)
                        collected.append(row)
                    rows[arm] = collected
            finally:
                if server is not None and hasattr(server, 'close'):
                    server.close()
            name = str(seed)
            successes[name] = {arm: sum(1 for row in rows[arm] if row['success']) for arm in config.ARMS}
            counts[name] = {arm: len(rows[arm]) for arm in config.ARMS}
            contrasts[name] = {'te_minus_h6': paired_effect(rows['baseline_h6'], rows['baseline_te']),
                               'te_minus_h1': paired_effect(rows['baseline_h1'], rows['baseline_te']),
                               'h1_minus_h6': paired_effect(rows['baseline_h6'], rows['baseline_h1'])}
        reading = config.reading(contrasts, successes, cfg['reading_rule'])
        report = dict(reading)
        report.update({'contract_digest': cfg['digest'], 'pool': proof, 'successes': successes,
                       'states_per_arm': counts, 'contrasts': contrasts,
                       'lane_accounting_failures': 0,
                       'new_training_updates': 0, 'teacher_action_queries': 0,
                       'scientific_scope': cfg['scientific_scope'],
                       'budgets': {str(seed): [round(json.loads((root / ('model_%d' % seed) /
                                                                  'budget_ledger.json').read_text(
                                                 encoding='utf-8'))['spent_seconds'], 1),
                                               config.CAP_PER_MODEL_HOURS * 3600] for seed in config.SEEDS}})
        return report
    finally:
        backend.close()
