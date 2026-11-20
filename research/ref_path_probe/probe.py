"""Run F3's own states through the F4 serving sequence and compare.

The serving calls are copied line-for-line from research/f4_learning/evaluate.py so a divergence can only
come from the path, not from this file inventing a third protocol. Nothing here writes to F3 or F4.
"""
from pathlib import Path
import json

import numpy as np

from research.skill_recovery import common, rollout, teacher_feature_bridge as bridge
from research.fte_followup.recovery_validation import ResetGuard, physical_initial_state
from research.p1_closeout import contract as p1_contract
from research.p1_closeout.runtime import Budget, Paused, progress
from . import config


def _server(device='cuda'):
    old = p1_contract.FTE_RUNS[0]
    bridge_cfg = common.read_json(old / 'BRIDGE_CONFIG.json')
    checkpoint = bridge.selected_head_checkpoint(old)
    return bridge.FTE6Server(bridge_cfg, checkpoint, device=device, run_dir=old)


def _f3_signature(seeds):
    """F3's own executed-action signature for the same states, read from its committed traces."""
    out = {}
    for receipt in sorted(config.F3_UNITS.glob('*.json')):
        row = json.loads(receipt.read_text(encoding='utf-8'))['row']
        if row['arm'] != 'baseline_h6' or row['reset_seed'] not in seeds:
            continue
        with np.load(receipt.with_suffix('.npz'), allow_pickle=False) as blob:
            action = np.asarray(blob['action_xy'], dtype=np.float64)
        out[row['reset_seed']] = {'f3_mean_abs_first150': round(float(np.abs(action[:150]).mean()), 6),
                                  'f3_mean_abs_all': round(float(np.abs(action).mean()), 6),
                                  'f3_steps': int(len(action))}
    return out


def run(cfg, *, device='cuda'):
    """Replay the stratified states under F4's protocol; return both strata's outcomes."""
    run_root = Path(cfg['run'])
    run_root.mkdir(parents=True, exist_ok=True)
    state = common.read_json(run_root / 'PIPELINE_STATE.json')
    if state['contract_digest'] != cfg['digest']:
        raise ValueError('probe identity mismatch')
    outcomes = config.validate(cfg)
    resets = {entry['seed']: entry for entry in common.read_json(Path(cfg['resets_source']))['resets']}
    wins = cfg['strata']['f3_successes']
    losses = cfg['strata']['f3_failures_sampled']
    budget = Budget(run_root, cfg['caps_hours'])
    backend = None
    server = None
    results = {}
    try:
        from spatial.backend import RealBackend
        backend = RealBackend(device)
        for index, seed in enumerate(wins + losses):
            if (run_root / 'STOP').exists() or (config.ROOT / 'STOP').exists():
                raise Paused('probe pause requested')
            budget.tick()
            stratum = 'f3_success' if seed in wins else 'f3_failure'
            key = '%d|%s' % (seed, stratum)
            saved = common.episode_unit(run_root, 'probe', key)
            if saved:
                results[seed] = saved[0]
                continue
            entry = resets[seed]
            if entry['initial_state_sha256'] != cfg['pinned_initial_hashes'][str(seed)]:
                raise ValueError('F3 reset manifest no longer matches the pinned state for %d' % seed)
            if server is None:
                server = _server(device)
            guard = ResetGuard(backend, entry['initial_state_sha256'])
            observed = {}

            def callback(event):
                budget.tick()
                observed['step'] = event['step']
                progress(run_root, 'reference path probe', episodes_done=index, episodes_planned=len(wins) + len(losses),
                         seed=seed, episode_step=event['step'])

            row, arrays = rollout.trajectory(guard, server, condition=common.condition_for_cell('home'),
                                             reset_seed=seed, inference_seed=1000000 + seed, mode=cfg['mode'],
                                             horizon=6, executed_length=6, max_steps=cfg['max_steps'],
                                             record_images=False, on_replan=callback)
            if not row['valid']:
                raise ValueError('probe reset fingerprint mismatch at %d' % seed)
            action = np.asarray(arrays['action_xy'], dtype=np.float64)
            # ResetGuard.reset already compared the same fingerprint immediately after reset and raised on
            # any drift, so reaching here is the state-identity proof.
            row.update(stratum=stratum, reset_seed=seed, initial_state_sha256=entry['initial_state_sha256'],
                       initial_state_verified_at_reset=True,
                       mean_abs_first150=round(float(np.abs(action[:150]).mean()), 6),
                       mean_abs_all=round(float(np.abs(action).mean()), 6))
            common.episode_unit(run_root, 'probe', key, row=row, arrays=arrays)
            results[seed] = row
    finally:
        if server is not None and hasattr(server, 'close'):
            server.close()
        if backend is not None:
            backend.close()

    signature = _f3_signature(set(wins) | set(losses))
    reproduced = sum(1 for seed in wins if results[seed]['success'])
    stray = sum(1 for seed in losses if results[seed]['success'])
    verdict = config.verdict(reproduced, stray, len(wins), cfg['verdict_rule'])
    delta = [abs(results[seed]['mean_abs_first150'] - signature[seed]['f3_mean_abs_first150'])
             for seed in wins if seed in signature]
    report = dict(verdict)
    report.update({
        'probe_contract_digest': cfg['digest'],
        'f3_reference_rate': cfg['f3_reference_rate'],
        'episodes_compared': len(results),
        'per_state': {str(seed): {'stratum': results[seed]['stratum'],
                                  'f3_success': outcomes[seed]['success'],
                                  'probe_success': bool(results[seed]['success']),
                                  'f3_steps': outcomes[seed]['steps'],
                                  'probe_steps': results[seed]['steps'],
                                  'f3_stage': outcomes[seed].get('stage'),
                                  'probe_stage': results[seed].get('stage'),
                                  'f3_mean_abs_first150': signature.get(seed, {}).get('f3_mean_abs_first150'),
                                  'probe_mean_abs_first150': results[seed]['mean_abs_first150'],
                                  'f3_final_dxy': outcomes[seed].get('final_dxy'),
                                  'probe_final_dxy': results[seed].get('final_dxy')}
                      for seed in sorted(results)},
        'median_abs_action_first150_difference': round(float(np.median(delta)), 6) if delta else None,
        'states_verified_by_reset_guard': sum(1 for row in results.values()
                                              if row.get('initial_state_verified_at_reset')),
        'new_training_updates': 0, 'teacher_action_queries': 0, 'new_states_materialized': 0,
        'budget_seconds': round(json.loads((run_root / 'budget_ledger.json').read_text(
            encoding='utf-8'))['spent_seconds'], 1),
        'scientific_scope': cfg['scientific_scope'],
    })
    common.write_json(run_root / 'PROBE_RESULT.json', report)
    return report
