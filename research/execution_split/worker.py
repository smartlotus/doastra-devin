"""Run the one new F2 arm; anchors come from F1's committed units, re-verified not trusted."""
from pathlib import Path
import numpy as np
from research.skill_recovery import common, rollout
from research.fte_followup.recovery_validation import paired_effect
from research.p1_closeout.evaluation import summarize
from research.g2_diagnostic import runner
from research.g2_revalidation import worker as observed
from . import config

ARM = config.ARM
BLOCK = config.BLOCK


def freeze_proof(run, row, cfg):
    """Re-read the committed per-call camera hashes and prove the conditioning window was block-frozen."""
    saved = runner.verified_unit(run, f"{row['train_seed']}|{row['arm']}|{row['reset_seed']}", cfg)
    if not saved: raise ValueError('F2 unit disappeared during analysis')
    shas = [str(value) for value in np.asarray(saved[1]['cam_top_sha256'])]
    calls = len(shas)
    violations = [index for index in range(calls) if shas[index] != shas[(index // BLOCK) * BLOCK]]
    return {'chunk_calls': calls, 'expected_blocks': (calls + BLOCK - 1) // BLOCK,
            'distinct_boundary_windows': len({shas[(index // BLOCK) * BLOCK] for index in range(calls)}),
            'within_block_window_mismatches': len(violations),
            'first_mismatch': violations[0] if violations else None}


def decide(results, gate):
    """Apply the reading rules frozen in the contract; nothing is chosen after seeing the numbers."""
    primary = {seed: value['truncation_only_frozen_minus_h6']['difference_pp'] for seed, value in results.items()}
    secondary = {seed: value['recency_only_h1_minus_frozen']['difference_pp'] for seed, value in results.items()}
    truncation = (all(value <= -15 for value in primary.values())
                  and all(abs(value) <= 5 for value in secondary.values()))
    recency = (all(abs(value) <= 5 for value in primary.values())
               and all(value <= -15 for value in secondary.values()))
    both = all(value <= -10 for value in primary.values()) and all(value <= -10 for value in secondary.values())
    label = ('truncation_dominant' if truncation else 'recency_dominant' if recency
             else 'both_contribute' if both else 'unresolved')
    return {'primary_pp_per_model': primary, 'secondary_pp_per_model': secondary,
            'primary_equal_seed_mean_pp': float(sum(primary.values()) / len(primary)),
            'secondary_equal_seed_mean_pp': float(sum(secondary.values()) / len(secondary)),
            'reading': label, 'rule': gate[label], 'automatic_additional_budget': False}


def finish(cfg, run, rows):
    seed = cfg['diagnostic']['train_seeds'][0]
    fresh = rows[f'{seed}|{ARM}']
    if len(fresh) != cfg['diagnostic']['states']: raise ValueError('F2 cell incomplete')
    registered = cfg['diagnostic']['registered_initial_hashes']
    for row in fresh:
        saved = runner.verified_unit(run, f"{seed}|{ARM}|{row['reset_seed']}", cfg)
        if not saved or saved[0] != row: raise ValueError('F2 raw receipt mismatch')
        if row['initial_state_sha256'] != registered[str(row['reset_seed'])]:
            raise ValueError('F2 physical state is not the pinned F1 pool state')
    anchors = config.anchor_rows(seed)
    h6, h1 = anchors['baseline_h6'], anchors['baseline_h1']
    mine = {row['reset_seed']: row['initial_state_sha256'] for row in fresh}
    for name, group in (('baseline_h6', h6), ('baseline_h1', h1)):
        theirs = {row['reset_seed']: row['initial_state_sha256'] for row in group}
        if theirs.keys() != mine.keys(): raise ValueError(f'F2 anchor pairing mismatch against {name}')
        if any(theirs[key] != mine[key] for key in mine):
            raise ValueError(f'F2 anchor {name} ran a different physical state')

    primary = paired_effect(h6, fresh)        # queued-tail truncation alone
    secondary = paired_effect(fresh, h1)      # conditioning recency alone
    total = paired_effect(h6, h1)             # F1's penalty, for the additivity check
    freeze = [freeze_proof(run, row, cfg) for row in fresh]
    broken = [index for index, item in enumerate(freeze) if item['within_block_window_mismatches']]
    if broken:
        raise ValueError(f'F2 conditioning freeze failed on {len(broken)} units, first index {broken[0]}')

    model = {'summary': {ARM: summarize(fresh),
                         'anchor_baseline_h6': {'successes': int(sum(r['success'] for r in h6)), 'count': len(h6)},
                         'anchor_baseline_h1': {'successes': int(sum(r['success'] for r in h1)), 'count': len(h1)}},
             'truncation_only_frozen_minus_h6': primary,
             'recency_only_h1_minus_frozen': secondary,
             'total_h1_minus_h6_anchors': total,
             'freeze_evidence': {
                 'units': len(freeze),
                 'chunk_calls_mean': float(np.mean([item['chunk_calls'] for item in freeze])),
                 'expected_blocks_mean': float(np.mean([item['expected_blocks'] for item in freeze])),
                 'distinct_boundary_windows_mean': float(np.mean([item['distinct_boundary_windows']
                                                                  for item in freeze])),
                 'within_block_window_mismatches_total': int(sum(item['within_block_window_mismatches']
                                                                for item in freeze))},
             'instrumented_cost': {ARM: {
                 'mean_policy_calls': float(np.mean([r['generations'] for r in fresh])),
                 'mean_episode_wall_s': float(np.mean([r['wall_s'] for r in fresh])),
                 'anchor_h1_mean_policy_calls': float(np.mean([r['generations'] for r in h1])),
                 'anchor_h6_mean_policy_calls': float(np.mean([r['generations'] for r in h6])),
                 'scope': 'instrumented rollout including logging; not robot-loop frequency or pure model latency'}}}
    return {'status': 'COMPLETE', 'contract_digest': cfg['digest'], 'models': {str(seed): model},
            'total_episodes': len(fresh), 'method_admitted': False, 'independent_confirmation': False,
            'new_training_executed': False, 'teacher_action_queries': 0, 'fresh_state_claim': False,
            'anchor_episodes_rerun': 0}


def execute(cfg, run, seed):
    original_execute = runner.execute
    original_finish = runner.finish
    original_trajectory = rollout.trajectory
    previous_config = observed.config
    observed.config = config

    def pool_bound_execute(ignored, run, *, backend_factory, server_factory):
        job = config.model_cfg(config.rollout_cfg(cfg), seed)
        return original_execute(job, run, backend_factory=backend_factory, server_factory=server_factory)

    def split_trajectory(backend, probe, **kwargs):
        if probe.arm != ARM:
            return original_trajectory(backend, probe, **kwargs)
        kwargs['mode'] = 'h1'
        inner = probe.chunk
        cache = [None]
        counter = [0]

        def frozen_chunk(window):
            index = counter[0]
            counter[0] += 1
            if index % BLOCK == 0: cache[0] = list(window)
            return inner(cache[0])

        probe.chunk = frozen_chunk
        try:
            row, arrays = original_trajectory(backend, probe, **kwargs)
        finally:
            probe.chunk = inner
        row['block_frozen_calls'] = counter[0]
        return row, arrays

    runner.execute = pool_bound_execute
    runner.finish = finish
    rollout.trajectory = split_trajectory
    try:
        return observed.execute(cfg, Path(run), seed)
    finally:
        runner.execute = original_execute
        runner.finish = original_finish
        rollout.trajectory = original_trajectory
        observed.config = previous_config
