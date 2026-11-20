"""Materialize the new F3 pool once, run three existing modes, and commit the generated chunks."""
from pathlib import Path
import numpy as np
from research.skill_recovery import common, rollout
from research.p1_closeout.runtime import Budget
from research.fte_followup.recovery_validation import physical_initial_state, paired_effect
from research.g2_diagnostic import runner
from research.g2_revalidation import worker as observed
from research import lane_provenance as lp
from . import config

ARMS = config.ARMS
MODES = config.MODES


def lane_telemetry(arrays):
    """How far is the executed action from lane 0 of the chunk that covered that step?

    h1 should be ~0 (it executes lane 0), h6 large (it executes lanes 1..5 of its chunk), and te is the
    ensemble's actual departure from the head lane, which is the size of the mechanism being claimed.
    """
    steps = np.asarray(arrays['captured_replan_steps'], dtype=np.int64)
    chunks = np.asarray(arrays['captured_predicted_chunks'], dtype=np.float64)
    executed = np.asarray(arrays['action_xy'], dtype=np.float64)
    if len(steps) == 0 or len(executed) == 0:
        return None
    head_tail = []
    for chunk in chunks:
        head = float(np.linalg.norm(chunk[0]))
        tail = float(np.linalg.norm(chunk[1:].mean(axis=0)))
        head_tail.append(tail / head if head > 1e-9 else 0.0)
    deviation = []
    for index in range(len(executed)):
        covering = int(np.searchsorted(steps, index, side='right') - 1)
        if covering < 0:
            continue
        deviation.append(float(np.linalg.norm(executed[index] - chunks[covering][0])))
    return {'chunk_calls': int(len(steps)), 'tail_over_head_mean': float(np.mean(head_tail)),
            'executed_vs_head_lane_mean': float(np.mean(deviation)) if deviation else None,
            'executed_vs_head_lane_max': float(np.max(deviation)) if deviation else None}


def finish(cfg, run, rows):
    seed = cfg['diagnostic']['train_seeds'][0]
    states = cfg['diagnostic']['states']
    registered = cfg['diagnostic']['registered_initial_hashes']
    groups = {arm: rows[f'{seed}|{arm}'] for arm in ARMS}
    telemetry, states_seen = {}, {}
    for arm, group in groups.items():
        if len(group) != states: raise ValueError('F3 arm incomplete: ' + arm)
        for row in group:
            saved = runner.verified_unit(run, f'{seed}|{arm}|{row["reset_seed"]}', cfg)
            if not saved or saved[0] != row: raise ValueError('F3 raw receipt mismatch: ' + arm)
            if row['initial_state_sha256'] != registered[str(row['reset_seed'])]:
                raise ValueError('F3 physical state is not the materialized pool state: ' + arm)
            if 'captured_predicted_chunks' not in saved[1]:
                raise ValueError('F3 chunk provenance missing for ' + arm)
            if arm != 'baseline_te' and not row['lane_accounting_matches']:
                raise ValueError('F3 lane accounting not reconciled for ' + arm)
            telemetry.setdefault(arm, []).append(lane_telemetry(saved[1]))
        states_seen[arm] = {row['reset_seed'] for row in group}
    if len({frozenset(value) for value in states_seen.values()}) != 1:
        raise ValueError('F3 arms did not run the identical physical state set')

    te, h6, h1 = groups['baseline_te'], groups['baseline_h6'], groups['baseline_h1']
    summary = {}
    for arm, group in groups.items():
        values = [item for item in telemetry[arm] if item]
        stages = sorted({row.get('stage') for row in group if not row['success']})
        summary[arm] = {
            'successes': int(sum(bool(row['success']) for row in group)), 'count': len(group),
            'mean_chunk_calls': float(np.mean([item['chunk_calls'] for item in values])),
            'tail_over_head_mean': round(float(np.mean([item['tail_over_head_mean'] for item in values])), 4),
            'executed_vs_head_lane_mean': round(float(np.mean(
                [item['executed_vs_head_lane_mean'] for item in values
                 if item['executed_vs_head_lane_mean'] is not None])), 6),
            'mean_episode_wall_s': round(float(np.mean([row['wall_s'] for row in group])), 3),
            'failure_stages': {stage: sum(1 for row in group if not row['success'] and row.get('stage') == stage)
                               for stage in stages}}
    model = {'summary': summary,
             'ensembling_vs_plan_following_te_minus_h6': paired_effect(h6, te),
             'ensembling_vs_head_only_te_minus_h1': paired_effect(h1, te),
             'head_only_vs_plan_following_h1_minus_h6': paired_effect(h6, h1)}
    return {'status': 'COMPLETE', 'contract_digest': cfg['digest'], 'models': {str(seed): model},
            'total_episodes': sum(len(group) for group in groups.values()), 'method_admitted': False,
            'independent_confirmation': False, 'new_training_executed': False, 'teacher_action_queries': 0,
            'predicted_chunks_committed': True}


def decide(results, gate):
    """Apply the reading rules frozen in the contract before any number existed."""
    primary = {seed: value['ensembling_vs_plan_following_te_minus_h6']['difference_pp']
               for seed, value in results.items()}
    secondary = {seed: value['ensembling_vs_head_only_te_minus_h1']['difference_pp']
                 for seed, value in results.items()}
    recovers = (all(abs(value) <= 5 for value in primary.values())
                and all(value >= 10 for value in secondary.values()))
    partial = (all(value >= 10 for value in secondary.values())
               and all(value <= -15 for value in primary.values()))
    nothing = all(abs(value) <= 5 for value in secondary.values())
    label = ('ensembling_recovers' if recovers else 'ensembling_partial' if partial
             else 'tail_carries_nothing' if nothing else 'unresolved')
    return {'primary_te_minus_h6_pp': primary, 'secondary_te_minus_h1_pp': secondary,
            'primary_equal_seed_mean_pp': float(sum(primary.values()) / len(primary)),
            'secondary_equal_seed_mean_pp': float(sum(secondary.values()) / len(secondary)),
            'reading': label, 'rule': gate[label], 'automatic_additional_budget': False}


def execute(cfg, run, seed):
    original_execute = runner.execute
    original_finish = runner.finish
    original_trajectory = rollout.trajectory
    previous_config = observed.config
    observed.config = config

    def materialising_execute(ignored, run, *, backend_factory, server_factory):
        meter = Budget(run, cfg['revalidation']['budget_per_model_hours'])
        backend = backend_factory('cuda')
        path = config.RUN / 'RESETS_MATERIALIZED.json'
        if path.exists():
            payload = common.read_json(path)
        else:
            class ResetBudgetGuard:
                def __getattr__(self, name): return getattr(backend, name)

                def reset(self, *args, **kwargs):
                    meter.tick()
                    return backend.reset(*args, **kwargs)

            payload = rollout.materialize_dev_resets(ResetBudgetGuard(), count=config.STATES,
                                                     base_seed=config.BASE, max_probe=config.MAX_PROBE)
            for entry in payload['resets']:
                backend.reset(common.condition_for_cell('home'), entry['seed'])
                entry['initial_state_sha256'] = physical_initial_state(backend)[0]
                meter.tick()
            common.write_json(path, payload)
        job = config.model_cfg(config.effective_cfg(cfg, payload), seed)
        meter.tick()
        return original_execute(job, run, backend_factory=backend_factory, server_factory=server_factory)

    def arm_trajectory(backend, probe, **kwargs):
        kwargs['mode'] = MODES[probe.arm]
        forwarded, capture = lp.instrument(kwargs.get('on_replan'), horizon=6, action_dim=2)
        kwargs['on_replan'] = forwarded
        row, arrays = original_trajectory(backend, probe, **kwargs)
        report = capture.compare_to_executed(np.asarray(arrays['action_xy'], dtype=np.float64))
        # h6 and h1 must reconcile lane for lane. The ensemble deliberately executes a weighted mean over
        # several chunks, so a lane mismatch there is the mechanism itself, not a defect; its size is kept.
        if probe.arm != 'baseline_te' and not report['matches']:
            raise ValueError('lane accounting failed for %s: max abs error %.3e'
                             % (probe.arm, report['max_abs_error']))
        arrays.update(capture.arrays())
        row['lane_accounting_matches'] = bool(report['matches'])
        row['lane_accounting_segments'] = int(report['segments'])
        row['lane_accounting_max_abs_error'] = float(report['max_abs_error'])
        return row, arrays

    runner.execute = materialising_execute
    runner.finish = finish
    rollout.trajectory = arm_trajectory
    try:
        return observed.execute(cfg, Path(run), seed)
    finally:
        runner.execute = original_execute
        runner.finish = original_finish
        rollout.trajectory = original_trajectory
        observed.config = previous_config
