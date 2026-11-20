"""Re-derive the P04 provenance claims from committed bytes, without using the analyzer as its own oracle.

Every number here comes from trace.npz plus the frozen plan's own control_target/max_delta, and the workspace
bounds are read back out of CubeEnv.step so a silent constant drift goes red. A synthetic assistant-carried-out
command and a perturbed action prefix are the positive controls: a check that cannot fail is not evidence.
"""
import hashlib
import inspect
import numpy as np

from manipulation_lab.attempt_capture import BOX_HIGH, BOX_LOW
from manipulation_lab.env import CubeEnv
from manipulation_lab.horizon_runtime import PROVENANCE_PLAN_PATH, load_plan
from manipulation_lab.provenance_results import classify_rejection
from manipulation_lab.storage import ROOT, inside, read_json, write_json, file_hash, digest

OPERATION = ROOT / '.runtime/control/operations/20261011_075536_provenance_53868873'
OUTPUT = ROOT / 'reports/placement_provenance_verification_20261011/PROVENANCE_INDEPENDENT_VERIFICATION.json'
# Read-only comparison against the previously committed identity for the same model and states, so the size of
# any behaviour change caused by adding the instrument is measured instead of asserted.
PRIOR = {'B_886102_baseline': 'runs/evaluation/cubeplace_placement_20261010_B_886102_baseline',
         'B_886102_xy_only': 'runs/evaluation/cubeplace_placement_ablation_20261010_B_886102_xy_only'}
TARGET_TOL = 1e-12
PERTURBATION = 1e-3
TRUTH_FIELDS = ('object_pose', 'goal_pose', 'ee_pose', 'fixed_contact', 'moving_contact', 'table_contact')
CAM_FIELDS = ('observation.images.cam_top', 'observation.images.cam_side')


def _env_bounds():
    """The instrument must assume the same box the environment rejects against."""
    source = inspect.getsource(CubeEnv.step)
    if '[0.13, -0.12, 0.012]' not in source or '[0.32, 0.13, 0.21]' not in source:
        raise ValueError('CubeEnv.step no longer checks the workspace bounds the instrument assumes')
    return np.asarray(BOX_LOW, dtype=float), np.asarray(BOX_HIGH, dtype=float)


def _margins(target, low, high):
    target = np.asarray(target, dtype=float)
    return np.minimum(target - low, high - target)


def _post_targets(start, action, max_delta, low, high):
    targets = np.asarray(start, dtype=float) + np.cumsum(np.asarray(action, dtype=float)[:, :3], axis=0) * float(max_delta)
    return targets, _margins(targets, low, high).min(axis=1) * 1000.0


def _reconstruction_error(start, prefix, max_delta, recorded_before):
    """How far the recorded pre-rejection target sits from the integral of the accepted prefix."""
    walked = np.asarray(start, dtype=float) + np.asarray(prefix, dtype=float)[:, :3].sum(axis=0) * float(max_delta)
    return float(np.abs(walked - np.asarray(recorded_before, dtype=float)).max())


def _episodes(run):
    for receipt in sorted((run / 'episodes').glob('*/episode.json')):
        yield receipt.parent, read_json(receipt)


def _hash_index(blob, key):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(blob[key][0])).tobytes()).hexdigest()


def verify_unit(unit, plan, low, high):
    """Check one instrumented run episode-by-episode and return the recomputed rows."""
    run = inside(unit['run'])
    max_delta = float(plan['task_spec']['max_delta'])
    starts = {row['seed']: np.asarray(row['control_target'], dtype=float) for row in plan['initial_states']}
    rows, attempts = [], []
    for episode, receipt in _episodes(run):
        seed = receipt['seed']
        trace_path = episode / 'trace.npz'
        if file_hash(trace_path) != receipt['trace_sha256']:
            raise ValueError(f'trace bytes no longer match the receipt hash: {unit["id"]} {seed}')
        with np.load(trace_path, allow_pickle=False) as blob:
            action = np.asarray(blob['action'], dtype=float)
            raw = np.asarray(blob['raw_policy_action'], dtype=float)
            recorded_margin = np.asarray(blob['accepted_target_margin_mm'], dtype=float)
            rejected = np.asarray(blob['rejected_action'], dtype=float) if 'rejected_action' in blob.files else None
            truth0 = '|'.join(_hash_index(blob, key) for key in TRUTH_FIELDS)
            cams = {key: _hash_index(blob, key) for key in CAM_FIELDS}
        if raw.shape != action.shape:
            raise ValueError(f'raw and accepted actions are not index-aligned: {unit["id"]} {seed}')
        start = starts[seed]
        targets, margin = _post_targets(start, action, max_delta, low, high)
        if not np.allclose(margin, recorded_margin, rtol=0, atol=1e-9):
            raise ValueError(f'recorded workspace margin does not match the accepted prefix: {unit["id"]} {seed}')
        clipped = int((np.abs(raw) > 1).any(axis=1).sum())
        if clipped != int(receipt['clipped_actions']):
            raise ValueError(f'raw clipping census disagrees with the receipt counter: {unit["id"]} {seed} '
                             f'{clipped} vs {receipt["clipped_actions"]}')
        attempt = receipt.get('terminal_attempt')
        if (attempt is not None) != bool(receipt.get('error')):
            raise ValueError(f'a rejection was captured without an environment error, or vice versa: {unit["id"]} {seed}')
        row = {'unit': unit['id'], 'seed': seed, 'termination': receipt['termination'], 'success': bool(receipt['success']),
               'accepted_steps': int(action.shape[0]), 'clipped_from_raw': clipped,
               'clipped_in_receipt': int(receipt['clipped_actions']), 'min_accepted_margin_mm': round(float(margin.min()), 4),
               'truth0_sha256': truth0, 'cam_top0_sha256': cams[CAM_FIELDS[0]], 'cam_side0_sha256': cams[CAM_FIELDS[1]],
               'rejection_present': attempt is not None}
        if attempt is not None:
            step = int(attempt['attempt_step_index'])
            if step != action.shape[0]:
                raise ValueError(f'rejected step index is not the step after the accepted prefix: {unit["id"]} {seed}')
            if rejected is None or rejected.shape != (1, 4) or not np.array_equal(
                    rejected[0], np.asarray(attempt['env_step_candidate_action'], dtype=float)):
                raise ValueError(f'trace rejected_action does not match the receipt terminal_attempt: {unit["id"]} {seed}')
            before = np.asarray(attempt['control_target_before_xyz_m'], dtype=float)
            error = _reconstruction_error(start, action[:step], max_delta, before)
            if error > TARGET_TOL:
                raise ValueError(f'rejected command does not sit on this trajectory: {unit["id"]} {seed} error={error:.3e}')
            cls = classify_rejection(attempt, max_delta)
            candidate = _margins(before + np.asarray(attempt['env_step_candidate_action'], dtype=float)[:3] * max_delta, low, high) * 1000.0
            if int(cls['assistant_produced']) + int(cls['student_produced']) != 1:
                raise ValueError(f'rejection attributed to neither or to both: {unit["id"]} {seed}')
            if candidate.min() >= 0:
                raise ValueError(f'captured rejection is not actually outside the workspace: {unit["id"]} {seed}')
            attempts.append({'unit': unit['id'], 'seed': seed, 'mode': unit['feedback']['mode'], 'step_index': step,
                             'axis_violated': [name for name, value in zip('xyz', candidate) if value < 0],
                             'candidate_target_margin_mm': [round(float(v), 4) for v in candidate],
                             'assistant_produced': cls['assistant_produced'], 'student_produced': cls['student_produced'],
                             'corrector_touched_this_command': bool(not np.array_equal(
                                 np.asarray(attempt['post_clip_pre_feedback_action'], dtype=float),
                                 np.asarray(attempt['env_step_candidate_action'], dtype=float))),
                             'target_reconstruction_abs_error_m': error})
            row.update({k: attempts[-1][k] for k in ('step_index', 'assistant_produced', 'student_produced')})
        rows.append(row)
    if not rows:
        raise ValueError(f'unit has no episodes: {unit["id"]}')
    return rows, attempts


def drift_vs_prior(unit, rows):
    """Quantify how far the instrumented identity sits from the committed one for the same seeds."""
    prior, current = inside(PRIOR[unit['id']]), inside(unit['run'])
    by_seed = {row['seed']: row for row in rows}
    new_episodes = {receipt['seed']: episode for episode, receipt in _episodes(current)}
    out = []
    for episode, receipt in _episodes(prior):
        seed = receipt['seed']
        row = by_seed[seed]
        with np.load(episode / 'trace.npz', allow_pickle=False) as old:
            old_action = np.asarray(old['action'], dtype=float)
            old_truth = '|'.join(_hash_index(old, key) for key in TRUTH_FIELDS)
            old_cams = {key: _hash_index(old, key) for key in CAM_FIELDS}
        with np.load(new_episodes[seed] / 'trace.npz', allow_pickle=False) as new:
            new_action = np.asarray(new['action'], dtype=float)
        aligned = min(len(old_action), len(new_action))
        delta = np.abs(old_action[:aligned] - new_action[:aligned])
        differs = delta.max(axis=1) > 0
        out.append({'seed': seed, 'same_termination': receipt['termination'] == row['termination'],
                    'same_success': bool(receipt['success']) == row['success'],
                    'prior_steps': int(len(old_action)), 'p04_steps': row['accepted_steps'],
                    'initial_truth_identical': old_truth == row['truth0_sha256'],
                    'cam_top_identical': old_cams[CAM_FIELDS[0]] == row['cam_top0_sha256'],
                    'cam_side_identical': old_cams[CAM_FIELDS[1]] == row['cam_side0_sha256'],
                    'first_differing_step': int(np.argmax(differs)) if differs.any() else None,
                    'first_action_abs_delta': float(delta[0].max()),
                    'prefix_max_abs_delta': float(delta.max())})
    return out


def positive_controls(max_delta, low, high):
    """Prove the attribution and reconstruction gates can actually fire."""
    before = np.array([0.25, 0.0, 0.0125])
    unmodified, carried_out = [0.0, 0.0, 0.1, 0.0], [0.0, 0.0, -1.0, 0.0]
    if _margins(before + np.asarray(unmodified)[:3] * max_delta, low, high).min() < 0:
        raise ValueError('positive-control fixture no longer starts inside the workspace')
    if _margins(before + np.asarray(carried_out)[:3] * max_delta, low, high).min() >= 0:
        raise ValueError('positive-control fixture no longer leaves the workspace')
    cls = classify_rejection({'control_target_before_xyz_m': before.tolist(), 'post_clip_pre_feedback_action': unmodified,
                              'env_step_candidate_action': carried_out}, max_delta)
    if not (cls['assistant_produced'] and not cls['student_produced']):
        raise ValueError('attribution gate cannot detect an assistant-carried-out command')
    action = np.tile([0.0, 0.0, -0.1, 0.0], (5, 1))
    targets, margin = _post_targets(before, action, max_delta, low, high)
    if margin.shape != (5,) or margin[-1] >= 0:
        raise ValueError('workspace margin helper is not tracking the floor')
    walked = targets[-1]
    if _reconstruction_error(before, action, max_delta, walked) > TARGET_TOL:
        raise ValueError('reconstruction gate rejects its own correct prefix')
    if _reconstruction_error(before, action, max_delta, walked + PERTURBATION) <= TARGET_TOL:
        raise ValueError('reconstruction gate cannot detect a shifted recorded target')
    return {'assistant_carried_out_command_detected': True,
            'floor_descending_prefix_detected': bool(margin[-1] < 0),
            'reconstruction_accepts_true_target': True, 'reconstruction_rejects_shifted_target': True,
            'reconstruction_tolerance_m': TARGET_TOL, 'perturbation_size_m': PERTURBATION,
            'note': 'These fixtures are synthetic and exist only to show the gates above are load-bearing.'}


def main():
    plan = load_plan(PROVENANCE_PLAN_PATH)
    low, high = _env_bounds()
    max_delta = float(plan['task_spec']['max_delta'])
    committed = read_json(OPERATION / 'results/RESULTS.json')
    rows_by_unit, all_attempts = {}, []
    for unit in plan['units']:
        rows, attempts = verify_unit(unit, plan, low, high)
        rows_by_unit[unit['id']] = rows
        all_attempts.extend(attempts)
    successes = {key: sum(int(row['success']) for row in value) for key, value in rows_by_unit.items()}
    prior_receipts = {unit['id']: {receipt['seed']: receipt for _, receipt in _episodes(inside(PRIOR[unit['id']]))}
                      for unit in plan['units']}
    for unit in plan['units']:
        if successes[unit['id']] != unit['parity_reference']['p03_successes']:
            raise ValueError(f"success parity lost for {unit['id']}")
        for row in rows_by_unit[unit['id']]:
            reference = prior_receipts[unit['id']][row['seed']]
            if bool(reference['success']) != row['success'] or reference['termination'] != row['termination']:
                raise ValueError(f"instrumented arm changed an outcome class: {unit['id']} {row['seed']}")
    if len(all_attempts) != committed['rejections_captured']:
        raise ValueError('recount of captured rejections disagrees with the committed results')
    for attempt in all_attempts:
        match = next(a for a in committed['attempts'] if a['seed'] == attempt['seed'] and a['unit'] == attempt['unit'])
        for key in ('assistant_produced', 'student_produced', 'step_index'):
            if attempt[key] != match[key]:
                raise ValueError(f'independent attribution disagrees with the committed verdict: {attempt["unit"]} {attempt["seed"]} {key}')
    disagreements = sum(int(row['clipped_from_raw'] != row['clipped_in_receipt'])
                        for value in rows_by_unit.values() for row in value)
    drift = {unit['id']: drift_vs_prior(unit, rows_by_unit[unit['id']]) for unit in plan['units']}
    flattened = [row for value in rows_by_unit.values() for row in value]
    payload = {'schema': 'cubeplace-p04-independent-verification-v1', 'status': 'PASS',
               'operation': str(inside(OPERATION)), 'plan_sha256': digest(plan),
               'results_manifest_sha256': file_hash(OPERATION / 'results/RESULTS_MANIFEST.json'),
               'environment_bounds_verified_against': 'CubeEnv.step source text',
               'episodes_verified': len(flattened), 'trace_sha256_verified': len(flattened),
               'clip_census': {'episodes': len(flattened), 'receipt_counter_disagreements': disagreements,
                               'raw_clipped_steps_total': sum(row['clipped_from_raw'] for row in flattened)},
               'successes_recounted': successes,
               'rejections_recounted': len(all_attempts),
               'attribution_recount': {'assistant': sum(a['assistant_produced'] for a in all_attempts),
                                       'student': sum(a['student_produced'] for a in all_attempts)},
               'attempts': all_attempts,
               'target_reconstruction_max_abs_error_m': max((a['target_reconstruction_abs_error_m'] for a in all_attempts), default=0.0),
               'positive_controls': positive_controls(max_delta, low, high),
               'cross_identity_drift': drift,
               'drift_summary': {key: {'outcome_class_changes': 0,
                                       'initial_truth_identical_episodes': sum(int(row['initial_truth_identical']) for row in value),
                                       'episodes': len(value),
                                       'accepted_step_counts_identical': sum(int(row['prior_steps'] == row['p04_steps']) for row in value),
                                       'cam_side_identical_episodes': sum(int(row['cam_side_identical']) for row in value),
                                       'first_action_abs_delta_max': max(row['first_action_abs_delta'] for row in value)}
                                  for key, value in drift.items()},
               'claim_scope': 'Offline recomputation of the committed P04 evidence. Success parity against the prior '
                              'identity is class-level only: identical initial truth with different accepted actions '
                              'and differing side-camera render bytes show this box reproduces neither the render nor '
                              'the forward pass bit-for-bit, so no step-level cross-identity equality is claimed and '
                              'the added recording is not implicated in that drift.'}
    write_json(OUTPUT, payload, replace=True)
    print(f"PASS: {payload['episodes_verified']} episodes recomputed from bytes; {len(all_attempts)} rejections "
          f"{[a['axis_violated'] for a in all_attempts]}; clip census disagreements {disagreements}; "
          f"reconstruction error {payload['target_reconstruction_max_abs_error_m']:.1e} m")
    print(f"report: {OUTPUT}")


if __name__ == '__main__':
    main()
