"""The P04 independent verifier must be able to go red, otherwise it is not evidence.

Each case starts from one self-consistent instrumented episode and breaks exactly one thing, so every gate that
protects a published attribution number is shown to fire: the trace hash, the raw-versus-receipt clipping census,
the recorded workspace margin, the target reconstruction that ties the rejected command to this trajectory, the
rejected-action row, and the rejection/error presence pairing.
"""
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from manipulation_lab.attempt_capture import BOX_HIGH, BOX_LOW
from manipulation_lab.storage import ROOT, file_hash, write_json

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/verify_placement_provenance_run.py'
_spec = importlib.util.spec_from_file_location('p04_provenance_verifier', SCRIPT)
verifier = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(verifier)

MD = 0.008
SEED = 918000
START = np.array([0.22, -0.04, 0.025])
# Three accepted steps that leave the control target 0.5 mm above the floor, then one downward command that
# crosses it, so the fixture reproduces the mechanism P04 actually found rather than a synthetic extreme.
STEP_ACTIONS = np.array([[1.0, 0.05, -0.5, 1.0], [0.1, -0.05, -0.5, 1.0], [0.1, 0.05, -0.5625, 0.0]])
RAW = np.array([[1.4, 0.05, -0.5, 1.0], [0.1, -0.05, -0.5, 1.0], [0.1, 0.05, -0.5625, 0.0]])
REJECT = [0.0, 0.0, -0.5, 0.0]
PLAN = {'task_spec': {'max_delta': MD}, 'initial_states': [{'seed': SEED, 'control_target': START.tolist()}]}
UNIT = {'id': 'fixture_unit', 'run': '', 'feedback': {'mode': 'xy_only'}}


def _margins(targets):
    return np.minimum(targets - BOX_LOW, BOX_HIGH - targets).min(axis=1) * 1000.0


def build(case, *, with_attempt=True):
    """Write one instrumented episode whose recorded numbers are all derived from its own action array."""
    run = ROOT / '.runtime/tmp/p04_verifier_test' / case
    shutil.rmtree(run.parent, ignore_errors=True)
    episode = run / 'episodes' / '000'
    episode.mkdir(parents=True)
    steps = len(STEP_ACTIONS)
    targets = START + np.cumsum(STEP_ACTIONS[:, :3], axis=0) * MD
    attempt = None
    if with_attempt:
        attempt = {'attempt_step_index': steps, 'rejection_reason': 'Action leaves the development workspace',
                   'raw_model_action': list(REJECT), 'post_clip_pre_feedback_action': list(REJECT),
                   'env_step_candidate_action': list(REJECT), 'control_target_before_xyz_m': targets[-1].tolist()}
    arrays = {'action': STEP_ACTIONS, 'raw_policy_action': RAW, 'accepted_target_margin_mm': _margins(targets),
              'object_pose': np.zeros((steps + 1, 7)), 'goal_pose': np.zeros((steps + 1, 7)),
              'ee_pose': np.zeros((steps + 1, 7)),
              'fixed_contact': np.zeros(steps + 1, dtype=bool), 'moving_contact': np.zeros(steps + 1, dtype=bool),
              'table_contact': np.ones(steps + 1, dtype=bool),
              'observation.images.cam_top': np.zeros((steps + 1, 4, 4, 3), dtype=np.uint8),
              'observation.images.cam_side': np.zeros((steps + 1, 4, 4, 3), dtype=np.uint8)}
    if with_attempt:
        arrays['rejected_action'] = np.asarray([REJECT])
    np.savez(episode / 'trace.npz', **arrays)
    receipt = {'index': 0, 'seed': SEED, 'steps': steps, 'termination': 'policy_failure', 'success': False,
               'clipped_actions': int((np.abs(RAW) > 1).any(axis=1).sum()), 'feedback_overrides': 1,
               'trace_sha256': file_hash(episode / 'trace.npz'),
               'error': 'Action leaves the development workspace' if with_attempt else None,
               'terminal_attempt': attempt}
    write_json(episode / 'episode.json', receipt)
    return dict(UNIT, run=str(run.relative_to(ROOT)).replace('\\', '/')), episode, receipt


def resave(episode, receipt, **changes):
    """Rewrite the trace with the given array changes and keep the receipt hash honest."""
    with np.load(episode / 'trace.npz', allow_pickle=False) as blob:
        arrays = {key: blob[key] for key in blob.files}
    arrays.update(changes)
    np.savez(episode / 'trace.npz', **arrays)
    write_json(episode / 'episode.json', dict(receipt, trace_sha256=file_hash(episode / 'trace.npz')), replace=True)


def run(unit):
    return verifier.verify_unit(unit, PLAN, *verifier._env_bounds())


def test_the_fixture_itself_is_physically_the_found_mechanism():
    targets = START + np.cumsum(STEP_ACTIONS[:, :3], axis=0) * MD
    assert (verifier._margins(targets, BOX_LOW, BOX_HIGH).min(axis=1) >= 0).all(), 'accepted prefix must stay inside'
    crossed = targets[-1] + np.asarray(REJECT)[:3] * MD
    per_axis = verifier._margins(crossed, BOX_LOW, BOX_HIGH) * 1000.0
    assert per_axis[2] < 0 and per_axis[0] > 0 and per_axis[1] > 0, 'only the z axis may cross the floor'


def test_self_consistent_episode_passes_and_is_attributed_to_the_student():
    unit, _, _ = build('pass')
    rows, attempts = run(unit)
    assert rows[0]['clipped_from_raw'] == 1 == rows[0]['clipped_in_receipt']
    assert len(attempts) == 1 and attempts[0]['student_produced'] and not attempts[0]['assistant_produced']
    assert attempts[0]['axis_violated'] == ['z']
    assert attempts[0]['corrector_touched_this_command'] is False


def test_trace_byte_change_is_refused():
    unit, episode, _ = build('hash')
    with (episode / 'trace.npz').open('ab') as stream:
        stream.write(b'\x00')
    with pytest.raises(ValueError, match='trace bytes no longer match'):
        run(unit)


def test_clipping_census_must_match_the_receipt_counter():
    unit, episode, receipt = build('clip')
    write_json(episode / 'episode.json', dict(receipt, clipped_actions=receipt['clipped_actions'] + 1), replace=True)
    with pytest.raises(ValueError, match='raw clipping census disagrees'):
        run(unit)


def test_recorded_margin_must_follow_the_accepted_action_prefix():
    unit, episode, receipt = build('margin')
    with np.load(episode / 'trace.npz', allow_pickle=False) as blob:
        shifted = np.asarray(blob['accepted_target_margin_mm']) + 1.0
    resave(episode, receipt, accepted_target_margin_mm=shifted)
    with pytest.raises(ValueError, match='recorded workspace margin does not match'):
        run(unit)


def test_rejected_command_must_sit_on_this_trajectory():
    unit, episode, receipt = build('recon')
    before = receipt['terminal_attempt']['control_target_before_xyz_m']
    write_json(episode / 'episode.json', dict(receipt, terminal_attempt=dict(
        receipt['terminal_attempt'], control_target_before_xyz_m=[v + 0.001 for v in before])), replace=True)
    with pytest.raises(ValueError, match='does not sit on this trajectory'):
        run(unit)


def test_trace_rejected_action_must_equal_the_recorded_candidate():
    unit, episode, receipt = build('row')
    resave(episode, receipt, rejected_action=np.asarray([[0.5, 0.5, 0.5, 0.5]]))
    with pytest.raises(ValueError, match='rejected_action does not match'):
        run(unit)


def test_a_capture_without_an_environment_error_is_refused():
    unit, episode, receipt = build('presence')
    write_json(episode / 'episode.json', dict(receipt, error=None), replace=True)
    with pytest.raises(ValueError, match='without an environment error'):
        run(unit)
