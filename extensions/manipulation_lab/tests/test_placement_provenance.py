"""The P04 instrument must record what it claims, and must not touch anything else.

Covers the handed-vs-local capture parity, the raw/clipped/candidate distinction, the real CubeEnv rejection
text, and the registered classification. Full-run trace alignment is exercised by the CPU instrument probe
bound into the acceptance ticket, because that needs real ACT weights.
"""
import importlib.util
from pathlib import Path
import numpy as np
import pytest

from manipulation_lab.attempt_capture import capture_attempt
from manipulation_lab.ee_fk import EeSiteFK
from manipulation_lab.env import CubeEnv
from manipulation_lab.placement_feedback import DEFAULTS
from manipulation_lab.provenance_results import classify_rejection
from manipulation_lab.specs import TaskSpec

HANDED = Path(__file__).resolve().parents[3] / 'research/diagnostics_20261010/attempt_capture.py'
MAX_DELTA = 0.008
INSIDE = [0.22, -0.04, 0.09]


def attempt(pre_xy, post_xy, raw, before=INSIDE, reason=None):
    return capture_attempt(step=7, raw_model_action=raw, post_clip_pre_feedback_action=pre_xy,
                           executed_candidate_action=post_xy, control_target_before=before,
                           max_delta=MAX_DELTA, accepted=reason is None, rejection_reason=reason)


def test_local_capture_matches_the_handed_module_byte_for_byte_in_output():
    spec = importlib.util.spec_from_file_location('handed_attempt_capture', HANDED)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    kwargs = dict(step=3, raw_model_action=[2.0, -0.5, 0.1, 1.0], post_clip_pre_feedback_action=[1.0, -0.5, 0.1, 1.0],
                  executed_candidate_action=[0.4, 0.9, 0.0, 1.0], control_target_before=INSIDE, max_delta=MAX_DELTA,
                  accepted=False, rejection_reason='Action leaves the development workspace')
    assert capture_attempt(**kwargs) == module.capture_attempt(**kwargs)


def test_raw_clipped_and_candidate_are_kept_apart_and_inputs_are_not_mutated():
    raw, clipped, candidate = [3.0, -0.5, 0.25, 1.0], [1.0, -0.5, 0.25, 1.0], [0.4, 0.9, 0.0, 1.0]
    record = attempt(clipped, candidate, raw, reason='Action leaves the development workspace')
    assert record['raw_model_action'] == raw and record['raw_action_clipped'] is True
    assert record['post_clip_pre_feedback_action'] == clipped
    assert record['env_step_candidate_action'] == candidate
    assert record['raw_model_action'] != record['env_step_candidate_action']
    assert raw[0] == 3.0  # capture copies rather than clamps in place


def test_accepted_steps_cannot_carry_a_reason_and_rejections_must_have_one():
    with pytest.raises(ValueError):
        capture_attempt(step=1, raw_model_action=[2.0, 0, 0, 1], post_clip_pre_feedback_action=[1.0, 0, 0, 1],
                        executed_candidate_action=[0.5, 0, 0, 1], control_target_before=INSIDE, max_delta=MAX_DELTA,
                        accepted=True, rejection_reason='Action leaves the development workspace')
    with pytest.raises(ValueError):
        capture_attempt(step=0, raw_model_action=[0, 0, 0, 1], post_clip_pre_feedback_action=[0, 0, 0, 1],
                        executed_candidate_action=[0, 0, 0, 1], control_target_before=INSIDE, max_delta=MAX_DELTA,
                        accepted=False)


def test_classification_follows_the_registered_rules():
    near_high_x = [0.3175, 0.0, 0.09]
    inside_case = attempt([0.2, 0, 0, 1], [1.0, 0, 0, 1], [1.4, 0, 0, 1], before=near_high_x,
                          reason='Action leaves the development workspace')
    verdict = classify_rejection(inside_case, MAX_DELTA)
    assert verdict['margin_pre_feedback_mm'] > 0 and verdict['margin_post_feedback_mm'] < 0
    assert verdict['assistant_produced'] is True and verdict['student_produced'] is False
    already_out = attempt([1.0, 0, 0, 1], [1.0, 0, 0, 1], [1.9, 0, 0, 1], before=near_high_x,
                          reason='Action leaves the development workspace')
    assert classify_rejection(already_out, MAX_DELTA)['student_produced'] is True
    assert classify_rejection(already_out, MAX_DELTA)['assistant_produced'] is False
    both_inside = attempt([0.2, 0, 0, 1], [0.4, 0, 0, 1], [0.9, 0, 0, 1], reason='Unreachable action target: IK residual 0.01 m')
    verdict = classify_rejection(both_inside, MAX_DELTA)
    assert verdict['assistant_produced'] is False and verdict['student_produced'] is False
    assert verdict['margin_pre_feedback_mm'] > 0 and verdict['margin_post_feedback_mm'] > 0


def test_real_environment_rejection_text_is_preserved_verbatim():
    spec = TaskSpec(task='cube_place', version='so100-v1-dev')
    with CubeEnv(spec, render=False) as env:
        env.reset(910000)
        env.target = np.array([0.3175, 0.0, 0.09])
        candidate = np.array([1.0, 0.0, 0.0, 1.0])
        with pytest.raises(ValueError) as caught:
            env.step(candidate)
    reason = str(caught.value)
    assert 'workspace' in reason.lower()
    record = attempt([1.0, 0.0, 0.0, 1.0], candidate, [4.0, 0.0, 0.0, 1.0], before=[0.3175, 0.0, 0.09], reason=reason)
    assert record['rejection_reason'] == reason
    assert record['env_step_candidate_action'] == candidate.tolist()
    assert record['workspace_violation_predicted'] is True and record['workspace_min_signed_margin_mm'] < 0


# --- committed-episode schema -------------------------------------------------------------
# The first real P04 launch died here: runner.verify_episode requires an exact trace key set, and a
# four-step pause-window probe never commits an episode, so only these cases cover that gate.
import json
import shutil
from dataclasses import asdict
from manipulation_lab.runner import verify_episode
from manipulation_lab.storage import ROOT, digest, file_hash, write_json

N, HORIZON = 2, 4
SPEC = asdict(TaskSpec(task='cube_place', version='so100-v1-dev'))
FLAG = {'attempt_provenance': 'doastra-cubeplace-action-attempt-v1'}
PROVENANCE_ARRAYS = {'raw_policy_action': np.tile([[0.4, 0.2, 0.3, 1.0]], (N, 1)),
                     'accepted_target_margin_mm': np.full(N, 3.1)}


def build(case, *, identity_extra=None, arrays_extra=None, drop=()):
    directory = ROOT / '.runtime/tmp/p04_schema_test' / case
    if directory.exists():
        shutil.rmtree(directory)
    episode = directory / 'episodes' / '000'
    episode.mkdir(parents=True)
    arrays = {
        'action': np.tile([[0.1, 0.2, 0.3, 1.0]], (N, 1)),
        'phase': np.array(['student_act'] * N),
        'time': np.arange(N + 1) / SPEC['control_hz'],
        'observation.state': np.tile([-0.22, -1.68, 1.64, 1.62, 0.22, 0.8], (N + 1, 1)),
        'object_pose': np.tile([0.243, -0.002, 0.0119, 1.0, 0.0, 0.0, 0.0], (N + 1, 1)),
        'goal_pose': np.tile([0.234, 0.057, 0.012, 1.0, 0.0, 0.0, 0.0], (N + 1, 1)),
        'ee_pose': np.tile([0.219, -0.04, 0.088, 0.0, 0.7, 0.0, 0.7], (N + 1, 1)),
        'linear_speed': np.zeros(N + 1), 'angular_speed': np.zeros(N + 1),
        'fixed_contact': np.zeros(N + 1, dtype=bool), 'moving_contact': np.zeros(N + 1, dtype=bool),
        'table_contact': np.ones(N + 1, dtype=bool), 'jaw_open': np.ones(N + 1, dtype=bool),
        'query_offset': np.arange(N) % HORIZON, 'select_action_seconds': np.full(N, 0.01),
        'proposed_action': np.tile([[0.1, 0.2, 0.3, 1.0]], (N, 1)),
        'feedback_ee_xy': np.array([EeSiteFK(TaskSpec(**SPEC)).site_xyz(state)[:2]
                                    for state in np.tile([-0.22, -1.68, 1.64, 1.62, 0.22, 0.8], (N, 1))]),
        'feedback_override': np.zeros(N, dtype=bool),
        'feedback_release_candidate': np.zeros(N, dtype=bool)}
    arrays.update(arrays_extra or {})
    for key in drop:
        arrays.pop(key)
    np.savez_compressed(episode / 'trace.npz', **arrays)
    identity = {'spec': SPEC, 'render': False, 'execution_action_steps': HORIZON,
                'placement_feedback': {'mode': 'baseline', **DEFAULTS}, 'source': 'student_act'}
    identity.update(identity_extra or {})
    manifest = {'identity': identity, 'identity_hash': digest(identity), 'seeds': [918000]}
    write_json(directory / 'manifest.json', manifest)
    write_json(episode / 'episode.json', {
        'index': 0, 'seed': 918000, 'identity': manifest['identity_hash'], 'source': 'student_act',
        'steps': N, 'success': False, 'lifted': False, 'termination': 'policy_failure',
        'error': 'Action leaves the development workspace', 'clipped_actions': 1, 'feedback_overrides': 0,
        'trace_sha256': file_hash(episode / 'trace.npz'),
        'inference': {'execution_steps': HORIZON, 'chunk_queries': 1, 'uncommitted_chunk_queries': 0,
                      'select_action_seconds': 0.02, 'uncommitted_select_action_seconds': 0.0}})
    return episode, manifest


def check(episode):
    return verify_episode(episode, json.loads((episode.parent.parent / 'manifest.json').read_text(encoding='utf-8')))


def test_committed_episode_passes_when_provenance_arrays_match_the_identity():
    episode, manifest = build('pass', identity_extra=FLAG, arrays_extra=PROVENANCE_ARRAYS)
    assert verify_episode(episode, manifest)['steps'] == N


def test_provenance_arrays_without_the_identity_flag_are_refused():
    episode, manifest = build('no_flag', arrays_extra=PROVENANCE_ARRAYS)
    with pytest.raises(ValueError, match='schema mismatch'):
        verify_episode(episode, manifest)


def test_identity_flag_without_both_core_arrays_is_refused():
    episode, manifest = build('missing', identity_extra=FLAG, arrays_extra=PROVENANCE_ARRAYS,
                              drop=('accepted_target_margin_mm',))
    with pytest.raises(ValueError, match='schema mismatch'):
        verify_episode(episode, manifest)


def test_rejected_action_must_be_one_four_wide_row():
    episode, manifest = build('bad_row', identity_extra=FLAG,
                              arrays_extra={**PROVENANCE_ARRAYS, 'rejected_action': np.array([1.0, 0.0, 0.0, 1.0])})
    with pytest.raises(ValueError, match='shape mismatch'):
        verify_episode(episode, manifest)


def test_plain_episode_schema_stays_exact():
    episode, manifest = build('plain')
    assert verify_episode(episode, manifest)['steps'] == N
    rogue, _ = build('rogue', arrays_extra={'surprise': np.zeros(N)})
    with pytest.raises(ValueError, match='schema mismatch'):
        check(rogue)
