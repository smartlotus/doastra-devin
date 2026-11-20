"""Synthetic schema and timing tests; no renderer, native model or policy."""
from copy import deepcopy

import numpy as np
import pytest

from research.synchronized_visual_capture.qualification import frame_hash, h6_windows, validate_saved_case


def sample():
    n, cut = 8, 300
    actions = np.full((n, 2), [.2, .01], np.float32)
    images = np.stack([np.full((224, 224, 3), i, np.uint8) for i in range(n + 2)])
    data = dict(action_xy=actions, cam_top=images, cam_side=images.copy(),
                joint_state=np.zeros((n + 2, 5), np.float32),
                integration=np.zeros((n + 1, 130), np.float64),
                mocap_xy=np.vstack([actions[0], actions]).astype(np.float64),
                observation_steps=np.arange(cut - 1, cut + n + 1),
                action_steps=np.arange(cut, cut + n))
    receipt = dict(case_key='case', cut_step=cut, source_contract_digest='a' * 64,
                   joint_encoding='query_data_float32',
                   previous_frame_source='bound_source_cut_previous_observation',
                   camera_hashes={k: [frame_hash(x) for x in data[k]] for k in ('cam_top', 'cam_side')})
    return receipt, data


def check(receipt, data):
    return validate_saved_case(receipt, data, action_low=[.075, -.17], action_high=[.39, .17])


def test_legal_windows_include_genuine_previous_frame_and_executed_h6():
    r, a = sample()
    assert check(r, a)['observation_schema_qualified']
    assert not check(r, a)['dataset_admitted']
    windows = list(h6_windows(a))
    assert len(windows) == 3
    for i, window in enumerate(windows):
        assert window['absolute_step'] == 300 + i
        assert window['cam_top'][:, 0, 0, 0].tolist() == [i, i + 1]
        np.testing.assert_array_equal(window['executed_h6'], a['action_xy'][i:i + 6])
    windows[0]['cam_top'][0] = 255
    assert a['cam_top'][0, 0, 0, 0] == 0


@pytest.mark.parametrize('fault,failed_check', [
    ('missing_camera', 'cam_side_shape'),
    ('shifted_observation', 'observation_steps'),
    ('shifted_action', 'action_steps'),
    ('tampered_frame', 'cam_top_hashes'),
    ('malformed_hashes', 'cam_top_hashes'),
    ('nonfinite_native', 'integration_finite'),
    ('illegal_action', 'action_bounds'),
    ('misapplied_target', 'mocap_action_alignment'),
    ('missing_previous', 'cam_top_shape'),
    ('joint_dtype', 'joint_state_dtype'),
    ('short_actions', 'absolute_horizon'),
])
def test_corruption_or_missing_evidence_is_rejected(fault, failed_check):
    r, a = sample()
    if fault == 'missing_camera': del a['cam_side']
    elif fault == 'shifted_observation': a['observation_steps'] += 1
    elif fault == 'shifted_action': a['action_steps'] += 1
    elif fault == 'tampered_frame': a['cam_top'][2, 0, 0, 0] = 99
    elif fault == 'malformed_hashes': r['camera_hashes'] = {'cam_top': None}
    elif fault == 'nonfinite_native': a['integration'][2, 0] = np.nan
    elif fault == 'illegal_action': a['action_xy'][2, 0] = .5
    elif fault == 'misapplied_target': a['mocap_xy'][3, 0] += .001
    elif fault == 'missing_previous': a['cam_top'] = a['cam_top'][1:]
    elif fault == 'joint_dtype': a['joint_state'] = a['joint_state'].astype(np.float64)
    elif fault == 'short_actions': a['action_xy'] = a['action_xy'][:5]
    result = check(r, a)
    assert not result['observation_schema_qualified']
    assert failed_check in result['reasons']


def test_no_in_place_mutation_and_float64_physical_mocap_allowed():
    r, a = sample()
    original = deepcopy(a)
    assert check(r, a)['checks']['mocap_action_alignment']
    for key in a:
        np.testing.assert_array_equal(a[key], original[key])


class FakeEnv:
    def __init__(self):
        self.current_step = 300
        self.lane = 0
        self.mismatch = False

    def frame(self, lane):
        from research.synchronized_visual_capture.replay import JOINTS
        return dict(cam_top=np.full((224, 224, 3), lane + 1, np.uint8),
                    cam_side=np.full((224, 224, 3), lane + 2, np.uint8),
                    **{name: float(lane) for name in JOINTS})

    def native(self):
        return np.full(130, self.lane + float(self.mismatch), np.float64)

    def truth(self):
        return dict(block_xy=np.array([.2, .01]), target_xy=np.array([.2, .01]),
                    joint_state=np.full(5, self.lane), dxy=0.,
                    yaw_error_deg=0. if self.lane == 8 else 30.,
                    mocap_xy=np.array([.2, .01], np.float32).astype(np.float64))

    def step(self, action):
        self.lane += 1
        self.current_step += 1
        return self.frame(self.lane), 0., self.lane == 8, False, {}


def reference(env):
    rows = []
    for i in range(9):
        env.lane = i
        rows.append(env.truth())
    env.lane = 0
    return dict(action_xy=np.full((8, 2), [.2, .01], np.float32),
                integration=np.stack([np.full(130, i) for i in range(9)]),
                **{name: np.asarray([r[name] for r in rows]) for name in rows[0]})


def test_replay_checkpoint_between_chunks_preserves_timeline_and_all_labels():
    from research.synchronized_visual_capture.replay import new_capture, advance_chunk, materialize
    env = FakeEnv()
    ref = reference(env)
    cap = new_capture(dict(key='case', cut_step=300), env.frame(-1), env.frame(0), env.native(), env.truth()['mocap_xy'])
    snapshots, charged = [], []
    args = dict(integration=env.native, truth=env.truth, reserve=lambda: charged.append(1),
                commit=snapshots.append, parity_atol=1e-10, truth_atol=1e-8)
    assert not advance_chunk(env, cap, ref, **args)
    assert cap['cursor'] == 6 and len(charged) == 6
    restored = deepcopy(snapshots[-1])
    assert advance_chunk(env, restored, ref, **args)
    assert len(charged) == 8 and len(snapshots) == 2
    receipt, arrays = materialize(restored, 'a' * 64)
    assert check(receipt, arrays)['observation_schema_qualified']
    windows = list(h6_windows(arrays))
    assert len(windows) == 3
    assert windows[0]['cam_top'][:, 0, 0, 0].tolist() == [0, 1]
    assert windows[-1]['absolute_step'] == 302


def test_replay_parity_failure_keeps_charge_and_never_commits():
    from research.synchronized_visual_capture.replay import new_capture, advance_chunk, ReplayMismatch
    env = FakeEnv()
    ref = reference(env)
    cap = new_capture(dict(key='case', cut_step=300), env.frame(-1), env.frame(0), env.native(), env.truth()['mocap_xy'])
    def step_with_mismatch(action):
        env.lane += 1
        env.current_step += 1
        env.mismatch = True
        return env.frame(env.lane), 0., False, False, {}
    env.step = step_with_mismatch
    charged, committed = [], []
    with pytest.raises(ReplayMismatch, match='native transition'):
        advance_chunk(env, cap, ref, integration=env.native, truth=env.truth,
                      reserve=lambda: charged.append(1), commit=committed.append,
                      parity_atol=1e-10, truth_atol=1e-8)
    assert charged == [1] and committed == [] and cap['cursor'] == 0
