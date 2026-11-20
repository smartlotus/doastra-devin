from types import SimpleNamespace
import numpy as np
import pytest
from manipulation_lab.placement_feedback import PlacementFeedback, DEFAULTS


def controller(mode):
    return PlacementFeedback({'mode': mode, **DEFAULTS}, max_delta=.008,
        fk=SimpleNamespace(site_xyz=lambda joints: np.r_[joints[:2], .03]))


def arm(c):
    for dz in [-1, -1, -1, 1, 1, 1, 1, 1]:
        a, info = c.apply([0, 0, dz, 1], [.20, .06], [.24, .065])
        c.commit(a, info)
    assert c.carry_command_seen


def test_preserves_grasp_prefix_and_baseline_actions():
    for mode in ('baseline', 'hold', 'align'):
        c = controller(mode)
        proposed = np.array([.1, -.2, .3, -1])
        actual, info = c.apply(proposed, [.20, .06], [.24, .065])
        np.testing.assert_array_equal(actual, proposed)
        assert not info['override']
    c = controller('baseline'); arm(c)
    actual, info = c.apply([.1, .2, -.1, -1], [.20, .06], [.24, .065])
    np.testing.assert_array_equal(actual, [.1, .2, -.1, -1])
    assert info['release_candidate'] and not info['override']


def test_hold_isolates_gripper_and_align_adds_bounded_translation():
    for mode in ('hold', 'align'):
        c = controller(mode); arm(c)
        actual, info = c.apply([-.3, -.2, -.5, -1], [.20, .06], [.24, .065])
        assert actual[3] == 1 and info['override']
        if mode == 'hold':
            np.testing.assert_array_equal(actual[:3], [-.3, -.2, -.5])
        else:
            np.testing.assert_allclose(actual[:3], [1, .3125, 0], atol=1e-12)
        assert c.overrides == 0  # A rejected env.step cannot commit a correction.
        c.commit(actual, info)
        assert c.overrides == 1


def test_single_factor_modes_change_only_their_own_component():
    expected = {'hold': [-.3, -.2, -.5], 'xy_only': [1, .3125, -.5],
                'height_only': [-.3, -.2, 0], 'align': [1, .3125, 0]}
    for mode, want in expected.items():
        c = controller(mode); arm(c)
        actual, info = c.apply([-.3, -.2, -.5, -1], [.20, .06], [.24, .065])
        assert info['override'] and actual[3] == 1
        np.testing.assert_allclose(actual[:3], want, atol=1e-12)


def test_near_goal_release_and_budget_do_not_hold_forever():
    c = controller('align'); arm(c)
    actual, info = c.apply([0, 0, 0, -1], [.24, .065], [.24, .065])
    assert actual[3] == -1 and not info['override']
    for i in range(12):
        actual, info = c.apply([0, 0, 0, -1], [.20, .06], [.24, .065])
        assert info['override']; c.commit(actual, info)
    actual, info = c.apply([0, 0, 0, -1], [.20, .06], [.24, .065])
    assert not info['override'] and actual[3] == -1
    c.commit(actual, info)
    assert not c.carry_command_seen


def test_rejects_parameter_scan_and_nonfinite_observations():
    with pytest.raises(ValueError):
        PlacementFeedback({'mode': 'align', **DEFAULTS, 'radius_m': .018}, max_delta=.008, fk=None)
    with pytest.raises(ValueError):
        controller('align').apply([0, 0, 0, -1], [0, 0], [float('nan'), 0])


def test_hold_reuses_last_closed_command_instead_of_stronger_grip():
    c = controller('hold'); arm(c)
    c.last_closed_gripper = .75
    actual, info = c.apply([0, 0, 0, -1], [.20, .06], [.24, .065])
    assert info['override'] and actual[3] == .75
