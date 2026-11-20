import numpy as np

from manipulation_lab.env import CubeEnv
from manipulation_lab.expert import ScriptedExpert
from manipulation_lab.specs import TaskSpec
from manipulation_lab.cubeplace_initial_state import verify_reset
from manipulation_lab.runner import append_state, save_progress, restore_progress
from manipulation_lab.storage import ROOT, read_json


def test_real_reset_and_single_step_simulator_checkpoint_restore(tmp_path, monkeypatch):
    from manipulation_lab import storage
    monkeypatch.setattr(storage, 'inside', lambda p: p)
    frozen = read_json(ROOT / 'configs/cubeplace_memory_20261009/INITIAL_STATES.json')['payload']
    recipe = frozen['CP3'][0]
    spec = TaskSpec(**frozen['task_spec'])
    with CubeEnv(spec, render=False) as original, CubeEnv(spec, render=False) as restored:
        obs = original.reset(recipe['seed'])
        first = verify_reset(original, recipe)
        restored.reset(recipe['seed'])
        second = verify_reset(restored, recipe)
        assert first['settled_state_sha256'] == second['settled_state_sha256']
        from manipulation_lab.cubeplace_results import verify_initial_trace
        initial_trace = tmp_path / 'initial.npz'
        arrays = {'observation.state': np.asarray([obs['observation.state']]),
                  'object_pose': np.asarray([original.truth().object_pose]),
                  'goal_pose': np.asarray([original.truth().goal_pose])}
        np.savez(initial_trace, **arrays)
        verify_initial_trace(initial_trace, first)
        import pytest
        arrays['observation.state'][0, 0] += .1
        np.savez(initial_trace, **arrays)
        with pytest.raises(AssertionError):
            verify_initial_trace(initial_trace, first)
        expert = ScriptedExpert(spec)
        history = {'action': [], 'phase': []}
        append_state(history, original, obs)
        action = expert.action(original.truth(), original.target)
        obs, *_ = original.step(action)
        history['action'].append(action.copy())
        history['phase'].append(expert.phase)
        append_state(history, original, obs)
        checkpoint = tmp_path / 'state.npz'
        save_progress(checkpoint, original, expert, history, 1.25)
        restored_expert = ScriptedExpert(spec)
        recovered, elapsed = restore_progress(checkpoint, restored, restored_expert)
        assert elapsed == 1.25
        assert restored.step_count == 1
        np.testing.assert_array_equal(restored.target, original.target)
        np.testing.assert_array_equal(restored.data.qpos, original.data.qpos)
        np.testing.assert_array_equal(restored.data.qvel, original.data.qvel)
        np.testing.assert_array_equal(restored.data.ctrl, original.data.ctrl)
        np.testing.assert_array_equal(recovered['action'], history['action'])
        assert restored_expert.phase == expert.phase
        assert restored_expert.ticks == expert.ticks
        next_action = expert.action(original.truth(), original.target)
        resumed_action = restored_expert.action(restored.truth(), restored.target)
        np.testing.assert_array_equal(next_action, resumed_action)
        original.step(next_action)
        restored.step(resumed_action)
        np.testing.assert_allclose(original.data.qpos, restored.data.qpos, rtol=0, atol=1e-12)
        np.testing.assert_allclose(original.data.qvel, restored.data.qvel, rtol=0, atol=1e-12)
