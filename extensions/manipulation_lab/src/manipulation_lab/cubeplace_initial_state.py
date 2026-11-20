"""Validate and identify the settled state obtained from a frozen home recipe."""
import numpy as np

from .storage import digest


def verify_reset(env, recipe):
    if env.seed != recipe['seed'] or recipe['reset_profile'] != 'default' or env.step_count != 0:
        raise ValueError('Frozen reset seed/profile/step mismatch')
    np.testing.assert_allclose(env.target, recipe['control_target'], rtol=0, atol=1e-12)
    np.testing.assert_allclose(env.model.body_pos[env.goal_body][:2], recipe['goal_xy'], rtol=0, atol=1e-12)
    rng = np.random.default_rng(recipe['seed'])
    object_xy = np.asarray([.24, 0.]) + rng.uniform(-.008, .008, 2)
    goal_xy = np.asarray([.24, .065]) + rng.uniform(-.008, .008, 2)
    np.testing.assert_allclose(object_xy, recipe['object_xy'], rtol=0, atol=1e-12)
    np.testing.assert_allclose(goal_xy, recipe['goal_xy'], rtol=0, atol=1e-12)
    # Include velocities and actuator state, rather than only the visible joint positions.
    state = {'seed': env.seed, 'qpos': env.data.qpos.tolist(), 'qvel': env.data.qvel.tolist(),
             'ctrl': env.data.ctrl.tolist(), 'target': env.target.tolist(),
             'goal': env.model.body_pos[env.goal_body].tolist()}
    state['joint_observation'] = env.data.qpos[env.qadr].astype(np.float32).tolist()
    state['object_pose'] = list(env.truth().object_pose)
    state['goal_pose'] = list(env.truth().goal_pose)
    if not all(np.isfinite(state[k]).all() for k in ('qpos', 'qvel', 'ctrl', 'target', 'goal')):
        raise ValueError('Nonfinite settled reset state')
    return {'recipe_sha256': digest(recipe), 'settled_state_sha256': digest(state), 'state': state}
