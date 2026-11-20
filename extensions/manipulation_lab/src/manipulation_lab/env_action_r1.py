"""Typed action rejection for future contracts; old environment stays frozen."""
from .env import CubeEnv as OriginalCubeEnv


class ActionRejected(ValueError):
    """A finite policy command violates the admitted action/IK workspace."""


class CubeEnv(OriginalCubeEnv):
    def step(self, action):
        np = self.np
        if not self._ready or self.step_count >= self.spec.max_steps or self.tracker.success:
            raise RuntimeError("Reset required before stepping")
        action = np.asarray(action, dtype=float)
        if action.shape != (4,) or not np.isfinite(action).all() or (np.abs(action) > 1).any():
            raise ActionRejected("Expected finite normalized [dx,dy,dz,gripper] in [-1,1]")
        candidate = self.target + action[:3] * self.spec.max_delta
        if ((candidate < [0.13, -0.12, 0.012]) | (candidate > [0.32, 0.13, 0.21])).any():
            raise ActionRejected("Action leaves the development workspace")
        q, residual = self.solve_ik(candidate)
        if residual > 0.008:
            raise ActionRejected(f"Unreachable action target: IK residual {residual:.6f} m")
        if not np.isfinite(residual) or not np.isfinite(q).all():
            raise RuntimeError('Nonfinite IK result')
        self.target = candidate
        # Positive gripper means closed, negative means open; Jaw is a position servo.
        self.data.ctrl[self.act] = [*q, 0.4 * (1 - action[3])]
        for _ in range(round(1 / self.spec.control_hz / self.model.opt.timestep)):
            self.mj.mj_step(self.model, self.data)
        if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
            raise RuntimeError("Nonfinite simulator state")
        self.step_count += 1
        truth = self.truth()
        success = self.tracker.update(truth)
        truncated = self.step_count >= self.spec.max_steps and not success
        info = {**self.tracker.state(), "ik_residual": residual,
                "termination": "success" if success else "timeout" if truncated else "running"}
        return self.observe(), float(success), success, truncated, info

