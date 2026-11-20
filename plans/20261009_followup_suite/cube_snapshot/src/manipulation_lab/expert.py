"""Privileged finite-state expert. Never called by a student observation adapter."""


class ScriptedExpert:
    def __init__(self, spec):
        self.spec = spec
        self.phase = "approach"
        self.ticks = 0
        self.grasp_xy = None

    def action(self, truth, control_target):
        import numpy as np
        obj = np.array(truth.object_pose[:3])
        ee = np.array(truth.ee_pose[:3])
        goal = np.array(truth.goal_pose[:3])
        if self.grasp_xy is None:
            self.grasp_xy = obj[:2].copy()
        self.ticks += 1
        target, grip = np.array(control_target).copy(), -1.
        if self.phase == "approach":
            target = np.r_[self.grasp_xy, 0.085]
            if np.linalg.norm(ee - target) < 0.008:
                self._next("descend")
        elif self.phase == "descend":
            target = np.r_[self.grasp_xy, self.spec.cube_half_size + 0.003]
            if np.linalg.norm(ee - target) < 0.006:
                self._next("close")
        elif self.phase == "close":
            grip = 1.
            if self.ticks >= 12:
                self._next("lift")
        elif self.phase == "lift":
            grip = 1.
            target = np.r_[self.grasp_xy, 0.085]
            if np.linalg.norm(ee - target) < 0.008 and self.ticks >= 12:
                self._next("hold" if self.spec.task == "cube_lift" else "transport")
        elif self.phase == "hold":
            grip = 1.
        elif self.phase == "transport":
            grip = 1.
            target = np.r_[goal[:2], 0.085]
            if np.linalg.norm(ee - target) < 0.008:
                self._next("lower")
        elif self.phase == "lower":
            grip = 1.
            target = np.r_[goal[:2], self.spec.cube_half_size + 0.005]
            if np.linalg.norm(ee - target) < 0.006:
                self._next("release")
        elif self.phase == "release":
            if self.ticks >= 12:
                self._next("retreat")
        elif self.phase == "retreat":
            target = np.r_[goal[:2], 0.085]
        else:
            raise RuntimeError(f"Unknown expert phase {self.phase}")
        return np.r_[np.clip((target - control_target) / self.spec.max_delta, -1, 1), grip]

    def _next(self, phase):
        self.phase, self.ticks = phase, 0
