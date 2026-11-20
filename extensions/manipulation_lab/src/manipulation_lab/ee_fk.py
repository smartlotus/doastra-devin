"""Grasp-center FK from the served 6-channel joint state (RC1 pilot feasibility gate).

`CubeEnv.observation.state` is the qpos of Rotation, Pitch, Elbow, Wrist_Pitch, Wrist_Roll,
Jaw.  The recorded `ee_pose` is the `grasp_center` site on Fixed_Jaw, whose pose depends on
the first five joints only (Jaw drives Moving_Jaw, a sibling chain).  So the EE anchor can be
reconstructed from the visible state plus the static scene geometry alone — no simulator
truth.  The model string is built by the lab's own `env.scene_xml`, so this FK is tied to
the same scene the recorder used.
"""
from __future__ import annotations

import numpy as np

SITE = "grasp_center"
ARM_JOINTS = 5  # the site's pose is determined by the first five served channels


class EeSiteFK:
    """Forward kinematics of the grasp-center site from served joint angles (CPU only)."""

    def __init__(self, spec=None):
        import mujoco

        from .env import scene_xml
        from .specs import TaskSpec

        self.model = mujoco.MjModel.from_xml_string(scene_xml(spec or TaskSpec()))
        self.data = mujoco.MjData(self.model)
        self.site_id = self.model.site(SITE).id
        self.qadr = [int(self.model.jnt_qposadr[self.model.joint(n).id])
                     for n in ("Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll")]
        self.data.qpos[:] = self.model.qpos0
        mujoco.mj_kinematics(self.model, self.data)

    def site_xyz(self, joint_state):
        state = np.asarray(joint_state, dtype=np.float64)
        if state.shape[-1] < len(self.qadr):
            raise ValueError(f"state needs at least {len(self.qadr)} channels")
        single = state.ndim == 1
        flat = state.reshape(-1, state.shape[-1])
        out = np.empty((len(flat), 3), dtype=np.float64)
        import mujoco

        for row, values in enumerate(flat):
            self.data.qpos[:] = self.model.qpos0
            for adr, value in zip(self.qadr, values[:len(self.qadr)]):
                self.data.qpos[adr] = value
            mujoco.mj_kinematics(self.model, self.data)
            out[row] = self.data.site_xpos[self.site_id]
        if not np.isfinite(out).all():
            raise ValueError("nonfinite FK; the served state is outside the model")
        return out[0] if single else out


def verify_against_episode(trace_path, fk=None, frames=None):
    """Max absolute FK-vs-recorded error over one recorded episode trace."""
    with np.load(trace_path, allow_pickle=False) as blob:
        state = blob["observation.state"][:(frames if frames else None)]
        ee_xy = blob["ee_pose"][:, :2].astype(np.float64)
    fk = fk or EeSiteFK()
    error = np.abs(fk.site_xyz(state)[:, :2] - ee_xy)
    return {"frames": len(state), "max_error_m": float(error.max()),
            "mean_error_m": float(error.mean())}
