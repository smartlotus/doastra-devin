"""Gymnasium wrapper for the SO-100 PushT task (2D end-effector mocap control).

Observation layout (intentionally LeRobot-compatible raw keys):
    cam_top / cam_side                         -> observation.images.cam_*   (224x224 RGB uint8)
    Rotation, Pitch, Elbow, Wrist_Pitch,
    Wrist_Roll                                 -> observation.state           (5x float32)

LeRobot's ``build_dataset_frame`` maps the short image keys to
``observation.images.*`` and assembles ``observation.state`` from the joint
scalars using the dataset feature ``names``, so this exact layout is required
for ``infer.py`` to feed the policy correctly.

Windows notes:
    * MuJoCo 3.3.x on Windows supports ``glfw``/``wgl`` only. Do NOT set
      ``MUJOCO_GL=egl`` (that raises a RuntimeError at import time).
    * The renderer must be closed explicitly via ``env.close()``; otherwise a
      GLFW callback can become ``None`` during interpreter shutdown and raise
      ``TypeError: 'NoneType' object is not callable``.
"""

import gymnasium as gym
import numpy as np
import mujoco
import cv2
from gymnasium import spaces

from helper import check_xy_pose_match

STATE_LOW = -10.0
STATE_HIGH = 10.0


class PushT(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 10}

    def __init__(self, xml_path, max_steps=1000, render_mode="rgb_array",
                 width=224, height=224, target_xy=None):
        super().__init__()
        self.render_mode = render_mode
        self.max_steps = max_steps
        self.pos_random_range = 0.05
        self.width = width
        self.height = height

        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)

        try:
            self.renderer = mujoco.Renderer(self.model, height=height, width=width)
        except Exception as exc:  # noqa: BLE001 - translate to an actionable error
            raise RuntimeError(
                "Failed to create the MuJoCo GLFW/WGL renderer. "
                "This is the usual hybrid-GPU / virtual-display crash point. "
                "Please close remote-graphics tools (UU远程/GameViewer, spacedesk, "
                "Parsec, Sunshine/Moonlight, virtual displays), make sure a real "
                "monitor session is active, and verify the per-app GPU preference "
                "for this python.exe is set to 'High performance'."
            ) from exc

        self.act_names = ["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll"]
        self.act_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
            for n in self.act_names
        ]
        self.mocap_id = self.model.body("target_mocap").mocapid[0]

        t_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "T_block")
        self.t_qpos_adr = self.model.jnt_qposadr[self.model.body_jntadr[t_body_id]]

        # T_sign has no joint: its pose is a model field, so reset() can move it and
        # mj_forward then makes the render AND the T_sign_anchor predicate follow from
        # that one write. None = leave it exactly where the XML welded it (default
        # protocol, byte-identical to before this argument existed).
        self.sign_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "T_sign")
        self.sign_home_xy = self.model.body_pos[self.sign_body][:2].astype(np.float64).copy()
        self.target_xy = None
        if target_xy is not None:
            xy = np.asarray(target_xy, dtype=np.float64).reshape(-1)
            if xy.size != 2:
                raise ValueError(f"target_xy needs 2 values, got {xy.tolist()}")
            if np.linalg.norm(xy - self.sign_home_xy) > 0.15:
                raise ValueError(
                    f"target_xy {xy.tolist()} is >150 mm from the authored pose "
                    f"{self.sign_home_xy.tolist()}; refusing to invent an out-of-workspace goal"
                )
            self.target_xy = xy

        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )
        self.observation_space = spaces.Dict(
            {
                "cam_top": spaces.Box(low=0, high=255, shape=(height, width, 3), dtype=np.uint8),
                "cam_side": spaces.Box(low=0, high=255, shape=(height, width, 3), dtype=np.uint8),
                **{
                    name: spaces.Box(low=STATE_LOW, high=STATE_HIGH, shape=(), dtype=np.float32)
                    for name in self.act_names
                },
            }
        )

        self.current_step = 0
        self.key_id = 0
        self._obs = None
        self._closed = False

    # ------------------------------------------------------------------ #
    def _set_mocap_2d(self, action):
        """action: [target_x, target_y] in mocap frame (absolute position)."""
        dx, dy = action
        org_pos = self.data.mocap_pos[self.mocap_id]
        self.data.mocap_pos[self.mocap_id] = [dx, dy, org_pos[2]]

    def get_observation(self):
        self.renderer.update_scene(self.data, camera="top_view")
        img_top = self.renderer.render().copy()

        self.renderer.update_scene(self.data, camera="side_view")
        img_side = self.renderer.render().copy()

        state = {
            name: float(self.data.qpos[jid])
            for name, jid in zip(self.act_names, self.act_ids)
        }

        self._obs = {"cam_top": img_top, "cam_side": img_side, **state}
        return self._obs

    # ------------------------------------------------------------------ #
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.current_step = 0
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.key_id)

        # Randomize T_block planar position (same distribution as upstream).
        self.data.qpos[self.t_qpos_adr:self.t_qpos_adr + 2] = [
            self.np_random.uniform(0.25 - self.pos_random_range, 0.25 + self.pos_random_range),
            self.np_random.uniform(-self.pos_random_range, self.pos_random_range),
        ]
        self.data.qpos[self.t_qpos_adr + 2] = 0.01

        # Randomize T_block yaw (quaternion around z).
        rad = self.np_random.uniform(-0.5, 0.5)
        self.data.qpos[self.t_qpos_adr + 3:self.t_qpos_adr + 7] = [
            np.cos(rad), 0.0, 0.0, np.sin(rad)
        ]

        # Place the target sign. Writing the home xy back is a no-op, so the default
        # protocol is untouched, and a shared env object recovers after a probe run.
        # No np_random draw here: block randomization must stay seed-reproducible.
        self.model.body_pos[self.sign_body][:2] = (
            self.sign_home_xy if self.target_xy is None else self.target_xy
        )

        mujoco.mj_forward(self.model, self.data)
        return self.get_observation(), {}

    def step(self, action):
        """action: [target_x, target_y]; returns gymnasium 5-tuple."""
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if action.shape[0] != 2:
            raise ValueError(f"Expected 2D action [x, y], got shape {action.shape}")

        self._set_mocap_2d(action)

        control_dt = 1.0 / 10.0  # 10 Hz, matching metadata render_fps
        sim_steps = int(control_dt / self.model.opt.timestep)
        for _ in range(sim_steps):
            self.data.ctrl[self.act_ids] = self.data.qpos[self.act_ids]
            mujoco.mj_step(self.model, self.data)

        obs = self.get_observation()

        ok, dxy, dyaw = check_xy_pose_match(
            self.model, self.data, "T_sign_anchor", "T_block_anchor",
            pos_tol=0.015, yaw_tol_deg=5.0,
        )

        reward = -0.01
        if ok:
            reward += 20.0

        self.current_step += 1
        terminated = bool(ok)
        truncated = self.current_step >= self.max_steps
        info = {"dxy": float(dxy), "dyaw": float(dyaw), "success": terminated}
        return obs, reward, terminated, truncated, info

    def render(self):
        if self._obs is None:
            self.get_observation()
        img1 = cv2.resize(self._obs["cam_top"], (448, 448))
        img2 = cv2.resize(self._obs["cam_side"], (448, 448))
        return np.concatenate([img1, img2], axis=1)

    # ------------------------------------------------------------------ #
    def close(self):
        """Release the MuJoCo GL context while the GLFW module is still alive."""
        if self._closed:
            return
        self._closed = True
        if getattr(self, "renderer", None) is not None:
            try:
                self.renderer.close()
            except Exception:  # noqa: BLE001 - best effort at shutdown
                pass
            self.renderer = None
        return super().close()

    def __del__(self):  # pragma: no cover - safety net
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass
