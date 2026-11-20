"""SO100 rigid-body manipulation with joint servos and a physical gripper.

The original asset is unchanged. The scene removes its mocap weld and drives
the existing arm actuators with a bounded position/direction IK controller.
Only the reset sets the object's pose; no object constraint or force is used.
"""
from pathlib import Path
import xml.etree.ElementTree as ET

from .specs import SuccessTracker, TaskSpec, Truth

LAB_ROOT = Path(__file__).resolve().parents[2]
JOINTS = ("Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw")


def scene_xml(spec):
    root = ET.parse(LAB_ROOT / "assets/so100/so_arm100_leader.xml").getroot()
    root.find("compiler").set("meshdir", str(LAB_ROOT / "assets/so100/assets"))
    root.remove(root.find("size"))
    root.remove(root.find("equality"))
    world = root.find("worldbody")
    world.remove(world.find("body[@name='target_mocap']"))
    root.find("option").set("timestep", "0.002")
    for joint in root.findall(".//default[@class='so_arm100']/joint"):
        joint.set("damping", "0.5")
    ee = world.find(".//body[@name='Fixed_Jaw']")
    ET.SubElement(ee, "site", name="grasp_center", pos="0 -0.096 0", size="0.002", rgba="0 0 0 0")
    ET.SubElement(world, "light", pos="0.2 -0.2 0.8", dir="0 0 -1", diffuse="0.8 0.8 0.8")
    ET.SubElement(world, "light", pos="0.3 -0.4 0.4", dir="0 1 -0.5", diffuse="0.6 0.6 0.6", castshadow="false")
    ET.SubElement(world, "geom", name="table", type="plane", size="0.6 0.6 0.05", rgba="0.25 0.28 0.32 1", friction="1 0.01 0.001")
    cube = ET.SubElement(world, "body", name="cube", pos=f"0.24 0 {spec.cube_half_size}")
    ET.SubElement(cube, "freejoint", name="cube_joint")
    ET.SubElement(cube, "geom", name="cube_geom", type="box", size=" ".join([str(spec.cube_half_size)] * 3),
                  mass=str(spec.cube_mass), rgba="0.85 0.18 0.08 1", friction="1 0.01 0.001", condim="4")
    target = ET.SubElement(world, "body", name="goal", pos="0.24 0.055 0.0005")
    ET.SubElement(target, "geom", name="goal_marker", type="cylinder", size="0.026 0.0005", rgba="0.1 0.85 0.35 1", contype="0", conaffinity="0")
    ET.SubElement(world, "camera", name="cam_top", pos="0.22 0 0.65", xyaxes="1 0 0 0 1 0", fovy="48")
    ET.SubElement(world, "camera", name="cam_side", pos="0.30 -0.45 0.28", xyaxes="0.985 0.17 0 -0.073 0.423 0.903", fovy="48")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "headlight", ambient="0.4 0.4 0.4", diffuse="0.6 0.6 0.6")
    ET.SubElement(visual, "global", offwidth=str(spec.image_size), offheight=str(spec.image_size))
    return ET.tostring(root, encoding="unicode")


class CubeEnv:
    """CPU dynamics by default. RGB must be requested explicitly."""

    def __init__(self, spec=None, *, render=False):
        import mujoco
        import numpy as np
        self.mj, self.np = mujoco, np
        self.spec = spec or TaskSpec()
        self.model = mujoco.MjModel.from_xml_string(scene_xml(self.spec))
        self.data = mujoco.MjData(self.model)
        self.ik_data = mujoco.MjData(self.model)
        self.joints = [self.model.joint(n).id for n in JOINTS]
        self.qadr = self.model.jnt_qposadr[self.joints]
        self.dadr = self.model.jnt_dofadr[self.joints]
        self.act = [self.model.actuator(n).id for n in JOINTS]
        self.site = self.model.site("grasp_center").id
        self.body = self.model.body("Fixed_Jaw").id
        self.cube_body = self.model.body("cube").id
        self.cube_geom = self.model.geom("cube_geom").id
        self.table_geom = self.model.geom("table").id
        self.object_adr = int(self.model.joint("cube_joint").qposadr[0])
        self.object_dadr = int(self.model.joint("cube_joint").dofadr[0])
        self.goal_body = self.model.body("goal").id
        self.fixed_geoms = {i for i in range(self.model.ngeom) if self.model.geom_bodyid[i] == self.body}
        self.moving_geoms = {i for i in range(self.model.ngeom) if self.model.geom_bodyid[i] == self.model.body("Moving_Jaw").id}
        self.renderer = mujoco.Renderer(self.model, height=self.spec.image_size, width=self.spec.image_size) if render else None
        self.render_enabled = render
        self._ready = False

    def solve_ik(self, target, initial=None):
        np, mj, m, d = self.np, self.mj, self.model, self.ik_data
        d.qpos[:] = self.data.qpos
        if initial is not None:
            d.qpos[self.qadr[:5]] = initial
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        target = np.asarray(target, dtype=float)
        # Fingers extend along local -Y, so local +Y points upward.
        finger_axis = np.array([0., 0., 1.])
        for _ in range(100):
            mj.mj_forward(m, d)
            axis = d.xmat[self.body].reshape(3, 3)[:, 1]
            pos_error = target - d.site_xpos[self.site]
            rot_error = np.cross(axis, finger_axis)
            if np.linalg.norm(pos_error) < 0.0003 and np.linalg.norm(rot_error) < 0.015:
                break
            mj.mj_jacSite(m, d, jp, jr, self.site)
            jac = np.vstack([jp[:, self.dadr[:5]], 0.08 * jr[:, self.dadr[:5]]])
            error = np.r_[pos_error, 0.08 * rot_error]
            dq = np.linalg.solve(jac.T @ jac + 1e-5 * np.eye(5), jac.T @ error)
            d.qpos[self.qadr[:5]] += np.clip(dq, -0.12, 0.12)
            limits = m.jnt_range[self.joints[:5]]
            d.qpos[self.qadr[:5]] = np.clip(d.qpos[self.qadr[:5]], limits[:, 0] + 0.002, limits[:, 1] - 0.002)
        mj.mj_forward(m, d)
        return d.qpos[self.qadr[:5]].copy(), float(np.linalg.norm(target - d.site_xpos[self.site]))

    def reset(self, seed=0, *, object_xy=None, goal_xy=None):
        np, mj = self.np, self.mj
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        rng = np.random.default_rng(seed)
        obj = np.asarray(object_xy if object_xy is not None else [0.24, 0.] + rng.uniform(-0.008, 0.008, 2), dtype=float)
        goal = np.asarray(goal_xy if goal_xy is not None else [0.24, 0.065] + rng.uniform(-0.008, 0.008, 2), dtype=float)
        for point in (obj, goal):
            if point.shape != (2,) or not np.isfinite(point).all() or not (0.17 <= point[0] <= 0.29 and -0.08 <= point[1] <= 0.09):
                raise ValueError("Reset outside development workspace")
        if np.linalg.norm(obj - goal) < 0.045:
            raise ValueError("Object and goal must start at least 45 mm apart")
        mj.mj_resetData(self.model, self.data)
        self.data.qpos[self.qadr] = [0., -1.7, 1.7, 1.3, 0., 0.8]
        self.data.qpos[self.object_adr:self.object_adr + 7] = [*obj, self.spec.cube_half_size + 0.001, 1., 0., 0., 0.]
        self.model.body_pos[self.goal_body] = [*goal, 0.0005]
        self.target = np.array([0.22, -0.04, 0.09])
        q, residual = self.solve_ik(self.target)
        if residual > 0.008:
            raise ValueError(f"Initial IK failed: {residual:.6f} m")
        self.data.qpos[self.qadr[:5]] = q
        self.data.ctrl[self.act] = [*q, 0.8]
        mj.mj_forward(self.model, self.data)
        for _ in range(250):
            mj.mj_step(self.model, self.data)
        self.step_count = 0
        self.tracker = SuccessTracker(self.spec)
        self._ready = True
        self.seed = seed
        return self.observe()

    def observe(self):
        result = {"observation.state": self.data.qpos[self.qadr].astype(self.np.float32).copy()}
        if self.renderer is not None:
            for name in ("cam_top", "cam_side"):
                self.renderer.update_scene(self.data, camera=name)
                result["observation.images." + name] = self.renderer.render().copy()
        return result

    def truth(self):
        np, d = self.np, self.data
        touching = set()
        for contact in d.contact:
            if contact.dist <= 0 and self.cube_geom in (contact.geom1, contact.geom2):
                touching.add(contact.geom2 if contact.geom1 == self.cube_geom else contact.geom1)
        v = d.qvel[self.object_dadr:self.object_dadr + 6]
        return Truth(tuple(d.xpos[self.cube_body]) + tuple(d.xquat[self.cube_body]),
                     (*self.model.body_pos[self.goal_body][:2], self.spec.cube_half_size, 1., 0., 0., 0.),
                     tuple(d.site_xpos[self.site]) + tuple(d.xquat[self.body]),
                     float(np.linalg.norm(v[:3])), float(np.linalg.norm(v[3:])),
                     bool(touching & self.fixed_geoms), bool(touching & self.moving_geoms),
                     self.table_geom in touching, bool(d.qpos[self.qadr[5]] > 0.5))

    def step(self, action):
        np = self.np
        if not self._ready or self.step_count >= self.spec.max_steps or self.tracker.success:
            raise RuntimeError("Reset required before stepping")
        action = np.asarray(action, dtype=float)
        if action.shape != (4,) or not np.isfinite(action).all() or (np.abs(action) > 1).any():
            raise ValueError("Expected finite normalized [dx,dy,dz,gripper] in [-1,1]")
        candidate = self.target + action[:3] * self.spec.max_delta
        if ((candidate < [0.13, -0.12, 0.012]) | (candidate > [0.32, 0.13, 0.21])).any():
            raise ValueError("Action leaves the development workspace")
        q, residual = self.solve_ik(candidate)
        if residual > 0.008:
            raise ValueError(f"Unreachable action target: IK residual {residual:.6f} m")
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

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
