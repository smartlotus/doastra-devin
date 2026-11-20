#!/usr/bin/env python3
"""P2: displacement wrapper + non-terminating recording for gym_pusht.

Three displacement kinds, delta in pixels (applied post-reset, pre-step):
- "object": translate only the block body by delta
- "goal":   translate only env.goal_pose (rendering + criterion follow it)
- "joint":  translate block and goal by the same delta (agent untouched)
- "home"/None: untouched

Episodes never terminate on success: `step` reports terminated=False so a
vector env never autoresets mid-horizon; the runner runs the full
`episode_length` steps and computes coverage post-hoc against BOTH the
episode's current goal pose and the home goal pose, reusing the env's own
shapely geometry (pymunk_to_shapely + get_goal_pose_body).

Seed screening: candidates are drawn sequentially; a seed is feasible iff,
for EVERY condition in CONDITIONS (3 kinds x 4 dirs x 4 amplitudes), the
displaced block/goal geometries stay inside the walls, do not overlap the
agent circle, and coverage vs both goals is below the success threshold.
The first 100 feasible seeds are frozen in eval_seeds.json for P3/P5.
"""

from __future__ import annotations

import numpy as np
import shapely.geometry as sg
from shapely import affinity

from gym_pusht.envs.pusht import PushTEnv, pymunk_to_shapely

SUCCESS_THRESHOLD = 0.95
EPISODE_LENGTH = 300

# arena inner face: wall segments at 5/506 with radius 2 -> inner faces 7/504
INNER_BOUNDS = sg.box(7.0, 7.0, 504.0, 504.0)
AGENT_RADIUS = 15.0

# P3 amplitude grid: 10/20/40/60% of the 120 px T bar, integer px
AMPLITUDES = [12, 24, 48, 72]
DIRECTIONS = [(1, 0), (-1, 0), (0, 1), (0, -1)]
KINDS = ["object", "goal", "joint"]
CONDITIONS = [
    {"kind": k, "dir": d, "amp": a}
    for k in KINDS for d in DIRECTIONS for a in AMPLITUDES
]
SEED_CANDIDATE_BASE = 3000  # disjoint from card seeds (1000+) and P1 (2000+)


def goal_geom_at(env, pose):
    """Shapely MultiPolygon of the T-shaped goal zone at `pose` (env geometry)."""
    body = PushTEnv.get_goal_pose_body(np.asarray(pose, dtype=float))
    return pymunk_to_shapely(body, env.unwrapped.block.shapes)


def coverage(env, block_pose, goal_pose) -> float:
    """Coverage of the block at `block_pose` inside the goal at `goal_pose`,
    byte-for-byte the env's _get_coverage geometry: momentarily places the
    real block body at `pose` and restores it afterwards."""
    u = env.unwrapped
    saved_pos, saved_ang = tuple(u.block.position), u.block.angle
    try:
        # angle first: pymunk rotates about the CoG, which shifts `position`
        # (the world-space local origin). Setting position last reproduces
        # the recorded pose's transform exactly.
        u.block.angle = float(block_pose[2])
        u.block.position = list(np.asarray(block_pose, dtype=float)[:2])
        bg = pymunk_to_shapely(u.block, u.block.shapes)
    finally:
        u.block.angle = saved_ang
        u.block.position = saved_pos
    gg = goal_geom_at(env, goal_pose)
    return bg.intersection(gg).area / gg.area


class CoverageOracle:
    """Fast coverage evaluator: caches the env's own shapely polygons in
    body-local frame once, then applies the same local_to_world rigid map
    (rotate about the local origin, then translate) per query. Identical to
    `coverage()`/env `_get_coverage` (asserted in tests) but ~100x faster,
    which matters for post-hoc scoring of millions of steps."""

    def __init__(self, env):
        u = env.unwrapped
        saved_pos, saved_ang = tuple(u.block.position), u.block.angle
        try:
            u.block.angle = 0.0
            u.block.position = [0.0, 0.0]
            self._block_local = pymunk_to_shapely(u.block, u.block.shapes)
        finally:
            u.block.angle = saved_ang
            u.block.position = saved_pos
        goal0 = PushTEnv.get_goal_pose_body(np.array([0.0, 0.0, 0.0]))
        self._goal_local = pymunk_to_shapely(goal0, u.block.shapes)
        self._goal_area = self._goal_local.area

    @staticmethod
    def _at(geom, pose):
        return affinity.translate(
            affinity.rotate(geom, float(pose[2]), origin=(0.0, 0.0),
                            use_radians=True),
            float(pose[0]), float(pose[1]))

    def block_at(self, pose):
        return self._at(self._block_local, pose)

    def goal_at(self, pose):
        return self._at(self._goal_local, pose)

    def coverage(self, block_pose, goal_pose) -> float:
        g = self.goal_at(goal_pose)
        return self.block_at(block_pose).intersection(g).area / g.area


def agent_geom(env) -> sg.Polygon:
    c = env.unwrapped.agent.position
    return sg.Point(float(c[0]), float(c[1])).buffer(AGENT_RADIUS, resolution=32)


def block_geom(env):
    return pymunk_to_shapely(env.unwrapped.block, env.unwrapped.block.shapes)


class DisplacedPushTEnv(PushTEnv):
    """PushTEnv with a post-reset displacement and no success termination."""

    def __init__(self, kind=None, delta=(0.0, 0.0), **kwargs):
        self.displace_kind = kind if kind != "home" else None
        self.delta = np.asarray(delta, dtype=float)
        super().__init__(**kwargs)

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        if self.displace_kind is not None and not np.all(self.delta == 0):
            if self.displace_kind in ("object", "joint"):
                p = self.block.position
                self.block.position = (float(p.x + self.delta[0]),
                                       float(p.y + self.delta[1]))
                # exact translation: no physics step (collision response
                # would perturb the shift); refresh the spatial index instead
                self.space.reindex_shapes_for_body(self.block)
            if self.displace_kind in ("goal", "joint"):
                self.goal_pose = self.goal_pose + np.array(
                    [self.delta[0], self.delta[1], 0.0])
            obs = self.get_obs()
            info = self._get_info()
            info["is_success"] = False
            info["coverage"] = self._get_coverage()
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        return obs, reward, False, truncated, info


def make_displaced_env(env_cfg, kind=None, delta=(0.0, 0.0)):
    """env_fn-compatible maker honoring env_cfg.gym_kwargs."""
    kw = {k: v for k, v in env_cfg.gym_kwargs.items()
          if k != "max_episode_steps"}  # the loop owns the horizon
    return DisplacedPushTEnv(kind=kind, delta=delta, **kw)


def _geoms_ok(block_geom, goal_geom, home_goal_geom, agent) -> bool:
    """Feasibility of ONE displaced configuration."""
    if not (INNER_BOUNDS.covers(block_geom) and INNER_BOUNDS.covers(goal_geom)):
        return False
    if block_geom.intersects(agent) or goal_geom.intersects(agent):
        return False
    if block_geom.intersection(goal_geom).area / goal_geom.area \
            >= SUCCESS_THRESHOLD:
        return False
    if block_geom.intersection(home_goal_geom).area / home_goal_geom.area \
            >= SUCCESS_THRESHOLD:
        return False
    return True


def feasible_conditions(env):
    """For the CURRENT reset state of `env`, return the list of CONDITIONS
    under which the displaced config is feasible (in bounds, no agent
    overlap, coverage < threshold vs both goals)."""
    u = env.unwrapped
    block0 = pymunk_to_shapely(u.block, u.block.shapes)
    goal0 = goal_geom_at(env, u.goal_pose)
    agent = agent_geom(env)
    ok = []
    for c in CONDITIONS:
        dx, dy = c["dir"][0] * c["amp"], c["dir"][1] * c["amp"]
        bg = affinity.translate(block0, dx, dy) if c["kind"] in ("object", "joint") else block0
        gg = affinity.translate(goal0, dx, dy) if c["kind"] in ("goal", "joint") else goal0
        if _geoms_ok(bg, gg, goal0, agent):
            ok.append(c)
    return ok


def displaced_state_feasible(env, home_goal_pose) -> bool:
    """Whether the env's CURRENT (already displaced) reset state is feasible:
    block/goal in bounds, no agent overlap, coverage < threshold vs the
    current and the home goal."""
    u = env.unwrapped
    bg = pymunk_to_shapely(u.block, u.block.shapes)
    gg = goal_geom_at(env, u.goal_pose)
    hg = goal_geom_at(env, home_goal_pose)
    return _geoms_ok(bg, gg, hg, agent_geom(env))


def screen_seeds(env, n_needed=100, base=SEED_CANDIDATE_BASE,
                 max_candidates=10000):
    """Scan seeds base, base+1, ...; keep the first n_needed feasible under
    every condition. Returns (seeds, n_rejected)."""
    seeds, rejected = [], 0
    for s in range(base, base + max_candidates):
        env.reset(seed=s)
        if len(feasible_conditions(env)) == len(CONDITIONS):
            seeds.append(s)
            if len(seeds) >= n_needed:
                return seeds, rejected
        else:
            rejected += 1
    raise RuntimeError(f"only {len(seeds)} feasible seeds in {max_candidates}")
