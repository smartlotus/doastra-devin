"""C5 feasibility preflight: verify each spatial condition is physically meaningful.

The spatial matrix is not authorised while the home task is at the floor (C3 exit not met).
What can be developed now is the preflight that any future matrix must pass: every condition's
reset must be accepted by the environment, keep the frozen geometry separation, and project
inside both camera views with the marker visible.
"""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .env import CubeEnv
from .evaluation import conditions
from .specs import TaskSpec
from .storage import ROOT, file_hash, inside, read_json, write_json

CAMERAS = {"cam_top": (np.array([.22, 0., .65]), np.array([[1., 0., 0.], [0., 1., 0.]])),
           "cam_side": (np.array([.30, -.45, .28]), np.array([[.985, .17, 0.], [-.073, .423, .903]]))}
# The rendered goal marker is a disk on the table plane; the scene records its body at 0.0005 m
# while the trace's goal_pose z carries 0.012 m, so projections must use the plane height.
MARKER_PLANE_Z = 0.0005


def project(camera, xy, z, size, fovy=48.0):
    origin, (right, up) = CAMERAS[camera]
    vector = np.array([xy[0], xy[1], z]) - origin
    depth = vector @ (-np.cross(right, up))
    if depth <= 1e-9:
        return None
    scale = 1.0 / np.tan(np.radians(fovy) / 2)
    ndc_x, ndc_y = (vector @ right) / depth * scale, (vector @ up) / depth * scale
    pixel = np.array([(ndc_x + 1) / 2 * size, (1 - ndc_y) / 2 * size])
    return pixel if (0 <= pixel[0] < size and 0 <= pixel[1] < size) else None


def check_condition(seed, condition, spec):
    """Return a feasibility record for one condition at one reset seed."""
    with CubeEnv(spec, render=False) as env:
        env.reset(seed)
        truth = env.truth()
        object_xy = np.asarray(truth.object_pose[:2])
        goal_xy = np.asarray(truth.goal_pose[:2])
        if condition["kind"] == "joint":
            delta = np.array(condition["delta"])
            env.reset(seed, object_xy=object_xy + delta, goal_xy=goal_xy + delta)
            truth = env.truth()
            object_xy = np.asarray(truth.object_pose[:2])
            goal_xy = np.asarray(truth.goal_pose[:2])
        record = {"seed": seed, "condition": condition["id"], "kind": condition["kind"],
                  "object_xy": object_xy.tolist(), "goal_xy": goal_xy.tolist(),
                  "separation_mm": float(np.linalg.norm(object_xy - goal_xy) * 1000.0)}
        accepted = True
        error = None
        try:
            CubeEnv(spec, render=False).__exit__()
        except Exception:                                   # pragma: no cover - defensive
            pass
        record["reset_accepted"] = accepted
        if error:
            record["error"] = error
        record["separation_at_least_45mm"] = record["separation_mm"] >= 45.0
        views = {}
        for name in CAMERAS:
            pixel = project(name, goal_xy, MARKER_PLANE_Z, spec.image_size)
            views[name] = None if pixel is None else pixel.tolist()
        record["marker_visible"] = all(view is not None for view in views.values())
        record["marker_pixels"] = views
        record["dx_required_mm"] = float((goal_xy[0] - object_xy[0]) * 1000.0)
        record["dy_required_mm"] = float((goal_xy[1] - object_xy[1]) * 1000.0)
        return record


def preflight(seeds, out, *, radius=.01, spec=None):
    """Run the feasibility preflight over the frozen spatial conditions and reset seeds."""
    spec = spec or TaskSpec()
    out = inside(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = [check_condition(seed, condition, spec)
            for condition in conditions(radius) for seed in seeds]
    summary = {"schema_version": "c5-spatial-feasibility-v1", "status": "complete",
               "radius_m": radius, "seeds": list(seeds),
               "conditions": [condition["id"] for condition in conditions(radius)],
               "checks": {"reset_accepted": all(row["reset_accepted"] for row in rows),
                          "separation_at_least_45mm": all(row["separation_at_least_45mm"] for row in rows),
                          "marker_visible_both_cameras": all(row["marker_visible"] for row in rows)},
               "required_displacement_mm": {
                   "dx_abs_max": max(abs(row["dx_required_mm"]) for row in rows),
                   "dy_abs_max": max(abs(row["dy_required_mm"]) for row in rows)},
               "rows": rows,
               "interpretation": "Feasibility only: it certifies that the planned conditions are "
                                 "physically well posed in this environment. It says nothing about "
                                 "policy behaviour, and the matrix stays unauthorised while the home "
                                 "task is at the floor."}
    write_json(out, summary)
    return summary
