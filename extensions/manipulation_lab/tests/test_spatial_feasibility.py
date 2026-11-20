"""C5 feasibility preflight: conditions are well posed, refusals stay loud."""
import json
import tempfile
import unittest
from pathlib import Path

from manipulation_lab.env import CubeEnv
from manipulation_lab.evaluation import conditions
from manipulation_lab.spatial_feasibility import (MARKER_PLANE_Z, check_condition, preflight,
                                                  project)
from manipulation_lab.specs import TaskSpec
from manipulation_lab.storage import ROOT, inside, read_json


class ProjectionTests(unittest.TestCase):
    def test_visible_and_out_of_view_points(self):
        self.assertIsNotNone(project("cam_top", [0.24, 0.0], 0.0005, 128))
        self.assertIsNone(project("cam_top", [5.0, 0.0], 0.0005, 128))

    def test_projection_matches_the_rendered_frame(self):
        with CubeEnv(render=True) as env:
            env.reset(741002, goal_xy=[0.28, 0.05])
            truth = env.truth()
            pixel = project("cam_top", truth.goal_pose[:2], MARKER_PLANE_Z, 128)
            self.assertIsNotNone(pixel)
            env.renderer.update_scene(env.data, camera="cam_top")
            frame = env.renderer.render()
            green = (frame[..., 1].astype(float)
                     - (frame[..., 0].astype(float) + frame[..., 2].astype(float)) / 2) > 40
            rows, columns = __import__("numpy").nonzero(green)
            if len(rows):
                centroid = [float(columns.mean()), float(rows.mean())]
                self.assertLess(float(abs(centroid[0] - pixel[0]) + abs(centroid[1] - pixel[1])), 6.0)


class FeasibilityTests(unittest.TestCase):
    def test_every_condition_passes_the_feasibility_checks(self):
        base = ROOT / ".runtime/tmp"
        base.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as temporary:
            out = inside(temporary) / "feasibility.json"
            summary = preflight([741003], out)
            self.assertEqual(summary["status"], "complete")
            self.assertTrue(all(summary["checks"].values()), summary["checks"])
            self.assertEqual(len(summary["rows"]), len(conditions()) )
            self.assertEqual(read_json(out)["schema_version"], "c5-spatial-feasibility-v1")
            for row in summary["rows"]:
                self.assertTrue(row["separation_at_least_45mm"], row)
                self.assertTrue(row["marker_visible"], row)

    def test_radius_is_bounded(self):
        with self.assertRaises(ValueError):
            conditions(.05)
