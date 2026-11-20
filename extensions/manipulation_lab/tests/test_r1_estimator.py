"""Guard rails for the frozen R1 goal-marker estimator (no ground truth at inference)."""
import json
from pathlib import Path
import unittest

import numpy as np

from manipulation_lab.r1_estimator import (CALIBRATION_SCHEMA, DEFAULT_CAMERA, GoalMarkerEstimator,
                                           homography_from_camera, pixel_from_plane_point,
                                           plane_point_from_pixel)

ROOT = Path(__file__).resolve().parents[1]
CALIBRATION = ROOT / "configs/r1_estimator_calibration_20260924.json"


def paint_blob(size, centre, colour=(0, 200, 100), radius=2):
    frame = np.zeros((size, size, 3), dtype=np.uint8)
    for row in range(int(centre[1]) - radius, int(centre[1]) + radius + 1):
        for column in range(int(centre[0]) - radius, int(centre[0]) + radius + 1):
            if 0 <= row < size and 0 <= column < size:
                frame[row, column] = colour
    return frame


class ProjectionTests(unittest.TestCase):
    def test_plane_projection_round_trips(self):
        for world in ([0.24, 0.0], [0.20, 0.06], [0.27, -0.03]):
            pixel = pixel_from_plane_point(world, DEFAULT_CAMERA)
            self.assertTrue(np.all(pixel >= 0) and np.all(pixel < DEFAULT_CAMERA["size"]))
            recovered = plane_point_from_pixel(pixel, DEFAULT_CAMERA)
            np.testing.assert_allclose(recovered[:2], world, atol=1e-9)

    def test_frozen_homography_matches_the_closed_form(self):
        matrix = homography_from_camera(DEFAULT_CAMERA)
        for pixel in ([3.5, 9.25], [64.0, 64.0], [120.0, 100.0]):
            world = plane_point_from_pixel(pixel, DEFAULT_CAMERA)
            projected = matrix @ np.array([pixel[0], pixel[1], 1.0])
            np.testing.assert_allclose(projected[:2] / projected[2], world[:2], atol=1e-9)

    def test_ray_parallel_to_the_plane_is_refused(self):
        camera = dict(DEFAULT_CAMERA, origin=[0.22, 0.0, 0.0], plane_z=0.0)
        self.assertIsNone(plane_point_from_pixel([64.0, 64.0], camera))


class EstimatorTests(unittest.TestCase):
    def setUp(self):
        self.estimator = GoalMarkerEstimator(green_floor=40.0, min_area=8,
                                             camera=dict(DEFAULT_CAMERA), image_size=128)

    def test_reconstructs_a_synthetic_marker_exactly_at_the_painted_pixel(self):
        world = np.array([0.24, 0.05])
        pixel = pixel_from_plane_point(world, DEFAULT_CAMERA)
        centre = np.round(pixel)                       # the painter can only place integer pixels
        estimate, valid = self.estimator.estimate(paint_blob(128, centre))
        self.assertTrue(valid)
        # the estimator must be exact for the painted centroid; only painter rounding remains
        np.testing.assert_allclose(estimate, plane_point_from_pixel(centre, DEFAULT_CAMERA)[:2],
                                   atol=1e-9)
        self.assertLess(float(np.linalg.norm(estimate - world)), 0.0072)   # within one pixel scale

    def test_missing_marker_is_invalid_and_zero_valued(self):
        estimate, valid = self.estimator.estimate(np.zeros((128, 128, 3), dtype=np.uint8))
        self.assertFalse(valid)
        np.testing.assert_array_equal(estimate, np.zeros(2))

    def test_blob_below_min_area_is_invalid(self):
        pixel = pixel_from_plane_point(np.array([0.24, 0.05]), DEFAULT_CAMERA)
        frame = paint_blob(128, pixel, radius=0)
        estimate, valid = self.estimator.estimate(frame)
        self.assertFalse(valid)                     # a single pixel cannot be a marker
        np.testing.assert_array_equal(estimate, np.zeros(2))

    def test_interface_takes_only_an_image(self):
        signature = GoalMarkerEstimator.estimate.__code__.co_varnames[
            :GoalMarkerEstimator.estimate.__code__.co_argcount]
        self.assertEqual(signature, ("self", "frame"))


class CalibrationContractTests(unittest.TestCase):
    def test_frozen_calibration_loads_and_matches_its_own_parameters(self):
        self.assertTrue(CALIBRATION.is_file(), "run scripts/calibrate_r1_estimator.py first")
        contract = json.loads(CALIBRATION.read_text(encoding="utf-8"))
        estimator = GoalMarkerEstimator.from_calibration(CALIBRATION)
        self.assertEqual(contract["schema_version"], CALIBRATION_SCHEMA)
        self.assertEqual(estimator.green_floor, contract["green_floor"])
        self.assertEqual(estimator.min_area, contract["min_area"])
        self.assertEqual(estimator.camera["origin"], DEFAULT_CAMERA["origin"])
        self.assertTrue(contract["train_only_selection"])

    def test_tampered_homography_is_refused(self):
        self.assertTrue(CALIBRATION.is_file(), "run scripts/calibrate_r1_estimator.py first")
        contract = json.loads(CALIBRATION.read_text(encoding="utf-8"))
        contract["homography"] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        path = ROOT / ".runtime/tmp/tampered_r1_calibration.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(contract), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "homography"):
            GoalMarkerEstimator.from_calibration(path)
        path.unlink()
