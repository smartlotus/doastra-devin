"""Frozen camera estimator for the R1 task-reference channel: the goal-marker position.

The channel is a scene quantity (where the green target marker sits), never an expert
internal quantity: no action, phase, cumulative command target or cube ground truth enters
`estimate()`. Calibration parameters live in a JSON contract; the inverse projection is a
closed-form pinhole ray/plane intersection, so the only tunable knobs are the chroma floor
and the minimum blob area, both selected on the training partition only.
"""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

DEFAULT_CAMERA = {"name": "cam_top", "origin": [0.22, 0.0, 0.65], "right": [1.0, 0.0, 0.0],
                  "up": [0.0, 1.0, 0.0], "fovy": 48.0, "size": 128, "plane_z": 0.0005}
CALIBRATION_SCHEMA = "r1-goal-marker-estimator-v1"


def camera_vectors(camera):
    origin = np.asarray(camera["origin"], dtype=np.float64)
    right = np.asarray(camera["right"], dtype=np.float64)
    up = np.asarray(camera["up"], dtype=np.float64)
    forward = -np.cross(right, up)
    return origin, right, up, forward


def plane_point_from_pixel(pixel, camera):
    """Intersect the camera ray through a pixel with the horizontal marker plane."""
    origin, right, up, forward = camera_vectors(camera)
    size, plane_z = camera["size"], camera["plane_z"]
    ndc_x = 2.0 * float(pixel[0]) / size - 1.0
    ndc_y = 1.0 - 2.0 * float(pixel[1]) / size
    scale = 1.0 / np.tan(np.radians(camera["fovy"]) / 2.0)
    direction = (ndc_x / scale) * right + (ndc_y / scale) * up + forward
    if abs(direction[2]) < 1e-9:
        return None
    distance = (plane_z - origin[2]) / direction[2]
    if distance <= 0:
        return None
    return origin + distance * direction


def pixel_from_plane_point(point, camera):
    """Forward projection of a plane point; used for calibration and tests only."""
    origin, right, up, forward = camera_vectors(camera)
    size = camera["size"]
    point = np.asarray(point, dtype=np.float64)
    if len(point) == 2:
        point = np.array([point[0], point[1], camera["plane_z"]])
    vector = point - origin
    depth = vector @ forward
    if depth <= 1e-9:
        return None
    scale = 1.0 / np.tan(np.radians(camera["fovy"]) / 2.0)
    ndc_x, ndc_y = (vector @ right) / depth * scale, (vector @ up) / depth * scale
    return np.array([(ndc_x + 1) / 2 * size, (1 - ndc_y) / 2 * size])


def homography_from_camera(camera):
    """3x3 pixel->plane homography recovered from the closed form (verification aid)."""
    size = camera["size"]
    corners = np.array([[0., 0.], [size - 1., 0.], [0., size - 1.], [size - 1., size - 1.]])
    world = [plane_point_from_pixel(corner, camera) for corner in corners]
    source = np.hstack([corners, np.ones((4, 1))])
    target = np.array([[point[0], point[1], 1.0] for point in world])
    matrix = np.linalg.solve(source.T @ source, source.T @ target).T
    return matrix / matrix[2, 2]


def chroma_green(frame):
    array = np.asarray(frame, dtype=np.float64)
    return array[..., 1] - (array[..., 0] + array[..., 2]) / 2.0


@dataclass(frozen=True)
class GoalMarkerEstimator:
    """Frozen estimator: chroma mask, weighted centroid, plane back-projection."""

    green_floor: float
    min_area: int
    camera: dict
    image_size: int

    @classmethod
    def from_calibration(cls, path):
        contract = json.loads(Path(path).read_text(encoding="utf-8"))
        if contract.get("schema_version") != CALIBRATION_SCHEMA:
            raise ValueError("Unknown R1 estimator calibration schema")
        camera = dict(DEFAULT_CAMERA)
        camera.update(contract["camera"])
        estimator = cls(green_floor=float(contract["green_floor"]), min_area=int(contract["min_area"]),
                        camera=camera, image_size=int(camera["size"]))
        expected = homography_from_camera(camera)
        stored = np.asarray(contract["homography"], dtype=np.float64)
        if not np.allclose(stored / stored[2, 2], expected, atol=1e-9):
            raise ValueError("Frozen homography disagrees with the camera parameters")
        return estimator

    def mask(self, frame):
        return chroma_green(frame) > self.green_floor

    def centroid(self, frame):
        """Chroma-weighted centroid of the marker blob, or None when not detectable."""
        mask = self.mask(frame)
        area = int(mask.sum())
        if area < self.min_area:
            return None, area
        rows, columns = np.nonzero(mask)
        weight = chroma_green(frame)[mask]
        total = weight.sum()
        if total <= 0:
            return None, area
        return np.array([(columns @ weight) / total, (rows @ weight) / total]), area

    def estimate(self, frame):
        """Return (goal_xy_metres, valid). No ground truth of any kind is used."""
        centroid, area = self.centroid(frame)
        if centroid is None or not (0 <= centroid[0] < self.image_size and 0 <= centroid[1] < self.image_size):
            return np.zeros(2), False
        point = plane_point_from_pixel(centroid, self.camera)
        if point is None:
            return np.zeros(2), False
        return np.asarray(point[:2], dtype=np.float64), True
