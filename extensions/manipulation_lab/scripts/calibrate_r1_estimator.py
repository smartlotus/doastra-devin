"""Calibrate the frozen R1 goal-marker estimator and run its pre-registered gate.

Read-only over the train/validation partitions of two existing datasets; the test partition
is never opened. Thresholds are selected on train only (rule frozen in
reports/r1_contract_20260924/estimator_001/METHODS.md). Nothing here trains a policy.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from manipulation_lab.r1_estimator import (DEFAULT_CAMERA, CALIBRATION_SCHEMA,  # noqa: E402
                                           chroma_green, homography_from_camera,
                                           pixel_from_plane_point, plane_point_from_pixel)
from manipulation_lab.storage import file_hash, inside, read_json, write_json  # noqa: E402

FLOORS = (20, 30, 40, 50, 60)
AREAS = (8, 16, 32, 64)
DATASETS = ("cube_place_cohort_a", "c3_x_offset_20260924_001")
CALIBRATION = "configs/r1_estimator_calibration_20260924.json"


def dataset_dir(name):
    path = inside(name)
    return path if (path / "bundle.json").exists() else inside(Path("datasets") / name)


def frames(dataset, split):
    """Yield (score, gt xy, gt pixel) per frame of a partition."""
    directory = dataset_dir(dataset)
    bundle = read_json(directory / "bundle.json")["payload"]
    rows = {row["id"]: row for row in bundle["episodes"]}
    for episode_id in bundle["splits"][split]:
        row = rows[episode_id]
        with np.load(Path(row["source_run"]) / "episodes" / f"{row['source_index']:03d}/trace.npz",
                     mmap_mode="r", allow_pickle=False) as trace:
            images, goals = trace["observation.images.cam_top"], trace["goal_pose"]
            for index in range(len(images)):
                world = np.asarray(goals[index][:2], dtype=np.float64)
                yield (chroma_green(images[index]), world,
                       pixel_from_plane_point(world, DEFAULT_CAMERA))


def evaluate(items, green_floor, min_area):
    denominator = numerator = 0
    errors = {axis: [] for axis in (0, 1)}
    for score, world, pixel in items:
        if pixel is None or not (0 <= pixel[0] < DEFAULT_CAMERA["size"] and 0 <= pixel[1] < DEFAULT_CAMERA["size"]):
            continue
        denominator += 1
        mask = score > green_floor
        area = int(mask.sum())
        if area < min_area:
            continue
        rows, columns = np.nonzero(mask)
        weight = score[mask]
        total = weight.sum()
        if total <= 0:
            continue
        centroid = np.array([(columns @ weight) / total, (rows @ weight) / total])
        if not (0 <= centroid[0] < DEFAULT_CAMERA["size"] and 0 <= centroid[1] < DEFAULT_CAMERA["size"]):
            continue
        point = plane_point_from_pixel(centroid, DEFAULT_CAMERA)
        if point is None:
            continue
        numerator += 1
        for axis in (0, 1):
            errors[axis].append(abs(point[axis] - world[axis]) * 1000.0)
    summary = {"frames_gt_in_view": denominator, "frames_valid": numerator,
               "coverage": (numerator / denominator) if denominator else 0.0}
    for axis in (0, 1):
        values = np.asarray(errors[axis], dtype=np.float64)
        summary[f"mae_mm_axis{axis}"] = float(values.mean()) if len(values) else None
        summary[f"p95_mm_axis{axis}"] = float(np.percentile(values, 95)) if len(values) else None
    return summary

def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--calibration", default=CALIBRATION)
    args = parser.parse_args()
    out = inside(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train_items = {dataset: list(frames(dataset, "train")) for dataset in DATASETS}
    candidates = []
    for floor in FLOORS:
        for area in AREAS:
            pooled = {dataset: evaluate(train_items[dataset], floor, area) for dataset in DATASETS}
            coverage = sum(value["coverage"] for value in pooled.values()) / len(pooled)
            mae = [value["mae_mm_axis0"] for value in pooled.values() if value["mae_mm_axis0"] is not None]
            candidates.append({"green_floor": floor, "min_area": area,
                               "train_pooled_coverage": coverage,
                               "train_pooled_mae_mm_axis0": float(np.mean(mae)) if mae else None,
                               "per_dataset": pooled})
    candidates.sort(key=lambda row: (-row["train_pooled_coverage"],
                                     row["train_pooled_mae_mm_axis0"] if row["train_pooled_mae_mm_axis0"]
                                     is not None else float("inf"), row["green_floor"]))
    chosen = candidates[0]

    camera = dict(DEFAULT_CAMERA)
    homography = homography_from_camera(camera)
    contract = {"schema_version": CALIBRATION_SCHEMA, "camera": camera,
                "green_floor": chosen["green_floor"], "min_area": chosen["min_area"],
                "homography": (homography / homography[2, 2]).tolist(),
                "selected_rule": "max pooled train coverage, then min train MAE, then lower floor",
                "train_only_selection": True}
    calibration_path = ROOT / args.calibration
    if calibration_path.exists():
        raise FileExistsError(calibration_path)
    write_json(calibration_path, contract)

    gate = {"schema_version": "r1-estimator-gate-v1",
            "thresholds": {"mae_mm": 5.0, "p95_mm": 10.0, "coverage": .98},
            "frozen": {"green_floor": chosen["green_floor"], "min_area": chosen["min_area"],
                       "calibration_sha256": file_hash(calibration_path)}, "datasets": {}}
    overall = True
    for dataset in DATASETS:
        parts = {split: evaluate(list(frames(dataset, split)), chosen["green_floor"], chosen["min_area"])
                 for split in ("train", "validation")}
        passed = all(parts[split][f"{metric}_axis{axis}"] is not None
                     and parts[split][f"{metric}_axis{axis}"] <= limit
                     for split in parts for axis in (0, 1)
                     for metric, limit in (("mae_mm", 5.0), ("p95_mm", 10.0))) and \
            all(parts[split]["coverage"] >= .98 for split in parts)
        parts["status"] = "PASS" if passed else "FAIL"
        overall = overall and passed
        gate["datasets"][dataset] = parts
    gate["status"] = "PASS" if overall else "FAIL"

    write_json(out / "CALIBRATION.json", {"schema_version": "r1-estimator-calibration-v1",
                                          "candidate_grid": {"green_floor": list(FLOORS), "min_area": list(AREAS)},
                                          "selection_rule": contract["selected_rule"],
                                          "candidates": candidates, "chosen": chosen,
                                          "train_partition_only": True})
    write_json(out / "ESTIMATOR_GATE.json", gate)
    write_json(out / "RUN.json", {"schema_version": "r1-estimator-run-v1",
                                  "datasets": {dataset: {
                                      "bundle_sha256": read_json(dataset_dir(dataset) / "bundle.json")["sha256"],
                                      "bundle_file_sha256": file_hash(dataset_dir(dataset) / "bundle.json")}
                                      for dataset in DATASETS},
                                  "camera": camera, "methods_sha256": file_hash(out / "METHODS.md"),
                                  "source_script_sha256": file_hash(Path(__file__)),
                                  "calibration": str(calibration_path)})
    print(json.dumps({"status": gate["status"],
                      "chosen": {"green_floor": chosen["green_floor"], "min_area": chosen["min_area"]},
                      "coverage": {d: {s: round(gate["datasets"][d][s]["coverage"], 4)
                                       for s in ("train", "validation")} for d in DATASETS},
                      "mae_mm_axis0": {d: {s: gate["datasets"][d][s]["mae_mm_axis0"]
                                           for s in ("train", "validation")} for d in DATASETS},
                      "p95_mm_axis1": {d: {s: gate["datasets"][d][s]["p95_mm_axis1"]
                                           for s in ("train", "validation")} for d in DATASETS},
                      "calibration": str(calibration_path)}, indent=2))


if __name__ == "__main__":
    main()

