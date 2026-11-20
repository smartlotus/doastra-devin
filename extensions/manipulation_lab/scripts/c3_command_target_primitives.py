"""P1/P2 primitives: is the horizontal displacement reference in the student's inputs, and
does action-chunk averaging explain the ~0.002 dx amplitude ratio?

Read-only CPU analysis over two existing dataset bundles (train/validation only). The
protocol and decision criteria are pre-registered in
reports/command_target_20260924/primitives_001/METHODS.md and must not be tuned after
seeing results. Nothing here trains a policy, renders, collects, or writes to a bundle.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from manipulation_lab.storage import digest, file_hash, inside, read_json, write_json  # noqa: E402

MOVING_THRESHOLD = .2
ACTION_STEPS = 4
CV_FOLDS = 5
CV_SEED = 82001
RIDGE_ALPHA = 1.0
GRAY_DOWNSAMPLE = 8


def ridge_fit(X, y, alpha=RIDGE_ALPHA):
    """Standardised ridge regression; returns (weights, bias, mean, std)."""
    mean, std = X.mean(0), X.std(0)
    std = np.where(std < 1e-12, 1.0, std)
    design = np.hstack([(X - mean) / std, np.ones((len(X), 1))])
    penalty = np.eye(design.shape[1]) * alpha
    penalty[-1, -1] = 0.0
    weights = np.linalg.solve(design.T @ design + penalty, design.T @ y)
    return weights, mean, std


def ridge_predict(X, weights, mean, std):
    std = np.where(std < 1e-12, 1.0, std)
    return np.hstack([(X - mean) / std, np.ones((len(X), 1))]) @ weights


def r2_score(y, prediction):
    residual = float(((y - prediction) ** 2).sum())
    total = float(((y - y.mean()) ** 2).sum())
    return 1.0 - residual / total if total > 0 else 0.0


def cv_report(X, y):
    """Sequential, unshuffled k-fold cross-validation on the training rows only."""
    folds = np.array_split(np.arange(len(y)), CV_FOLDS)
    predictions = np.zeros(len(y))
    for fold in folds:
        if not len(fold):
            continue
        held = np.zeros(len(y), dtype=bool)
        held[fold] = True
        weights, mean, std = ridge_fit(X[~held], y[~held])
        predictions[fold] = ridge_predict(X[held], weights, mean, std)
    return {"cv_r2": r2_score(y, predictions), "cv_mae_mm": float(np.abs(y - predictions).mean()),
            "cv_folds": CV_FOLDS, "cv_note": "sequential unshuffled folds, seed %d" % CV_SEED}


def partition_report(X_train, y_train, X_other, y_other):
    weights, mean, std = ridge_fit(X_train, y_train)
    prediction = ridge_predict(X_other, weights, mean, std)
    baseline = np.full(len(y_other), y_train.mean())
    return {"fit_train_n": int(len(y_train)), "eval_n": int(len(y_other)),
            "r2": r2_score(y_other, prediction), "mae_mm": float(np.abs(y_other - prediction).mean()),
            "baseline_mae_mm": float(np.abs(y_other - baseline).mean()),
            "baseline_improvement_ratio": float(np.abs(y_other - baseline).mean()
                                                / max(np.abs(y_other - prediction).mean(), 1e-12))}


def gray16(frame):
    """Static-geometry pixel features: luminance, downsampled, flattened, scaled to 0..1."""
    luminance = frame[..., 0] * .299 + frame[..., 1] * .587 + frame[..., 2] * .114
    return (luminance[::GRAY_DOWNSAMPLE, ::GRAY_DOWNSAMPLE].reshape(-1) / 255.0).astype(np.float64)


def dataset_dir(dataset):
    """Accept either a lab-relative path or a bare dataset name under datasets/."""
    path = inside(dataset)
    return path if (path / "bundle.json").exists() else inside(Path("datasets") / dataset)


def episode_rows(dataset, split):
    bundle = read_json(dataset_dir(dataset) / "bundle.json")
    payload = bundle["payload"]
    if digest(payload) != bundle["sha256"]:
        raise ValueError(f"Dataset payload receipt mismatch: {dataset}")
    rows = {row["id"]: row for row in payload["episodes"]}
    return [rows[episode_id] for episode_id in payload["splits"][split]], payload


def geometry_features(dataset, split):
    rows, _ = episode_rows(dataset, split)
    state, pixels, target, seeds = [], [], [], []
    for row in rows:
        episode = dataset_dir(dataset) / "episodes" / row["id"]
        state.append(np.load(episode / "observation.state.npy", mmap_mode="r", allow_pickle=False)[0])
        cameras = [np.load(episode / f"observation.images.cam_{name}.npy", mmap_mode="r",
                           allow_pickle=False)[0] for name in ("top", "side")]
        pixels.append(np.concatenate([gray16(cameras[0]), gray16(cameras[1])]))
        target.append((row["initial_goal"][0] - row["initial_object"][0]) * 1000.0)
        seeds.append(row["seed"])
    return (np.asarray(state, dtype=np.float64), np.asarray(pixels, dtype=np.float64),
            np.asarray(target, dtype=np.float64), seeds)

def probe_report(name, X_train, y_train, X_validation, y_validation):
    weights, mean, std = ridge_fit(X_train, y_train)
    train_prediction = ridge_predict(X_train, weights, mean, std)
    result = {"probe": name, "features": int(X_train.shape[1]),
              "train_r2": r2_score(y_train, train_prediction),
              "train_mae_mm": float(np.abs(y_train - train_prediction).mean()),
              "train_baseline_mae_mm": float(np.abs(y_train - y_train.mean()).mean()),
              "cv": cv_report(X_train, y_train),
              "validation": partition_report(X_train, y_train, X_validation, y_validation)}
    return result


def p1(datasets, reference_path):
    contract = None
    if reference_path:
        diagnostic = Path(reference_path)
        audit = read_json(inside(diagnostic.parent / "CONTRACT_AUDIT.json"))
        contract = audit["checks"]["command_target_vs_actual_ee"]["by_partition"]
    report = {"schema_version": "c3-command-target-p1-v1", "moving_threshold": MOVING_THRESHOLD,
              "ridge_alpha": RIDGE_ALPHA, "gray_downsample": GRAY_DOWNSAMPLE,
              "r2_oracle_reference_mm": {partition: {axis: contract[partition]["mean_abs_error_mm_xyz"][axis]
                                                     for axis in range(3)}
                                         for partition in contract} if contract else None,
              "datasets": {}}
    for dataset in datasets:
        state_train, pixels_train, y_train, seeds_train = geometry_features(dataset, "train")
        state_val, pixels_val, y_val, seeds_val = geometry_features(dataset, "validation")
        report["datasets"][dataset] = {
            "target_definition_mm": "(initial_goal[0] - initial_object[0]) * 1000",
            "target_stats": {"train_mean_mm": float(y_train.mean()), "train_std_mm": float(y_train.std()),
                             "train_abs_range_mm": [float(np.abs(y_train).min()), float(np.abs(y_train).max())],
                             "train_seeds": seeds_train, "validation_seeds": seeds_val,
                             "validation_targets_mm": [float(v) for v in y_val]},
            "probes": [probe_report("state_joint_positions_frame0", state_train, y_train, state_val, y_val),
                       probe_report("rgb_frame0_gray16_both_cameras", pixels_train, y_train, pixels_val, y_val)]}
    return report


def action_structure(dataset, split):
    rows, _ = episode_rows(dataset, split)
    per_episode = []
    for row in rows:
        actions = np.load(dataset_dir(dataset) / "episodes" / row["id"] / "action.npy",
                          mmap_mode="r", allow_pickle=False)
        dx = np.asarray(actions[:, 0], dtype=np.float64)
        moving = np.abs(dx) > MOVING_THRESHOLD
        chunk_mean = np.array([dx[index:index + ACTION_STEPS].mean() for index in range(len(dx))])
        if not moving.any():
            per_episode.append({"seed": row["seed"], "moving_frames": 0, "r_chunk": None,
                                "drop_out_fraction": None, "frames_to_90pct_abs_dx": None,
                                "moving_runs": 0, "moving_run_length_median": None})
            continue
        absolute = np.abs(dx)
        cumulative = np.cumsum(absolute) / absolute.sum()
        indices = np.flatnonzero(moving)
        breaks = np.flatnonzero(np.diff(indices) > 1)
        runs = np.split(indices, breaks + 1)
        per_episode.append({
            "seed": row["seed"], "moving_frames": int(moving.sum()), "frames": int(len(dx)),
            "r_chunk": float(np.abs(chunk_mean[moving]).mean() / np.abs(dx[moving]).mean()),
            "drop_out_fraction": float((np.abs(chunk_mean[moving]) <= MOVING_THRESHOLD).mean()),
            "frames_to_90pct_abs_dx": float((np.searchsorted(cumulative, .9) + 1) / len(dx)),
            "moving_runs": int(len(runs)),
            "moving_run_length_median": float(np.median([len(run) for run in runs])),
            "dx_abs_sum": float(absolute.sum())})
    return per_episode


def median(rows, key):
    values = [row[key] for row in rows if row.get(key) is not None]
    return {"median": float(np.median(values)) if values else None,
            "mean": float(np.mean(values)) if values else None,
            "n": int(len(values))}


def p2(datasets, reference_path):
    reference = None
    if reference_path:
        teacher = read_json(inside(reference_path))
        dx = next(row for row in teacher["baselines_and_offset0"]["validation"]["policy_raw"]
                  if row["axis"] == "dx")
        reference = {"validation_dx_moving_amplitude_ratio": dx["moving_amplitude_ratio"],
                     "validation_dx_moving_n": dx["moving_n"], "source": str(reference_path)}
    report = {"schema_version": "c3-command-target-p2-v1", "action_steps": ACTION_STEPS,
              "chunk_size": 16, "moving_threshold": MOVING_THRESHOLD,
              "student_reference": reference, "datasets": {}}
    for dataset in datasets:
        parts = {}
        for split in ("train", "validation"):
            rows = action_structure(dataset, split)
            parts[split] = {"episodes": rows,
                            "summary": {key: median(rows, key) for key in
                                        ("r_chunk", "drop_out_fraction", "frames_to_90pct_abs_dx",
                                         "moving_run_length_median")},
                            "moving_frames_total": int(sum(row["moving_frames"] for row in rows)),
                            "frames_total": int(sum(row.get("frames", 0) for row in rows))}
        report["datasets"][dataset] = parts
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--datasets", nargs="+", required=True,
                        help="dataset names relative to the lab root; test partitions are never read")
    parser.add_argument("--out", required=True, help="output directory for the primitive receipts")
    parser.add_argument("--reference", default="reports/c3_home_pilot_20260924/experiment_001/"
                        "teacher_diagnostic/TEACHER_DIAGNOSTICS.json",
                        help="teacher-frame diagnostic used only as a read-only reference value")
    args = parser.parse_args()
    out = inside(args.out)
    out.mkdir(parents=True, exist_ok=True)
    reference = args.reference or None
    p1_result, p2_result = p1(args.datasets, reference), p2(args.datasets, reference)
    run = {"schema_version": "c3-command-target-run-v1", "datasets": {}, "reference": reference,
           "source_script_sha256": file_hash(Path(__file__)),
           "methods_sha256": file_hash(ROOT / "reports/command_target_20260924/primitives_001/METHODS.md")}
    for dataset in args.datasets:
        directory = dataset_dir(dataset)
        bundle = read_json(directory / "bundle.json")
        run["datasets"][dataset] = {"path": str(directory), "bundle_sha256": bundle["sha256"],
                                    "bundle_file_sha256": file_hash(directory / "bundle.json"),
                                    "splits": {key: len(value) for key, value in bundle["payload"]["splits"].items()}}
    for name, result in (("P1_RESULTS.json", p1_result), ("P2_RESULTS.json", p2_result),
                         ("RUN.json", run)):
        write_json(out / name, result)
    print(json.dumps({"status": "complete", "out": str(out),
                      "p1": {dataset: {probe["probe"]: {"cv_r2": round(probe["cv"]["cv_r2"], 4),
                                                        "cv_mae_mm": round(probe["cv"]["cv_mae_mm"], 3)}
                                      for probe in value["probes"]}
                             for dataset, value in p1_result["datasets"].items()},
                      "p2": {dataset: {split: {key: (None if value["median"] is None else round(value["median"], 4))
                                               for key, value in parts["summary"].items()}
                                      for split, parts in value.items()}
                             for dataset, value in p2_result["datasets"].items()}}, indent=2))


if __name__ == "__main__":
    main()

