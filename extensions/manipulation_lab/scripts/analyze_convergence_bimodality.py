"""Convergence-bimodality analysis for same-recipe ACT training runs.

Extracts the cumulative per-update loss / grad-norm trajectories from the final
checkpoint of each run and compares seeds that learned dx (validation-L1 mode)
against seeds that did not. Read-only CPU analysis; writes CSV curves plus a
JSON summary. No training, evaluation or rendering happens here.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

MODE_LABELS = {
    # empirically calibrated in-sample on 6 seeds (experiment_006 RESULT.md §2);
    # requires out-of-sample validation before being used as a gate
    "learn": ("runs/training/m1_exp10000_20260925_001", "877101"),
    "learn2": ("runs/training/m1_exp10000_seed877111_20260925_002", "877111"),
    "learn3": ("runs/training/m1_c7_seed879111_20260925_001", "879111"),
    "nolearn1": ("runs/training/m1_exp10000_seed877121_20260925_001", "877121"),
    "nolearn2": ("runs/training/m1_c7_seed879101_20260925_001", "879101"),
    "nolearn3": ("runs/training/m1_c7_seed879121_20260925_001", "879121"),
}


def extract_run(run_dir):
    report = json.load(open(Path(run_dir) / "TRAINING_REPORT.json"))
    final_ckpt = Path(run_dir) / "checkpoints" / f"step_{report['steps']:06d}" / "state.pt"
    state = torch.load(final_ckpt, map_location="cpu", weights_only=False)
    losses = state["losses"]
    steps = np.asarray([row["step"] for row in losses], dtype=np.int64)
    loss = np.asarray([row["loss"] for row in losses], dtype=np.float64)
    grad = np.asarray([row["grad_norm"] for row in losses], dtype=np.float64)
    return {"steps": steps, "loss": loss, "grad": grad,
            "final_val_l1": report["final_validation_l1"],
            "init_val_l1": report["initial_validation_l1"],
            "step": state["step"]}


def downsample(steps, values, window=250):
    n = (len(values) // window) * window
    if n == 0:
        return steps[:0], values[:0]
    v = values[:n].reshape(-1, window).mean(axis=1)
    s = steps[:n].reshape(-1, window).max(axis=1)
    return s, v


def first_persistent_separation(curves_learn, curves_nolearn, window=250, factor=2.0, hold=8):
    """First window index where the NO-LEARN group's rolling loss exceeds the
    LEARN group's by `factor` x for `hold` consecutive windows afterwards."""
    n_windows = min(len(c) for c in curves_learn + curves_nolearn)
    for w in range(n_windows - hold):
        learn_mean = np.mean([c[w] for c in curves_learn])
        nolearn_mean = np.mean([c[w] for c in curves_nolearn])
        if learn_mean > 0 and nolearn_mean > factor * learn_mean:
            if all(np.mean([c[w + k] for c in curves_nolearn]) > factor * np.mean([c[w + k] for c in curves_learn])
                   for k in range(1, hold)):
                return w, learn_mean, nolearn_mean
    return None, None, None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="reports/m1_transport_20260925/analysis/bimodality")
    parser.add_argument("--window", type=int, default=250)
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    curves = {}
    summary = {}
    for label, (run_dir, seed) in MODE_LABELS.items():
        data = extract_run(run_dir)
        s, l = downsample(data["steps"], data["loss"], args.window)
        _, g = downsample(data["steps"], data["grad"], args.window)
        mode = "learn" if label.startswith("learn") else "nolearn"
        curves[label] = {"steps": s, "loss": l, "grad": g, "mode": mode}
        summary[label] = {"seed": seed, "mode": mode, "run": run_dir,
                          "final_val_l1": data["final_val_l1"],
                          "init_val_l1": data["init_val_l1"],
                          "loss@1k": float(l[min(3, len(l) - 1)]) if len(l) else None,
                          "loss@2k": float(l[min(7, len(l) - 1)]) if len(l) else None,
                          "loss@5k": float(l[min(19, len(l) - 1)]) if len(l) else None,
                          "final_loss_mean@250": float(l[-1]) if len(l) else None,
                          "grad_max_first_1k": float(g[:4].max()) if len(g) else None,
                          "grad_mean_first_1k": float(g[:4].mean()) if len(g) else None,
                          "grad_mean_last_1k": float(g[-4:].mean()) if len(g) else None}

    with open(out_dir / "loss_curves.csv", "w", newline="") as f:
        writer = csv.writer(f)
        header = ["step"] + [f"{label}_loss" for label in curves] + [f"{label}_grad" for label in curves]
        writer.writerow(header)
        n = min(len(c["steps"]) for c in curves.values())
        for i in range(n):
            row = [int(curves[list(curves)[0]]["steps"][i])]
            row += [float(curves[k]["loss"][i]) for k in curves]
            row += [float(curves[k]["grad"][i]) for k in curves]
            writer.writerow(row)

    learn_curves = [c["loss"] for c in curves.values() if c["mode"] == "learn"]
    nolearn_curves = [c["loss"] for c in curves.values() if c["mode"] == "nolearn"]
    sep_window, learn_m, nolearn_m = first_persistent_separation(learn_curves, nolearn_curves)

    grad_learn_early = np.mean([c["grad"][:4].mean() for c in curves.values() if c["mode"] == "learn"])
    grad_nolearn_early = np.mean([c["grad"][:4].mean() for c in curves.values() if c["mode"] == "nolearn"])

    result = {"per_run": summary,
              "separation": {"first_persistent_window": sep_window,
                             "window_step": None if sep_window is None else int(next(iter(curves.values()))["steps"][sep_window]),
                             "learn_loss_at_separation": None if learn_m is None else float(learn_m),
                             "nolearn_loss_at_separation": None if nolearn_m is None else float(nolearn_m),
                             "early_grad_learn_mean": float(grad_learn_early),
                             "early_grad_nolearn_mean": float(grad_nolearn_early)},
              "calibration_note": "mode labels are in-sample (6 seeds); thresholds require out-of-sample validation"}
    with open(out_dir / "SUMMARY.json", "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result["separation"], indent=2))
    for label, row in summary.items():
        print(f"{label:9} seed={row['seed']} mode={row['mode']:7} finalValL1={row['final_val_l1']:.4f} "
              f"loss@1k={row['loss@1k']:.3f} loss@5k={row['loss@5k']:.3f} final={row['final_loss_mean@250']:.4f}")


if __name__ == "__main__":
    main()
