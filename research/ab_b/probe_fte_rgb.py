"""Run the relocated encoder and two frozen heads on one original H6 window."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

from .native_policy import FTE6, QuerySeeds
from .serving import STATE_NAMES, executed_absolute_xy, prepare_history

EPISODE = "391ece912689d121b5745ee8596d8ea97aa7a79cf1edd203228847aa913014c2"


def run(root):
    import torch

    start = time.monotonic()
    torch.set_num_threads(2)
    if (root / "STOP").exists():
        raise RuntimeError("project STOP")
    bundle = root / "data/standalone_fte_20261017"
    manifest = json.loads((root / "reports/standalone_fte_20261017/EXPORT.json").read_bytes())["files"]
    global_before = torch.get_rng_state().clone()
    seeds = QuerySeeds(21271003)
    first = seeds.next()
    saved = seeds.snapshot()
    rest = [seeds.next(), seeds.next()]
    seeds.restore(saved)
    seed_match = [first, *rest] == [806026478, 126421202, 585588504]
    seed_replay = [seeds.next(), seeds.next()] == rest
    mat = root / "runs/rbc_teacher_rollouts_20261006/material" / EPISODE
    zfile = root / f"runs/fte_bridge_20261007/features/train-{EPISODE}.npz"
    if sha256(zfile.read_bytes()).hexdigest() != "bd78804174123cfaeaf8f38c2c6e30a922faead1ba5c6ae05abe8b81f2e4a181":
        raise ValueError("original feature cache digest drift")
    arrays = {k: np.load(mat / f"{k}.npy", mmap_mode="r", allow_pickle=False)
              for k in ("cam_top", "cam_side", "joint_state")}
    inputs = [{**{k: arrays[k][t] for k in ("cam_top", "cam_side")},
               **dict(zip(STATE_NAMES, arrays["joint_state"][t], strict=True))} for t in (5, 6)]
    frames, view = prepare_history(*inputs, previous_step=5, current_step=6)
    with np.load(zfile, allow_pickle=False) as z:
        if z["anchors"][1] != 6:
            raise ValueError("different original cache window")
        original = z["z"][1].copy()
    rows = []
    for seed in (6101, 6102):
        if (root / "STOP").exists() or time.monotonic() - start > 120:
            raise RuntimeError("frozen probe deadline or STOP")
        model = FTE6(bundle, bundle, manifest, manifest, seed, "cpu")
        features, a = model.chunk(frames, return_feature=True)
        b = model.chunk(frames)
        # Compare resulting actions against the same head on original CUDA features.
        with torch.inference_mode():
            archived_prediction = model.head.net(torch.from_numpy(original).reshape(1, -1)).reshape(6, 2).numpy()
        archived_action = (archived_prediction + 1) / 2 * model.span + model.minimum
        served = executed_absolute_xy("fte6", a, lower_m=[.075, -.17], upper_m=[.39, .17])
        rows.append(dict(seed=seed, feature_max_abs_delta=float(np.max(np.abs(original - features))),
                         physical_max_abs_delta_m=float(np.max(np.abs(a - archived_action))),
                         repeated_raw_exact=bool(np.array_equal(a, b) and np.array_equal(a, served)),
                         physical_H6=a.tolist()))
    thresholds = {"feature_max_abs_delta": 5e-5, "physical_max_abs_delta_m": 1e-5}
    rng_unchanged = bool(torch.equal(global_before, torch.get_rng_state()))
    passed = seed_match and seed_replay and rng_unchanged and all(
        r["repeated_raw_exact"] and all(r[k] <= bound for k, bound in thresholds.items()) for r in rows)
    return dict(status="ORIGINAL_FTE_RGB_CPU_SERVING_PASS" if passed else "ORIGINAL_FTE_RGB_CPU_PARITY_FAILED",
                scope="One archived training window, two original encoders/head loads and two queries per head",
                torch=str(torch.__version__), numpy=np.__version__, device="cpu", input_sha256=view,
                thresholds=thresholds, rows=rows, archived_ddim_query_seed_chain=[first, *rest],
                archived_seed_match=seed_match, resumed_seed_match=seed_replay, global_rng_unchanged=rng_unchanged,
                teacher_queries=0, fte_queries=4, head_reference_forwards=2, controls=0,
                active_seconds=time.monotonic() - start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.project_root.resolve(strict=True))
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["status"].endswith("_PASS") else 1)
