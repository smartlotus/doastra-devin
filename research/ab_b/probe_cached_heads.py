"""B01 offline load/inference check on two fixed original FTE heads.

Two heads, 223 historical diagnostic windows per head, four CPU batches
each. No encoder construction, teacher, renderer, physics, or training.
This is not the B01 native 512-control qualification or a model selection.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path

import numpy as np

from audit_inputs import BRIDGE, P1, digest, read, require


def probe(root):
    import torch

    torch.set_num_threads(2)
    bridge_path = root / "research/skill_recovery/teacher_feature_bridge.py"
    spec = importlib.util.spec_from_file_location("original_fte_bridge", bridge_path)
    bridge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bridge)
    contract = read(root / P1)
    base = root / BRIDGE
    manifest = read(base / "FEATURES_MANIFEST.json")["episodes"]
    split = read(base / "FTE_SPLIT.json")
    zs, targets = [], []
    for row in split["validation"]:
        entry = manifest[row["episode_id"]]
        path = base / entry["file"]
        require(digest(path) == entry["sha256"] == contract["inputs"][str(path)], "feature drift")
        with np.load(path, allow_pickle=False) as data:
            zs.append(data["z"])
            targets.append(data["labels"])
    features, labels = np.concatenate(zs), np.concatenate(targets)
    require(features.shape == (223, 266) and labels.shape == (223, 6, 2), "diagnostic count")
    tolerance_mm = 0.002  # CPU versus archived CUDA fp32 aggregate, fixed before reading new predictions
    heads = []
    for i, name in enumerate(contract["fte_checkpoints"]):
        checkpoint = Path(name)
        parent = checkpoint.parent.parent
        config_path, stats_path = (parent / name for name in ("BRIDGE_CONFIG.json", "ACTION_STATS.json"))
        for path in (checkpoint, config_path, stats_path):
            require(digest(path) == contract["inputs"][str(path)], f"{path.name}: refuses unpinned input")
        config = read(config_path)
        stats = bridge.ActionStats(read(stats_path))
        # Only deserialize trusted, byte-verified local historical checkpoints.
        payload = torch.load(checkpoint, weights_only=False, map_location="cpu")
        require(payload["step"] == 3000 and config["seed"] == (6101, 6102)[i], "endpoint drift")
        head = bridge.build_head(266, config).eval()
        head.load_state_dict(payload["head"], strict=True)
        require(head.parameter_count() == 138252, "head size drift")
        measured = bridge.evaluate_head(head, features, labels, stats, device="cpu", batch=64)
        old = read(parent / "RESULT_FTE_FULL.json")["metrics_validation_episodes"]
        fields = ("mae_coord_mm", "l2_action_mm", "lane_l2_p95_mm")
        errors = {key: abs(measured[key] - old[key]) for key in fields}
        require(max(errors.values()) <= tolerance_mm, "original physical metrics differ beyond tolerance")
        require(measured["masked_lanes"] == old["masked_lanes"] == 223 * 6, "lane count")
        heads.append({"seed": config["seed"], "checkpoint_sha256": digest(checkpoint),
                      "deployed_head_parameters": head.parameter_count(), "measured_mm": {k: measured[k] for k in fields},
                      "archived_mm": {k: old[k] for k in fields}, "absolute_error_mm": errors})
    return {
        "status": "B01_CACHED_FTE_CPU_HEAD_PARITY_ONLY",
        "observed_at_utc": datetime.now(timezone.utc).isoformat(),
        "torch_version": str(torch.__version__), "bridge_source_sha256": digest(bridge_path),
        "device": "cpu", "precision": "float32", "diagnostic_windows_per_head": 223,
        "head_forward_batches": 8, "head_window_evaluations": 446, "heads": heads,
        "aggregate_tolerance_mm": tolerance_mm,
        "new_controls": 0, "teacher_queries": 0, "optimizer_updates": 0,
        "excluded_from_science": True, "native_B01_qualified": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(probe(args.project_root.resolve(strict=True)), indent=2))


if __name__ == "__main__":
    main()
