"""Assemble the C-NOMINAL-SUPPORT-V1 merged dataset from two audited bundles.

The standard builder hard-codes a 1/5+1/5 held-out split, which cannot place all 77
bound support episodes into the training partition.  This assembler therefore builds
the merged dataset directly from the two audited bundles (m1_research train-13 +
cube_place_cohort_a 64), hard-links every recorded array byte-identical, verifies each
hash, and keeps the minimum mechanics hold-out (1 validation + 1 test episode) that
`verify_dataset` requires.  Train-only normalization statistics cover the 75 training
episodes.  Everything is validated by the lab's own `verify_dataset`, including
re-verification of every source recording.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "src"))

from manipulation_lab.dataset import verify_dataset  # noqa: E402
from manipulation_lab.storage import digest, file_hash, read_json, write_json  # noqa: E402

M1_DIR = LAB / "datasets/m1_research_20260925_001"
COHORT_DIR = LAB / "datasets/cube_place_cohort_a"
OUT = LAB / "datasets/c01_support_merged_20260930"
HOLD_OUT = 2  # the minimum mechanics hold-out verify_dataset enforces


def main():
    m1 = read_json(M1_DIR / "bundle.json")["payload"]
    cohort = read_json(COHORT_DIR / "bundle.json")["payload"]
    if m1["task_contract"] != cohort["task_contract"]:
        raise ValueError("task contracts differ; C00 admission is stale")

    small_ids = list(m1["splits"]["train"])
    assert len(small_ids) == 13, len(small_ids)
    cohort_ids = sorted(cohort["splits"]["train"] + cohort["splits"]["validation"]
                        + cohort["splits"]["test"])
    assert len(cohort_ids) == 64, len(cohort_ids)
    validation_ids = cohort_ids[-2:-1]
    test_ids = cohort_ids[-1:]
    train_ids = small_ids + cohort_ids[:-HOLD_OUT]
    assert len(train_ids) == 75 and len(validation_ids) == 1 and len(test_ids) == 1

    rows_by_id = {}
    for source_dir, source_payload, wanted in ((M1_DIR, m1, small_ids),
                                               (COHORT_DIR, cohort, cohort_ids)):
        index = {row["id"]: row for row in source_payload["episodes"]}
        for episode_id in wanted:
            row = dict(index[episode_id])
            rows_by_id[episode_id] = (source_dir, row)

    if OUT.exists():
        raise FileExistsError(f"{OUT} exists; the merged dataset is write-once")
    (OUT / "episodes").mkdir(parents=True)
    episodes = []
    for episode_id, (source_dir, row) in rows_by_id.items():
        new_files = {}
        for key, resource in row["files"].items():
            source_file = source_dir / resource["path"]
            if file_hash(source_file) != resource["sha256"]:
                raise ValueError(f"source array drift: {source_file}")
            target = OUT / resource["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(source_file, target)
            except OSError:
                import shutil

                shutil.copy2(source_file, target)
            if file_hash(target) != resource["sha256"]:
                raise ValueError(f"materialized array drift: {target}")
            new_files[key] = dict(resource)
        episodes.append(dict(row, files=new_files))
    episodes.sort(key=lambda r: r["id"])

    stats_samples = {"observation.state": [], "action": []}
    train_set = set(train_ids)
    for row in episodes:
        if row["id"] not in train_set:
            continue
        for key in stats_samples:
            array = __import__("numpy").load(OUT / row["files"][key]["path"], mmap_mode="r")
            n = row["frames"]
            stats_samples[key].append(__import__("numpy").asarray(array[:n]))
    import numpy as np

    stats = {}
    for key, samples in stats_samples.items():
        data = np.concatenate(samples).astype(np.float64)
        stats[key] = {"mean": data.mean(0).tolist(),
                      "std": np.maximum(data.std(0), 1e-3).tolist()}
    geometry = np.asarray([r["initial_object"][:2] + r["initial_goal"][:2] for r in episodes])
    attempts = list(m1["attempts"]) + list(cohort["attempts"])
    bundle = {"schema": 1, "purpose": "research", "source": "simulation_expert",
              "task_contract": m1["task_contract"], "split_seed": None,
              "episodes": episodes, "attempts": attempts,
              "splits": {"train": sorted(train_ids), "validation": list(validation_ids),
                         "test": list(test_ids)},
              "stats": stats, "stats_from": sorted(train_ids),
              "image_transform": "fixed_imagenet_mean_std",
              "coverage": {"columns": ["object_x", "object_y", "goal_x", "goal_y"],
                            "min": geometry.min(0).tolist(),
                            "max": geometry.max(0).tolist(),
                            "interpretation": "empirical coordinate bounds, not reachable-space coverage"}}
    write_json(OUT / "bundle.json", {"payload": bundle, "sha256": digest(bundle)})
    assembly = {
        "schema": "c01-merged-assembly-v1",
        "sources": [{"dataset": str(M1_DIR), "bundle_sha256": file_hash(M1_DIR / "bundle.json"),
                     "members": len(small_ids)},
                    {"dataset": str(COHORT_DIR), "bundle_sha256": file_hash(COHORT_DIR / "bundle.json"),
                     "members": len(cohort_ids)}],
        "splits": {"train": len(train_ids), "validation": len(validation_ids),
                   "test": len(test_ids)},
        "hold_out_rule": f"the last {HOLD_OUT} sorted cohort_a episode ids (deterministic, "
                         "no outcome was inspected); they serve the trainer's internal "
                         "validation metric only, never checkpoint selection",
        "assembler_sha256": file_hash(Path(__file__)),
        "note": "direct assembly because build_dataset hard-codes a 1/5+1/5 held-out split; "
                "every array is hard-linked byte-identical and re-verified by verify_dataset"}
    write_json(OUT / "assembly_manifest.json", assembly)
    verified = verify_dataset(OUT)
    print(f"assembled + verified: {OUT}")
    print(f"episodes {len(verified['episodes'])}, splits "
          f"{ {k: len(v) for k, v in verified['splits'].items()} }")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
