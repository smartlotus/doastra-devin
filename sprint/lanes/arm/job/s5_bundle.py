"""S5: build a student-data-v1 bundle from an S4 demo manifest.

Replicates spatial.student_data.prepare_bundle's cache layout and stats
computation, minus the historical CELLS completeness gate (S4 datasets carry a
single cell id by design: 'home' or 'div_NNNN').

Split: deterministic by seed — first N_VALID ids (sorted by seed) go to
validation_ids, the rest to train_ids. Seeds never overlap splits.

Args: PROJ_ROOT MANIFEST_JSON EPISODES_DIR OUT_DIR [--valid N]
EPISODES_DIR holds the extracted episodes/*.npz; row["path"] is rewritten to it.
"""
import json, os, sys, uuid
from pathlib import Path

PROJ, MANIFEST, EPDIR, OUT = map(Path, sys.argv[1:5])
N_VALID = 10
if "--valid" in sys.argv:
    N_VALID = int(sys.argv[sys.argv.index("--valid") + 1])

os.chdir(PROJ)
sys.path.insert(0, str(PROJ / "src"))
OUT.mkdir(parents=True, exist_ok=True)

import numpy as np
import spatial.core as core
core.SOURCE = PROJ.parent / "source"
from spatial.core import file_hash, write_json, read_json
from spatial.expert_data import verify_episode

obj = json.loads(MANIFEST.read_text())
assert obj["source"] == "simulation_expert"
rows = sorted(obj["episodes"], key=lambda r: r["seed"])
for r in rows:                       # point receipts at the extracted npz dir
    r["path"] = str(EPDIR / Path(r["path"]).name)
    r["expert_config"]["max_seconds"] = float(r["expert_config"]["max_seconds"])

cache_root = OUT / "student_cache"
catalog = {}
for row in rows:
    gate = verify_episode({**row, "metadata": row["metadata"]})
    assert gate["accepted"], (row["seed"], gate)
    folder = cache_root / row["id"][:32]
    folder.mkdir(parents=True, exist_ok=True)
    hashes = {}
    with np.load(row["path"], allow_pickle=False) as a:
        for key in ("cam_top", "cam_side", "joint_state", "action_xy"):
            arr = a[key][:row["frames"]]
            if key not in ("cam_top", "cam_side"):
                arr = arr.astype(np.float32)
            p = folder / (key + ".npy")
            with p.open("wb") as f:
                np.save(f, arr, allow_pickle=False)
            hashes[p.name] = file_hash(p)
    write_json(folder / "cache.json",
               {"source": row["sha256"], "frames": row["frames"], "files": hashes})
    catalog[row["id"]] = {"id": row["id"], "cell": row["cell"], "split": row["split"],
                          "seed": row["seed"], "frames": row["frames"],
                          "cache": str(folder), "cache_hash": file_hash(folder / "cache.json"),
                          "source_sha256": row["sha256"]}

valid = [r["id"] for r in rows[:N_VALID]]
train = [r["id"] for r in rows[N_VALID:]]
assert not set(train) & set(valid)
stats = {}
for feature, key in (("observation.state", "joint_state"), ("action", "action_xy")):
    x = np.concatenate([np.load(Path(catalog[i]["cache"]) / (key + ".npy"), mmap_mode="r")
                        for i in train]).astype(np.float64)
    stats[feature] = {"mean": x.mean(0).tolist(), "std": np.maximum(x.std(0), 1e-6).tolist(),
                      "min": x.min(0).tolist(), "max": x.max(0).tolist()}
for key in ("cam_top", "cam_side"):
    stats["observation.images." + key] = {"mean": [[[.485]], [[.456]], [[.406]]],
                                          "std": [[[.229]], [[.224]], [[.225]]]}
bundle = {"schema": "student-data-v1", "dataset": str(MANIFEST),
          "dataset_hash": file_hash(MANIFEST), "train_ids": train,
          "validation_ids": valid, "catalog": catalog, "stats": stats,
          "calibration": "S4 demo set; deterministic seed-ordered split"}
write_json(OUT / "bundle.json", bundle)
print(json.dumps({"train": len(train), "validation": len(valid),
                  "bundle": str(OUT / "bundle.json")}))
