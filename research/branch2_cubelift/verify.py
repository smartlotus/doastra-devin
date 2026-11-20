"""Independent array-based audit of B2-0 table against original trace bytes."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def main(report):
    report = Path(report)
    manifest = json.loads((report / "SOURCE_MANIFEST.json").read_text(encoding="utf-8"))
    for relative, item in manifest["files"].items():
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == item["sha256"], relative
    rows = list(csv.DictReader((report / "STAGE_TABLE.csv").open(encoding="utf-8-sig")))
    assert len(rows) == 20 and len({(r["unit"], r["root"]) for r in rows}) == 20
    results = []
    for row in rows:
        assert row["status"] == "VALID", row["missing_reason"]
        parent = ROOT / row["parent_episode"]
        original = json.loads((parent.parents[1] / "manifest.json").read_text(encoding="utf-8"))
        spec = original["identity"]["spec"]
        width = int(np.ceil(spec["stable_seconds"] * spec["control_hz"]))
        with np.load(parent / "trace.npz", allow_pickle=False) as t:
            height = t["object_pose"][:, 2] >= spec["cube_half_size"] + spec["lift_height"]
            grasp = t["fixed_contact"] & t["moving_contact"]
            off = ~t["table_contact"]
            instantaneous_lift = height & grasp & off
            instantaneous_lift[0] = False
            ever_lifted = np.maximum.accumulate(instantaneous_lift)
            stable = ((t["linear_speed"] <= spec["max_linear_speed"]) &
                      (t["angular_speed"] <= spec["max_angular_speed"]))
            ready = ever_lifted & height & grasp & stable
            ready[0] = False
            windows = np.convolve(ready.astype(int), np.ones(width, dtype=int), mode="valid")
            hits = np.flatnonzero(windows == width) + width - 1
            expected = {"bilateral_contact": grasp, "off_table": off, "height_reached": height}
            for key, mask in expected.items():
                found = np.flatnonzero(mask[1:]) + 1
                first = str(int(found[0])) if found.size else "NOT_OBSERVED"
                assert row["first_" + key + "_frame"] == first
            assert row["first_stable_lift_frame"] == (str(int(hits[0])) if hits.size else "NOT_OBSERVED")
            assert (row["stable_lift_first_hit"] == "True") == bool(hits.size)
            assert (row["original_csv_lifted"] == "True") == bool(instantaneous_lift.any())
            if hits.size:
                end = int(hits[0])
                witness = list(range(end - width + 1, end + 1))
                assert row["stable_witness_frames"] == ",".join(map(str, witness))
                assert np.all(ready[witness]) and np.allclose(np.diff(t["time"][witness]), 0.1)
            assert row["first_drop_frame"] == row["first_drop_sim_time"] == "UNKNOWN"
            results.append({"unit": row["unit"], "root": int(row["root"]),
                            "stable_lift": bool(hits.size), "first_stable_frame": int(hits[0]) if hits.size else None})
    assert "torch" not in sys.modules and "mujoco" not in sys.modules
    result = {"status": "PASS", "rows": len(results), "input_files_rehashed": len(manifest["files"]),
              "independent_method": "Vectorized historical-lift latch and sliding five-frame sum; no SuccessTracker import",
              "torch_imported": "torch" in sys.modules, "mujoco_imported": "mujoco" in sys.modules,
              "episodes": results}
    with (report / "INDEPENDENT_VERIFICATION.json").open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k != "episodes"}, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
