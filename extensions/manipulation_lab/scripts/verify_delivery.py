"""Read the fixed development receipts; never launches a simulation."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from manipulation_lab.runner import report
from manipulation_lab.storage import PROJECT, file_hash, read_json


def verify():
    evidence = ROOT / "reports/development_20260922"
    names = ("place_fixed10_v1", "lift_fixed10_v1", "rgb_place_final", "recovery_final")
    results = {name: report(ROOT / ".runtime/rehearsals" / name) for name in names}
    for name, result in results.items():
        assert result["complete"] == result["expected"], name
        assert result["technical_failures"] == 0, name
    paused = read_json(evidence / "paused_status.json")
    assert paused["complete"] == 0 and paused["paused"]
    control = ROOT / ".runtime/rehearsals/place_fixed10_v1"
    resumed = ROOT / ".runtime/rehearsals/recovery_final"
    with np.load(evidence / "paused_step30.npz", allow_pickle=False) as prefix, np.load(resumed / "episodes/000/trace.npz", allow_pickle=False) as completed:
        assert json.loads(str(prefix["metadata"]))["step"] == 30
        for key in prefix.files:
            if key.startswith("h_"):
                np.testing.assert_array_equal(prefix[key], completed[key[2:]][:len(prefix[key])])
    for index in (0, 1):
        assert file_hash(control / f"episodes/{index:03d}/trace.npz") == file_hash(resumed / f"episodes/{index:03d}/trace.npz")
    for name in names:
        run = ROOT / ".runtime/rehearsals" / name
        manifest = read_json(run / "manifest.json")
        assert file_hash(run / "source.zip") == manifest["source_archive_sha256"]
    before = read_json(evidence / "mainline_before.json")
    after = {p.relative_to(PROJECT).as_posix(): file_hash(p)
             for directory in ("src", "scripts", "configs") for p in (PROJECT / directory).rglob("*") if p.is_file()}
    changes = sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
    return {"evidence_integrity": "PASS", "purpose": "development_only",
            "tasks": {n: {k: r[k] for k in ("complete", "successes", "technical_failures", "rendered")}
                      for n, r in results.items()},
            "recovery": "step30 prefix unchanged; both final trace files byte-identical to uninterrupted runs",
            "mainline_files_checked": len(before), "mainline_changes_since_start": changes,
            "training_implemented": False, "formal_collection_started": False}


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2, allow_nan=False))
