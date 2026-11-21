"""S4 merge: pick the first TARGET_N accepted demos per set in attempt-slot order,
verify each via expert_data.verify_episode (CachedDataset's own integrity check),
emit dataset.json manifest + stats.

Args: PROJ_ROOT S4_WORK_DIR OUT_DIR [--target N]
"""
import json, os, sys
from pathlib import Path

PROJ, WORK, OUT = map(Path, sys.argv[1:4])
TARGET = 100
if "--target" in sys.argv:
    TARGET = int(sys.argv[sys.argv.index("--target") + 1])

os.chdir(PROJ)
sys.path.insert(0, str(PROJ / "src"))
OUT.mkdir(parents=True, exist_ok=True)

import numpy as np
import spatial.core as core
core.SOURCE = PROJ.parent / "source"
from spatial.core import read_json
from spatial.expert_data import verify_episode

stats = {}
for s in ("home", "div"):
    attempts = 0
    for p in sorted(WORK.glob(f"rows_{s}_shard*.jsonl")):
        attempts += len(p.read_text().splitlines())
    rows = [read_json(p) for p in sorted((WORK / s / "receipts").glob("*.json"))]
    rows.sort(key=lambda r: r["seed"])   # slot order == seed order
    picked = rows[:TARGET]
    assert len(picked) == TARGET, f"{s}: only {len(picked)} receipts of {TARGET}"
    episodes = []
    for row in picked:
        gate = verify_episode(row)          # hash + shapes + quality-gate re-derivation
        assert gate["accepted"], (s, row["seed"], gate)
        row["archive_path"] = f"episodes/{Path(row['path']).name}"
        episodes.append(row)
    manifest = {"schema_version": 1, "source": "simulation_expert",
                "set": s, "episodes": episodes}
    (OUT / f"{s}_dataset.json").write_text(json.dumps(manifest, indent=1))
    offs = [np.hypot(*e["condition"]["delta"]) * 1000 for e in episodes]
    stats[s] = {"qualified": len(episodes), "attempts": attempts,
                "yield": round(len(rows) / attempts, 4),
                "seed_range": [int(picked[0]["seed"]), int(picked[-1]["seed"])],
                "target_offset_mm": {"min": round(min(offs), 2),
                                     "max": round(max(offs), 2),
                                     "mean": round(float(np.mean(offs)), 2)},
                "frames_total": int(sum(e["frames"] for e in episodes))}
    print(s, json.dumps(stats[s]), flush=True)

(OUT / "S4.stats.json").write_text(json.dumps(stats, indent=1))
