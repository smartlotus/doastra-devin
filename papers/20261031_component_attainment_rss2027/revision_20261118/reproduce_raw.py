"""Re-decode the two primary trajectory cohorts from the original project root."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("project", type=Path)
project = parser.parse_args().project
events = here.parent / "numerical/temporal_events.csv"
summary = json.loads((here / "audit.json").read_text())
rows = [r for r in csv.DictReader(events.open(encoding="utf-8")) if r["study"] in ("F3", "Step4")]
outcomes = defaultdict(Counter)
transitions = defaultdict(Counter)
pairs = defaultdict(dict)
initial = defaultdict(set)
stops = Counter()
errors = []
sources = hashlib.sha256()
max_dxy_delta = 0.
raw_yaw_pairs = 0
for r in rows:
    receipt_path = project / r["receipt"]
    trace_path = project / r["trajectory"]
    receipt_bytes = receipt_path.read_bytes()
    rec = json.loads(receipt_bytes)
    row = rec["row"]
    digest = hashlib.sha256(trace_path.read_bytes()).hexdigest()
    sources.update((r["receipt"] + hashlib.sha256(receipt_bytes).hexdigest() + digest).encode())
    with np.load(trace_path, allow_pickle=False) as z:
        distance = np.linalg.norm(z["block_xy"] - z["target_xy"], axis=1)
        yaw = np.abs(z["signed_yaw_error_deg"])
        max_dxy_delta = max(max_dxy_delta, float(np.max(abs(distance-z["dxy"]))))
        fields = ("block_xy","target_xy","ee_xy","joint_state","dxy","signed_yaw_error_deg")
        start = tuple(z[f][0].tobytes() for f in fields)
        raw_yaw_pairs += int("block_yaw" in z and "target_yaw" in z)
        saved_geometry = np.allclose(distance,z["dxy"],atol=1e-7,rtol=0) and np.array_equal(yaw,z["yaw_error_deg"])
    p, y = distance <= .015, yaw <= 5.
    j = p & y
    success = bool(j.any())
    controls = len(j)-1
    first = lambda flag: str(np.flatnonzero(flag)[0]) if flag.any() else ""
    cat = ("joint_success" if success else "both_unsynchronized" if p.any() and y.any()
           else "position_only" if p.any() else "yaw_only" if y.any() else "neither_reached")
    key = (r["study"], r["model"], r["root"])
    checks = {
        "hash": digest == rec["arrays_sha256"],
        "identity": rec["key"] == "|".join((r["model"],r["arm"],r["root"])) and row["initial_state_sha256"] == r["initial_state_sha256"],
        "valid": row["valid"] and r["valid"]=="1",
        "geometry": saved_geometry,
        "initial": not (p[0] or y[0] or row["initial_success"]) and r["position_initial"]==r["yaw_initial"]=="0",
        "hit_indices": [first(a) for a in (p,y,j)] == [r[k] for k in ("first_position_index","first_yaw_index","first_joint_index")],
        "endpoint": success == row["success"] and (not success)==row["timeout"] and cat==r["category"],
        "length": controls==row["steps"]==int(r["controls"]) and len(j)==int(r["saved_states"]),
        "stop": (first(j)==str(controls) and controls<1000) if success else controls==1000,
        "unique": r["arm"] not in pairs[key],
    }
    errors.extend({"receipt":r["receipt"],"check":k} for k,v in checks.items() if not v)
    initial[r["study"],r["root"]].add(start)
    pairs[key][r["arm"]] = cat
    outcomes[" ".join((*key[:2],r["arm"]))][cat] += 1
    stops["first_joint_hit" if success else "horizon"] += 1
for (study,head,root), arms in pairs.items():
    dest = transitions[f"{study} {head}"]
    if arms["baseline_h6"] == "joint_success":
        dest[arms["baseline_h1"]] += 1
checks = {"sample":len(rows)==480 and len(pairs)==160 and len(initial)==80,
          "initial_fields_match":all(len(v)==1 for v in initial.values()),
          "twelve_cells":outcomes==summary["outcomes"],
          "paired_transitions":transitions==summary["h6_success_to_h1"],
          "stopping_counts":stops==summary["stops"]}
errors.extend({"check":k} for k,v in checks.items() if not v)
result = dict(trajectories=len(rows),receipts=len(rows),source_digest=sources.hexdigest(),
              physical_roots=len(initial),head_root_pairs=len(pairs),stops=stops,
              maximum_distance_discrepancy_m=max_dxy_delta, raw_yaw_pairs=raw_yaw_pairs,
              checks=checks, discrepancies=errors, outcomes=outcomes, h6_success_to_h1=transitions)
(here/"raw_audit.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
print(json.dumps({"checks":checks,"discrepancies":len(errors)}))
raise SystemExit(bool(errors))
