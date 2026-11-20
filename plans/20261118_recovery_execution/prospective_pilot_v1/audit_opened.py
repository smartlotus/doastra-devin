"""Run on opened development material only. Supply the project root as argv[1]."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

root = Path(sys.argv[1])
stage = root / ".runtime/ab_b_local_20261110/bottleneck_inputs_001"
near = root / ".runtime/ops_ab_b_bottleneck/reports/ab_b/B02b/near_goal_intervention"

def read(path):
    return json.loads(path.read_bytes())

def center(frame):
    r, g, b = frame.transpose(2, 0, 1)
    mask = (r > 190) & (g > 80) & (g < 175) & (b < 55)
    y, x = np.nonzero(mask)
    return np.array([x.mean(), y.mean()]) if len(x) >= 30 else np.full(2, np.nan)

def rule(t, top, side, joints, actions):
    motion = [np.linalg.norm(v[t]-v[t-6]) for v in (top, side)]
    travel = np.linalg.norm(np.diff(actions[t-6:t], axis=0), axis=1).sum()
    valid = bool(np.isfinite(motion).all() and np.isfinite(joints[t-6:t+1]).all())
    return valid, bool(valid and max(motion) <= 2 and travel >= .010), motion

pins = read(stage / "STAGING.json")["files"]
files = sorted((stage / "staging").glob("*.npz"))
assert len(files) == 28
episodes, windows = [], []
for file in files:
    assert hashlib.sha256(file.read_bytes()).hexdigest() == pins[file.name]["sha256"]
    with np.load(file) as z:
        features = [np.array([center(f) for f in z[k]]) for k in ("cam_top","cam_side")]
        features += [z["joint_state"], z["action_xy"]]
        xy, initial = z["block_xy"], float(z["dxy"][0])
    earliest = None
    for t in range(6,len(xy),6):
        valid, fires, motion = rule(t,*features)
        prefix = [v[:t+1].copy() for v in features]
        prefix[-1] = prefix[-1][:t]
        short = rule(t,*prefix)
        assert (valid,fires) == short[:2] and np.array_equal(motion,short[2],equal_nan=True)
        if fires and earliest is None:
            earliest = t
        distance = float(np.linalg.norm(xy[t]-xy[t-6]))
        lagged = float(np.linalg.norm(xy[t-1]-xy[t-7])) if t>=7 else None
        windows.append((valid, fires, distance, lagged, max(motion)))
    episodes.append(dict(file=file.name,first=earliest,initial_in_band=initial<=.015))
validrows=[r for r in windows if r[0]]
hits=[r for r in validrows if r[1]]
def corr(i):
    pairs=[(r[4],r[i]) for r in validrows if r[i] is not None]
    return float(np.corrcoef(np.array(pairs).T)[0,1])
fixed=read(near/"ACTION_TRIGGER_READOUT_001.json")["fixed_rows"]
audit=read(near/"AUDIT_001.json")
cost=audit["active_seconds"]/audit["counts"]["controls"]
prefix=read(near/"CPU_PREFIX_NATIVE_RESULT_001.json")["trials"]
action_checks=0
for case in sorted({t["case"] for t in prefix}):
    arms={t["arm"]:np.array([c["action"] for c in t["controls"]]) for t in prefix if t["case"]==case}
    for length in range(1,7):
        a,b=arms["ORIGINAL"],arms["SIBLING_BLOCK"]
        assert np.array_equal((2*a-b)[:length],2*a[:length]-b[:length])
        assert np.allclose((2*a-b)[:length],arms["OPPOSITE_DELTA"][:length],atol=1e-7,rtol=0)
        action_checks+=1
result=dict(episodes=episodes,windows=len(windows),valid=len(validrows),fires=len(hits),
    true_motion_le_2mm_when_firing=sum(r[2]<=.002 for r in hits),
    corr_motion=corr(2),corr_motion_lag1=corr(3),action_prefix_checks=action_checks,
    fixed_coverage=sum(r["controls"]>120 for r in fixed),fixed_total=len(fixed),
    seconds_per_control=cost,planning=[dict(roots=n,half_width_pp=[round(196*(q/n)**.5,1) for q in (.1,.2,.4)],
    controls=8000*n,queries=1342*n,active_seconds=n*int(np.ceil(360+8000*cost*1.2)),lease_seconds=8*n*380)
    for n in (8,16,32,64,128)])
print(json.dumps(result,indent=2))


