"""In-memory scorer checks only. Run with the B prospective directory as argv[1]."""
from copy import deepcopy
from pathlib import Path
import sys
from score_pilot import ROOTS, SEEDS, module, score

directory = Path(sys.argv[1])
policy = module(directory, "pilot_policies")
a,b,c,d = policy.ARMS
rows = []
for i,root in enumerate(ROOTS):
    for j,seed in enumerate(SEEDS):
        for arm in policy.ARMS:
            win = i == 0 or (arm == b and i == j+1)
            controls = 200 if win else 1000
            step = policy.intervention_step(arm,2068111800+i)
            exposure = "NO_INTERVENTION" if arm == a else "DELIVERED"
            charges = dict(resets=1,controls=controls,physics_steps=50*controls,
                           fte_queries=(controls+5)//6+int(arm != a))
            charges.update(native_policy_queries=charges["fte_queries"], teacher_queries=0, teacher_nfe=0, optimizer_updates=0)
            rows.append(dict(root=root,seed=seed,arm=arm,status="SUCCESS" if win else "TIMEOUT",
                             initial_observation_sha256=f"{i:064x}",assigned_step=step,controls=controls,exposure=exposure,seconds=1,charges=charges))

sessions = {root:(10.,20.) for root in ROOTS}
def read(items, budget=sessions):
    return score(items,directory,0,budget)

r = read(rows)
assert r["decision"]=="DESIGN_INDEPENDENT_VALIDATION" and r["direction"]=="RETAIN_HYPOTHESIS"
assert len(r["discordant_physical_roots"])==2
assert read(rows,{})["decision"]=="INCONCLUSIVE"
assert read(rows,{**sessions,ROOTS[1]:(2920,3040)})["decision"]=="CLOSE"
missing = deepcopy(rows)
missing[1] = {**{k:rows[1][k] for k in ("root","seed","arm")}, "status":"TECHNICAL_UNKNOWN"}
x = read(missing)
ab = x["per_seed"][SEEDS[0]]["contrasts"][f"{b} minus {a}"]
assert x["decision"]=="INCONCLUSIVE" and ab["missing_pairs"]==1 and ab["net"]["bounds"]==[0,.125]
harm = deepcopy(rows)
harm[1].update(status="TIMEOUT",controls=1000,charges=deepcopy(rows[-1]["charges"]))
assert read(harm)["harm_stop"] and read(harm)["decision"]=="CLOSE"
ties = deepcopy(rows)
for i,row in enumerate(ties):
    if row["arm"] in (c,d):
        fixed = ties[i-(policy.ARMS.index(row["arm"])-1)]
        row.update(status=fixed["status"],controls=fixed["controls"],charges=fixed["charges"])
x = read(ties)
assert x["timing"]=="CLOSE_SELECTIVITY" and x["direction"]=="CLOSE_PREFERENCE"
for invalid in [rows[:-1], rows+[rows[0]]]:
    try:
        read(invalid)
    except ValueError:
        continue
    raise AssertionError("Invalid grid accepted")
for field in ("teacher_queries","teacher_nfe","optimizer_updates","native_policy_queries"):
    for missing_field in (True,False):
        invalid = deepcopy(rows)
        if missing_field:
            del invalid[0]["charges"][field]
        else:
            invalid[0]["charges"][field] += 1
        try:
            read(invalid)
        except ValueError:
            continue
        raise AssertionError(f"Invalid {field} accepted")
for index,digest in [(0,None),(0,"g"*64),(1,"f"*64),(4,"f"*64)]:
    invalid = deepcopy(rows)
    invalid[index]["initial_observation_sha256"] = digest
    try:
        read(invalid)
    except ValueError:
        continue
    raise AssertionError("Invalid or inconsistent initial digest accepted")
print("Synthetic tests passed; no pilot outcomes read or produced.")
