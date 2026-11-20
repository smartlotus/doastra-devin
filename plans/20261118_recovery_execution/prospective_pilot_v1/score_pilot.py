"""Offline readout for pilot_episode *_RESULT.json files.

Use independently audited inputs. B-line audit_pilot_matrix.verify_trace and
the matrix auditor bind the raw trace, sealed physical root and charged ledger.
This readout verifies the result-level digests and counters before scoring.
"""
import argparse
from collections import Counter
import importlib.util
import itertools
import json
import math
import re
from pathlib import Path

ROOTS = [f"feasibility-{i:03d}" for i in range(1, 9)]
SEEDS = (954111001, 954111002)
CAPS = dict(controls=8000, physics_steps=400000, resets=8, fte_queries=1342, native_policy_queries=1342,
            teacher_queries=0, teacher_nfe=0, optimizer_updates=0)
OUTCOME = {"SUCCESS": True, "TIMEOUT": False, "TECHNICAL_UNKNOWN": None, "ACTION_OUT_OF_ENVELOPE": None}
ATTEMPT = {"DELIVERED", "REFUSED_NONFINITE_SIBLING", "REFUSED_OUTSIDE_ENVELOPE_OR_NONFINITE"}


def module(directory, name):
    spec = importlib.util.spec_from_file_location(name, directory / (name + ".py"))
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def score(rows, directory, reflected, sessions):
    paired = module(directory, "pilot_paired")
    policy = module(directory, "pilot_policies")
    arms = tuple(policy.ARMS)
    if reflected not in range(4):
        raise ValueError("Expected audited reflected success count in 0..3")
    if reflected == 3 and arms[-1] == "fixed_reflected":
        raise ValueError("3/3 requires a frozen cheap-perturbation policy and its actual results")
    keys = set(itertools.product(ROOTS, SEEDS, arms))
    records = {}
    starts = {}
    costs = {root: Counter() for root in ROOTS}
    unknown_cost = False
    for row in rows:
        root, seed, arm = key = tuple(row[k] for k in ("root", "seed", "arm"))
        if key not in keys or key in records:
            raise ValueError(f"Duplicate or unregistered key {key}")
        result = OUTCOME[row["status"]]
        digest = row.get("initial_observation_sha256")
        if digest is not None or result is not None:
            if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
                raise ValueError(f"Invalid initial observation digest for {key}")
            if starts.setdefault(root,digest) != digest:
                raise ValueError(f"Initial observations differ across paired arms or heads for {root}")
        step = policy.intervention_step(arm, 2068111800 + ROOTS.index(root))
        if row.get("assigned_step", step) != step:
            raise ValueError(f"Assigned boundary differs for {key}")
        exposure = row.get("exposure")
        if exposure is not None and exposure not in ATTEMPT | {"NOT_REACHED","NO_INTERVENTION"}:
            raise ValueError(f"Unknown exposure for {key}")
        if result is not None:
            controls = row["controls"]
            if type(controls) is not int or not 0 <= controls <= 1000 or (not result and controls != 1000):
                raise ValueError(f"Invalid terminal control for {key}")
            expected = {"NO_INTERVENTION"} if step is None else ATTEMPT if controls > step else {"NOT_REACHED"}
            if exposure not in expected or "assigned_step" not in row:
                raise ValueError(f"Inconsistent completed exposure for {key}")
        charges = row.get("charges")
        if charges is None or row.get("seconds") is None:
            if result is not None:
                raise ValueError(f"Missing completed costs for {key}")
            unknown_cost = True
        if charges is not None:
            if charges.keys() != CAPS.keys() or any(type(v) is not int or v < 0 for v in charges.values()):
                raise ValueError(f"Invalid ledger for {key}")
            if any(charges[k] for k in ("teacher_queries","teacher_nfe","optimizer_updates")):
                raise ValueError(f"Forbidden resources charged for {key}")
            if charges["native_policy_queries"] != charges["fte_queries"]:
                raise ValueError(f"Native/FTE query counts disagree for {key}")
            if result is not None:
                extra = int(exposure in ATTEMPT and (arm != arms[-1] or reflected < 3))
                expected_charges = dict(controls=controls, physics_steps=50*controls, resets=1,
                                        fte_queries=(controls+5)//6+extra)
                if any(charges[k] != v for k,v in expected_charges.items()):
                    raise ValueError(f"Completed episode and ledger disagree for {key}")
            costs[root].update(charges)
        if row.get("seconds") is not None:
            if not math.isfinite(row["seconds"]) or row["seconds"] < 0:
                raise ValueError(f"Invalid elapsed seconds for {key}")
            costs[root]["episode_seconds"] += row["seconds"]
        records[key] = row
    if records.keys() != keys:
        raise ValueError("Supply all 64 assigned keys, including explicit TECHNICAL_UNKNOWN entries")

    over = []
    for root, totals in costs.items():
        over.extend((root,k) for k,cap in CAPS.items() if totals[k] > cap)
        if totals["episode_seconds"] > 2918:
            over.append((root,"episode_seconds"))
        if root in sessions:
            active, lease = sessions[root]
            if not all(math.isfinite(x) and x >= 0 for x in (active,lease)) or active > lease or active + .001 < totals["episode_seconds"]:
                raise ValueError(f"Inconsistent measured session times for {root}")
            if active > 2918 or lease > 3040:
                over.append((root,"session_seconds"))
    if set(sessions) - set(ROOTS):
        raise ValueError("Unregistered session")

    summaries = {}
    primary = []
    discordant_roots = set()
    for seed in SEEDS:
        data = {}
        vectors = {arm:[OUTCOME[records[root,seed,arm]["status"]] for root in ROOTS] for arm in arms}
        for left,right in itertools.combinations(arms,2):
            data[f"{right} minus {left}"] = paired.paired(list(zip(vectors[left],vectors[right])))
        arm_data = {}
        for arm in arms:
            receipts = [records[root,seed,arm] for root in ROOTS]
            triggered = [r.get("exposure") in ATTEMPT for r in receipts]
            by_baseline = {}
            for flag,label in [(True,"success"),(False,"failure")]:
                subset = [i for i,b in enumerate(vectors[arms[0]]) if b is flag]
                by_baseline[label] = dict(attempted=sum(triggered[i] for i in subset), known_baselines=len(subset))
            arm_data[arm] = dict(sibling_queries_from_attempts=(sum(triggered) if arm != arms[-1] or reflected < 3 else 0), attempted=sum(triggered), planned=8, by_baseline=by_baseline,
                                 exposures=dict(Counter(r.get("exposure") or "UNKNOWN" for r in receipts)),
                                 observed_seconds=sum(r.get("seconds") or 0 for r in receipts),
                                 observed_fte=sum((r.get("charges") or {}).get("fte_queries",0) for r in receipts))
        a,b,c,d = arms
        for arm in arms:
            for metric in ("observed_seconds","observed_fte"):
                arm_data[arm][metric+"_minus_original"] = arm_data[arm][metric]-arm_data[a][metric]
        ab = data[f"{b} minus {a}"]
        discordant_roots.update(root for root,x,y in zip(ROOTS,vectors[a],vectors[b]) if None not in (x,y) and x!=y)
        summaries[seed] = dict(contrasts=data, exposure_and_cost=arm_data)
        primary.append((ab,arm_data[b]["by_baseline"]))

    def bounds(report, metric):
        if report["complete"]:
            v = report[metric]
            return None if v is None else (v,v)
        return report[metric]["bounds"]

    def net_ranges(right,left):
        return [bounds(s["contrasts"][f"{right} minus {left}"],"net") for s in summaries.values()]

    harm_stop = any((bounds(ab,"harm") or (0,))[0] > .1 and
                    (ab["complete"] or not ab["harm"]["undefined_possible"]) for ab,_ in primary)
    timing = net_ranges(c,b)
    direction = net_ranges(d,b)
    timing_close = all(lo >= 0 for lo,hi in timing)
    d_close = all(lo >= 0 for lo,hi in direction)
    # Retain direction only if the sibling adds no losses relative to original.
    direction_supported = all(hi <= -.125 for lo,hi in direction) and all(
        ab["complete"] and ab["table"]["10"]==0 for ab,_ in primary)
    complete = all(OUTCOME[r["status"]] is not None for r in records.values())
    qualify = complete and len(discordant_roots)>=2 and all(
        ab["net"]>=.125 and ab["table"]["10"]==0 and
        all(x["attempted"]>0 for x in exposure.values()) for ab,exposure in primary)
    decision = "CLOSE" if over or harm_stop else "INCONCLUSIVE"
    if decision != "CLOSE" and qualify and not unknown_cost and len(sessions)==8 and not timing_close and not d_close:
        decision = "DESIGN_INDEPENDENT_VALIDATION"
    totals = Counter()
    for values in costs.values():
        totals.update(values)
    return dict(decision=decision, harm_stop=harm_stop, exceeded_caps=over,
                observed_total_cost=totals, eight_root_caps={k:8*v for k,v in CAPS.items()},
                observed_active_seconds=sum(x[0] for x in sessions.values()),
                observed_lease_seconds=sum(x[1] for x in sessions.values()),
                measured_sessions=len(sessions), active_cap_seconds=23344, lease_cap_seconds=24320,
                timing="CLOSE_SELECTIVITY" if timing_close else "UNRESOLVED",
                direction="CLOSE_PREFERENCE" if d_close else "RETAIN_HYPOTHESIS" if direction_supported and reflected<3 else "UNRESOLVED",
                discordant_physical_roots=sorted(discordant_roots), per_seed=summaries,
                observed_costs=costs, session_active_lease_seconds=sessions, charges_incomplete=unknown_cost,
                rows=[records[key] for key in sorted(records)], reflected_successes=reflected)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prospective", type=Path, help="B prospective directory containing pilot_paired.py and pilot_policies.py")
    p.add_argument("results", type=Path, help="Original result directory; recursively reads *_RESULT.json")
    p.add_argument("--reflected-successes",type=int,required=True)
    p.add_argument("--session",nargs=3,action="append",default=[],metavar=("ROOT","ACTIVE_S","LEASE_S"))
    args = p.parse_args()
    sessions = {root:(float(active),float(lease)) for root,active,lease in args.session}
    if len(sessions)!=len(args.session):
        p.error("Duplicate session")
    rows = [json.loads(f.read_text(encoding="utf-8-sig")) for f in args.results.rglob("*_RESULT.json")]
    print(json.dumps(score(rows,args.prospective,args.reflected_successes,sessions),allow_nan=False,indent=2))


if __name__=="__main__":
    main()
