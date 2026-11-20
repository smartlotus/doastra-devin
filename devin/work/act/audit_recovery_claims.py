#!/usr/bin/env python3
"""Offline audit of the recovery measurement package (DoAstra lane `act`).

Reproduces the published analysis-level claims of
papers/20261031_component_attainment_rss2027 from the vendored compact event
tables only; performs no experiment, provider call or trajectory replay.
The receipt->NPZ sha256 binding and source_digest chain are already covered by
`python3 devin/evidence/verify.py --group recovery`; this audit instead
recomputes the event-table analysis (outcomes, paired transitions, stops,
percentage-point contrasts) and the nine OPENED_CASES suffix rows.

  python3 -B devin/work/act/audit_recovery_claims.py   # writes audit_recovery_claims.json

Exit 0 = PASS. Python 3.11+, stdlib only.
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PAPER = ROOT / "papers/20261031_component_attainment_rss2027"
NUM = PAPER / "numerical"
REV = PAPER / "revision_20261118"
PLANS = ROOT / "plans/20261118_recovery_execution"
OUT = Path(__file__).with_name("audit_recovery_claims.json")

report = {"audit": "offline_recovery_measurement_reproduction", "checks": [], "failures": []}


def check(name, actual, expected, detail=None):
    ok = actual == expected
    entry = {"name": name, "expected": expected, "actual": actual, "ok": ok}
    if detail is not None:
        entry["detail"] = detail
    report["checks"].append(entry)
    if not ok:
        report["failures"].append(name)
    return ok


def load_csv(path):
    with path.open(encoding="utf8", newline="") as fh:
        return list(csv.DictReader(fh))


temporal = load_csv(NUM / "temporal_events.csv")
diffusion = load_csv(NUM / "diffusion_events.csv")
retained = load_csv(NUM / "retained_events.csv")
lost_csv = load_csv(NUM / "lost_successes.csv")
intervals = load_csv(NUM / "paired_intervals.csv")
opened001 = load_csv(PLANS / "OPENED_CASES_001.csv")
opened002 = load_csv(PLANS / "OPENED_CASES_002.csv")

audit = json.loads((REV / "audit.json").read_text(encoding="utf8"))
raw = json.loads((REV / "raw_audit.json").read_text(encoding="utf8"))
reproduced = json.loads((NUM / "REPRODUCED.json").read_text(encoding="utf8"))
external = json.loads((ROOT / "devin/evidence/EXTERNAL_INPUTS.json").read_text(encoding="utf8"))
manuscript = (PAPER / "manuscript.md").read_text(encoding="utf8")
same_state = (PLANS / "SAME_STATE_MEASUREMENT.md").read_text(encoding="utf8")

PRIMARY_STUDIES = {"F3", "Step4"}
primary = [r for r in temporal if r["study"] in PRIMARY_STUDIES]

# ---- A. primary 480-row partition ----
check("primary rows", len(primary), 480)
check("audit records", audit["records"], 480)
check("raw trajectories", raw["trajectories"], 480)
check("raw receipts", raw["receipts"], 480)
check("physical roots", len({(r["study"], r["root"]) for r in primary}), raw["physical_roots"])
check("physical roots == 80", raw["physical_roots"], 80)
check("head-root pairs", len({(r["study"], r["model"], r["root"]) for r in primary}),
      raw["head_root_pairs"])
check("head-root pairs == 160", raw["head_root_pairs"], 160)
check("unique receipts", len({r["receipt"] for r in primary}), 480)
check("unique trajectories", len({r["trajectory"] for r in primary}), 480)
check("unique episode cells", len({(r["study"], r["model"], r["root"], r["arm"]) for r in primary}),
      480)
check("cell grid", sorted(Counter((r["study"], r["model"], r["arm"]) for r in primary).values()),
      [40] * 12)
check("study grid", dict(Counter(r["study"] for r in primary)), {"F3": 240, "Step4": 240})
check("arm set", sorted({r["arm"] for r in primary}),
      ["baseline_h1", "baseline_h6", "baseline_te"])
check("model set", sorted({r["model"] for r in primary}), ["6101", "6102"])
check("recovery entries in EXTERNAL_INPUTS",
      sum(1 for f in external["files"] if f["group"] == "recovery"), 480,
      detail="count binding only; sha256 chain is covered by devin/evidence/verify.py --group recovery")
check("all primary valid", all(r["valid"] == "1" for r in primary), True)
check("all primary non-initial", all(r["initial_success"] == "0" for r in primary), True)

# ---- B. outcome table and stops ----
outcome_recomputed = {}
for r in primary:
    key = f"{r['study']} {r['model']} {r['arm']}"
    outcome_recomputed.setdefault(key, Counter())[r["category"]] += 1
outcome_recomputed = {k: dict(v) for k, v in outcome_recomputed.items()}
check("12-cell outcome table", outcome_recomputed, audit["outcomes"])
check("audit outcomes == raw outcomes", audit["outcomes"], raw["outcomes"])

totals = Counter()
for v in outcome_recomputed.values():
    totals.update(v)
check("category name set", sorted(audit["categories"]), sorted(totals))
check("totals arithmetic", dict(totals),
      {"neither_reached": 257, "yaw_only": 49, "position_only": 33,
       "both_unsynchronized": 12, "joint_success": 129})
check("initially_met", audit["initially_met"], 0)
check("all rows initially unmet",
      all(r["position_initial"] == "0" and r["yaw_initial"] == "0"
          and r["both_initially_unsatisfied"] == "1" for r in primary), True)
stops = {"first_joint_hit": sum(1 for r in primary if r["category"] == "joint_success"),
         "horizon": sum(1 for r in primary if r["category"] != "joint_success")}
check("stops recomputed", stops, raw["stops"])
check("non-joint rows reach horizon 1000",
      all(r["controls"] == "1000" for r in primary if r["category"] != "joint_success"), True)
check("max distance discrepancy", raw["maximum_distance_discrepancy_m"],
      2.7755575615628914e-17)
check("raw yaw pairs", raw["raw_yaw_pairs"], 0)
check("discrepancies empty", raw["discrepancies"], [])
check("raw verifier flags", raw["checks"],
      {"sample": True, "initial_fields_match": True, "twelve_cells": True,
       "paired_transitions": True, "stopping_counts": True})

# ---- C. paired h6 -> h1 transitions ----
by_cell_root = {}
for r in primary:
    by_cell_root[(r["study"], r["model"], r["root"], r["condition"], r["arm"])] = r


def paired_lost_gained(study, model, cand_arm, ref_arm):
    """Return (h1 outcomes of reference-success pairs, gained count).

    Matches audit.json's h6_success_to_h1 shape: for every (root, condition)
    pair where the reference arm reached joint success, the candidate arm's
    outcome category — joint_success included — is counted.
    """
    outcomes, gained = Counter(), 0
    for (s, m, root, cond, arm), row in by_cell_root.items():
        if (s, m, arm) != (study, model, cand_arm):
            continue
        ref = by_cell_root[(s, m, root, cond, ref_arm)]
        ref_js = ref["category"] == "joint_success"
        cand_js = row["category"] == "joint_success"
        if ref_js:
            outcomes[row["category"]] += 1
        if cand_js and not ref_js:
            gained += 1
    return dict(outcomes), gained


h6toh1 = {}
lost_total, neither_lost = 0, 0
for study in ("F3", "Step4"):
    for model in ("6101", "6102"):
        outcomes, _ = paired_lost_gained(study, model, "baseline_h1", "baseline_h6")
        h6toh1[f"{study} {model}"] = outcomes
        lost_total += sum(outcomes.values()) - outcomes.get("joint_success", 0)
        neither_lost += outcomes.get("neither_reached", 0)
check("h6_success_to_h1 recomputed", h6toh1, audit["h6_success_to_h1"])
check("h6->h1 losses per cell",
      {k: sum(v.values()) - v.get("joint_success", 0) for k, v in h6toh1.items()},
      {"F3 6101": 16, "F3 6102": 17, "Step4 6101": 18, "Step4 6102": 0})
check("lost neither per cell", {k: v.get("neither_reached", 0) for k, v in h6toh1.items()},
      {"F3 6101": 10, "F3 6102": 12, "Step4 6101": 13, "Step4 6102": 0})
check("total lost successes", lost_total, 51)
check("lost reaching neither", neither_lost, 35)
check("losses attaining both separately (both_unsync)",
      {k: v.get("both_unsynchronized", 0) for k, v in h6toh1.items()},
      {"F3 6101": 0, "F3 6102": 0, "Step4 6101": 1, "Step4 6102": 0})

gains = {}
for study in ("F3", "Step4"):
    for model in ("6101", "6102"):
        _, g = paired_lost_gained(study, model, "baseline_h1", "baseline_h6")
        gains[f"{study} {model}"] = g
check("h6->h1 gains", gains, {"F3 6101": 1, "F3 6102": 2, "Step4 6101": 3, "Step4 6102": 0})
check("total gains", sum(gains.values()), 6)

# ---- D. lost_successes.csv full recomputation ----
lost_rows_ok = True
lost_row_detail = []
for row in lost_csv:
    outcomes, gained = paired_lost_gained(row["study"], row["model"],
                                        row["candidate"], row["reference"])
    lost = sum(outcomes.values()) - outcomes.get("joint_success", 0)
    ref_key = (row["study"], row["model"], row["reference"])
    ref_js = sum(1 for (s, m, r, c, a), rr in by_cell_root.items()
                 if (s, m, a) == ref_key and rr["category"] == "joint_success")
    cand_js = sum(1 for (s, m, r, c, a), rr in by_cell_root.items()
                  if (s, m, a) == (row["study"], row["model"], row["candidate"])
                  and rr["category"] == "joint_success")
    expected = {"lost": lost, "gained": gained,
                "net_success_count": cand_js - ref_js}
    expected.update({c: outcomes.get(c, 0) for c in
                     ("neither_reached", "position_only", "yaw_only", "both_unsynchronized")})
    actual = {"lost": int(row["lost"]), "gained": int(row["gained"]),
              "net_success_count": int(row["net_success_count"]),
              "neither_reached": int(row["neither_reached"]),
              "position_only": int(row["position_only"]),
              "yaw_only": int(row["yaw_only"]),
              "both_unsynchronized": int(row["both_unsynchronized"])}
    if actual != expected:
        lost_rows_ok = False
        lost_row_detail.append({"row": dict(row), "recomputed": expected})
check("lost_successes.csv rows", len(lost_csv) if lost_rows_ok else lost_row_detail,
      len(lost_csv), detail="all transition rows recomputed from temporal_events.csv")

# ---- E. paired_intervals.csv differences ----
METRIC_FNS = {
    "joint_success": lambda r: r["category"] == "joint_success",
    "position_ever": lambda r: r["position_ever"] == "1",
    "yaw_ever": lambda r: r["yaw_ever"] == "1",
    "missing_marginal": lambda r: r["both_ever"] == "0",
    "both_unsynchronized": lambda r: r["category"] == "both_unsynchronized",
}
int_ok, int_bad = True, []
for row in intervals:
    fn = METRIC_FNS[row["metric"]]
    cand_n = sum(1 for (s, m, r, c, a), rr in by_cell_root.items()
                 if (s, m, a) == (row["study"], row["model"], row["candidate"]) and fn(rr))
    ref_n = sum(1 for (s, m, r, c, a), rr in by_cell_root.items()
                if (s, m, a) == (row["study"], row["model"], row["reference"]) and fn(rr))
    diff = (cand_n - ref_n) / 40 * 100
    if abs(diff - float(row["difference_pp"])) > 1e-9:
        int_ok = False
        int_bad.append(row["study"] + " " + row["model"] + " " + row["metric"])
check("paired interval difference_pp", int_ok, True,
      detail="ci bounds and draws are bootstrap artifacts; point differences recomputed" if int_ok else int_bad)
check("interval root_clusters all 40",
      all(row["root_clusters"] == "40" for row in intervals), True)
check("interval bounds bracket point estimates",
      all(float(r["ci95_low_pp"]) <= float(r["difference_pp"]) <= float(r["ci95_high_pp"])
          for r in intervals), True)

# ---- F. manuscript pp arithmetic ----
def cell(study, model, arm):
    return Counter(r["category"] for r in primary
                   if (r["study"], r["model"], r["arm"]) == (study, model, arm))


def missing(c):
    return c["neither_reached"] + c["position_only"] + c["yaw_only"]


NONFLOOR = [("F3", "6101"), ("F3", "6102"), ("Step4", "6101")]
h1_minus_h6 = [round((cell(s, m, "baseline_h1")["joint_success"]
                      - cell(s, m, "baseline_h6")["joint_success"]) / 40 * 100, 2)
               for s, m in NONFLOOR]
check("H1-H6 pp", h1_minus_h6, [-37.5, -37.5, -37.5])
check("Step4 6102 floor", [cell("Step4", "6102", a)["joint_success"]
                           for a in ("baseline_h1", "baseline_h6", "baseline_te")],
      [0, 0, 0])
missing_up = [round((missing(cell(s, m, "baseline_h1"))
                     - missing(cell(s, m, "baseline_h6"))) / 40 * 100, 2)
              for s, m in NONFLOOR]
check("missing-component increase pp", missing_up, [40.0, 40.0, 45.0])
async_change = [round((cell(s, m, "baseline_h1")["both_unsynchronized"]
                       - cell(s, m, "baseline_h6")["both_unsynchronized"]) / 40 * 100, 2)
                for s, m in NONFLOOR]
check("async failure decrease pp", async_change, [-2.5, -2.5, -7.5])
check("async counts h6->h1",
      [(cell(s, m, "baseline_h6")["both_unsynchronized"],
        cell(s, m, "baseline_h1")["both_unsynchronized"]) for s, m in NONFLOOR],
      [(2, 1), (1, 0), (4, 1)])
te_minus_h1 = [round((cell(s, m, "baseline_te")["joint_success"]
                      - cell(s, m, "baseline_h1")["joint_success"]) / 40 * 100, 2)
               for s, m in NONFLOOR]
check("TE-H1 pp", te_minus_h1, [37.5, 37.5, 30.0])
missing_down = [round((missing(cell(s, m, "baseline_h1"))
                       - missing(cell(s, m, "baseline_te"))) / 40 * 100, 2)
                for s, m in NONFLOOR]
check("TE missing-component decrease pp", missing_down, [35.0, 42.5, 30.0])
check("Step4 6101 TE 17/40 vs H6 20/40",
      (cell("Step4", "6101", "baseline_te")["joint_success"],
       cell("Step4", "6101", "baseline_h6")["joint_success"]), (17, 20))
check("global 59 h6 successes",
      sum(cell(s, m, "baseline_h6")["joint_success"] for s in ("F3", "Step4")
          for m in ("6101", "6102")), 59)

# ---- G. nine OPENED_CASES suffix rows ----
check("002 rows", len(opened002), 9)
check("002 roots x arms",
      sorted({(r["root"], r["arm"]) for r in opened002}),
      sorted([(r, a) for r in ("mr-r06", "mr-r07", "mr-r08")
              for a in ("ORIGINAL", "SIBLING_BLOCK", "OPPOSITE_DELTA")]))
by_arm = {}
for r in opened002:
    by_arm.setdefault(r["arm"], {})[r["root"]] = r
check("ORIGINAL all TIMEOUT@1000",
      all(r["endpoint"] == "TIMEOUT" and r["terminal_control"] == "1000"
          for r in by_arm["ORIGINAL"].values()), True)
check("SIBLING all SUCCESS",
      [by_arm["SIBLING_BLOCK"][r]["terminal_control"]
       for r in ("mr-r06", "mr-r07", "mr-r08")], ["412", "258", "294"])
check("OPPOSITE endpoints",
      [(by_arm["OPPOSITE_DELTA"][r]["endpoint"], by_arm["OPPOSITE_DELTA"][r]["terminal_control"])
       for r in ("mr-r06", "mr-r07", "mr-r08")],
      [("TIMEOUT", "1000"), ("TIMEOUT", "1000"), ("SUCCESS", "169")])
check("cut+6 == handback",
      all(int(r["cut"]) + 6 == int(r["handback"]) for r in opened002), True)
check("remaining == 1000 - handback",
      all(int(r["remaining_controls_to_deadline"]) == 1000 - int(r["handback"])
          for r in opened002), True)
check("remaining values", sorted({r["remaining_controls_to_deadline"] for r in opened002}),
      ["838", "862", "868"])
key001 = {(r["root"], r["arm"]): r for r in opened001}
prefix_fields = ("cut", "handback", "position_mm", "absolute_yaw_deg",
                 "cpu_prefix_file_sha256")
identical = sum(1 for k, r in key001.items()
                if all(r[f] == by_arm.get(k[1], {}).get(k[0], {}).get(f)
                       for f in prefix_fields))
check("001 prefix fields identical in all 9 of 002", identical, 9)
full_identical = sum(1 for k, r in key001.items()
                     if all(r[f] == by_arm.get(k[1], {}).get(k[0], {}).get(f)
                            for f in r))
check("001 non-reflected rows fully identical", full_identical, 6,
      detail="OPPOSITE_DELTA rows gain endpoint/terminal_control/archive_sha256 in 002")
check("001 reflected arm awaiting",
      sum(1 for r in opened001 if r["arm"] == "OPPOSITE_DELTA"
          and "AWAITING" in r["endpoint"]), 3)
check("same-state success counts text", "0/3" in same_state and "3/3" in same_state
      and "1/3" in same_state, True)
check("suffix handback values in SAME_STATE_MEASUREMENT.md",
      all(r["handback"] in same_state for r in opened002), True)

# ---- H. secondary strata ----
check("temporal total rows", len(temporal), 2220)
check("study census", dict(Counter(r["study"] for r in temporal)),
      {"spatial_scan": 1520, "F3": 240, "Step4": 240, "F4": 200, "D1a": 20})
scan = [r for r in temporal if r["study"] == "spatial_scan"]
check("scan grid 2x38x20", (len({r["model"] for r in scan}),
                            len({r["condition"] for r in scan}),
                            len({r["root"] for r in scan})), (2, 38, 20))
check("scan 4 initial excluded",
      sum(1 for r in scan if r["initial_success"] == "1" and r["valid"] == "0"), 4)
d1a = [r for r in temporal if r["study"] == "D1a"]
check("D1a rows", len(d1a), 20)
check("D1a categories", dict(Counter(r["category"] for r in d1a)),
      {"yaw_only": 8, "joint_success": 6, "both_unsynchronized": 6})
check("D1a yaw/position attainment",
      (sum(int(r["yaw_ever"]) for r in d1a), sum(int(r["position_ever"]) for r in d1a)),
      (20, 12))
check("retained grid", (len(retained), len({r["model"] for r in retained})), (1000, 10))
ret_td = {m: (sum(1 for r in retained if r["model"] == m and r["category"] == "temporal_discordance"),
              sum(1 for r in retained if r["model"] == m and r["category"] != "joint_success"))
          for m in ("fte_6101", "fte_6102", "act_7101", "act_7102", "teacher")}
check("retained async/failures", ret_td,
      {"fte_6101": (2, 50), "fte_6102": (3, 59), "act_7101": (8, 66),
       "act_7102": (3, 67), "teacher": (4, 29)})
check("retained all initially unmet",
      all(r["initial_position_met"] == "0" and r["initial_yaw_met"] == "0" for r in retained),
      True)
dif = {u: [r for r in diffusion if r["updates"] == u] for u in ("1000", "4000")}
check("diffusion per-recipe valid", {u: len(v) for u, v in dif.items()},
      {"1000": 592, "4000": 592})
check("diffusion initial strata per recipe",
      {u: (sum(int(r["initial_position"]) for r in v),
           sum(int(r["initial_yaw"]) for r in v),
           sum(int(r["both_initially_unsatisfied"]) for r in v)) for u, v in dif.items()},
      {"1000": (40, 64, 488), "4000": (40, 64, 488)})


def dif_stats(rows):
    fails = [r for r in rows if r["success"] == "0"]
    unmet = [r for r in fails if r["both_initially_unsatisfied"] == "1"]
    async_all = sum(1 for r in fails if r["category"] == "both_unsynchronized")
    async_unmet = sum(1 for r in unmet if r["category"] == "both_unsynchronized")
    missing_unmet = sum(1 for r in unmet if r["category"] != "both_unsynchronized")
    return len(fails), async_all, len(unmet), async_unmet, missing_unmet


check("diffusion short recipe", dif_stats(dif["1000"]), (573, 64, 479, 22, 457))
check("diffusion long recipe", dif_stats(dif["4000"]), (513, 87, 442, 57, 385))

# ---- I. REPRODUCED.json and manuscript text ----
valid_nonf4 = sum(1 for r in temporal if r["study"] != "F4" and r["valid"] == "1")
check("REPRODUCED valid_records", reproduced["valid_records"],
      valid_nonf4 + len(retained) + len(diffusion))
check("REPRODUCED valid_records == 4200", valid_nonf4 + len(retained) + len(diffusion), 4200)
check("REPRODUCED primary", reproduced["primary_episodes"], 480)
check("REPRODUCED lost/neither",
      (reproduced["lost_successes"], reproduced["neither_among_lost"]), (51, 35))
contrast_recomputed = []
for s, m in [("F3", "6101"), ("F3", "6102"), ("Step4", "6101"), ("Step4", "6102")]:
    lost, _ = paired_lost_gained(s, m, "baseline_h1", "baseline_h6")
    h6, h1 = cell(s, m, "baseline_h6")["joint_success"], cell(s, m, "baseline_h1")["joint_success"]
    contrast_recomputed.append({"study": s, "model": m, "h6_success": h6, "h1_success": h1,
                                "difference_pp": (h1 - h6) / 40 * 100,
                                "lost": sum(lost.values()) - lost.get("joint_success", 0),
                                "lost_categories": {k: v for k, v in lost.items()
                                                    if k != "joint_success"}})
contr_stored = [{k: c[k] for k in ("study", "model", "h6_success", "h1_success",
                                   "difference_pp", "lost", "lost_categories")}
                for c in reproduced["contrasts"]]
check("REPRODUCED contrasts", contrast_recomputed, contr_stored)

text_claims = ["16, 17 and 18", "1, 2 and 3", "10/16, 12/17 and 13/18",
               "35 of 51", "-37.5", "40, 40 and 45", "37.5, 37.5 and 30",
               "35, 42.5 and 30", "17/40 versus H6 20/40", "592 valid records",
               "64/573", "22/479", "87/513", "57/442", "457/479", "385/442",
               "2/50 and 3/59", "8/66 and 3/67", "4/29"]
check("manuscript text claims present", [c for c in text_claims if c not in manuscript], [])

# ---- summary ----
report["summary"] = {
    "primary_rows": len(primary), "outcome_cells": len(outcome_recomputed),
    "checks": len(report["checks"]), "failures": len(report["failures"]),
}
OUT.write_text(json.dumps(report, indent=2), encoding="utf8")
print(json.dumps(report["summary"]))
for f in report["failures"]:
    print("FAIL:", f)
sys.exit(1 if report["failures"] else 0)
