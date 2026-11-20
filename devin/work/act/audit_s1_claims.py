#!/usr/bin/env python3
"""Offline audit of the S1 manuscript's source_audit.json claims (DoAstra lane `act`).

Reproduces the archived S1 evidence arithmetic from the vendored compact
tables only; performs no experiment, provider call or trace replay.

  python3 -B devin/work/act/audit_s1_claims.py   # writes audit_s1_claims.json

Exit 0 = PASS. Python 3.11+, stdlib only.
"""
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PAPER = ROOT / "papers/20260922_nature_structure"
EV = PAPER / "evidence"
TAB = PAPER / "tables"
OUT = Path(__file__).with_name("audit_s1_claims.json")

report = {"audit": "offline_s1_source_audit_reproduction", "checks": [], "failures": []}


def check(name, actual, expected, detail=None):
    ok = actual == expected
    entry = {"name": name, "expected": expected, "actual": actual, "ok": ok}
    if detail is not None:
        entry["detail"] = detail
    report["checks"].append(entry)
    if not ok:
        report["failures"].append(name)
    return ok


def load_csv(name):
    with (TAB / name).open(encoding="utf8", newline="") as fh:
        return list(csv.DictReader(fh))


audit = json.loads((EV / "source_audit.json").read_text(encoding="utf8"))
quoted = json.loads((EV / "quoted_values.json").read_text(encoding="utf8"))
verification = json.loads((EV / "verification.json").read_text(encoding="utf8"))

# ---- A. source_audit.json structure and totals ----
nodes = audit["nodes"]
node_by_path = {n["node"]: n for n in nodes}
check("nodes are unique", len({n["node"] for n in nodes}), len(nodes))
check("node count", len(nodes), 18)
check("input_hashes count", len(audit["input_hashes"]), 55,
      detail="original Windows run-path hashes; original files are not vendored, so identity is count+shape only")
check("input hash shape", all(len(v) == 64 for v in audit["input_hashes"].values()), True)
check("record bundle hash shape",
      all(len(n["record_bundle_sha256"]) == 64 for n in nodes), True)

groups = {"local": [n for n in nodes if n["node"].endswith("local_confirmation")],
          "student": [n for n in nodes if "\\eval_" in n["node"] and "student_campaign" in n["node"]],
          "diffusion": [n for n in nodes if "n8b_replicate" in n["node"]]}
check("group sizes", {k: len(v) for k, v in groups.items()},
      {"local": 1, "student": 9, "diffusion": 8})
tot = {k: sum(n[f] for n in nodes) for k, f in
       (("records", "records"), ("valid", "valid"), ("successes", "successes"))}
check("total records", tot["records"], 25000 + 500)
check("total valid", tot["valid"], 25196)
check("total successes", tot["successes"], 4290)
for name, exp in (("local", (900, 900, 468)), ("student", (23400, 23112, 3724)),
                  ("diffusion", (1200, 1184, 98))):
    sub = groups[name]
    check(f"{name} records/valid/successes",
          [sum(n[f] for n in sub) for f in ("records", "valid", "successes")],
          list(exp))
check("verification record_count matches recomputed",
      verification["record_count"], tot["records"])
check("verification source_files_checked matches input_hashes",
      verification["source_files_checked"], len(audit["input_hashes"]))
check("quantitative_template_fields equals quoted_values entries",
      verification["quantitative_template_fields"], len(quoted))

# ---- B. student_records.csv reproduction ----
rec = load_csv("student_records.csv")
check("student_records rows", len(rec), 23400)
valid = [r for r in rec if r["valid"] == "True"]
check("student valid / excluded", [len(valid), len(rec) - len(valid)], [23112, 288])

node_match = True
detail = {}
for (g, s), exp in {("current_support", "101"): 446, ("current_support", "202"): 371,
                    ("current_support", "303"): 510, ("random", "101"): 364,
                    ("random", "202"): 517, ("random", "303"): 391,
                    ("stratified", "101"): 545, ("stratified", "202"): 264,
                    ("stratified", "303"): 316}.items():
    sub = [r for r in rec if r["group"] == g and r["training_seed"] == s]
    subv = [r for r in sub if r["valid"] == "True"]
    node = node_by_path[f"runs\\student_campaign_20260910_095428_89133ce2\\eval_{g}_{s}"]
    got = (len(sub), len(subv), sum(r["success"] == "True" for r in subv))
    want = (node["records"], node["valid"], node["successes"])
    ok = got == want == (2600, 2568, exp)
    node_match &= ok
    detail[f"{g}_{s}"] = {"csv": got, "audit": want}
check("per-node student counts match source_audit", node_match, True, detail=detail)

for var, exp_k in (("act_a0", 2133), ("act_a2", 1591)):
    sub = [r for r in valid if r["variant"] == var]
    check(f"pooled {var} valid successes", sum(r["success"] == "True" for r in sub), exp_k)
    check(f"pooled {var} valid", len(sub), 11556)
conds = {r["condition"] for r in rec}
check("13 goal locations", len(conds), 13, detail=sorted(conds))
for g, s in {(r["group"], r["training_seed"]) for r in rec}:
    pass
cells = {}
for r in rec:
    cells.setdefault((r["group"], r["training_seed"], r["variant"]), 0)
    cells[(r["group"], r["training_seed"], r["variant"])] += 1
check("18 variant cells of 1300 each", sorted(set(cells.values())), [1300])

REGION = {c: ("home" if c == "home" else
              "interp10" if c.endswith("010") else
              "train20" if c.endswith("020") else "extra30")
          for c in conds}

# macro rate per (group, seed, variant, region): condition-macro rate, i.e. the mean of
# per-condition successes/valid over the region's conditions; summary takes the mean/sd
# of those rates across the 3 training seeds -> student_summary
regions_csv = load_csv("student_regions.csv")
summary_csv = load_csv("student_summary.csv")
reg_recomp = {}
for (g, s, v, region) in {(r["group"], r["training_seed"], r["variant"],
                          REGION[r["condition"]]) for r in valid}:
    rates = []
    for cond in sorted(c for c in conds if REGION[c] == region):
        sub = [r for r in valid if r["group"] == g and r["training_seed"] == s
               and r["variant"] == v and r["condition"] == cond]
        rates.append(sum(r["success"] == "True" for r in sub) / len(sub))
    reg_recomp[(g, s, v, region)] = sum(rates) / len(rates)
csv_reg = {(r["group"], r["seed"], r["mode"], r["region"]): float(r["macro_rate"])
           for r in regions_csv}
check("student_regions macro rates reproduce",
      all(math.isclose(reg_recomp[k], v, rel_tol=1e-9, abs_tol=1e-12)
          for k, v in csv_reg.items()), True,
      detail=f"{len(csv_reg)} rows")

sum_ok, sum_detail = True, {}
for row in summary_csv:
    key = (row["mode"], row["group"], row["region"])
    vals = [reg_recomp[(row["group"], s, row["mode"], row["region"])]
            for s in ("101", "202", "303")]
    mean = sum(vals) / 3
    sd = math.sqrt(sum((x - mean) ** 2 for x in vals) / 2)
    ok = math.isclose(mean, float(row["mean"]), rel_tol=1e-9, abs_tol=1e-12) and \
        math.isclose(sd, float(row["sd"]), rel_tol=1e-9, abs_tol=1e-12)
    sum_ok &= ok
    sum_detail[f"{row['group']}/{row['mode']}/{row['region']}"] = ok
check("student_summary means/sd reproduce", sum_ok, True, detail=sum_detail)

qmap = {"act_a0_current_support_home": ("act_a0", "current_support", "home"),
        "act_a2_current_support_home": ("act_a2", "current_support", "home"),
        "act_a0_stratified_home": ("act_a0", "stratified", "home"),
        "act_a2_stratified_home": ("act_a2", "stratified", "home"),
        "act_a0_random_extra30": ("act_a0", "random", "extra30"),
        "act_a0_stratified_extra30": ("act_a0", "stratified", "extra30"),
        "act_a2_random_extra30": ("act_a2", "random", "extra30"),
        "act_a2_stratified_extra30": ("act_a2", "stratified", "extra30")}
sum_map = {(r["mode"], r["group"], r["region"]): float(r["mean"]) * 100
           for r in summary_csv}
check("8 quoted regional percentages", {k: f"{sum_map[v]:.2f}" for k, v in qmap.items()},
      {k: quoted[k] for k in qmap})
check("quoted student totals",
      [quoted["student_attempts"], quoted["student_valid"], quoted["student_excluded"]],
      ["23,400", "23,112", "288"])
check("quoted pooled counts",
      [quoted["a0_total"], quoted["per_mode_valid"], quoted["a2_total"], quoted["a0_favours"]],
      ["2133", "11,556", "1591", "7"])

# ---- C. exact McNemar + Holm recomputation (manuscript formula) ----
def mcnemar(gain, loss):
    n = gain + loss
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(gain, loss) + 1)) / 2 ** n)


def holm(family):
    order = sorted(range(len(family)), key=lambda i: family[i]["p"])
    m = len(family)
    adj = [0.0] * m
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * family[i]["p"]))
        adj[i] = run
    return adj


contrasts = {r["condition"] + "/" + r["first"]: r for r in load_csv("local_contrasts.csv")}
recomputed_local = []
for c in audit["local_contrasts"]:
    p = mcnemar(c["gain"], c["loss"])
    recomputed_local.append(dict(c, p=p))
    csvc = contrasts[c["condition"] + "/" + c["first"]]
    check(f"local contrast {c['condition']} {c['first']} vs {c['second']} fields",
          {k: c[k] for k in ("pairs", "gain", "loss", "difference_pp", "p", "holm_p")},
          {k: float(csvc[k]) if k in ("difference_pp", "p", "holm_p") else int(csvc[k])
           for k in ("pairs", "gain", "loss", "difference_pp", "p", "holm_p")})
    check(f"local {c['condition']} difference_pp",
          round((c["gain"] - c["loss"]) / c["pairs"] * 100, 10), round(c["difference_pp"], 10))
    check(f"local {c['condition']} exact P", p, c["p"])
adj = holm(recomputed_local)
check("local Holm-adjusted P", [a["holm_p"] for a in recomputed_local],
      [a for a in adj], detail="family of 3, planned before confirmation")

recipes = {r["seed"]: r for r in load_csv("diffusion_recipes.csv")}
recomputed_diff = []
for c in audit["diffusion_contrasts"]:
    p = mcnemar(c["gain"], c["loss"])
    recomputed_diff.append(dict(c, p=p))
    csvc = recipes[str(c["seed"])]
    check(f"diffusion seed {c['seed']} fields",
          {k: c[k] for k in ("short_success", "long_success", "valid", "gain", "loss",
                             "difference_pp", "p", "holm_p")},
          {k: float(csvc[k]) if k in ("difference_pp", "p", "holm_p") else int(csvc[k])
           for k in ("short_success", "long_success", "valid", "gain", "loss",
                     "difference_pp", "p", "holm_p")})
    check(f"diffusion {c['seed']} difference_pp",
          round((c["gain"] - c["loss"]) / c["valid"] * 100, 10),
          round(c["difference_pp"], 10))
    check(f"diffusion {c['seed']} exact P", p, c["p"])
adj_d = holm(recomputed_diff)
check("diffusion Holm-adjusted P", [a["holm_p"] for a in recomputed_diff],
      [a for a in adj_d], detail="family of 4 optimizer seeds")

# diffusion node successes per seed arm
diff_ok = True
for c in audit["diffusion_contrasts"]:
    seed = c["seed"]
    short = node_by_path[f"runs\\n8b_replicate_1000u_b10\\eval_i_d24_{seed}_r1000"]
    long_ = node_by_path[f"runs\\n8b_replicate_4000u_b10\\eval_i_d24_{seed}_r4000"]
    diff_ok &= (short["successes"], long_["successes"], short["valid"], long_["valid"],
                short["records"]) == (c["short_success"], c["long_success"], 148, 148, 150)
check("diffusion node successes equal contrast short/long", diff_ok, True)

short_k = sum(c["short_success"] for c in audit["diffusion_contrasts"])
long_k = sum(c["long_success"] for c in audit["diffusion_contrasts"])
n = sum(c["valid"] for c in audit["diffusion_contrasts"])
check("recipe pooled percentages",
      [f"{100*short_k/n:.2f}", f"{100*long_k/n:.2f}", f"{100*(long_k-short_k)/n:.2f}"],
      [quoted["recipe_short"], quoted["recipe_long"], quoted["recipe_difference"]])

# ---- D. local confirmation cells ----
lc = load_csv("local_confirmation.csv")
cells_sum = (sum(int(r["valid"]) for r in lc), sum(int(r["successes"]) for r in lc))
check("local confirmation cells", cells_sum, (900, 468))
manuscript_cells = {("act_a0", "home"): 79, ("act_a2", "home"): 74, ("diffusion", "home"): 83,
                    ("act_a0", "target_x_p020"): 22, ("act_a2", "target_x_p020"): 29,
                    ("diffusion", "target_x_p020"): 70, ("act_a0", "joint_x_p020"): 13,
                    ("act_a2", "joint_x_p020"): 35, ("diffusion", "joint_x_p020"): 63}
check("manuscript cell counts",
      {f"{r['mode']}/{r['condition']}": int(r["successes"]) for r in lc},
      {f"{k[0]}/{k[1]}": v for k, v in manuscript_cells.items()})

# ---- E. execution modes and selection ----
em = load_csv("execution_modes.csv")
favour_a0 = sum(float(r["difference_pp"]) > 0 for r in em)
check("models favouring A0", favour_a0, 7)
neg = sorted(f"{r['group']}/{r['seed']}" for r in em if float(r["difference_pp"]) <= 0)
check("models favouring A2", neg, ["random/303", "stratified/303"],
      detail="manuscript names the stratified group 'balanced'")

sel = load_csv("training_selection.csv")
steps = {}
for r in sel:
    steps[r["selected_step"]] = steps.get(r["selected_step"], 0) + 1
check("selected checkpoint steps", steps, {"2000": 2, "3000": 5, "4000": 2})
check("all runs completed 5000 updates", sorted({r["updates"] for r in sel}), ["5000"])
check("9 training runs", len(sel), 9)

# ---- F. manuscript text spot checks (exact rendered strings) ----
ms = (PAPER / "manuscript_en.md").read_text(encoding="utf8")
text_claims = {
    "local cells": "79/100, 74/100 and 83/100",
    "shift cells": "22/100, 29/100 and 70/100",
    "joint cells": "13/100, 35/100 and 63/100",
    "pp differences": "48, 41 and 28 percentage points",
    "adjusted Ps": "3.3024 × 10⁻¹¹, 5.4337 × 10⁻⁸ and 3.0695 × 10⁻⁴",
    "student totals": "23,400 records and 23,112 valid outcomes after 288",
    "pooled A0": "2133/11,556",
    "pooled A2": "1591/11,556",
    "A0 favoured": "higher 13-condition macro success for 7 models",
    "selection steps": "five at 3,000 updates, two at 4,000 and two at 2,000",
    "recipe means": "3.21% to 13.34%",
    "recipe delta": "10.14 percentage points",
    "900 episodes": "900 episodes: three policy configurations, three conditions and 100 shared reset seeds",
    "expert gate": "Of 248 collection attempts, 243 met the specified quality gates",
    "pool": "40 accepted training demonstrations: 24 at home and four at each of four target",
    "student selection": "Each student selects 20 trajectories",
}
for name, needle in text_claims.items():
    check(f"manuscript text: {name}", needle in ms, True)

# table 1 recipe rows rendered in the manuscript
for seed, short, long_ in (("4301", 6, 13), ("4302", 4, 21), ("4303", 4, 18), ("4304", 5, 27)):
    check(f"manuscript recipe row {seed}", f"| {seed} | {short}/148 | {long_}/148 |" in ms, True)

report["claims_not_recomputable_in_clone"] = [
    "248-attempt expert collection split 172 train / 38 validation / 38 test and 243 accepted",
    "composition of the 40-trajectory training pool (24 home + 4 per target)",
    "per-student 20-trajectory selections and shared normalization inputs",
    "55 input_hashes (original Windows run paths; originals not vendored)",
]
report["scope"] = ("compact vendored evidence: source_audit.json, quoted_values.json, "
                   "verification.json and tables/*.csv; original 25,500 episode JSONs "
                   "are not in this checkout")
report["verdict"] = "PASS" if not report["failures"] else "FAIL"
OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")

failed = report["failures"]
print(f"checks: {len(report['checks'])}  failures: {len(failed)}")
for c in report["checks"]:
    print(("PASS " if c["ok"] else "FAIL ") + c["name"])
print("VERDICT", report["verdict"])
sys.exit(0 if not failed else 1)
