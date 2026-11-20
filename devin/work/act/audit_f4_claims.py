#!/usr/bin/env python3
"""Offline audit of F4 stratum, sensitivity grid and checkpoint-chain claims.

Extends devin/work/act/audit_recovery_claims.py to the parts of
papers/20261031_component_attainment_rss2027 not covered there: the F4
learning-intervention stratum (claims live in the companion manuscript's
supplement.tex S5, per revision_20261118/REPRODUCTION.md), the vendored
nine-cell sensitivity grid, the spatial-scan/teacher-screen strata claims,
and the checkpoint/verification chain (checkpoint.json +
VERIFICATION_SUMMARY.json hashes and recorded commands).

  python3 -B devin/work/act/audit_f4_claims.py   # writes audit_f4_claims.json

Exit 0 = PASS. Python 3.11+, stdlib only. Entries that cannot be recomputed
from vendored files are recorded under "not_recomputable", never failed.
"""
import csv
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PAPER = ROOT / "papers/20261031_component_attainment_rss2027"
NUM = PAPER / "numerical"
REV = PAPER / "revision_20261118"
COMPANION = ROOT / "papers/20261031_encoder_reuse_submission/supplement.tex"
OUT = Path(__file__).with_name("audit_f4_claims.json")

report = {"audit": "offline_f4_sensitivity_checkpoint_reproduction",
          "checks": [], "failures": [], "not_recomputable": []}


def check(name, actual, expected, detail=None):
    ok = actual == expected
    entry = {"name": name, "expected": expected, "actual": actual, "ok": ok}
    if detail is not None:
        entry["detail"] = detail
    report["checks"].append(entry)
    if not ok:
        report["failures"].append(name)
    return ok


def skip(name, why):
    report["not_recomputable"].append({"name": name, "reason": why})


def load_csv(path):
    with path.open(encoding="utf8", newline="") as fh:
        return list(csv.DictReader(fh))


temporal = load_csv(NUM / "temporal_events.csv")
retained = load_csv(NUM / "retained_events.csv")
diffusion = load_csv(NUM / "diffusion_events.csv")
grid = load_csv(NUM / "sensitivity_grid.csv")

audit = json.loads((REV / "audit.json").read_text(encoding="utf8"))
raw = json.loads((REV / "raw_audit.json").read_text(encoding="utf8"))
checkpoint = json.loads((REV / "checkpoint.json").read_text(encoding="utf8"))
vsum = json.loads((PAPER / "VERIFICATION_SUMMARY.json").read_text(encoding="utf8"))
supplement = COMPANION.read_text(encoding="utf8")
manuscript = (PAPER / "manuscript.md").read_text(encoding="utf8")
reproduction = (REV / "REPRODUCTION.md").read_text(encoding="utf8")

f4 = [r for r in temporal if r["study"] == "F4"]
scan = [r for r in temporal if r["study"] == "spatial_scan"]
d1a = [r for r in temporal if r["study"] == "D1a"]
primary = [r for r in temporal if r["study"] in ("F3", "Step4")]


def js(rows):
    return sum(1 for r in rows if r["category"] == "joint_success")


# ---- A. F4 learning-intervention stratum ----
check("F4 rows", len(f4), 200)
check("F4 roots", len({r["root"] for r in f4}), 20)
check("F4 arm set", sorted({r["arm"] for r in f4}), sorted([
    "execution_aligned_6101", "execution_aligned_6101_te",
    "execution_aligned_6102", "execution_aligned_6102_te",
    "old_fte_6101", "old_fte_6102",
    "uniform_dense_6101", "uniform_dense_6101_te",
    "uniform_dense_6102", "uniform_dense_6102_te"]))
check("F4 20 rows per arm", sorted(Counter(r["arm"] for r in f4).values()), [20] * 10)
check("F4 all home/valid/unmet",
      all(r["condition"] == "home" and r["valid"] == "1"
          and r["both_initially_unsatisfied"] == "1" for r in f4), True)
check("F4 arms disjoint from primary interface arms",
      sorted({r["arm"] for r in f4} & {r["arm"] for r in primary}), [],
      detail="supports 'learning-intervention archive excluded from primary interface analysis'")
check("F4 roots disjoint from primary pools",
      sorted({r["root"] for r in f4} & {r["root"] for r in primary}), [])

# ---- B. F4 quantitative claims (companion supplement.tex S5) ----
f4_js = {a: js([r for r in f4 if r["arm"] == a]) for a in {r["arm"] for r in f4}}
check("F4 H6 counts 9->1 at 6101",
      (f4_js["uniform_dense_6101"], f4_js["execution_aligned_6101"]), (9, 1),
      detail="supplement.tex S5: 'H6 counts are 9$\\rightarrow$1 at seed 6101'")
check("F4 H6 counts 0->0 at 6102",
      (f4_js["uniform_dense_6102"], f4_js["execution_aligned_6102"]), (0, 0))
check("F4 -40 pp arithmetic", (f4_js["execution_aligned_6101"] - f4_js["uniform_dense_6101"]) / 20 * 100,
      -40.0)
check("F4 all four new-head TE entries 0/20",
      [f4_js[a] for a in ("uniform_dense_6101_te", "uniform_dense_6102_te",
                          "execution_aligned_6101_te", "execution_aligned_6102_te")],
      [0, 0, 0, 0])
check("F4 old_fte reference 0/20 both seeds",
      (f4_js["old_fte_6101"], f4_js["old_fte_6102"]), (0, 0),
      detail="supplement calls the old reference anomalous")
check("F4 outcome census", dict(Counter(r["category"] for r in f4)),
      {"neither_reached": 125, "yaw_only": 48, "position_only": 13,
       "both_unsynchronized": 4, "joint_success": 10})

# ---- C. Pool disjointness and twelve-count cross-check ----
check("Step4 roots disjoint from F3",
      sorted({r["root"] for r in temporal if r["study"] == "Step4"}
             & {r["root"] for r in temporal if r["study"] == "F3"}), [])
check("primary conditions all home",
      sorted({r["condition"] for r in primary}), ["home"])
check("F3/F4/Step4 episode totals",
      (sum(1 for r in temporal if r["study"] == "F3"), len(f4),
       sum(1 for r in temporal if r["study"] == "Step4")), (240, 200, 240),
      detail="supplement.tex S5 receipt recount claim")
js_cells = {}
for r in primary:
    k = f"{r['study']} {r['model']} {r['arm']}"
    js_cells[k] = js_cells.get(k, 0) + (r["category"] == "joint_success")
s5_expected = {"F3 6101": (18, 3, 18), "F3 6102": (21, 6, 21),
               "Step4 6101": (20, 5, 17), "Step4 6102": (0, 0, 0)}
s5_actual = {sm: (js_cells[f"{sm} baseline_h6"], js_cells[f"{sm} baseline_h1"],
                  js_cells[f"{sm} baseline_te"]) for sm in s5_expected}
check("twelve success counts match supplement S5 table", s5_actual, s5_expected)
for sm, (h6, h1, te) in s5_expected.items():
    row = f"{h6}/40 & {h1}/40 & {te}/40"
    check(f"S5 row text {sm}", row in supplement, True)
check("S5 learning-intervention prose",
      "9$\\rightarrow$1" in supplement and "-40 and 0 percentage points" in supplement
      and "0/20" in supplement, True)

# ---- D. spatial scan stratum ----
check("scan rows", len(scan), 1520)
check("scan grid 2x38x20", (len({r["model"] for r in scan}),
                            len({r["condition"] for r in scan}),
                            len({r["root"] for r in scan})), (2, 38, 20))
check("scan kind census", dict(Counter(r["kind"] for r in scan)),
      {"target": 520, "joint": 480, "object": 480, "home": 40},
      detail="per model: 13 target + 12 joint + 12 object + 1 home = 38 conditions")
dx = sorted({float(r["dx_mm"]) for r in scan})
check("scan offsets 10/20/40 + asymmetric probe",
      ({10.0, 20.0, 40.0} <= set(dx)) and (-51.7 in dx), True,
      detail=str(dx))
check("scan 4 initial-success exclusions",
      sum(1 for r in scan if r["initial_success"] == "1" and r["valid"] == "0"), 4)
scan_unmet = {m: [r for r in scan if r["model"] == m and r["both_initially_unsatisfied"] == "1"]
              for m in ("act_a2", "diffusion")}
check("scan both-unmet records per model",
      {m: len(v) for m, v in scan_unmet.items()}, {"act_a2": 683, "diffusion": 683})
check("scan async in unmet stratum",
      {m: sum(1 for r in v if r["category"] == "both_unsynchronized")
       for m, v in scan_unmet.items()}, {"act_a2": 63, "diffusion": 65})

# ---- E. D1a teacher screen ----
check("D1a rows", len(d1a), 20)
check("D1a four roots x five conditions",
      (len({r["root"] for r in d1a}), len({r["condition"] for r in d1a})), (4, 5))
check("D1a condition set",
      sorted({r["condition"] for r in d1a}),
      ["home", "target_x_m030", "target_x_p030", "target_y_m030", "target_y_p030"])
check("D1a roots overlap retained identifier set",
      {r["root"] for r in d1a} <= {r["root"] for r in retained}, True)
check("D1a all valid+unmet",
      all(r["valid"] == "1" and r["both_initially_unsatisfied"] == "1" for r in d1a), True)
check("D1a categories", dict(Counter(r["category"] for r in d1a)),
      {"yaw_only": 8, "joint_success": 6, "both_unsynchronized": 6})
check("D1a attainment yaw/position/joint",
      (sum(int(r["yaw_ever"]) for r in d1a), sum(int(r["position_ever"]) for r in d1a),
       sum(int(r["joint_ever"]) for r in d1a)), (20, 12, 6))
check("D1a failures 14 = 8 yaw-only + 6 async",
      20 - js(d1a), 14)

# ---- F. sensitivity grid (vendored) ----
check("grid rows", len(grid), 72)
check("grid cells", sorted({(r["position_mm"], r["yaw_deg"]) for r in grid}),
      [(a, b) for a in ("10", "15", "20") for b in ("3", "5", "7")])
check("grid census 9x4x2",
      (len({(r["position_mm"], r["yaw_deg"]) for r in grid}),
       len({(r["pool"], r["model"]) for r in grid}),
       len({r["stratum"] for r in grid})), (9, 4, 2))
check("grid 'all' stratum n=40",
      all(r["n"] == "40" for r in grid if r["stratum"] == "all"), True)
check("grid unmet stratum n<=40",
      all(1 <= int(r["n"]) <= 40 for r in grid
          if r["stratum"] == "both_initially_unsatisfied"), True,
      detail="tighter grid thresholds make some episodes initially satisfied; "
             "the unmet stratum legitimately drops below 40")

arith_bad = []
for r in grid:
    n = int(r["n"])
    for metric in ("success_observed", "missing_marginal", "both_unsynchronized"):
        diff = (int(r[f"{metric}_h1_count"]) - int(r[f"{metric}_h6_count"])) / n * 100
        if abs(diff - float(r[f"{metric}_h1_minus_h6_pp"])) > 1e-9:
            arith_bad.append(f"{r['pool']} {r['model']} {metric}")
    shared_h1 = int(r["success_observed_h1_count"]) - int(r["success_observed_h1_only"])
    shared_h6 = int(r["success_observed_h6_count"]) - int(r["success_observed_h6_only"])
    if shared_h1 != shared_h6:
        arith_bad.append(f"{r['pool']} {r['model']} shared-success identity")
    lost = int(r["h6_success_lost_under_h1"])
    split = sum(int(r[c]) for c in
                ("lost_neither", "lost_position_only", "lost_yaw_only",
                 "lost_both_unsynchronized", "lost_joint_success"))
    if split != lost:
        arith_bad.append(f"{r['pool']} {r['model']} lost split")
    if lost and r["lost_neither_fraction"]:
        if abs(float(r["lost_neither_fraction"])
               - int(r["lost_neither_count"]) / lost) > 1e-9:
            arith_bad.append(f"{r['pool']} {r['model']} lost fraction")
check("grid per-row arithmetic", arith_bad, [])

ranges = {}
for pool, model in sorted({(r["pool"], r["model"]) for r in grid}):
    vals = [float(r["missing_marginal_h1_minus_h6_pp"]) for r in grid
            if r["pool"] == pool and r["model"] == model and r["stratum"] == "all"]
    ranges[f"{pool} {model}"] = (min(vals), max(vals))
check("grid missing-component ranges",
      {k: v for k, v in ranges.items()},
      {"F3 6101": (7.5, 40.0), "F3 6102": (7.5, 52.5),
       "Step4 6101": (17.5, 45.0), "Step4 6102": (0.0, 0.0)})
check("grid direction positive in all 9 cells, non-floor",
      all(v[0] > 0 for k, v in ranges.items() if k != "Step4 6102"), True)
check("grid floor cell all-zero",
      all(float(r["missing_marginal_h1_minus_h6_pp"]) == 0.0 for r in grid
          if r["pool"] == "Step4" and r["model"] == "6102"), True)
check("grid direction persists in unmet stratum, non-floor",
      all(float(r["missing_marginal_h1_minus_h6_pp"]) > 0 for r in grid
          if r["stratum"] == "both_initially_unsatisfied"
          and (r["pool"], r["model"]) != ("Step4", "6102")), True,
      detail="manuscript: 'The direction also persists when both tolerances are initially unmet'")
check("grid unmet floor cell all-zero",
      all(float(r["missing_marginal_h1_minus_h6_pp"]) == 0.0 for r in grid
          if r["stratum"] == "both_initially_unsatisfied"
          and r["pool"] == "Step4" and r["model"] == "6102"), True)

# ---- G. checkpoint and verification chain ----
evidence_ok = []
for entry in checkpoint["verification"]:
    for ev in entry["evidence"]:
        evidence_ok.append((ROOT / ev).exists())
check("checkpoint evidence files exist", all(evidence_ok), True,
      detail=str([e["evidence"] for e in checkpoint["verification"]]))
check("checkpoint entry1: 480 records",
      audit["records"] == 480 and "reproduce.py" in checkpoint["verification"][0]["command"], True)
check("checkpoint entry1: 129 hits / 351 timeouts",
      raw["stops"] == {"horizon": 351, "first_joint_hit": 129}, True)
check("checkpoint entry2: 480 receipts/digests, zero differences",
      raw["trajectories"] == 480 and raw["receipts"] == 480
      and raw["discrepancies"] == [], True)
rev_pdf = REV / "manuscript.pdf"
page_objs = len(re.findall(rb"/Type\s*/Page[^s]", rev_pdf.read_bytes()))
check("revision pdf nine page objects (byte-level)", page_objs, 9,
      detail="heuristic count; 'nonblank + plots' render check needs PyMuPDF")
check("VERIFICATION_SUMMARY pdf_sha256",
      hashlib.sha256((PAPER / "manuscript.pdf").read_bytes()).hexdigest(),
      vsum["pdf_sha256"])
check("VERIFICATION_SUMMARY source_sha256 (manuscript.tex)",
      hashlib.sha256((PAPER / "manuscript.tex").read_bytes()).hexdigest(),
      vsum["source_sha256"])
valid_nonf4 = sum(1 for r in temporal if r["study"] != "F4" and r["valid"] == "1")
check("VERIFICATION_SUMMARY valid_records 4200",
      valid_nonf4 + len(retained) + len(diffusion), vsum["valid_records"])
check("checkpoint commands vendored",
      (REV / "reproduce.py").exists() and (REV / "reproduce_raw.py").exists(), True)
check("no new training flag", vsum["new_training_or_rollouts"], 0)

# ---- not recomputable from this clone ----
skip("six rendered_pages PNGs",
     "hashes recorded in VERIFICATION_SUMMARY.json; the PNGs themselves are not vendored")
skip("reproduce_raw.py NPZ pass",
     "needs the original 480 NPZ + receipts under a project root; only the event table is vendored")
skip("bootstrap CI draws (10000 x seed 20261031)",
     "point differences recomputed in audit_recovery_claims.py; draws need numpy RNG parity")
skip("registration audit vs 25 development-pool manifests",
     "supplement.tex S5 references it; manifest list is not vendored")
skip("PyMuPDF nine-nonblank-page visual inspection",
     "byte-level page-object count done instead (9); visual render needs PyMuPDF")
skip("top-level manuscript.pdf page count",
     "compressed object streams defeat the byte-level count; sha256 binding verifies the file")

# ---- summary ----
report["summary"] = {"checks": len(report["checks"]),
                     "failures": len(report["failures"]),
                     "not_recomputable": len(report["not_recomputable"])}
OUT.write_text(json.dumps(report, indent=2), encoding="utf8")
print(json.dumps(report["summary"]))
for f in report["failures"]:
    print("FAIL:", f)
sys.exit(1 if report["failures"] else 0)
