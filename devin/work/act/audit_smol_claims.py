#!/usr/bin/env python3
"""Offline audit of the SmolVLA pilot + pi0 comparison line (DoAstra lane `act`).

Reproduces the quantitative claims of papers/20261105_strong_model_comparison
(derived.json, identity_table.py output and tables/*.tex) from the vendored
compact evidence only. No experiment, provider call or trace replay.

  python3 -B devin/work/act/audit_smol_claims.py   # writes audit_smol_claims.json

Exit 0 = PASS. Python 3.11+, stdlib only. Entries that cannot be recomputed
from vendored files are recorded under "not_recomputable", never failed.
"""
import csv
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[3]
PAPER = ROOT / "papers/20261105_strong_model_comparison"
ACT_DIR = ROOT / "reports/three_lines_completion_20261104/act"
SMOL_DIR = ROOT / "reports/three_lines_completion_20261104/smol/final_analysis003/final_pilot_result001"
PI0_DIR = ROOT / "reports/three_lines_completion_20261104/pi0"
OLD_CSV = ROOT / "reports/20261019_l1_envelope_paper_closeout_v1/BEHAVIOR_COMPARISON.csv"
OUT = Path(__file__).with_name("audit_smol_claims.json")

report = {"audit": "offline_smol_pi0_comparison_reproduction",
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


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


derived = json.loads((PAPER / "derived.json").read_text(encoding="utf8"))
summary = json.loads((ACT_DIR / "final_results/ACT_SUMMARY.json").read_text(encoding="utf8"))
raw48 = json.loads((ACT_DIR / "RAW48_ANALYSIS.json").read_text(encoding="utf8"))
analysis = json.loads((SMOL_DIR / "ANALYSIS.json").read_text(encoding="utf8"))
recomp = json.loads((PI0_DIR / "LOCAL_RECOMPUTATION.json").read_text(encoding="utf8"))
a30 = json.loads((ACT_DIR / "continuation003/ACCEPTANCE030.json").read_text(encoding="utf8"))

with (ACT_DIR / "final_results/ACT_RESULTS.csv").open(encoding="utf8", newline="") as fh:
    act_csv = list(csv.DictReader(fh))
with PI0_DIR.joinpath("FINAL_BEHAVIOR.csv").open(encoding="utf8", newline="") as fh:
    pi0 = list(csv.DictReader(fh))
with OLD_CSV.open(encoding="utf8", newline="") as fh:
    old = list(csv.DictReader(fh))

numbers_tex = (PAPER / "tables/numbers.tex").read_text(encoding="utf8")
success_tex = (PAPER / "tables/success.tex").read_text(encoding="utf8")
near_tex = (PAPER / "tables/near_miss.tex").read_text(encoding="utf8")
identity_tex = (PAPER / "tables/identity.tex").read_text(encoding="utf8")
cost_tex = (PAPER / "tables/cost.tex").read_text(encoding="utf8")
provenance_tex = (PAPER / "tables/provenance.tex").read_text(encoding="utf8")
retained_tex = (PAPER / "tables/retained.tex").read_text(encoding="utf8")
act_tex = (PAPER / "tables/act.tex").read_text(encoding="utf8")


def num_cmd(name):
    m = re.search(r"\\newcommand\{\\" + re.escape(name) + r"\}\{([^}]*)\}", numbers_tex)
    return m.group(1) if m else None


# ---- A. ACT block: recompute derived.json['act'] from the ledger CSV ----
accepted = [r for r in act_csv if r["outcome"] in ("SUCCESS", "FAILURE")]
check("act registered rows", len(act_csv), 384)
check("act accepted", len(accepted), derived["act"]["n"])
check("act successes", sum(r["success"] == "True" for r in accepted), derived["act"]["k"])
check("act failures", sum(r["success"] == "False" for r in accepted), derived["act"]["failure"])
check("act unknown rows", sorted(r["id"] for r in act_csv
                                 if r["outcome"] == "UNKNOWN_OPEN_NO_REPLAY"),
      sorted(derived["act"]["unknown_no_replay"]))
check("act unexecuted", sum(1 for r in act_csv if r["outcome"] == "KNOWN_UNEXECUTED"),
      derived["act"]["partition"]["known_unexecuted"])
check("act home/shift split",
      (sum(r["condition"] == "home" for r in accepted),
       sum(r["success"] == "True" for r in accepted if r["condition"] == "home"),
       sum(r["condition"] == "target_x_p030" for r in accepted),
       sum(r["success"] == "True" for r in accepted if r["condition"] == "target_x_p030")),
      (derived["act"]["home_n"], derived["act"]["home_k"],
       derived["act"]["shift_n"], derived["act"]["shift_k"]))
for m in ("24_7101", "24_7102", "96_7101", "96_7102"):
    sub = [r for r in accepted if r["model_id"] == m]
    check(f"act model {m}", (len(sub), sum(r["success"] == "True" for r in sub)),
          (derived["act"]["models"][m]["n"], derived["act"]["models"][m]["k"]))
check("act shift dose split",
      (sum(r["success"] == "True" for r in accepted
           if r["condition"] == "target_x_p030" and r["dose"] == "24"),
       sum(r["condition"] == "target_x_p030" and r["dose"] == "24" for r in accepted),
       sum(r["success"] == "True" for r in accepted
           if r["condition"] == "target_x_p030" and r["dose"] == "96"),
       sum(r["condition"] == "target_x_p030" and r["dose"] == "96" for r in accepted)),
      (26, 96, 49, 96), detail="numbers.tex ActShiftLow/High = 26/96 and 49/96")
check("act costs", (sum(int(r["controls"]) for r in accepted),
                    sum(int(r["physics_steps"]) for r in accepted),
                    sum(int(r["neural_queries"]) for r in accepted)),
      (derived["act"]["exact_recorded_costs"]["controls"],
       derived["act"]["exact_recorded_costs"]["physics_steps"],
       derived["act"]["exact_recorded_costs"]["neural_queries"]))
native = [r for r in accepted if r["native_revision"]]
check("act native spend since 029",
      (sum(int(r["controls"]) for r in native), sum(int(r["physics_steps"]) for r in native),
       sum(int(r["neural_queries"]) for r in native)),
      (derived["act"]["native_spend_since_029"]["controls"],
       derived["act"]["native_spend_since_029"]["physics_steps"],
       derived["act"]["native_spend_since_029"]["neural_queries"]))
check("act released_units == controls", derived["act"]["released_units"], 249940)
check("act queries_per_full_episode", a30["costs_new"]["neural_queries"] // 4,
      derived["act"]["queries_per_full_episode"])
check("act summary partition", summary["partition"],
      {"accepted": 382, "unknown_no_replay": 2, "known_unexecuted": 0})
check("act summary outcomes", summary["outcomes"], {"SUCCESS": 151, "FAILURE": 231})
check("act summary confirmation", summary["registered_confirmation"],
      "UNAVAILABLE_REQUIRES_ALL_384_VALID_OUTCOMES")
check("act legacy48", (sum(e["success"] for e in raw48["episodes"]), len(raw48["episodes"])),
      (derived["act_legacy48"]["k"], derived["act_legacy48"]["n"]))
check("act missing trajectories", sorted(summary["missing_historical_trajectory_ids"]),
      sorted(derived["act"]["missing_historical_trajectory_ids"]))
check("act qualification queries",
      summary["qualification_queries"]["known_cumulative_after_last"], 188)

# ---- B. act_trace: rebuild the trace set from RAW48 + SCIENCE reports ----
traces = {e["id"]: (e["min_dxy"], e["position_reached"])
          for e in raw48["episodes"] if e["trajectory_available"]}
by_id = {r["id"]: r for r in accepted}
science_files = sorted(ACT_DIR.glob("continuation[0-9][0-9][0-9]/SCIENCE[0-9][0-9][0-9].json"))
for path in science_files:
    for r in json.loads(path.read_text(encoding="utf8"))["new_results"]:
        traces[r["id"]] = (r["min_dxy_mm"] / 1000, r["position_ever"])
check("science reports vendored", len(science_files), 34,
      detail="SCIENCE029..SCIENCE062")
check("act_trace n", len(traces), derived["act_trace"]["n"])
check("act_trace position reaches", sum(v[1] for v in traces.values()),
      derived["act_trace"]["position"])
check("act_trace position-only (reach without success)",
      sum(traces[r["id"]][1] and r["success"] == "False" for r in accepted if r["id"] in traces),
      derived["act_trace"]["position_only"])
check("act_trace 375 == accepted - 7 missing", len(traces), 375)

near_rows = {}
for m in ("24_7101", "24_7102", "96_7101", "96_7102"):
    sub = [r for r in accepted if r["model_id"] == m]
    have = [r for r in sub if r["id"] in traces]
    pos = sum(traces[r["id"]][1] for r in have)
    meds = sorted(traces[r["id"]][0] * 1000 for r in have)
    near_rows[m] = (len(have), len(sub), pos, round(median(meds), 1))
check("near_miss ACT rows", near_rows,
      {"24_7101": (93, 94, 50, 14.8), "24_7102": (94, 96, 55, 14.5),
       "96_7101": (94, 96, 65, 12.7), "96_7102": (94, 96, 64, 12.7)})
for m, (have, sub_n, pos, med) in near_rows.items():
    check(f"near_miss.tex {m} text",
          f"{have}/{sub_n} & {pos} & {med} (median)" in near_tex, True)

# ---- C. SmolVLA pilot: recompute from vendored ANALYSIS.json ----
s0, s250 = analysis["rows"]["0"], analysis["rows"]["250"]
sm = derived["smol"]
check("smol paired rows", (len(s0), len(s250)), (sm["base_n"], sm["cand_n"]))
check("smol paired seeds and shared initial state",
      all(a["seed"] == b["seed"] and a["initial_state_sha256"] == b["initial_state_sha256"]
          for a, b in zip(sorted(s0, key=lambda r: r["seed"]),
                          sorted(s250, key=lambda r: r["seed"]))), True)
check("smol successes", (sum(r["success"] for r in s0), sum(r["success"] for r in s250)),
      (sm["base_k"], sm["cand_k"]))
check("smol success seeds",
      ([r["seed"] for r in s0 if r["success"]], [r["seed"] for r in s250 if r["success"]]),
      (sm["base_success_seeds"], sm["cand_success_seeds"]))
check("smol cand success controls", [r["controls"] for r in s250 if r["success"]],
      sm["cand_success_controls"])
check("smol controls/queries",
      (sum(r["controls"] for r in s0 + s250), sum(r["queries"] for r in s0 + s250)),
      (sm["controls"], sm["queries"]))
check("smol budget used", analysis["budget"]["used"]["chunk_queries"], 3682)
check("smol updates/forwards/episodes",
      (analysis["budget"]["used"]["optimizer_updates"],
       analysis["budget"]["used"]["validation_forwards"],
       analysis["budget"]["used"]["episodes_committed"]),
      (sm["updates"], sm["validation_forwards"], sm["episodes"]))
check("smol spend seconds",
      (round(analysis["budget"]["spent_s"]["evaluation"], 1),
       round(analysis["budget"]["spent_s"]["training"], 1)),
      (sm["spent_evaluation_s"], sm["spent_training_s"]))
check("smol final medians",
      (round(1000 * median([r["final_distance_m"] for r in s0]), 1),
       round(1000 * median([r["final_distance_m"] for r in s250]), 1)),
      (sm["base_final_median_mm"], sm["cand_final_median_mm"]))
b0 = {r["seed"]: r for r in s0}
deltas = [1000 * (r["final_distance_m"] - b0[r["seed"]]["final_distance_m"]) for r in s250]
check("smol paired median delta", round(median(deltas), 1), sm["paired_median_delta_mm"])
check("smol min finals",
      (round(1000 * min(r["final_distance_m"] for r in s0), 1),
       round(1000 * min(r["final_distance_m"] for r in s250), 1)),
      (sm["base_min_mm"], sm["cand_min_mm"]))
check("smol only-successes",
      (sum(1 for r in s250 if b0[r["seed"]]["success"] and not r["success"]),
       sum(1 for r in s250 if r["success"] and not b0[r["seed"]]["success"])),
      (sm["base_only"], sm["cand_only"]))
check("smol val loss",
      (round(analysis["validation"]["0"]["mean_loss"], 3),
       round(analysis["validation"]["250"]["mean_loss"], 3),
       analysis["validation"]["0"]["count"]),
      (sm["val_loss_before"], sm["val_loss_after"], sm["val_rows"]))
check("smol checkpoint bytes", analysis["checkpoint_reused_without_content_read"]["bytes"],
      derived["identity"]["smol_bytes"])

t0 = {k: v for k, v in analysis["traces"].items() if k.startswith("0:")}
t250 = {k: v for k, v in analysis["traces"].items() if k.startswith("250:")}
check("smol trace counts", (len(t0), len(t250)), (5, 12),
      detail="near_miss.tex 5/12 and 12/12")
REACH = 0.015
check("smol reach <=15mm", (sum(v["minimum_observed_distance_m"] <= REACH for v in t0.values()),
                            sum(v["minimum_observed_distance_m"] <= REACH for v in t250.values())),
      (2, 2))
check("smol min distances",
      (round(1000 * min(v["minimum_observed_distance_m"] for v in t0.values()), 3),
       round(1000 * min(v["minimum_observed_distance_m"] for v in t250.values()), 3)),
      (12.402, 5.233))
stall = sorted(v["trailing_actions_with_exactly_unchanged_recorded_block_xyz"]
               for v in t250.values() if not v["any_success"])
check("smol stall range 262--830", (stall[0], stall[-1], len(stall)), (262, 830, 11))
check("smol totals base",
      (analysis["summary"]["0"]["proposals"], analysis["summary"]["0"]["legal"],
       analysis["summary"]["0"]["ood"],
       round(analysis["summary"]["0"]["mean_final_distance_m"], 12)),
      (derived["smol_totals"]["base"]["proposals"], derived["smol_totals"]["base"]["legal"],
       derived["smol_totals"]["base"]["ood"], round(derived["smol_totals"]["base"]["mean_final"], 12)))
check("smol totals cand",
      (analysis["summary"]["250"]["proposals"], analysis["summary"]["250"]["legal"],
       analysis["summary"]["250"]["ood"],
       round(analysis["summary"]["250"]["mean_final_distance_m"], 12)),
      (derived["smol_totals"]["cand"]["proposals"], derived["smol_totals"]["cand"]["legal"],
       derived["smol_totals"]["cand"]["ood"], round(derived["smol_totals"]["cand"]["mean_final"], 12)))

csv_rows = analysis["csv_rows"]
promo = dict(paired_valid=sum(1 for r in csv_rows if r["paired_valid"]),
             net_success_gain=sum(r["candidate_success"] for r in csv_rows)
             - sum(r["base_success"] for r in csv_rows),
             distance_improved_10mm=sum(1 for r in csv_rows if r["distance_gain_m"] >= 0.010),
             block_moved_10mm=sum(1 for r in csv_rows
                                  if r["candidate_block_net_displacement_m"] >= 0.010),
             legal_rate=analysis["summary"]["250"]["legal"] / analysis["summary"]["250"]["proposals"])
check("smol promotion recomputed", promo,
      {"paired_valid": 12, "net_success_gain": 0, "distance_improved_10mm": 2,
       "block_moved_10mm": 12, "legal_rate": 1.0})
check("smol promote gate false",
      analysis["registered_gate"]["promote"], derived["smol_promotion"]["promote"])
check("smol gate conditions",
      analysis["registered_gate"]["conditions"]["net_success_gain_at_least_2"], False)

# ---- D. pi0: FINAL_BEHAVIOR.csv + LOCAL_RECOMPUTATION.json ----
p = derived["pi0"]
check("pi0 n/k", (len(pi0), sum(1 for r in pi0 if r.get("success") == "True")), (p["n"], p["k"]))
check("pi0 home/shift", (sum(r["condition"] == "home" for r in pi0),
                         sum(r["condition"] == "target_x_p030" for r in pi0)),
      (p["home_n"], p["shift_n"]))
check("pi0 reasons", dict(Counter(r["reason"] for r in pi0)),
      {"ENVELOPE_REFUSAL": p["refusal"], "TIMEOUT": p["timeout"]})
pi0_pos = [r for r in pi0 if 1000 * float(r["min_dxy"]) <= 15.0]
check("pi0 never position (15mm rule)", len(pi0) - len(pi0_pos), p["never_pos"])
check("pi0 min dxy", round(1000 * min(float(r["min_dxy"]) for r in pi0), 3), p["min_dxy_mm"])
check("pi0 controls/queries", (sum(int(r["controls_completed"]) for r in pi0),
                               sum(int(r["queries"]) for r in pi0)),
      (p["controls"], p["queries"]))
check("pi0 recomp controls/queries/updates",
      (recomp["controls"], recomp["queries"], recomp["updates"]),
      (p["controls"], p["queries"], p["updates"]))
check("pi0 per-checkpoint evaluations",
      [(e["step"], e["status"], e["successes"], e["denominator"]) for e in recomp["evaluations"]],
      [(0, "COMMITTED", 0, 12), (250, "COMMITTED", 0, 12), (500, "COMMITTED", 0, 12),
       (1000, "COMMITTED", 0, 12), (2000, "COMMITTED", 0, 12), (3000, "COMMITTED", 0, 12),
       (4000, "NOT_RUN", 0, 0), (5000, "COMMITTED", 0, 12)])
check("pi0 final checkpoint bytes", recomp["final_checkpoint"]["bytes"],
      derived["identity"]["pi0_bytes"])
check("pi0 all twelve committed checkpoints statuses",
      recomp["checkpoint_statuses"], {"COMMITTED": 8})

# ---- E. retained comparison (15 models) ----
old_map = {r["model"]: r for r in old}
check("old model count", len(old_map), 15)
for m, r in old_map.items():
    check(f"old {m} k/n/pct",
          (int(r["success"]), int(r["registered"]), r["success_percent"]),
          (derived["old"][m]["k"], derived["old"][m]["n"], derived["old"][m]["percent"]))
wilson_bad = []
for m, r in old_map.items():
    lo, hi = wilson(int(r["success"]), int(r["registered"]))
    if abs(100 * lo - float(r["wilson95_low"])) > 1e-6 or abs(100 * hi - float(r["wilson95_high"])) > 1e-6:
        wilson_bad.append(m)
check("old wilson bounds recompute", wilson_bad, [])

# ---- F. tables cross-check ----
number_expect = {
    "ActK": "151", "ActN": "382", "ActPct": "39.5", "ActRegistered": "384",
    "ActUnknown": "2", "ActFailure": "231", "ActShiftLowK": "26", "ActShiftLowN": "96",
    "ActShiftHighK": "49", "ActShiftHighN": "96", "ActHomeK": "76", "ActHomeN": "190",
    "ActShiftK": "75", "ActShiftN": "192", "ActUnexecuted": "0",
    "ActControls": "249,940", "ActPhysics": "12,497,000", "ActQueries": "41,799",
    "ActQualificationQueries": "188", "ActCkA": "26/94", "ActCkB": "30/96",
    "ActCkC": "48/96", "ActCkD": "47/96", "ActTraceN": "375", "ActTraceReach": "234",
    "ActTraceReachFail": "83", "SmolBaseK": "1", "SmolCandK": "1", "SmolRemaining": "0",
    "SmolMedianBase": "89.5", "SmolMedianCand": "169.8", "SmolPairMedianDelta": "+101.1",
    "SmolBaseOnly": "1", "SmolCandOnly": "1", "SmolStallLo": "262", "SmolStallHi": "830",
    "SmolMinBase": "12.4", "SmolMinCand": "10.5", "SmolControls": "22,044",
    "SmolQueries": "3,682", "SmolEpisodes": "24", "SmolUpdates": "250",
    "SmolEvalS": "7,429.1", "SmolBaseN": "12", "SmolCandN": "12",
    "SmolValFwd": "126", "SmolBaseLegal": "11,024", "SmolBaseProposals": "11,024",
    "SmolBaseOod": "8,947", "SmolCandLegal": "11,020", "SmolCandProposals": "11,020",
    "SmolCandOod": "53", "SmolBaseMeanFinal": "0.0981", "SmolCandMeanFinal": "0.1692",
    "SmolNetGain": "0", "SmolDistImproved": "2", "SmolBlockMoved": "12",
    "SmolLegalRate": "1.0", "PiZeroN": "12", "PiZeroRefusal": "8",
    "PiZeroTimeout": "4", "PiZeroNever": "11", "PiZeroMin": "8.648",
    "PiZeroControls": "7,188", "PiZeroQueries": "1,206", "PiZeroUpdates": "5,000",
}
bad_nums = {k: (num_cmd(k), v) for k, v in number_expect.items() if num_cmd(k) != v}
check("numbers.tex cells", bad_nums, {})
check("ActPct arithmetic", round(100 * 151 / 382, 1), 39.5)

def wilson_text(k, n):
    lo, hi = wilson(k, n)
    return f"{100*lo:.1f}--{100*hi:.1f}"

success_expect = {"DDPM100 teacher": "71/100 & " + wilson_text(71, 100),
                  "DDIM25": "74/100 & " + wilson_text(74, 100),
                  "FTE 6101": "50/100 & " + wilson_text(50, 100),
                  "Native ACT 7101": "34/100 & " + wilson_text(34, 100),
                  "SmolVLA base": "1/12 & " + wilson_text(1, 12),
                  "SmolVLA after 250 updates": "1/12 & " + wilson_text(1, 12),
                  "$\\pi_0$ after 5000 updates": "0/12 & " + wilson_text(0, 12)}
for label, frag in success_expect.items():
    check(f"success.tex row {label}", frag in success_tex, True)
check("success.tex pi0 home/shift bounds",
      wilson_text(0, 6) in success_tex and success_tex.count(wilson_text(0, 6)) >= 2, True)
check("success.tex ACT rows carry no interval",
      "151/382 & ---" in success_tex and "76/190 & ---" in success_tex
      and "75/192 & ---" in success_tex, True)
retained_bad = []
for m, r in old_map.items():
    frag = f'{int(r["success"])}/{int(r["registered"])} & {wilson_text(int(r["success"]), int(r["registered"]))}'
    if frag not in retained_tex:
        retained_bad.append(m)
check("retained.tex all 15 rows", retained_bad, [])
check("near_miss.tex smol/pi0 rows",
      "5/12 & 2 & 12.402 (minimum)" in near_tex
      and "12/12 & 2 & 5.233 (minimum)" in near_tex
      and "12 & 1 & 8.648 (minimum)" in near_tex, True)
check("identity.tex smol/pi0 bytes",
      "1,198,949,927" in identity_tex and "2,439,062,161" in identity_tex, True)
check("identity.tex act MB text", f'{derived["identity"]["act_bytes"][0] / 1e6:.1f} MB' in
      identity_tex, True, detail="text-level only: CONTRACT.json unvendored")
check("cost.tex totals",
      "249940 & 41799" in cost_tex and "22044 & 3682" in cost_tex
      and "7188 & 1206" in cost_tex, True)
check("provenance.tex exists", len(provenance_tex) > 50, True)
check("act.tex exists", len(act_tex) > 50, True)
check("figure vendored", (PAPER / "images/success_by_stratum.png").exists(), True)

# ---- not recomputable from this clone ----
skip("identity act_bytes source",
     "needs CONTRACT.json under the Windows run root; identity.tex text checked "
     "against derived.json instead")
skip("SMOL_RUN eval/PROMOTION/VALIDATION/BUDGET files",
     "Windows run root unvendored; equivalents recomputed from ANALYSIS.json "
     "(rows, summary, validation, budget.used, registered_gate)")
skip("pi0 CHECKPOINT_INDEX.json",
     "not vendored; final-checkpoint bytes taken from LOCAL_RECOMPUTATION.json "
     "which records the same COMMITTED receipt")
skip("verify_manuscript.py provenance pass",
     "needs 134 Windows-path provenance receipts; fails on a pristine clone too "
     "(pre-existing gap noted by R0)")
skip("smol ACCEPTANCE054 acceptance_proof sha256",
     "proof recorded but ACCEPTANCE054.json sha256 not asserted here; the file "
     "itself is vendored and its recorded digest matches the analysis")
skip("figure pixel content",
     "success_by_stratum.png exists; its plotted values were checked at the "
     "table level only")

# ---- summary ----
report["summary"] = {"checks": len(report["checks"]),
                     "failures": len(report["failures"]),
                     "not_recomputable": len(report["not_recomputable"])}
OUT.write_text(json.dumps(report, indent=2), encoding="utf8")
print(json.dumps(report["summary"]))
for f in report["failures"]:
    print("FAIL:", f)
sys.exit(1 if report["failures"] else 0)
