#!/usr/bin/env python3
"""Offline claims sweep for the act/papers lane (DoAstra lane `act`).

Covers the quantitative claims of the papers group NOT already audited by
audit_act_ledger / audit_s1_claims / audit_recovery_claims / audit_f4_claims /
audit_smol_claims:

  * papers/20261105_strong_model_comparison/tables/provenance.tex —
    per-file SHA-256 prefix cells and the three ACT series digests.
  * papers/20261031_encoder_reuse_submission — every table_*.tex cell that the
    vendored numerical/ archive supports: retained/sampler/robot/encoder
    results, paired McNemar + Holm contrasts, ACT results/failures/costs,
    reproduced_* consistency against the 1300-row outcomes archive and the
    1184-row diffusion behavior archive.

  python3 -B devin/work/act/audit_sweep_claims.py   # writes audit_sweep_claims.json

Exit 0 = PASS. Python 3.11+, stdlib only. Unreproducible inputs are recorded
under "not_recomputable", never failed.
"""
import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[3]
ENC = ROOT / "papers/20261031_encoder_reuse_submission"
SMC = ROOT / "papers/20261105_strong_model_comparison"
ACT_DIR = ROOT / "reports/three_lines_completion_20261104/act"
NUM = ENC / "numerical"
OUT = Path(__file__).with_name("audit_sweep_claims.json")

report = {"audit": "offline_claims_sweep_papers_group",
          "checks": [], "failures": [], "not_recomputable": []}


def check(name, actual, expected, detail=None):
    ok = actual == expected
    e = {"name": name, "expected": expected, "actual": actual, "ok": ok}
    if detail is not None:
        e["detail"] = detail
    report["checks"].append(e)
    if not ok:
        report["failures"].append(name)
    return ok


def skip(name, why):
    report["not_recomputable"].append({"name": name, "reason": why})


def wilson(k, n, z=1.959963984540054):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


def wilson_pp(k, n):
    lo, hi = wilson(k, n)
    return f"{100*lo:.1f}--{100*hi:.1f}"


def mcnemar_exact(wins, losses):
    m = wins + losses
    if m == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(m, i) for i in range(min(wins, losses) + 1)) / 2 ** m)


def np_percentile_linear(values, q):
    s = sorted(values)
    pos = (len(s) - 1) * q / 100
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def tex_rows(path):
    body = Path(path).read_text(encoding="utf8")
    rows = []
    for line in body.splitlines():
        line = line.strip()
        if line.endswith(r"\\"):
            line = line[:-2].strip()
        if " & " in line:
            rows.append([c.strip() for c in line.split(" & ")])
    return rows


outcomes = {}
with NUM.joinpath("outcomes.csv").open(encoding="utf8", newline="") as fh:
    for r in csv.DictReader(fh):
        outcomes.setdefault(r["model"], {})[int(r["reset_seed"])] = int(r["success"])
act_oc = {}
act_stage = {}
with NUM.joinpath("ACT_OUTCOMES.csv").open(encoding="utf8", newline="") as fh:
    for r in csv.DictReader(fh):
        act_oc.setdefault(r["model"], {})[int(r["reset_seed"])] = r
stats = json.loads((NUM / "reproduced_statistics.json").read_text(encoding="utf8"))
act_stats = json.loads((NUM / "ACT_PAIRED_STATISTICS.json").read_text(encoding="utf8"))
serving = json.loads((NUM / "ACT_SERVING_COSTS.json").read_text(encoding="utf8"))
costs = json.loads((NUM / "cost_samples.json").read_text(encoding="utf8"))
manifest = json.loads((NUM / "MANIFEST.json").read_text(encoding="utf8"))

# ---------- A. provenance.tex digests ----------
prov_tex = (SMC / "tables/provenance.tex").read_text(encoding="utf8")
prov_cells = {m.group(1).strip().splitlines()[-1].strip(): m.group(2)
              for m in re.finditer(
    r"([^&\\]+?) & [^&]+? & \\texttt\{([0-9a-f]{16})\}", prov_tex)}

def sha_full(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha16(path):
    return sha_full(path)[:16]

def series_digest(items):
    return hashlib.sha256(json.dumps(sorted(items), separators=(",", ":"))
                        .encode("ascii")).hexdigest()[:16]

act_csv = list(csv.DictReader((ACT_DIR / "final_results/ACT_RESULTS.csv")
                              .open(encoding="utf8", newline="")))
acc_paths = sorted(ACT_DIR.glob("continuation[0-9][0-9][0-9]/ACCEPTANCE0[3-6][0-9].json"),
                   key=lambda p: p.name)
originals = set()
for p in [ACT_DIR / "ACCEPTANCE029.json", *acc_paths]:
    for c in json.loads(p.read_text(encoding="utf8"))["native_commits"]:
        originals.add(c["unit"])
historical = [(f"ACT historical counter {r['id']}", ROOT / r["source"])
              for r in act_csv
              if r["outcome"] in ("SUCCESS", "FAILURE") and r["id"] not in originals]
sci = {p.stem[-3:]: p for p in
       ACT_DIR.glob("continuation[0-9][0-9][0-9]/SCIENCE[0-9][0-9][0-9].json")}

file_rows = {
    "ACT output contract": ROOT / "plans/pusht_formal_act_20261022/OUTPUT_CONTRACT.json",
    "ACT training pool": ROOT / "deliverables/pusht_dataset192_20261022/manifest.json",
    "ACT 48-unit rehash": ACT_DIR / "RAW48_ANALYSIS.json",
    "ACT final results": ACT_DIR / "final_results/ACT_RESULTS.csv",
    "ACT final summary": ACT_DIR / "final_results/ACT_SUMMARY.json",
    "ACT final report": ACT_DIR / "final_results/ACT_RESULT_REPORT.md",
    "ACT 043--054 cloud byte audit":
        ACT_DIR / "cloud_first/evidence043_054/ACT_MISSING_LOCAL_CLOUD_AUDIT.json",
    "ACT 043--054 cloud audit binding": ACT_DIR / "cloud_first/evidence043_054/BINDING.json",
    "ACT 029 batch": sci["029"],
    "SmolVLA terminal acceptance":
        ROOT / "reports/three_lines_completion_20261031/smolvla/recovery054_native/ACCEPTANCE054.json",
    "SmolVLA paired analysis":
        ACT_DIR.parent / "smol/final_analysis003/final_pilot_result001/ANALYSIS.json",
    "pi0 final behavior": ROOT / "reports/three_lines_completion_20261104/pi0/FINAL_BEHAVIOR.csv",
    "pi0 recomputation": ROOT / "reports/three_lines_completion_20261104/pi0/LOCAL_RECOMPUTATION.json",
    "Retained 100-state comparison":
        ROOT / "reports/20261019_l1_envelope_paper_closeout_v1/BEHAVIOR_COMPARISON.csv",
}
missing_files = [k for k, v in file_rows.items() if not Path(v).exists()]
check("provenance vendored source files", missing_files, [])
for label, path in file_rows.items():
    check(f"provenance digest {label}", sha16(path) if Path(path).exists() else None,
          prov_cells.get(label))
hist_vendored = [(l, p) for l, p in historical if Path(p).exists()]
for label, path in hist_vendored:
    check(f"provenance digest {label}", sha16(path), prov_cells.get(label))
check("historical counter rows in tex", len(historical), 48)
skip("ACT historical counters digests + series",
     f"all {len(historical)} counter sources are Windows paths "
     "(C:\\Users\\...COMMIT.json); the 48 tex rows and the series digest "
     "cannot be recomputed in the clone")
groups = {
    "ACT trace rehashes": [(f"ACT {rev} trace rehash", sha_full(p))
                           for rev, p in sorted(sci.items()) if rev != "029"],
    "ACT native batch receipts": [(f"ACT {p.stem[-3:]} batch", sha_full(p)) for p in acc_paths],
}
check("act series group sizes",
      {k: len(v) for k, v in groups.items()},
      {"ACT trace rehashes": 33, "ACT native batch receipts": 33})
for g, items in groups.items():
    check(f"provenance series {g}", series_digest(items), prov_cells.get(g))
smol_run_rows = [l for l in prov_cells
                 if l.startswith("SmolVLA") and l not in
                 ("SmolVLA terminal acceptance", "SmolVLA paired analysis")]
check("provenance unvendored SMOL_RUN rows", len(smol_run_rows), 6)
skip("provenance SMOL_RUN digests",
     f"Windows run root unvendored; rows present: {sorted(smol_run_rows)}")
check("provenance.tex row count", len(prov_cells), 23,
      detail="14 file rows + 3 series rows + 6 SMOL_RUN rows")

# ---------- B. retained results tables ----------
check("outcomes membership",
      (len(outcomes), all(len(v) == 100 for v in outcomes.values()),
       len({tuple(sorted(v)) for v in outcomes.values()})),
      (13, True, 1), detail="13 models x 100 shared reset ids")

RES = {  # label, model key, results-table row expected cells
    "FTE 6101": "fte_6101", "FTE 6102": "fte_6102",
    "Frozen 6101": "imagenet_frozen_6101", "Frozen 6102": "imagenet_frozen_6102",
    "FT 6101": "imagenet_finetuned_6101", "FT 6102": "imagenet_finetuned_6102",
    "DDPM100": "teacher", "Hold": "hold",
}
for row in tex_rows(ENC / "table_results.tex"):
    label = row[0].replace(r"\_", "_")
    model = RES[label]
    k = sum(outcomes[model].values())
    lo, hi = wilson(k, 100)
    check(f"table_results {label} k/n", row[1], f"{k}/100")
    check(f"table_results {label} wilson", row[2], f"{100*lo:.1f}--{100*hi:.1f}")
    rec = costs[model]
    p50 = np_percentile_linear(rec["warm_ms"], 50)
    p95 = np_percentile_linear(rec["warm_ms"], 95)
    check(f"table_results {label} params",
          row[3], f'{rec["parameters"] / 1e6:.2f}')
    fmt = ".0f" if rec["parameters"] > 1e8 else ".2f"
    check(f"table_results {label} p50/p95", row[4],
          f"{p50:{fmt}}/{p95:{fmt}}")
    check(f"reproduced_statistics summary {model}",
          stats["summary"][model]["successes"], k)

check("act_results 7101",
      tex_rows(ENC / "table_act_results.tex")[0],
      ["ACT 7101", "34/100", wilson_pp(34, 100), "51.55", "separate"])
check("act_results 7102",
      tex_rows(ENC / "table_act_results.tex")[1],
      ["ACT 7102", "33/100", wilson_pp(33, 100), "51.55", "separate"])
check("act deployed params",
      serving["profiles"][0]["deployed_parameters"] / 1e6, 51.549058,
      detail="51.55 M shown in table_act_results")

# ---------- C. paired contrasts (outcomes.csv, 15 contrasts) ----------
def paired_diff(ref, cand, pool):
    seeds = sorted(pool[ref])
    w = sum(pool[cand][s] == 1 and pool[ref][s] == 0 for s in seeds)
    l = sum(pool[cand][s] == 0 and pool[ref][s] == 1 for s in seeds)
    return w, l, sum(pool[cand][s] for s in seeds) - sum(pool[ref][s] for s in seeds)

fams = defaultdict(list)
for key, c in stats["contrasts"].items():
    cand, ref = key.split("_minus_", 1)
    w, l, diff = paired_diff(ref, cand, outcomes)
    check(f"contrast {key} wins/losses/pp", (w, l, diff),
          (c["wins"], c["losses"], c["difference_pp"]))
    check(f"contrast {key} exact mcnemar",
          round(mcnemar_exact(w, l), 12), round(c["mcnemar_p"], 12))
    if "holm_family" in c:
        fams[c["holm_family"]].append(key)
check("contrast count", len(stats["contrasts"]), 15)
check("holm families", {k: len(v) for k, v in fams.items()},
      {"original_four_bc": 4, "later_four_robot_prior": 4,
       "later_two_encoder_control": 2, "later_three_sampler": 3})
for fam, keys in fams.items():
    ordered = sorted(keys, key=lambda k: stats["contrasts"][k]["mcnemar_p"])
    prev = 0.0
    for i, key in enumerate(ordered):
        prev = max(prev, min(1.0, (len(keys) - i) * stats["contrasts"][key]["mcnemar_p"]))
        check(f"holm {fam} {key}", round(stats["contrasts"][key]["holm_p"], 12),
              round(prev, 12))

PAIRED_TEX = {  # file: (contrast key, signed pp, formatted holm p)
    "table_paired.tex": [("fte_6101_minus_imagenet_frozen_6101", "+31", "6.2e-06"),
                         ("fte_6101_minus_imagenet_finetuned_6101", "+34", "2.3e-07"),
                         ("fte_6102_minus_imagenet_frozen_6102", "+31", "1e-06"),
                         ("fte_6102_minus_imagenet_finetuned_6102", "+26", "2.4e-05")],
    "table_robot_paired.tex": [("r3m_6101_minus_fte_6101", "-47", "5.7e-14"),
                              ("r3m_6101_minus_imagenet_frozen_6101", "-16", "0.0008"),
                              ("r3m_6102_minus_fte_6102", "-36", "4.5e-09"),
                              ("r3m_6102_minus_imagenet_frozen_6102", "-5", "0.3")],
    "table_sampler_paired.tex": [("ddim25_minus_teacher", "+3", "0.73"),
                                 ("ddim25_minus_fte_6101", "+24", "7.7e-05"),
                                 ("ddim25_minus_fte_6102", "+33", "1.1e-07")],
}
for fname, expect in PAIRED_TEX.items():
    rows = tex_rows(ENC / fname)
    check(f"{fname} row count", len(rows), len(expect))
    for i, (key, pp, holm) in enumerate(expect):
        c = stats["contrasts"][key]
        check(f"{fname} row {i} cells",
              (rows[i][1], rows[i][3], rows[i][4]),
              (pp, f"{c['wins']}/{c['losses']}", holm))
        ci = c["paired_bootstrap_95_pp"]
        check(f"{fname} row {i} bootstrap CI text",
              rows[i][2], f"$[{ci[0]:.0f},{ci[1]:.0f}]$")

# ---------- D. ACT paired + failures + serving ----------
act_pairs_expect = {"act_7101_minus_fte_6101": ("-16", "[-28,-3]", "14/30", "0.0679"),
                    "act_7101_minus_fte_6102": ("-7", "[-20,6]", "20/27", "0.56"),
                    "act_7101_minus_ddim25": ("-40", "[-52,-28]", "7/47", "1.15e-07"),
                    "act_7102_minus_fte_6101": ("-17", "[-29,-5]", "13/30", "0.0549"),
                    "act_7102_minus_fte_6102": ("-8", "[-20,5]", "17/25", "0.56"),
                    "act_7102_minus_ddim25": ("-41", "[-52,-30]", "4/45", "4.94e-09")}
ref_map = {"fte_6101": "fte_6101", "fte_6102": "fte_6102", "ddim25": "ddim25"}
act_contrasts = act_stats["contrasts"]
act_fam = list(act_contrasts)
act_holm = {}
ordered = sorted(act_contrasts, key=lambda k: act_contrasts[k]["exact_mcnemar_p"])
prev = 0.0
for i, key in enumerate(ordered):
    prev = max(prev, min(1.0, (len(ordered) - i) * act_contrasts[key]["exact_mcnemar_p"]))
    act_holm[key] = prev
act_tex_rows = tex_rows(ENC / "table_act_paired.tex")
for i, (key, (pp, ci, wl, holm)) in enumerate(act_pairs_expect.items()):
    act, ref = key.split("_minus_")
    seeds = sorted(act_oc[act])
    w = sum(int(act_oc[act][s]["success"]) == 1 and outcomes[ref_map[ref]][s] == 0 for s in seeds)
    l = sum(int(act_oc[act][s]["success"]) == 0 and outcomes[ref_map[ref]][s] == 1 for s in seeds)
    c = act_contrasts[key]
    check(f"act contrast {key} wins/losses recomputed", (w, l), (c["wins"], c["losses"]))
    check(f"act contrast {key} exact mcnemar recomputed",
          round(mcnemar_exact(w, l), 12), round(c["exact_mcnemar_p"], 12))
    check(f"act contrast {key} holm recomputed", round(act_holm[key], 12),
          round(c["holm_p"], 12))
    check(f"table_act_paired row {key}",
          (act_tex_rows[i][1], act_tex_rows[i][2], act_tex_rows[i][3], act_tex_rows[i][4]),
          (pp, "$" + ci + "$", wl, holm))
check("act_paired families", sorted({c["holm_family"] for c in act_contrasts.values()}),
      ["new_six_ACT_retained_contrasts"])
check("act_paired summary", (act_stats["summary"]["act_7101"]["successes"],
                             act_stats["summary"]["act_7102"]["successes"]), (34, 33))

fail_rows = tex_rows(ENC / "table_act_failures.tex")
for row, model in zip(fail_rows, ("act_7101", "act_7102")):
    fails = [r for r in act_oc[model].values() if r["success"] == "0"]
    pos_only = sum(float(r["final_dxy"]) <= 0.015 for r in fails)
    check(f"table_act_failures {model}",
          (row[1], row[2], row[3]),
          (f"{len(fails)}/100", str(pos_only), str(len(fails) - pos_only)))
    check(f"act_failures stage partition {model}",
          sum(Counter(r["stage"] for r in fails).values()), len(fails))

cost_rows = tex_rows(ENC / "table_act_costs.tex")
prof = {(p["seed"], p["repeat"]): p for p in serving["profiles"]}
for i, row in enumerate(cost_rows):
    key = tuple(int(x) for x in row[0].split("/"))
    p = prof[key]
    check(f"table_act_costs {row[0]}",
          (row[1], row[2], row[3], row[4]),
          (str(round(p["construction_ms"])), f'{p["first_query_ms"]:.1f}',
           f'{p["query_p50_ms"]:.2f}/{p["query_p95_ms"]:.2f}',
           f'{p["peak_allocated_bytes"] / 2**20:.1f}/{p["peak_reserved_bytes"] / 2**20:.0f}'))
check("serving profiles distinct checkpoints",
      len({p["sealed_checkpoint_sha256"] for p in serving["profiles"]}), 2)

# ---------- E. sampler / robot / encoder-control result rows ----------
for row, model in zip(tex_rows(ENC / "table_sampler_result.tex"),
                      ("ddim25", "r3m_6101", "r3m_6102")):
    k = sum(outcomes[model].values())
    rec = costs[model]
    check(f"table_sampler_result {model}",
          (row[1], row[2], row[3],
           row[4]),
          (f"{k}/100", wilson_pp(k, 100), f'{rec["parameters"] / 1e6:.2f}',
           f'{np_percentile_linear(rec["warm_ms"], 50):.0f}/'
           f'{np_percentile_linear(rec["warm_ms"], 95):.0f}'
           if model == "ddim25" else
           f'{np_percentile_linear(rec["warm_ms"], 50):.2f}/'
           f'{np_percentile_linear(rec["warm_ms"], 95):.2f}'))

enc_rows = tex_rows(ENC / "table_encoder_control.tex")
for i, (seed, exp) in enumerate((("6101", ("50", "4", "+46", "$[36,56]$", "6.96e-13")),
                                 ("6102", ("41", "10", "+31", "$[21,41]$", "1.23e-07")))):
    k = sum(outcomes[f"fte_{seed}"].values())
    u = sum(outcomes[f"untrained_{seed}"].values())
    c = stats["contrasts"][f"fte_{seed}_minus_untrained_{seed}"]
    check(f"encoder_control {seed} cells",
          (enc_rows[i][1], enc_rows[i][2], enc_rows[i][3], enc_rows[i][4], enc_rows[i][5]),
          (f"{k}/100", f"{u}/100", f'+{c["difference_pp"]:.0f}', exp[3],
           f'{c["holm_p"]:.3g}'))
    check(f"encoder_control {seed} vs expected text",
          (exp[0], exp[1], exp[2], exp[4]), (str(k), str(u),
           f'+{c["difference_pp"]:.0f}', f'{c["holm_p"]:.3g}'))

# ---------- F. reproduced_* consistency ----------
dev = json.loads((NUM / "reproduced_development.json").read_text(encoding="utf8"))
for fname, arms in (("development_local_pilot.json", ("base", "ungated", "gated")),
                    ("development_factor_pilot.json", ("harddemo", "softself", "hardself"))):
    pairs = json.loads((NUM / fname).read_text(encoding="utf8"))["reading"]["pairs"]
    for arm in arms:
        for phase, prefix in (("recovery", "candidate"), ("retention", "retention")):
            sub = [p for p in pairs if p["state_id"].startswith(prefix)]
            got = dev["counts"][fname][arm][phase]
            check(f"reproduced_dev {fname} {arm} {phase}",
                  (sum(p[arm] for p in sub), len(sub)),
                  (got["successes"], got["n"]))
check("development pilots vendored",
      all((NUM / f).exists() for f in
          ("development_local_pilot.json", "development_factor_pilot.json",
           "development_fresh.json", "development_shared_cut.json")), True)

diff_rows = list(csv.DictReader(NUM.joinpath("diffusion_behavior.csv")
                                .open(encoding="utf8", newline="")))
check("diffusion rows", len(diff_rows), 1184)
dsummary = json.loads((NUM / "diffusion_summary.json").read_text(encoding="utf8"))
diff_calc = {}
for r in diff_rows:
    key = (r["updates"], r["seed"])
    diff_calc.setdefault(key, []).append(r)
for b in dsummary["behavior"]:
    key = (str(b["updates"]), None)
    rows = [r for (u, s), rr in diff_calc.items() if u == str(b["updates"]) for r in rr]
    check(f"diffusion behavior {b['updates']} valid", len(rows), b["valid"])
    check(f"diffusion behavior {b['updates']} successes",
          sum(r["success"] == "True" for r in rows), b["successes"])
    check(f"diffusion behavior {b['updates']} categories",
          {"position_never_reached": sum(r["failure_category"] == "position_never_reached" for r in rows),
           "position_and_yaw_reached_at_different_times": sum(r["failure_category"] == "position_and_yaw_reached_at_different_times" for r in rows),
           "position_reached_yaw_never_reached": sum(r["failure_category"] == "position_reached_yaw_never_reached" for r in rows),
           "success": sum(r["success"] == "True" for r in rows)},
          b["categories"])
for c in dsummary["contrasts"]:
    short = [r for (u, s), rr in diff_calc.items() if u == "1000" and s == str(c["seed"]) for r in rr]
    long = [r for (u, s), rr in diff_calc.items() if u == "4000" and s == str(c["seed"]) for r in rr]
    by_reset = {r["reset"]: r for r in short}
    gain = sum(1 for r in long if r["success"] == "True" and by_reset[r["reset"]]["success"] == "False")
    loss = sum(1 for r in long if r["success"] == "False" and by_reset[r["reset"]]["success"] == "True")
    check(f"diffusion contrast seed {c['seed']}",
          (len(short), len(long), sum(r["success"] == "True" for r in short),
           sum(r["success"] == "True" for r in long), gain, loss),
          (c["valid"], c["valid"], c["short_success"], c["long_success"], c["gain"], c["loss"]))
    check(f"diffusion contrast seed {c['seed']} mcnemar",
          round(mcnemar_exact(gain, loss), 12), round(c["p"], 12))
diffs = [(sum(r["success"] == "True" for r in long_) - sum(r["success"] == "True" for r in short_)) / len(short_) * 100
         for c in dsummary["contrasts"]
         for short_ in [[r for (u, s), rr in diff_calc.items() if u == "1000" and s == str(c["seed"]) for r in rr]]
         for long_ in [[r for (u, s), rr in diff_calc.items() if u == "4000" and s == str(c["seed"]) for r in rr]]]
check("diffusion mean_difference_pp", round(sum(diffs) / len(diffs), 9),
      round(dsummary["mean_difference_pp"], 9))
sd = math.sqrt(sum((x - sum(diffs) / len(diffs)) ** 2 for x in diffs) / (len(diffs) - 1))
check("diffusion seed_difference_sd_pp", round(sd, 9), round(dsummary["seed_difference_sd_pp"], 9))
check("diffusion comparable flags", dsummary["comparable"]["original_batches"], 15)

man = json.loads((NUM / "MANIFEST.json").read_text(encoding="utf8"))
check("manifest counts", (man["models"], man["outcomes"], man["contrasts"], man["cost_records"]),
      (13, 1300, 15, 11))
unvendored_manifest = [f for f in man["files"] if not (NUM / f).exists()]
check("manifest unvendored files", unvendored_manifest,
      ["correction_predictions.npz", "development_shared_cut_traces.npz"])
pkg_sha = json.loads((NUM / "PACKAGE_SHA256.json").read_text(encoding="utf8"))
for f, h in man["files"].items():
    if (NUM / f).exists():
        check(f"manifest digest {f}", sha16(NUM / f), h[:16])
check("package sha256 file exists", bool(pkg_sha), True)

# ---------- G. not recomputable ----------
skip("table_loading.tex timings",
     "loading/construction times for retained models are not in numerical/ "
     "(cost_samples carries only warm_ms); source profile unvendored")
skip("paired bootstrap intervals redraw",
     "numpy rng seed 7301 resampling is not stdlib; recorded intervals checked "
     "against table cells instead")
skip("correction_mae_mm npz",
     "correction_predictions.npz not vendored in numerical/; MAE 3.48/1.19 mm "
     "unverifiable offline")
skip("development_fresh / shared_cut internals",
     "row-level semantics unvendored beyond file presence and counts; the "
     "manuscript only cites them qualitatively")
skip("diffusion batch_bootstrap_95_pp + training curve",
     "bootstrap draws and diffusion_training_curve.csv reduction unvendored "
     "as numpy work; summary cells verified against the behavior CSV")
skip("manuscript prose numbers",
     "prose not bound to tables was spot-checked via table cells; full prose "
     "extraction is out of sweep scope")

report["summary"] = {"checks": len(report["checks"]),
                     "failures": len(report["failures"]),
                     "not_recomputable": len(report["not_recomputable"])}
OUT.write_text(json.dumps(report, indent=2), encoding="utf8")
print(json.dumps(report["summary"]))
for f in report["failures"]:
    print("FAIL:", f)
sys.exit(1 if report["failures"] else 0)
