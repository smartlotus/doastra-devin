#!/usr/bin/env python3
"""Offline scaffold for pre-registered test `a-sustained-divergence-v1`.

Computes the sustained-vs-transient divergence split for matched
COMPLETE_NEW_PREFIX vs NEW_FIRST_ACTION_ONLY head pairs and the class-
stratified outcome contrast, per devin/work/a/PROSPECTIVE_SIGNAL.md.

Real-data path: --journals <path to per-head shared-control pose journals>
records {root_id, head, epoch, old_age, shared_controls_up_to_48,
          poses_first: [[x,y,yaw],...], poses_new: [[x,y,yaw],...],
          outcome_new, outcome_first}. Real journals are NOT vendored in the
repo -> mode prints INPUT_REQUIRED until the archive/derived table exists.

Default mode runs synthetic fixtures in devin/work/a/fixtures/ that prove
the logic on positive, negative and boundary cases. Stdlib only.
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
EPS = 2.0
DIVERGENCE_WINDOW = 6       # controls 1..6
SUSTAIN_CONTROL = 24        # control 24
MIN_SHARED = 6
BOOT_SEED = 2611161401
BOOT_REPS = 5000


def gap(first, new):
    """Diagnostic gap() convention: [mm xy distance, |deg yaw diff|]."""
    return [1000.0 * ((first[0] - new[0]) ** 2 + (first[1] - new[1]) ** 2) ** 0.5,
            abs(first[2] - new[2])]


def classify(rec):
    """Return divergence class for one matched head record."""
    if rec["shared_controls_up_to_48"] < MIN_SHARED:
        return "excluded_short"
    if "gaps" in rec:
        # Real-data path: precomputed [mm xy, |deg yaw|] per shared control
        # in the frozen diagnostic's gap() convention.
        gaps = [max(g) for g in rec["gaps"][:rec["shared_controls_up_to_48"]]]
    else:
        n = min(len(rec["poses_first"]), len(rec["poses_new"]))
        gaps = [max(gap(rec["poses_first"][i], rec["poses_new"][i]))
                for i in range(min(n, rec["shared_controls_up_to_48"]))]
    peak6 = max(gaps[:DIVERGENCE_WINDOW])
    if peak6 <= EPS:
        return "non_divergent"
    if len(gaps) < SUSTAIN_CONTROL:
        return "six_obs_no_24"
    return "sustained" if gaps[SUSTAIN_CONTROL - 1] > EPS else "transient"


def outcome_pair(rec):
    return f'{rec["outcome_new"]}/{rec["outcome_first"]}'


def contrast(rows):
    """(NEW wins - NEW loses) / denominator over outcome-pair counts."""
    win = rows.get("SUCCESS/TIMEOUT", 0) + rows.get("SUCCESS/ENVELOPE_REFUSAL", 0)
    lose = rows.get("TIMEOUT/SUCCESS", 0) + rows.get("ENVELOPE_REFUSAL/SUCCESS", 0)
    den = sum(rows.values())
    return {"pairs": dict(rows), "n": den,
            "contrast": (win - lose) / den if den else None}


def analyze(records):
    heads = {}
    for rec in records:
        cls = classify(rec)
        key = (rec["epoch"], rec["old_age"])
        heads.setdefault(key, []).append({"root_id": rec["root_id"], "head": rec["head"],
                                          "class": cls, "pair": outcome_pair(rec)})
    report = {"spec": "a-sustained-divergence-v1", "epsilon": EPS,
              "classes": Counter(), "by_class": {}, "by_stratum": {}}
    for key, rows in sorted(heads.items()):
        by_class = {}
        for r in rows:
            report["classes"][r["class"]] += 1
            if r["class"] in ("excluded_short", "six_obs_no_24"):
                continue
            by_class.setdefault(r["class"], Counter())[r["pair"]] += 1
        report["by_stratum"][f"{key[0]}/{key[1]}"] = {
            "denominator": len(rows),
            "by_class": {c: contrast(v) for c, v in by_class.items()},
        }
        for c, v in by_class.items():
            report["by_class"].setdefault(c, Counter()).update(v)
    report["by_class"] = {c: contrast(v) for c, v in report["by_class"].items()}
    report["classes"] = dict(report["classes"])
    return report


def bootstrap_class_contrast(records):
    """Root-clustered stratified draws over sustained-vs-transient contrast
    difference (sustained - transient). Returns percentile-95 envelope."""
    def diff(sample):
        by_class = {}
        for rec in sample:
            cls = classify(rec)
            if cls in ("excluded_short", "six_obs_no_24"):
                continue
            by_class.setdefault(cls, Counter())[outcome_pair(rec)] += 1
        s, t = contrast(by_class.get("sustained", {})), contrast(by_class.get("transient", {}))
        if s["contrast"] is None or t["contrast"] is None:
            return None
        return s["contrast"] - t["contrast"]

    # Root-clustered: resample whole roots within each stratum (root = unit).
    strata = {}
    for rec in records:
        strata.setdefault((rec["epoch"], rec["old_age"]), {}).setdefault(
            rec["root_id"], []).append(rec)
    rng = random.Random(BOOT_SEED)
    draws = []
    for _ in range(BOOT_REPS):
        sample = []
        for roots in strata.values():
            root_list = list(roots.values())
            for _ in root_list:
                sample.extend(root_list[rng.randrange(len(root_list))])
        d = diff(sample)
        if d is not None:
            draws.append(d)
    if not draws:
        return None
    draws.sort()
    lo = draws[int(0.025 * len(draws))]
    hi = draws[min(len(draws) - 1, int(0.975 * len(draws)))]
    return {"n": len(draws), "lower": lo, "upper": hi}


def fixture_records():
    fx = json.loads((HERE / "fixtures" / "heads.json").read_text())
    return fx


def run_fixtures():
    records = fixture_records()
    report = analyze(records)
    classes = report["classes"]
    exp = json.loads((HERE / "fixtures" / "expected.json").read_text())
    checks = [
        ("fixture class counts", classes == exp["classes"], classes),
        ("fixture sustained outcome pairs",
         report["by_class"]["sustained"]["pairs"] == exp["sustained_pairs"],
         report["by_class"]["sustained"]["pairs"]),
        ("fixture transient outcome pairs",
         report["by_class"]["transient"]["pairs"] == exp["transient_pairs"],
         report["by_class"]["transient"]["pairs"]),
        ("fixture non_divergent pairs",
         report["by_class"]["non_divergent"]["pairs"] == exp["non_divergent_pairs"],
         report["by_class"]["non_divergent"]["pairs"]),
        ("fixture stratum 24/1 denominator",
         report["by_stratum"]["24/1"]["denominator"] == exp["strata_24_1_n"],
         report["by_stratum"]["24/1"]["denominator"]),
        ("sustained > transient contrast separation on synthetic data",
         report["by_class"]["sustained"]["contrast"]
         > report["by_class"]["transient"]["contrast"],
         (report["by_class"]["sustained"]["contrast"],
          report["by_class"]["transient"]["contrast"])),
    ]
    env = bootstrap_class_contrast(records)
    checks.append(("bootstrap envelope produced", env is not None and env["n"] > 0, env))
    out = {"mode": "fixtures", "report": report, "envelope_sustained_minus_transient": env,
           "checks": [{"check": c, "pass": bool(p), "detail": d} for c, p, d in checks]}
    for c, p, d in checks:
        print(("PASS" if p else "FAIL"), c, ":", d)
    ok = all(p for _, p, _ in checks)
    out["status"] = "SCAFFOLD_PASS" if ok else "SCAFFOLD_FAIL"
    (HERE / "reproduction" / "PROSPECTIVE_FIXTURE_RESULT.json").write_text(json.dumps(out, indent=1))
    return 0 if ok else 2


def run_journals(path):
    p = Path(path)
    if not p.exists():
        print("INPUT_REQUIRED: per-head shared-control pose journals are not vendored.")
        print("Produce them with reproduce_a2_journals.py -> reproduction/A2S_SIGNAL_JOURNALS.json")
        return 3
    payload = json.loads(p.read_text())
    records = payload["records"] if isinstance(payload, dict) else payload
    report = analyze(records)
    report["envelope_sustained_minus_transient"] = bootstrap_class_contrast(records)
    print(json.dumps(report, indent=1))
    return 0


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "--journals":
        return run_journals(sys.argv[2])
    return run_fixtures()


if __name__ == "__main__":
    raise SystemExit(main())
