#!/usr/bin/env python3
"""P3 analysis: success tables, four-way decomposition, tracking gain, DDIM-10 qualifier.

Reads rows/P3.*.jsonl.gz and writes reports/P3.analysis.json (merged into P3.json by the
report writer). All metrics come from sprint/lib/goalmetrics.py — nothing reimplemented.

    python3 -B sprint/lanes/pub/analyze_p3.py
"""
from __future__ import annotations

import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from sprint.lib import goalmetrics as gm  # noqa: E402

LANE = ROOT / "sprint/lanes/pub"


def load_rows():
    rows = []
    for f in sorted(LANE.glob("rows/P3.*.jsonl.gz")):
        rows += [json.loads(l) for l in gzip.decompress(f.read_bytes()).splitlines() if l.strip()]
    return rows


def success_table(summary):
    """n / success rate per (model, kind, shift) x criterion — the 'success vs amplitude' data."""
    out = []
    for c in summary["cells"]:
        rec = {k: c[k] for k in ("platform", "policy_id", "arm", "train_seed", "kind", "shift")}
        rec["n"] = c["n"]
        rec["invalid"] = c["invalid"]
        for crit in gm.CRITERIA:
            rec[f"success_{crit}"] = round(c[f"success_{crit}"] / c["n"], 4) if c["n"] else None
        out.append(rec)
    return out


def class_table(rows, criterion):
    """Four-way outcome classes per (model, kind, shift)."""
    table = gm.decompose(rows, lambda r: gm.sprint_flags(r, criterion),
                         lambda r: (r["policy_id"], r["arm"], r["kind"],
                                    gm.shift_magnitude(r)))
    out = []
    for (policy, arm, kind, shift), counts in sorted(table.items(), key=repr):
        n = counts["n"]
        out.append({"policy_id": policy, "arm": arm, "kind": kind, "shift": shift,
                    "n": n, "invalid": counts["invalid"],
                    **{cls: round(counts[cls] / n, 4) if n else None for cls in gm.CLASSES}})
    return out


def gain_with_ci(rows):
    """Goal-only tracking gain per model at every evaluated shift + seed-level bootstrap CI."""
    by_model_goal = defaultdict(list)
    home_ep = defaultdict(list)
    for r in rows:
        if not r["valid"]:
            continue
        mk = gm.model_key(r)
        if r["kind"] == "home":
            home_ep[mk].append((tuple(r["endpoint"]), r["reset_seed"]))
        elif r["kind"] == "goal":
            by_model_goal[mk].append(r)
    out = []
    for mk, grows in sorted(by_model_goal.items(), key=repr):
        home = home_ep.get(mk, [])
        base = (sum(e[0] for e, _ in home) / len(home),
                sum(e[1] for e, _ in home) / len(home)) if home else (0.0, 0.0)
        by_shift = defaultdict(list)
        for r in grows:
            by_shift[gm.shift_magnitude(r)].append((tuple(r["g"]), tuple(r["endpoint"]),
                                                    r["reset_seed"]))
        for shift, samples in sorted(by_shift.items()):
            seeds = {}
            for g, ep, s in samples:
                seeds.setdefault(s, []).append((g, ep))
            point = gm.tracking_gain([(g, ep) for g, ep, _ in samples], base)

            def per_seed_stat(seed_list):
                pooled = [x for s in seed_list for x in seeds[s]]
                return gm.tracking_gain(pooled, base)

            lo, hi = gm.bootstrap_ci(sorted(seeds), per_seed_stat)
            out.append({"policy_id": mk[1], "arm": mk[2], "shift": shift, "n": len(samples),
                        "tracking_gain": round(point, 4),
                        "ci95": [round(lo, 4), round(hi, 4)]})
    return out


def ddim10_qualifier(summary):
    """True when DDIM-10 home success is within 10pp of default-sampling home success."""
    def home_rate(policy, arm, criterion):
        for c in summary["cells"]:
            if (c["policy_id"], c["arm"], c["kind"]) == (policy, arm, "home") and c["n"]:
                return c[f"success_{criterion}"] / c["n"]
        return None
    rates = {}
    for crit in gm.CRITERIA:
        default = home_rate("diffusion_pusht", "PUBLIC", crit)
        ddim = home_rate("diffusion_pusht", "PUBLIC_DDIM10", crit)
        rates[crit] = {"default": round(default, 4) if default is not None else None,
                       "ddim10": round(ddim, 4) if ddim is not None else None,
                       "diff_pp": (round((ddim - default) * 100, 2)
                                   if default is not None and ddim is not None else None)}
    # Qualified iff DDIM-10 stays within 10pp of default sampling on every criterion —
    # the workorder names no criterion, so the conservative reading (all three) applies.
    diffs = [abs(r["diff_pp"]) for r in rates.values() if r["diff_pp"] is not None]
    qualified = bool(diffs) and max(diffs) <= 10.0
    return {"ddim10_qualified": qualified, "home_success": rates}


def main():
    rows = load_rows()
    if not rows:
        raise SystemExit("no P3 rows found")
    summary = gm.standard_summary(rows)
    platform = "gym_pusht"
    primary_crit = gm.primary_criterion(
        summary, [(platform, "diffusion_pusht", "PUBLIC", None)])
    shift = gm.max_shift(summary, platform)
    gate = gm.gate_diagnosis(summary, platform, shift, primary_crit,
                           gate="G1", primary="diffusion_pusht", arm="PUBLIC")
    analysis = {
        "n_rows": len(rows),
        "n_invalid": sum(1 for r in rows if not r["valid"]),
        "files": len(list(LANE.glob("rows/P3.*.jsonl.gz"))),
        "primary_criterion": primary_crit,
        "success_table": success_table(summary),
        "class_table": {crit: class_table(rows, crit) for crit in gm.CRITERIA},
        "tracking_gain": gain_with_ci(rows),
        "gate": gate,
        **ddim10_qualifier(summary),
    }
    out = LANE / "reports" / "P3.analysis.json"
    out.write_text(json.dumps(analysis, ensure_ascii=False, indent=1) + "\n")
    print(f"{out.relative_to(ROOT)}: {len(rows)} rows, gate={gate['overall']}, "
          f"ddim10_qualified={analysis['ddim10_qualified']}")


if __name__ == "__main__":
    main()
