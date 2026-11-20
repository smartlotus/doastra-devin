"""E2: quantify first-hit criterion bias at the 20 mm displacement.

    python3 -B sprint/lanes/evid/analyze_e2.py

Reads sprint/data/historical_checkpoint_episodes.jsonl.gz (sha256 checked) and writes
reports/E2.json with, per policy x shift kind x magnitude:
  - four-class outcome decomposition (sprint.lib.goalmetrics)
  - how many "successes" (hit_current under first-hit termination) land inside the
    overlap of the new-goal and home-goal tolerance circles (class `both`)
  - the analytic fraction of the new tolerance circle covered by the home circle,
    for two 15 mm circles whose centres are `d` mm apart
"""
import gzip
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from sprint.lib import goalmetrics as gm  # noqa: E402

PACK = ROOT / "sprint/data/historical_checkpoint_episodes.jsonl.gz"
PACK_SHA256 = "e2fe0ecbe5e9ada1c18cf202bb28324e59d5b5ae7eeda3870178b6f50dde0b80"
STAGES = ("scan", "confirmation", "local_confirmation")
OUT_REP = Path(__file__).resolve().parent / "reports"

TOL_MM = 15.0          # SO100 legacy tolerance (metres 0.015 in goalmetrics)
MAIN_POLICIES = ("act_a2", "diffusion")
SUPP_POLICIES = ("act_a0",)
KINDS = ("target", "joint")


def load():
    data = PACK.read_bytes()
    assert hashlib.sha256(data).hexdigest() == PACK_SHA256, "pack digest mismatch"
    return [json.loads(line) for line in gzip.decompress(data).splitlines() if line.strip()]


def mm(row):
    """Nominal displacement magnitude in mm (target deltas are axis-aligned)."""
    return round(math.hypot(row["delta"][0], row["delta"][1]) * 1000)


def overlap_fraction(d_mm, r_mm=TOL_MM):
    """Area shared by two circles of radius r whose centres are d apart, over one circle."""
    if d_mm >= 2 * r_mm:
        return 0.0
    if d_mm <= 0:
        return 1.0
    area = 2 * r_mm * r_mm * math.acos(d_mm / (2 * r_mm)) \
        - d_mm / 2 * math.sqrt(4 * r_mm * r_mm - d_mm * d_mm)
    return area / (math.pi * r_mm * r_mm)


def cells(rows):
    """Four-class table per (variant, kind, mm) via sprint.lib."""
    table = gm.decompose(rows, gm.so100_legacy_flags,
                         lambda r: (r["variant"], r["kind"], mm(r)))
    out = []
    for (variant, kind, dist) in sorted(table):
        if kind not in KINDS:
            continue
        c = table[(variant, kind, dist)]
        n = c["n"]
        success = c["follow"] + c["both"]          # hit_current under first-hit
        lo, hi = gm.wilson(success, n)
        slo, shi = gm.wilson(c["both"], success)   # share of successes inside the overlap
        out.append({
            "policy": variant, "kind": kind, "mm": dist, "n": n,
            "invalid": c["invalid"],
            "success": success, "success_pct": round(100 * success / n, 2),
            "success_wilson95": [round(100 * lo, 2), round(100 * hi, 2)],
            "follow": c["follow"], "both": c["both"], "stale": c["stale"], "other": c["other"],
            "both_pct_of_n": round(100 * c["both"] / n, 2),
            "overlap_share_of_success_pct": round(100 * c["both"] / success, 2) if success else None,
            "overlap_share_wilson95": [round(100 * slo, 2), round(100 * shi, 2)] if success else None,
            "circle_overlap_fraction": round(overlap_fraction(dist), 4),
        })
    return out


def tracking_gain_by_cell(rows):
    """Per (policy, mm) tracking gain for kind=target, baseline = mean home endpoint.

    Same construction as E1 fig_c / the precheck: endpoint relative to the home goal
    comes from the so100_legacy adapter; the slope is gm.tracking_gain through origin.
    """
    out = []
    for policy in MAIN_POLICIES + SUPP_POLICIES:
        home_pts = [gm.so100_legacy_flags(r)[3] for r in rows
                    if r["variant"] == policy and r["kind"] == "home"
                    and r.get("valid") is not False]
        base = (sum(e[0] for e in home_pts) / len(home_pts),
                sum(e[1] for e in home_pts) / len(home_pts)) if home_pts else (0.0, 0.0)
        for dist in sorted({mm(r) for r in rows
                            if r["variant"] == policy and r["kind"] == "target"}):
            samples = [gm.so100_legacy_flags(r)[2:4] for r in rows
                       if r["variant"] == policy and r["kind"] == "target"
                       and mm(r) == dist and r.get("valid") is not False]
            if samples:
                out.append({"policy": policy, "kind": "target", "mm": dist,
                            "n": len(samples),
                            "tracking_gain": round(gm.tracking_gain(samples, base), 4)})
    return out


def object_shift_drop(rows):
    """Success-rate drop under object-only displacement (goal not moved) vs home."""
    table = gm.decompose(rows, gm.so100_legacy_flags,
                         lambda r: (r["variant"], r["kind"], mm(r)))
    out = []
    for policy in MAIN_POLICIES + SUPP_POLICIES:
        home = table.get((policy, "home", 0))
        if not home:
            continue
        home_rate = home["follow"] / home["n"]
        for dist in sorted({k[2] for k in table if k[0] == policy and k[1] == "object"}):
            c = table[(policy, "object", dist)]
            rate = (c["follow"] + c["both"]) / c["n"]
            out.append({"policy": policy, "kind": "object", "mm": dist, "n": c["n"],
                        "success_pct": round(100 * rate, 2),
                        "drop_vs_home_pp": round(100 * (home_rate - rate), 2)})
    return out


def seed_range(rows):
    seeds = sorted({r["seed"] for r in rows if r["kind"] in KINDS or r["kind"] == "home"})
    return {"min": seeds[0], "max": seeds[-1], "distinct": len(seeds),
            "repeat_values": sorted({r["repeat"] for r in rows})}


def success_check(rows):
    """decompose's follow+both must equal the raw `success` flag on valid rows."""
    bad = 0
    for r in rows:
        if r.get("valid") is False or r["kind"] not in KINDS:
            continue
        hit_current, _, _, _ = gm.so100_legacy_flags(r)
        bad += int(hit_current != bool(r["success"]))
    return bad


def main():
    rows = [r for r in load() if r["stage"] in STAGES]
    assert success_check(rows) == 0, "class decomposition disagrees with success flag"
    table = cells(rows)

    def pick(policy, kind, dist):
        return [c for c in table if c["policy"] == policy and c["kind"] == kind
                and c["mm"] == dist]

    # Headline: at 20 mm, what share of successes are overlap hits (class `both`).
    headline = []
    for policy in MAIN_POLICIES + SUPP_POLICIES:
        for kind in KINDS:
            for c in pick(policy, kind, 20):
                headline.append({
                    "policy": policy, "kind": kind, "n": c["n"],
                    "success": c["success"], "both": c["both"],
                    "overlap_share_of_success_pct": c["overlap_share_of_success_pct"],
                })

    # Observations the "15 mm tolerance + no following" story does not explain.
    unexplained = {
        "follow_at_40mm": [
            {"policy": c["policy"], "kind": c["kind"], "count": c["follow"], "n": c["n"],
             "pct": round(100 * c["follow"] / c["n"], 2)}
            for c in table if c["mm"] == 40 and c["follow"]],
        "object_shift_success_drop": object_shift_drop(rows),
        "tracking_gain_target": tracking_gain_by_cell(rows),
    }

    report = {
        "pack_sha256": PACK_SHA256,
        "stages": list(STAGES),
        "run": {"git_ref": "sprint/evid", "analysis_script": "sprint/lanes/evid/analyze_e2.py",
                "seeds": seed_range(rows)},
        "criterion": "legacy first-hit; hit_home from terminal pose (same as E1/precheck)",
        "tolerance_mm": TOL_MM,
        "geometry_overlap_fraction": {str(d): round(overlap_fraction(d), 4)
                                      for d in (10, 20, 40, 52)},
        "headline_20mm": headline,
        "table": table,
        "unexplained": unexplained,
        "cost": {"colab_units_used": 0, "gpu_hours": 0, "wall_hours": 0.01},
        "deviations": [
            "object-shift cells carry no goal displacement, so the overlap question does "
            "not apply to them; they enter the report only as the unexplained success drop",
            "act_a0 exists only at 20 mm (n=100/cell); it is reported beside the main "
            "policies, not pooled",
        ],
    }
    OUT_REP.mkdir(exist_ok=True)
    (OUT_REP / "E2.json").write_text(json.dumps(report, indent=1) + "\n")
    print("wrote reports/E2.json:", len(table), "cells")
    for h in headline:
        print(f"  {h['policy']:9s} {h['kind']:6s} 20mm  success {h['success']}/{h['n']}  "
              f"overlap share {h['overlap_share_of_success_pct']}%")


if __name__ == "__main__":
    main()
