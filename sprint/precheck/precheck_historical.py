"""Architect pre-check: do the historical checkpoints follow a displaced goal?

Reads the packed legacy episode rows and writes PRECHECK_RESULT.json and PRECHECK.md next to
this file. No simulator, model or network access.

    python3 -B sprint/precheck/precheck_historical.py
"""
import gzip
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sprint.lib import goalmetrics as gm  # noqa: E402

PACK = ROOT / "sprint/data/historical_checkpoint_episodes.jsonl.gz"
PACK_SHA256 = "e2fe0ecbe5e9ada1c18cf202bb28324e59d5b5ae7eeda3870178b6f50dde0b80"
STAGES = ("scan", "confirmation", "local_confirmation")  # same checkpoints, disjoint reset seeds
POLICIES = ("act_a0", "act_a2", "diffusion")


def load():
    raw = PACK.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PACK_SHA256:
        raise SystemExit("packed evidence changed")
    return [json.loads(line) for line in gzip.decompress(raw).splitlines()]


def magnitude_mm(row):
    return round(1000 * math.hypot(*row["delta"]))


def main():
    rows = [r for r in load() if r["stage"] in STAGES and r["variant"] in POLICIES]
    table = gm.decompose(rows, gm.so100_legacy_flags,
                         lambda r: (r["variant"], r["kind"], magnitude_mm(r)))
    cells = []
    for (policy, kind, mm), c in sorted(table.items()):
        n = c["n"]
        cell = {"policy": policy, "kind": kind, "shift_mm": mm, "n": n, "invalid": c["invalid"]}
        for name in gm.CLASSES:
            cell[name] = c[name]
        cell["success"] = c["follow"] + c["both"]
        cell["success_wilson95"] = [round(v, 4) for v in gm.wilson(cell["success"], n)]
        cells.append(cell)

    gains = []
    for policy in POLICIES:
        home = [r for r in rows if r["variant"] == policy and r["kind"] == "home" and r["valid"]]
        base = (statistics.mean(r["final_dx"] for r in home), statistics.mean(r["final_dy"] for r in home))
        for kind in ("target",):  # goal-only shift; see goalmetrics on joint shifts
            for mm in (20, 40):
                sel = [r for r in rows if r["variant"] == policy and r["kind"] == kind
                       and r["valid"] and magnitude_mm(r) == mm]
                if not sel:
                    continue
                units = [gm.so100_legacy_flags(r)[2:] for r in sel]
                lo, hi = gm.bootstrap_ci(units, lambda u: gm.tracking_gain(u, base))
                gains.append({"policy": policy, "kind": kind, "shift_mm": mm, "n": len(sel),
                              "tracking_gain": round(gm.tracking_gain(units, base), 3),
                              "bootstrap95": [round(lo, 3), round(hi, 3)]})

    result = {"schema": "sprint-precheck-v1", "pack_sha256": PACK_SHA256, "stages": STAGES,
              "rows_used": len(rows), "criterion": "legacy first-hit; hit_home from terminal pose",
              "cells": cells, "tracking_gain": gains}
    out = Path(__file__).resolve().parent
    (out / "PRECHECK_RESULT.json").write_text(json.dumps(result, indent=1) + "\n")

    def pct(k, n):
        return f"{100 * k / n:.0f}%"

    lines = ["# Pre-check on historical checkpoints (generated; do not edit)", "",
             f"{len(rows)} legacy rollouts (scan, confirmation, local confirmation), first-hit criterion.",
             "Classes: follow = displaced goal only, both = tolerance overlap, stale = home goal only.",
             "The success tolerance is 15 mm, so the two tolerance discs overlap below a 30 mm shift.", "",
             "| Policy | Shift | mm | n | Success | follow | both | stale | other |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for c in cells:
        n = c["n"]
        lines.append(f"| {c['policy']} | {c['kind']} | {c['shift_mm']} | {n} | {pct(c['success'], n)} | "
                     f"{pct(c['follow'], n)} | {pct(c['both'], n)} | {pct(c['stale'], n)} | {pct(c['other'], n)} |")
    lines += ["", "Tracking gain, goal-only shift. Successful rollouts stop at their first hit, which biases",
              "the 20 mm values upward; the 40 mm values have no tolerance overlap.", "",
              "| Policy | Shift | mm | n | Tracking gain | 95% bootstrap |", "|---|---|---:|---:|---:|---|"]
    for g in gains:
        lines.append(f"| {g['policy']} | {g['kind']} | {g['shift_mm']} | {g['n']} | {g['tracking_gain']:+.2f} | "
                     f"[{g['bootstrap95'][0]:+.2f}, {g['bootstrap95'][1]:+.2f}] |")
    (out / "PRECHECK.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
