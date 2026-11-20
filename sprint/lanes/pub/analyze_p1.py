#!/usr/bin/env python3
"""P1 analysis: success rate + Wilson CI per policy, compared with the
model-card rates. Numbers come only from the committed JSONL through
sprint/lib/goalmetrics.py (sprint_flags + wilson)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lib"))
import goalmetrics as gm  # noqa: E402

CARD = {"lerobot/diffusion_pusht": 0.654, "lerobot/vqbet_pusht": 0.638}


def rows(path):
    return [json.loads(l) for l in open(path)]


def summarize(rs):
    valid = [r for r in rs if r.get("valid") is not False]
    hits = []
    for r in valid:
        hit, _, _, _ = gm.sprint_flags(r, criterion="first")
        hits.append(hit)
    k, n = sum(hits), len(hits)
    lo, hi = gm.wilson(k, n)
    return {
        "n_episodes": len(rs),
        "n_valid": n,
        "n_invalid": len(rs) - n,
        "success": k,
        "success_rate": k / n if n else None,
        "wilson95": [lo, hi],
        "horizon_max": max(r["horizon"] for r in rs),
        "wall_s_total": round(sum(r["wall_s"] for r in rs), 1),
        "seeds": [r["reset_seed"] for r in rs],
    }


if __name__ == "__main__":
    out = {}
    for name, path in [
        ("lerobot/diffusion_pusht", "reports/P1_diffusion_episodes.jsonl"),
        ("lerobot/vqbet_pusht", "reports/P1_vqbet_episodes.jsonl"),
    ]:
        p = Path(__file__).parent / path
        if not p.exists():
            continue
        s = summarize(rows(p))
        s["card_success_rate"] = CARD[name]
        s["delta_pp_vs_card"] = round((s["success_rate"] - CARD[name]) * 100, 1)
        out[name] = s
    print(json.dumps(out, indent=2))
