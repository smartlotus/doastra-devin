"""Read-only aggregation for a deployment-efficiency run (G02 ``analyse``).

Analysis never mutates receipts and never runs units. Everything reported is
derived from receipts whose embedded digest re-verifies; a corrupted receipt
is counted as corrupted, never silently dropped. The parent run status is the
one derived by :mod:`execution.run_status` from validated receipts - a budget
interruption stays BUDGET_EXHAUSTED and can never be re-labelled COMPLETE.
"""
from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from pathlib import Path

from . import execution
from .latency_benchmark import quantiles

SCHEMA = "deployment-run-analysis-v1"


def collect_receipts(run_root):
    """Return ({name: validated receipt}, [corrupted names])."""
    run = Path(run_root)
    receipts_dir = run / "receipts"
    valid, corrupted = {}, []
    if not receipts_dir.is_dir():
        return valid, corrupted
    for path in sorted(receipts_dir.glob("*.json")):
        body = execution.valid_receipt(run_root, path.stem)
        if body is None:
            corrupted.append(path.stem)
        else:
            valid[path.stem] = body
    return valid, corrupted


def split_receipts(valid):
    quality, latency, other = {}, {}, {}
    for name, body in valid.items():
        kind = body.get("kind")
        if kind == "quality":
            quality[name] = body
        elif kind == "latency":
            latency[name] = body
        else:
            other[name] = body
    return quality, latency, other


def aggregate_quality(quality_receipts):
    """Per-model per-condition success counts, macro rates, paired win/loss on
    shared resets (same condition, same reset_seed, both models committed)."""
    per_model_condition = defaultdict(lambda: {"n": 0, "successes": 0})
    failures = Counter()
    by_pair = defaultdict(dict)
    for name, body in quality_receipts:
        model = body.get("model_id")
        condition = body.get("condition")
        seed = body.get("reset_seed")
        success = bool(body.get("success"))
        per_model_condition[(model, condition)]["n"] += 1
        per_model_condition[(model, condition)]["successes"] += int(success)
        if not success:
            failures[body.get("failure_type") or "unspecified"] += 1
        if condition is not None and seed is not None:
            by_pair[(condition, seed)][model] = success
    rates = {f"{model}|{condition}":
             {"n": cell["n"], "successes": cell["successes"],
              "rate": cell["successes"] / cell["n"] if cell["n"] else None}
             for (model, condition), cell in sorted(per_model_condition.items())}
    per_model = defaultdict(list)
    for (model, _condition), cell in per_model_condition.items():
        if cell["n"]:
            per_model[model].append(cell["successes"] / cell["n"])
    macros = {model: {"macro_rate": sum(rs) / len(rs), "conditions": len(rs)}
              for model, rs in sorted(per_model.items())}
    pairs = wins = losses = ties = 0
    for (_condition, _seed), outcomes in sorted(by_pair.items(),
                                                key=lambda item: repr(item[0])):
        if len(outcomes) < 2:
            continue
        pairs += 1
        ordered = sorted(outcomes)
        first, second = outcomes[ordered[0]], outcomes[ordered[1]]
        if first and not second:
            wins += 1
        elif second and not first:
            losses += 1
        else:
            ties += 1
    return {"per_model_condition": rates, "macro_per_model": macros,
            "paired": {"pairs": pairs, "first_model_wins": wins,
                       "first_model_losses": losses, "ties": ties},
            "failure_types": dict(sorted(failures.items()))}


def aggregate_latency(latency_receipts):
    """Recompute quantiles from raw samples stored in the receipts and compare
    against the summary the run recorded."""
    by_model = defaultdict(list)
    for _name, body in latency_receipts:
        by_model[body.get("model_id")].append(body.get("summary") or {})
    out = {}
    for model_id, summaries in sorted(by_model.items()):
        rounds = [r for summary in summaries for r in (summary.get("rounds") or [])]
        samples = [s for r in rounds for s in r.get("chunk_decision_ms_raw", [])]
        pops = [s for r in rounds for s in r.get("queue_pop_ms_raw", [])]
        recomputed = quantiles(samples)
        stored = next((s.get("chunk_decision_ms") for s in summaries
                       if s.get("chunk_decision_ms")), None)
        match = None
        if stored is not None and samples:
            match = all(abs(recomputed[key] - stored[key]) <= 1e-9
                        for key in ("p50", "p95", "max", "mean")
                        if stored.get(key) is not None)
        out[model_id] = {"receipts": len(summaries), "rounds": len(rounds),
                         "measurements": len(samples),
                         "chunk_decision_ms_recomputed": recomputed,
                         "queue_pop_ms_recomputed": quantiles(pops),
                         "stored_quantiles_match": match}
    return out


def read_budget_spent(run_root):
    path = Path(run_root) / "budget_ledger.json"
    if not path.is_file():
        return 0.0
    return float(json.loads(path.read_text(encoding="utf-8-sig"))["spent_seconds"])


def build_analysis(run_root, protocol_doc, expected_unit_ids=None):
    """Aggregate one run directory against a protocol document.

    expected_unit_ids: the quality plan's unit ids; when omitted the parent
    status is EXPECTED_UNITS_UNKNOWN and only receipts present are reported."""
    valid, corrupted = collect_receipts(run_root)
    quality, latency, other = split_receipts(valid)
    missing = None
    if expected_unit_ids is not None:
        missing = [u for u in expected_unit_ids if u not in quality]
        status = execution.run_status(run_root, expected_unit_ids)
    else:
        status = {"status": "EXPECTED_UNITS_UNKNOWN", "missing_units": None}
    return {
        "schema": SCHEMA,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "run_root": str(run_root),
        "protocol_id": protocol_doc.get("protocol_id"),
        "protocol_digest": execution.sha256_text(execution.canonical(protocol_doc)),
        "receipts": {"valid": len(valid), "corrupted": corrupted,
                     "quality": len(quality), "latency": len(latency),
                     "other": len(other)},
        "quality": aggregate_quality(quality.items()),
        "latency": aggregate_latency(latency.items()),
        "expected_units": len(expected_unit_ids) if expected_unit_ids is not None else None,
        "missing_units_count": len(missing) if missing is not None else None,
        "run_status": status,
        "budget_spent_seconds": read_budget_spent(run_root),
        "stop_present": (Path(run_root) / "STOP").exists(),
    }
