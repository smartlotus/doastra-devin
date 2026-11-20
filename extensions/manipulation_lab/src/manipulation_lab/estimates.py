"""Local measurements with explicit extrapolation, never an execution budget."""
from .storage import ROOT, read_json


def estimate(plan):
    anchors = {
        "collect": ROOT / ".runtime/rehearsals/learning_rgb16/elapsed.json",
        "train": ROOT / ".runtime/training/act_dev300/TRAINING_REPORT.json",
        "baseline": ROOT / ".runtime/evaluation/act_untrained_dev4/elapsed.json",
        "evaluate": ROOT / ".runtime/evaluation/act_trained_dev4/elapsed.json",
    }
    values = {k: read_json(v)["seconds"] if v.exists() else None for k, v in anchors.items()}
    n, updates, batch = len(plan["collection"]["seeds"]), plan["training"]["updates"], plan["training"]["batch_size"]
    e = len(plan["evaluation"]["seeds"])
    rates = {
        "collect": values["collect"] / 16 if values["collect"] is not None else None,
        "train": values["train"] / 300 * batch / 2 if values["train"] is not None else None,
        "baseline": values["baseline"] / 4 if values["baseline"] is not None else None,
        "evaluate": values["evaluate"] / 4 if values["evaluate"] is not None else None,
    }
    if plan["training"]["device"] != "cuda" or plan["training"]["dim_model"] != 128 or plan["training"]["encoder_layers"] != 2 or plan["training"]["chunk_size"] != 16:
        rates["train"] = None
    counts = {"collect": n, "prepare": n, "train": updates, "baseline": e, "evaluate": e, "compare": e, "spatial": e * 5}
    stages = {}
    for stage, count in counts.items():
        rate = rates.get("evaluate" if stage == "spatial" else stage)
        base = count * rate if rate is not None else None
        if stage == "prepare":
            low, high, method = max(15, n * .4), max(60, n * 1.8), "I/O allowance; no independent preparation benchmark"
        elif stage == "compare":
            low, high, method = 5, max(30, e * 2), "Raw-record audit allowance, not measured"
        elif base is None:
            low, high, method = None, None, "Local timing anchor unavailable"
        else:
            factor = 2.0 if stage == "train" else 2.5 if stage in ("evaluate", "spatial") else 2.0
            low, high = max(15, base * .8), max(45, base * factor + 30)
            method = "Local extrapolation; training batch scaling is approximate" if stage == "train" else "Local extrapolation plus startup and audit allowance"
            if stage == "baseline" and rates["evaluate"] is not None:
                high = max(high, count * rates["evaluate"] * 2.5 + 30)
                method = "Low anchor had early policy failures; upper range allows full-length episodes"
        stages[stage] = {"units": count, "low_seconds": low, "high_seconds": high,
                         "anchor_extrapolation_seconds": base, "method": method}
    core = ["collect", "prepare", "train", "baseline", "evaluate", "compare"]
    low = sum(stages[s]["low_seconds"] for s in core) if all(stages[s]["low_seconds"] is not None for s in core) else None
    high = sum(stages[s]["high_seconds"] for s in core) if all(stages[s]["high_seconds"] is not None for s in core) else None
    return {"stages": stages, "core_low_seconds": low, "core_high_seconds": high,
            "full_low_seconds": low + stages["spatial"]["low_seconds"] if low is not None and stages["spatial"]["low_seconds"] is not None else None,
            "full_high_seconds": high + stages["spatial"]["high_seconds"] if high is not None and stages["spatial"]["high_seconds"] is not None else None,
            "anchors": {k: {"path": str(p), "seconds": values[k]} for k, p in anchors.items()},
            "warning": "Not a completion promise. Excludes waiting for other jobs; spatial results may take longer. Training anchor excludes cold initialization."}
