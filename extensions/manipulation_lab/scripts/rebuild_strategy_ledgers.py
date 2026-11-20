"""Rebuild COST_LEDGER.json for strategy arms from authoritative decision logs.

The 20260927 driver's first version appended the same per-candidate dict at
both the screening and delivery steps (object aliasing), so S1's ledger
double-counted deliveries. Decision-log events are the authoritative source;
this script regenerates each arm's ledger from them plus the run reports.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("s0_uniform_noscreen", "s1_uniform_p038", "s2_phasev2_p038")
EVENT_FIELDS = {
    "screened": ("screen", "verdict"),
    "delivered": ("status", "DELIVERED"),
    "train_error": ("status", "train_error"),
    "screen_error": ("screen", "error"),
    "window_unknown": ("screen", "unknown_window"),
}


def rebuild(arm):
    base = ROOT / f"reports/strategy_comparison_20260927/{arm}"
    log_path = base / "DECISION_LOG.json"
    if not log_path.exists():
        return None
    candidates = {}
    for event in json.loads(log_path.read_text()):
        seed, kind = event.get("seed"), event["event"]
        if kind == "arm_start" or seed is None:
            continue
        def operative(sd):
            base = ROOT / f"runs/training/st_{arm}_seed{sd}_001"
            alt = ROOT / f"runs/training/st_{arm}_seed{sd}_002"
            best = None
            for cand in (base, alt):
                rp = cand / "TRAINING_REPORT.json"
                if not rp.exists():
                    continue
                status = json.loads(rp.read_text()).get("status")
                rank = 2 if status == "COMPLETE" else 1 if status == "PAUSED" else 0
                if best is None or rank > best[0]:
                    best = (rank, cand)
            return (best[1] if best else alt).relative_to(ROOT).as_posix()

        if seed not in (879701, 879711, 879721, 879731, 879741, 879751,
                        879801, 879811, 879821, 879831, 879841, 879851,
                        879901, 879911, 879921, 879931, 879941, 879951):
            continue  # phantom entries (e.g. argv-bug artifacts) are not pool members
        row = candidates.setdefault(seed, {"seed": seed, "run": operative(seed)})
        if kind == "screened":
            row.update(screen=event.get("verdict"), window_mean_loss=event.get("window_mean_loss"))
        elif kind == "delivered":
            gate = event.get("gate_info") or {}
            row.update(status="DELIVERED", dx_gate=gate.get("gate"),
                       dx_amplitude=gate.get("amplitude"), dx_mae=gate.get("mae"),
                       diag_status=gate.get("status"))
        elif kind == "train_error":
            row.update(status="train_error")
        elif kind == "screen_error":
            row.update(screen="error", note=event.get("stderr", "")[-200:])
        elif kind == "window_unknown":
            row.update(screen="unknown_window")
        if seed is not None and not row.get("active_seconds"):
            report = ROOT / row["run"] / "TRAINING_REPORT.json"
            if report.exists():
                report_data = json.loads(report.read_text())
                row["active_seconds"] = report_data.get("active_total_seconds")
                row["wall_seconds"] = report_data.get("wall_seconds")
    ledger = {"arm": arm, "source": "decision-log rebuild (aliasing fix)",
              "candidates": sorted(candidates.values(), key=lambda r: r["seed"])}
    (base / "COST_LEDGER.json").write_text(json.dumps(ledger, indent=2))
    return ledger


def main():
    for arm in ARMS:
        ledger = rebuild(arm)
        if ledger is None:
            print(arm, ": no decision log")
            continue
        delivered = [c for c in ledger["candidates"] if c.get("status") == "DELIVERED"]
        passes = sum(1 for c in delivered if c.get("dx_gate"))
        print(f"{arm}: candidates={len(ledger['candidates'])} delivered={len(delivered)} dx_passes={passes}")


if __name__ == "__main__":
    main()
