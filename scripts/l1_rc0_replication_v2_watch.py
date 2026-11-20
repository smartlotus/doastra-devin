"""Watch the S1 campaign to its terminal state, then analyse automatically.

Runs on CPU only and never touches the GPU: it polls the campaign's own receipts. When every
training receipt and evaluation gate is valid, or when the dispatcher has halted or stopped with
work outstanding, it produces ANALYSIS.json plus a short markdown report, states the gate verdict,
and records what still cannot be concluded. It does not restart, extend or repair anything.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))

from research.generalization import rc0_replication_v2 as protocol  # noqa: E402

sys.path.insert(0, str(ROOT / 'scripts'))
import importlib.util  # noqa: E402

_SPEC = importlib.util.spec_from_file_location(
    'v2_ops_for_watch', ROOT / 'scripts' / 'l1_rc0_replication_v2_operations.py')
ops = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ops)

POLL_SECONDS = 300


def now_utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def worker_alive(root):
    meta = root / "worker.json"
    if not meta.is_file():
        return False
    try:
        pid = json.loads(meta.read_text(encoding="utf-8"))["pid"]
    except Exception:  # noqa: BLE001
        return False
    try:
        import psutil
        return psutil.pid_exists(pid)
    except Exception:  # noqa: BLE001
        proc = Path(f"/proc/{pid}")
        return proc.is_dir() if proc.exists() else True


def report_markdown(analysis, cfg, digest):
    lines = [f"# S1 replication analysis - {protocol.PROTOCOL}",
             f"digest `{digest[:12]}`｜computed {analysis['computed_utc']}", "",
             f"**verdict: `{analysis['verdict']}`**", "",
             f"- primary mean dG: "
             f"{None if analysis['primary_mean_dG_pp'] is None else round(analysis['primary_mean_dG_pp'], 3)} pp"
             f" (gate needs >= {cfg['gate']['mean_dG_min_pp']})",
             f"- primary mean dH: "
             f"{None if analysis['primary_mean_dH_pp'] is None else round(analysis['primary_mean_dH_pp'], 3)} pp"
             f" (gate needs >= {cfg['gate']['mean_dH_min_pp']})",
             f"- per-cell common-valid floor met: {analysis['per_cell_common_valid_floor_met']}"
             f" (floor {cfg['gate']['min_common_valid_per_cell']})",
             f"- models with complete condition sets: {len(analysis['models_with_complete_condition_sets'])}"
             f" of {protocol.MODEL_COUNT}",
             f"- incomplete cells recorded: {len(analysis['cells_incomplete'])}",
             f"- campaign active hours: {round(analysis['cost']['total_hours'], 3)} of "
             f"{cfg['budget']['total_active_hours_cap']} cap", "", "## per cohort", ""]
    for cohort, values in sorted(analysis["contrasts"]["cohorts"].items()):
        lines.append(f"- {cohort}: mean dG "
                     f"{None if values['mean_dG_pp'] is None else round(values['mean_dG_pp'], 3)} pp,"
                     f" mean dH "
                     f"{None if values['mean_dH_pp'] is None else round(values['mean_dH_pp'], 3)} pp,"
                     f" seed pairs {values['n_seed_pairs']}, per-seed dG "
                     f"{[round(x, 2) for x in values['per_seed_dG_pp']]}")
    lines += ["", "## per model shifted and home rates", ""]
    for model, values in sorted(analysis["per_model"].items()):
        lines.append(f"- {model}: shifted mean {round(values['G'], 4)}, home {round(values['H'], 4)}")
    lines += ["", "## limits", ""]
    lines += [f"- {item}" for item in analysis["interpretation_limits"]]
    if analysis["models_missing"]:
        lines.append(f"- models without a complete condition set: "
                     f"{analysis['models_missing']}")
    lines.append("- the gate is a budgeted investment decision, not a significance test")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", default=None)
    parser.add_argument("--once", action="store_true", help="single pass, no waiting")
    parser.add_argument("--max-hours", type=float, default=14.0)
    args = parser.parse_args(argv)

    if args.freeze:
        freeze = Path(args.freeze)
    else:
        candidates = sorted(ROOT.glob("runs/l1_rc0_replication_v2_*/FREEZE.json"))
        marker = ROOT / "reports/l1_model_master_20261001" \
            / "LAUNCH_AUTHORIZATION_RC0_REPLICATION_V2.json"
        wanted = None
        if marker.is_file():
            wanted = json.loads(marker.read_text(encoding="utf-8")).get("protocol_digest12")
        if wanted:
            candidates = [c for c in candidates if wanted in c.parent.name]
        if not candidates:
            print(json.dumps({"status": "NO_FREEZE"}))
            return 2
        freeze = candidates[-1]
    cfg, digest = protocol.load_frozen(freeze)
    root = freeze.parent
    started = time.time()

    while True:
        completeness = ops.evaluate_completeness(cfg, digest)
        alive = worker_alive(root)
        dispatch_result = root / "dispatch_result.json"
        stopped_without_work = (not alive) and dispatch_result.is_file()
        if completeness["complete"]:
            state = "COMPLETE"
        elif stopped_without_work:
            recorded = json.loads(dispatch_result.read_text(encoding="utf-8"))
            state = f"DISPATCHER_STOPPED:{recorded.get('status')}"
            break
        elif not alive and not completeness["missing_training"]:
            state = "WORKER_GONE"
            break
        elif time.time() - started > args.max_hours * 3600:
            state = "WATCH_TIMEOUT"
            break
        else:
            state = "RUNNING"
        if state != "RUNNING":
            break
        if args.once:
            break
        print(f"{now_utc()} watch: {state} "
              f"(training missing {len(completeness['missing_training'])}, "
              f"evaluation missing {len(completeness['missing_evaluation'])})", flush=True)
        time.sleep(POLL_SECONDS)

    analysis = ops.analyse(cfg, digest)
    analysis["watch_state"] = state
    analysis["watch_observed_utc"] = now_utc()
    (root / "ANALYSIS.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    (root / "ANALYSIS_REPORT.md").write_text(report_markdown(analysis, cfg, digest),
                                             encoding="utf-8")
    print(json.dumps({"watch_state": state, "verdict": analysis["verdict"],
                      "primary_mean_dG_pp": analysis["primary_mean_dG_pp"],
                      "primary_mean_dH_pp": analysis["primary_mean_dH_pp"],
                      "complete": completeness["complete"],
                      "campaign_hours": round(analysis["cost"]["total_hours"], 3),
                      "report": str((root / "ANALYSIS_REPORT.md").relative_to(ROOT))},
                     indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
