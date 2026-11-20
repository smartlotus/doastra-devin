import argparse, json, sys, time
from pathlib import Path
from research.skill_recovery import common, cycle_control
from research.g2_diagnostic import control as shared
from research.baseline_stability.control import spawn_detached
from research.followup_suite.resources import wait_for_lab
from research.p1_closeout.runtime import Paused
from . import config, evaluation


def dispatch(run, note):
    import psutil
    run = Path(run); log = run / "logs" / f"dispatch-{time.time_ns()}.log"; log.parent.mkdir(parents=True, exist_ok=True)
    p = spawn_detached([sys.executable, "-u", "-B", "-m", "research.terminal_horizon_repair.control", "run", "--run", str(run), "--user-note", note], config.ROOT, log)
    common.write_json(run / "DISPATCH.json", {"pid":p.pid, "created":psutil.Process(p.pid).create_time(), "log":str(log)})


def worker(cfg, run, note):
    run = Path(run); state = common.read_json(run / "PIPELINE_STATE.json")
    try:
        with common.worker_session(run, stage="N21 horizon supervisor"):
            config.validate(cfg); stage = run / "evaluation"
            if "evaluation" not in state.get("stages", {}):
                state.update(status="WAITING_RESOURCE", current_stage="evaluation", current_run=str(stage)); common.write_json(run / "PIPELINE_STATE.json", state)
                wait_for_lab(run); state.update(status="RUNNING"); common.write_json(run / "PIPELINE_STATE.json", state)
                with common.worker_session(stage, stage="N21 five-lane evaluation", device="cuda"):
                    evaluation.evaluate(cfg, stage)
                state["stages"]["evaluation"] = {"status":"COMPLETE", "run":str(stage), "sha256":common.sha256_file(stage/"RESULT.json")}
            result = common.read_json(stage / "RESULT.json"); common.write_json(run / "RESULT.json", result)
            state.update(status="COMPLETE", result_sha256=common.sha256_file(run/"RESULT.json"), completed_utc=common.now_utc()); common.write_json(run / "PIPELINE_STATE.json", state)
    except Paused:
        state.update(status='PAUSED'); common.write_json(run / 'PIPELINE_STATE.json', state)
    except BaseException as exc:
        state.update(status="FAILED", last_error=f"{type(exc).__name__}: {exc}"); common.write_json(run / "PIPELINE_STATE.json", state); raise


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv); shared.config=config; shared.dispatch=dispatch; shared.run_worker=worker
    shared.write_state=lambda r,s: common.write_json(Path(r)/"PIPELINE_STATE.json",s)
    return shared.main(args)


if __name__ == "__main__": raise SystemExit(main())

