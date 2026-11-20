"""Summarize committed C3 home traces into stage-specific development evidence."""
import numpy as np

from .evaluation import eval_report
from .operator import load_plan, targets
from .runner import verify_episode
from .specs import TaskSpec
from .storage import ROOT, file_hash, inside, read_json, write_json

PLAN = ROOT / "configs/c3_home_pilot_20260924_001.json"
OUT = ROOT / "reports/c3_home_pilot_20260924/experiment_001/HOME_STAGE_REPORT.json"


def episode_stages(directory, manifest, spec):
    receipt = verify_episode(directory, manifest)
    with np.load(directory / "trace.npz", allow_pickle=False) as trace:
        object_xyz = trace["object_pose"][:, :3]
        goal_xyz = trace["goal_pose"][:, :3]
        ee_xyz = trace["ee_pose"][:, :3]
        planar = np.linalg.norm(object_xyz[:, :2] - goal_xyz[:, :2], axis=1) <= spec.place_tolerance
        supported = trace["table_contact"].astype(bool) & (np.abs(object_xyz[:, 2] - spec.cube_half_size) < .004)
        released = trace["jaw_open"].astype(bool) & ~trace["fixed_contact"].astype(bool) & ~trace["moving_contact"].astype(bool)
        retreated = np.linalg.norm(object_xyz - ee_xyz, axis=1) >= spec.retreat_distance
        both_jaws = trace["fixed_contact"].astype(bool) & trace["moving_contact"].astype(bool)
        milestones = {
            "two_jaw_contact": bool(both_jaws.any()),
            "lifted": bool(receipt["lifted"]),
            "object_near_goal": bool((planar & (np.arange(len(planar)) > 0)).any()),
            "supported_at_goal": bool((planar & supported).any()),
            "released_supported_at_goal": bool((planar & supported & released).any()),
            "retreated_after_release": bool((planar & supported & released & retreated).any()),
            "stable_success": bool(receipt["success"]),
        }
    return {"seed": receipt["seed"], "steps": receipt["steps"], "success": receipt["success"],
            "termination": receipt["termination"], "trace_sha256": receipt["trace_sha256"], "milestones": milestones}


def write_home_report():
    from .c3_pilot import validate_freeze
    validate_freeze()
    plan = load_plan(PLAN)
    paths = targets(plan)
    if OUT.exists():
        return read_json(OUT)
    for stage in ("baseline", "evaluate"):
        if not (paths[stage] / "manifest.json").is_file():
            return {"status": "WAITING", "reason": f"Missing C3 {stage} manifest"}
    baseline, trained = eval_report(paths["baseline"]), eval_report(paths["evaluate"])
    if not baseline["complete"] or not trained["complete"] or not paths["compare"].is_file():
        return {"status": "WAITING", "reason": "Frozen baseline, trained evaluation and comparison have not all completed"}
    model_report = read_json(paths["train"] / "TRAINING_REPORT.json")
    if not model_report["complete"] or model_report["steps"] != plan["training"]["updates"]:
        raise ValueError("C3 training is not complete")
    dataset_gate = read_json(paths["prepare"] / "C3_COVERAGE_GATE.json")
    if dataset_gate["status"] != "PASS":
        raise ValueError("C3 coverage gate failed")
    diagnostic_out = OUT.parent / "teacher_diagnostic"
    teacher_path = diagnostic_out / "TEACHER_DIAGNOSTICS.json"
    if not teacher_path.is_file():
        import sys
        from types import SimpleNamespace
        sys.path.insert(0, str(ROOT / "scripts"))
        from diagnose_policy_20260923 import run as diagnose
        stage = "teacher" if (diagnostic_out / "CONTRACT_AUDIT.json").is_file() else "all"
        diagnose(SimpleNamespace(checkpoint=str(paths["train"] / "checkpoints" / f"step_{plan['training']['updates']:06d}"),
                                 dataset=str(paths["prepare"]), out=str(diagnostic_out), batch_size=8, stage=stage))
    teacher = read_json(teacher_path)
    if teacher.get("status") != "complete" or teacher["sampling"]["test_partition_used_for_inference_or_metrics"]:
        raise ValueError("C3 teacher-frame diagnostic is incomplete or used test samples")
    dx = next(row for row in teacher["baselines_and_offset0"]["validation"]["policy_raw"] if row["axis"] == "dx")
    dx_ratio = dx["moving_mae"] / dx["moving_target_abs_mean"] if dx["moving_n"] else None
    spec = TaskSpec(**read_json(paths["train"] / "manifest.json")["identity"]["code"]["spec"])
    rows = {}
    for stage in ("baseline", "evaluate"):
        run = paths[stage]
        manifest = read_json(run / "manifest.json")
        rows[stage] = [episode_stages(run / "episodes" / f"{index:03d}", manifest, spec)
                       for index in range(len(plan["evaluation"]["seeds"]))]
        if [row["seed"] for row in rows[stage]] != plan["evaluation"]["seeds"]:
            raise ValueError("C3 home reset schedule differs from frozen plan")
    counts = {stage: {name: sum(int(row["milestones"][name]) for row in stage_rows)
                      for name in stage_rows[0]["milestones"]}
              for stage, stage_rows in rows.items()}
    result = {"schema_version": "c3-home-stage-report-v1", "status": "complete_development_pilot",
              "plan_sha256": file_hash(PLAN), "dataset_bundle_sha256": file_hash(paths["prepare"] / "bundle.json"),
              "training_report_sha256": file_hash(paths["train"] / "TRAINING_REPORT.json"),
              "baseline_report_sha256": file_hash(paths["baseline"] / "EVALUATION_REPORT.json"),
              "trained_report_sha256": file_hash(paths["evaluate"] / "EVALUATION_REPORT.json"),
              "paired_report_sha256": file_hash(paths["compare"]),
              "teacher_diagnostic_sha256": file_hash(teacher_path),
              "development_signals": {"validation_dx_moving_n": dx["moving_n"],
                  "validation_dx_normalized_moving_error": dx_ratio,
                  "validation_dx_amplitude_ratio": dx["moving_amplitude_ratio"],
                  "fixed_thresholds": {"dx_error_max": .75, "dx_amplitude_ratio_min": .25, "home_success_min": 1},
                  "dx_signal": bool(dx_ratio is not None and dx_ratio <= .75 and dx["moving_amplitude_ratio"] >= .25),
                  "home_signal": bool(sum(row["success"] for row in rows["evaluate"]) >= 1)},
              "reset_count_per_arm": len(plan["evaluation"]["seeds"]), "rows": rows, "milestone_counts": counts,
              "interpretation": "Development-only home signal and stage failures. This pilot has one training seed and a new data queue; it does not confirm learning, isolate queue/dose effects, or establish spatial generalization."}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    write_json(OUT, result)
    return result
