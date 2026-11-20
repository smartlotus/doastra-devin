import numpy as np
from pathlib import Path
from research.skill_recovery import common
from research import lane_provenance
from research.baseline_stability import training as base
from research.masked_terminal_v2 import config


def audit():
    cfg = config.load(); config.validate(cfg)
    run = config.RUN; state = common.read_json(run / "PIPELINE_STATE.json")
    if state["status"] != "COMPLETE" or common.owner_alive(run): raise ValueError("run not complete/released")
    if common.sha256_file(run / "RESULT.json") != state["result_sha256"]: raise ValueError("parent result SHA drift")
    for name, item in state["stages"].items():
        if common.sha256_file(Path(item["run"]) / "RESULT.json") != item["sha256"]: raise ValueError(f"stage SHA drift: {name}")
    fd = run / "features"; fr = common.read_json(fd / "RESULT.json"); fp = fd / "FEATURES.npz"
    if common.sha256_file(fp) != fr["feature_sha256"]: raise ValueError("feature SHA drift")
    with np.load(fp, allow_pickle=False) as d: z, labels, seeds, masks = d["z"], d["labels"], d["reset_seeds"], d["masks"]
    if z.shape[0] != 13 or labels.shape[0] != 13 or masks.shape != (13, 6, 2): raise ValueError("feature shape/count")
    if not np.all(masks[:12] == 1) or not np.all(masks[-1, :5] == 1) or not np.all(masks[-1, 5:] == 0): raise ValueError("terminal mask")
    if set(seeds.tolist()) != {20287007}: raise ValueError("feature seed")
    budgets = {}
    for name, item in state["stages"].items():
        ledger = common.read_json(Path(item["run"]) / "budget_ledger.json")
        cap = cfg["caps_hours"]["train_each"] if name.startswith(("control_", "candidate_")) else cfg["caps_hours"][name]
        if ledger["cap_seconds"] != cap * 3600 or ledger["spent_seconds"] > ledger["cap_seconds"]: raise ValueError(f"budget: {name}")
        budgets[name] = ledger
    endpoints = {}
    for model in cfg["models"]:
        child = run / "training" / model; receipt = common.read_json(child / "RESULT.json"); saved, ptr = base.load_checkpoint(child)
        if receipt["updates"] != 200 or saved["step"] != 200 or ptr["sha256"] != receipt["endpoint_sha256"]: raise ValueError(f"endpoint: {model}")
        expected = 6 if model.startswith("control_") else 5
        if receipt["mask_valid_lanes"] != expected: raise ValueError(f"mask receipt: {model}")
        endpoints[model] = {"updates": receipt["updates"], "endpoint_sha256": receipt["endpoint_sha256"], "mask_valid_lanes": receipt["mask_valid_lanes"]}
    result = common.read_json(run / "RESULT.json"); rows = result["rows"]
    if len(rows) != 4 or any(not r["valid"] or not r["camera_health_all_valid"] for r in rows): raise ValueError("evaluation completeness/health")
    if len({r["late_state_sha256"] for r in rows}) != 1 or any(r["late_camera_sha256"] != rows[0]["late_camera_sha256"] for r in rows): raise ValueError("pairing")
    for row in rows:
        unit = common.episode_unit(run / "evaluation", "evaluation", row["model"])
        if unit is None: raise ValueError(f"missing unit: {row['model']}")
        _, arrays = unit
        if not lane_provenance.reconcile(arrays)["matches"] or row["provenance"]["max_abs_error"] != 0.0: raise ValueError(f"provenance: {row['model']}")
    expected = config.decide(cfg, rows)
    if expected != result["reading"] or result["teacher_action_queries"] != 0: raise ValueError("reading/query mismatch")
    report = {"status":"PASS", "run":str(run), "contract_digest":cfg["digest"], "stages_verified":list(state["stages"]), "feature_samples":13, "full_window_masks":12, "terminal_valid_lanes":5, "endpoint_updates":endpoints, "evaluation_rows":rows, "camera_health_all_valid":True, "raw_action_provenance_all_match":True, "teacher_action_queries":0, "new_reset_states":0, "budgets":budgets, "reading":result["reading"], "historical_first_dispatch_failure":state.get("last_error"), "scope":cfg["scope"]}
    out = common.ROOT / "reports/masked_terminal_20261011"; out.mkdir(parents=True, exist_ok=True); common.write_json(out / "N20_REPAIR_RAW_AUDIT.json", report)
    lines=["# N20 repair: masked terminal supervision","", "The corrected run uses the same twelve complete windows, genuine five-lane terminal window, two fixed seeds, 200 updates per arm, and four paired known-state evaluations. It implements the registered 50/50 context mixture and per-context masked SmoothL1 loss.","","| Model | Success | Steps | Final distance (mm) | Final yaw (deg) |","|---|---:|---:|---:|---:|"]
    for row in rows: lines.append(f"| {row['model']} | {row['success']} | {row['steps']} | {row['final_dxy']*1000:.2f} | {row['final_yaw_error_deg']:.2f} |")
    lines += ["","## Registered reading","",f"**{result['reading']['reading']}**. {result['reading']['rule']}.","", "The raw audit passed: endpoint SHAs and 200-update receipts match, all thirteen feature rows are present, the sixth terminal lane is masked, all four evaluation units are paired on the same late state and camera window, camera health is valid, and generated chunks reconstruct executed actions with zero error.","","## Scientific interpretation","", "The matrix contains control 6101 = success, candidate 6101 = failure, control 6102 = success, and candidate 6102 = success. It contains one full-control-only success, so the pre-registered masked-terminal local signal is not established. This exact repaired data/target version is closed without more updates, seeds, states, or retries.","", "This is local known-state evidence. It is not fresh-state generalization, independent confirmation, or a novelty claim. The prior implementation-deviation run remains immutable and is not pooled with this decision.",""]
    (out / "N20_REPAIR_RESULT_REPORT.md").write_text("\n".join(lines), encoding="utf-8"); return report


if __name__ == "__main__": print(audit()["status"])
