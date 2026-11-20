from pathlib import Path
from research.skill_recovery import common
from research.p1_closeout import contract as p1
from research.masked_terminal_v2 import config as n20

ROOT = common.ROOT
PLAN = ROOT / "plans/20261012_terminal_execution_diagnostic"
RUN = ROOT / "runs/terminal_execution_diagnostic_20261012"


def sources():
    out = {}
    for folder in ("research/terminal_horizon", "operations/terminal_horizon"):
        for p in (ROOT / folder).glob("*"):
            if p.suffix in (".py", ".ps1"):
                out[p.relative_to(ROOT).as_posix()] = common.sha256_file(p)
    for p in ROOT.glob("*N21终止执行长度诊断*.bat"):
        out[p.name] = common.sha256_file(p)
    return out


def prepare():
    if (RUN / "PIPELINE_STATE.json").exists():
        raise ValueError("N21 launched identity immutable")
    parent = n20.load(); n20.validate(parent)
    parent_result = common.read_json(n20.RUN / "RESULT.json")
    if parent_result["status"] != "COMPLETE":
        raise ValueError("N21 requires complete N20 repair")
    inputs = {str(n20.PLAN / "CONTRACT.json"): common.sha256_file(n20.PLAN / "CONTRACT.json"),
              str(n20.RUN / "RESULT.json"): common.sha256_file(n20.RUN / "RESULT.json")}
    endpoints = {}
    for model in parent["models"]:
        child = n20.RUN / "training" / model
        receipt = common.read_json(child / "RESULT.json")
        pointer = common.read_json(child / "CHECKPOINT.json")["current"]
        endpoint = child / pointer["file"]
        if receipt["updates"] != 200 or common.sha256_file(endpoint) != pointer["sha256"]:
            raise ValueError(f"N21 endpoint drift: {model}")
        endpoints[model] = {"run": str(child), "endpoint_sha256": pointer["sha256"], "updates": 200}
        inputs[str(child / "RESULT.json")] = common.sha256_file(child / "RESULT.json")
        inputs[str(child / "CHECKPOINT.json")] = common.sha256_file(child / "CHECKPOINT.json")
        inputs[str(endpoint)] = pointer["sha256"]
    source_result = Path(parent["selection"][0]["source_run"]) / "RESULT.json"
    inputs[str(source_result)] = common.sha256_file(source_result)
    cfg = {
        "schema": "n21-fixed-endpoint-execution-length-v1", "run": str(RUN), "sources": sources(), "inputs": inputs,
        "parent_contract_digest": parent["digest"], "endpoints": endpoints, "models": parent["models"], "seeds": parent["seeds"],
        "selection": parent["selection"], "source": parent["selection"][0], "initial_state_sha256": parent["initial_state_sha256"],
        "late_state_sha256": parent["late_state_sha256"], "late_camera_sha256": parent["late_camera_sha256"],
        "feature_dim": parent["feature_dim"], "head": parent["head"], "action_stats": parent["action_stats"],
        "train": parent["train"], "camera_health": parent["camera_health"], "prefix_steps": 600, "max_steps": 1000,
        "execution_length": 5, "horizon": 6, "cap_hours": 1/3, "episodes": 4,
        "teacher_action_queries": 0, "new_reset_states": 0,
        "reading_rules": {
            "terminal_lane_execution_resolves": "candidate_6101 succeeds with five-lane execution while control_6101 remains successful and candidate_6102 does not regress",
            "terminal_lane_execution_not_resolved": "any other complete four-endpoint pattern; close the execution-length diagnostic without training or expansion",
        },
        "scope": "fixed N20 endpoints on one known late state; execution-length diagnostic only, no training, fresh-state generalization, confirmation or novelty",
    }
    cfg["digest"] = p1.digest(cfg)
    common.write_json(PLAN / "CONTRACT.json", cfg)
    return cfg


def load(): return common.read_json(PLAN / "CONTRACT.json")


def validate(cfg):
    if p1.digest({k: v for k, v in cfg.items() if k != "digest"}) != cfg["digest"]:
        raise ValueError("N21 contract drift")
    if sources() != cfg["sources"]:
        raise ValueError("N21 source drift")
    for path, sha in cfg["inputs"].items():
        if common.sha256_file(path) != sha:
            raise ValueError("N21 input drift: " + path)


def decide(cfg, rows):
    if len(rows) != 4 or {r["model"] for r in rows} != set(cfg["models"]):
        raise ValueError("N21 complete paired matrix required")
    if any(not r["valid"] or not r["camera_health_all_valid"] for r in rows):
        raise ValueError("N21 healthy paired matrix required")
    successes = {r["model"]: bool(r["success"]) for r in rows}
    if successes["candidate_6101"] and successes["control_6101"] and successes["candidate_6102"]:
        label = "terminal_lane_execution_resolves"
    else:
        label = "terminal_lane_execution_not_resolved"
    return {"reading": label, "rule": cfg["reading_rules"][label], "successes": successes}
