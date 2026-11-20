"""Offline Pi0 hardware/environment admission preflight.

This module never probes CUDA, contacts a provider, reads credentials, or starts
model code.  It validates frozen file identities and evaluates an explicitly
supplied host observation for a later operational admission.
"""
from __future__ import annotations
import hashlib, json
from pathlib import Path
from typing import Any

REQUIRED_STATUS = "DATA_BOUND_NOT_TRAINING"
REQUIRED_CASE_STATUS = "DATA_BOUND_WAIT_OPERATIONAL_ADMISSION"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _check(name: str, ok: bool, detail: str) -> dict[str, Any]:
    return {"name": name, "status": "PASS" if ok else "FAIL", "detail": detail}


def validate_frozen_inputs(project: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    """Validate local frozen references without touching runtime/provider state."""
    project = Path(project).resolve()
    checks: list[dict[str, Any]] = []
    for item in manifest["frozen_files"]:
        path = project / item["path"]
        exists = path.is_file()
        checks.append(_check("file:" + item["path"], exists and sha256(path) == item["sha256"],
                             "missing" if not exists else ("sha256 match" if sha256(path) == item["sha256"] else "sha256 mismatch")))
    bound = project / manifest["data_binding"]["final_receipt_path"]
    case = project / manifest["data_binding"]["case_path"]
    host = project / manifest["data_binding"]["host_path"]
    if bound.is_file() and case.is_file() and host.is_file():
        final, case_json, host_json = read_json(bound), read_json(case), read_json(host)
        checks += [
            _check("data:final-status", final.get("status") == REQUIRED_STATUS, str(final.get("status"))),
            _check("data:case-status", case_json.get("status") == REQUIRED_CASE_STATUS, str(case_json.get("status"))),
            _check("data:host-status", host_json.get("status") == REQUIRED_CASE_STATUS, str(host_json.get("status"))),
            _check("data:manifest-sha", final.get("data", {}).get("manifest_sha256") == manifest["data_binding"]["manifest_sha256"], "bound manifest identity"),
            _check("data:no-training", final.get("status") == REQUIRED_STATUS and final.get("execution_authorized") is False, "zero model/update calls"),
        ]
    else:
        checks.append(_check("data:binding-files", False, "bound receipt/case/host missing"))
    return {"checks": checks, "passed": all(x["status"] == "PASS" for x in checks)}


def evaluate_observation(manifest: dict[str, Any], observation: dict[str, Any] | None) -> dict[str, Any]:
    """Evaluate a caller-supplied host observation; no hardware query is performed."""
    if observation is None:
        return {"status": "NOT_OBSERVED", "admitted": False, "checks": [], "reason": "live host observation required"}
    req = manifest["requirements"]
    checks = [
        _check("host:linux", observation.get("os") == req["os"], str(observation.get("os"))),
        _check("host:python", observation.get("python") == req["python"], str(observation.get("python"))),
        _check("gpu:model", observation.get("gpu_model") == req["gpu_model"], str(observation.get("gpu_model"))),
        _check("gpu:memory", isinstance(observation.get("gpu_memory_bytes"), int) and observation["gpu_memory_bytes"] >= req["min_gpu_memory_bytes"], str(observation.get("gpu_memory_bytes"))),
        _check("gpu:bf16", observation.get("bf16") is True, str(observation.get("bf16"))),
        _check("disk:free", isinstance(observation.get("free_bytes"), int) and observation["free_bytes"] >= req["min_free_bytes"], str(observation.get("free_bytes"))),
        _check("ram:available", isinstance(observation.get("ram_available_bytes"), int) and observation["ram_available_bytes"] >= req["min_host_available_bytes"], str(observation.get("ram_available_bytes"))),
        _check("resource:exclusive", observation.get("exclusive_conflict") is False, str(observation.get("exclusive_conflict"))),
        _check("access:fresh", observation.get("fresh_access") is True, str(observation.get("fresh_access"))),
        _check("ticket:exact", observation.get("exact_ticket") is True, str(observation.get("exact_ticket"))),
    ]
    passed = all(x["status"] == "PASS" for x in checks)
    return {"status": "ADMITTED" if passed else "REJECTED", "admitted": passed, "checks": checks}


def run(project: Path, manifest_path: Path, observation: dict[str, Any] | None = None) -> dict[str, Any]:
    manifest = read_json(Path(manifest_path))
    frozen = validate_frozen_inputs(Path(project), manifest)
    live = evaluate_observation(manifest, observation)
    admitted = frozen["passed"] and live["admitted"]
    return {"schema": "pi0.hardware-preflight.result.v1", "status": "ADMITTED" if admitted else ("DATA_BOUND_NOT_TRAINING" if frozen["passed"] else "PREFLIGHT_FAILED"), "admitted": admitted, "frozen": frozen, "live": live, "provider_calls": 0, "model_calls": 0, "optimizer_updates": 0}

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("project", type=Path)
    p.add_argument("manifest", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args(); result = run(a.project, a.manifest)
    payload = json.dumps(result, indent=2, sort_keys=True)
    if a.output: a.output.write_text(payload + "\n", encoding="utf-8")
    else: print(payload)

