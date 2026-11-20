import json
from pathlib import Path
import pytest
from research.pi0_min_train_20261021.hardware_preflight import run, validate_frozen_inputs, evaluate_observation

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "plans/pi0_min_train_20261021/HARDWARE_ADMISSION_PREFLIGHT_001.json"

def test_bound_data_is_not_training_and_no_live_observation_admission():
    result = run(ROOT, MANIFEST)
    assert result["status"] == "DATA_BOUND_NOT_TRAINING"
    assert result["admitted"] is False
    assert result["provider_calls"] == result["model_calls"] == result["optimizer_updates"] == 0
    assert result["live"]["status"] == "NOT_OBSERVED"

def test_complete_synthetic_observation_can_pass_only_after_frozen_checks():
    manifest = json.loads(MANIFEST.read_text(encoding="utf8"))
    req = manifest["requirements"]
    obs = {"os": req["os"], "python": req["python"], "gpu_model": req["gpu_model"],
           "gpu_memory_bytes": req["min_gpu_memory_bytes"], "bf16": True,
           "free_bytes": req["min_free_bytes"], "ram_available_bytes": req["min_host_available_bytes"],
           "exclusive_conflict": False, "fresh_access": True, "exact_ticket": True}
    result = run(ROOT, MANIFEST, obs)
    assert result["status"] == "ADMITTED"
    assert result["admitted"] is True
    assert result["provider_calls"] == result["model_calls"] == result["optimizer_updates"] == 0

def test_wrong_gpu_or_precision_rejected():
    manifest = json.loads(MANIFEST.read_text(encoding="utf8"))
    obs = {"os":"Linux", "python":"3.13", "gpu_model":"T4", "gpu_memory_bytes": 80_000_000_000,
           "bf16":False, "free_bytes":10**12, "ram_available_bytes":10**12,
           "exclusive_conflict":False, "fresh_access":True, "exact_ticket":True}
    result = evaluate_observation(manifest, obs)
    assert result["admitted"] is False
    assert any(c["name"] == "gpu:model" and c["status"] == "FAIL" for c in result["checks"])
    assert any(c["name"] == "gpu:bf16" and c["status"] == "FAIL" for c in result["checks"])

def test_manifest_tamper_fails_closed(tmp_path):
    manifest = json.loads(MANIFEST.read_text(encoding="utf8"))
    target = ROOT / manifest["frozen_files"][0]["path"]
    original = target.read_bytes()
    try:
        target.write_bytes(original + b"tamper")
        result = run(ROOT, MANIFEST)
        assert result["status"] == "PREFLIGHT_FAILED"
        assert result["admitted"] is False
    finally:
        target.write_bytes(original)
