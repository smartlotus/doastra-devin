"""G01 deployment-asset inventory: existence, hashes, contracts, CPU loadability.

Read-only. The two historical assets live in the external lerobot workspace and are
touched only as files; nothing is written into any checkpoint directory. The load
probe runs in the project's production interpreter (so101 env) on CPU with all
network caches offline, because this repo's analyzer interpreter does not carry
torch. Parameter counts come from actually loaded weights, never directory names.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

from .semantic_index import safetensors_metadata

ROOT = Path(__file__).resolve().parents[2]
PRODUCTION_PYTHON = Path(r"C:\Users\28389\Desktop\lerobot\so101-workspace\envs\so101\python.exe")
RC0_RUN = "runs/l1_rc0_replication_v2_ef603edb6933"
REV_001_CATALOG = ROOT / "reports/deployment_direction_20261002/rev_001/MODEL_CATALOG.json"

HISTORICAL_ACT = r"C:/Users/28389/Desktop/lerobot/so101-workspace/work/outputs/01-new-stage/training/act/checkpoints_2026-08-27_23-14/final_model"
HISTORICAL_DIFFUSION = r"C:/Users/28389/Desktop/lerobot/so101-workspace/work/models/so100-pusht-diffusion"


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def candidates():
    """The fixed first-round scope: the two historical instances are the declared
    off-the-shelf selection pair; the eight RC0 replication students are inventoried
    but enter a measurement round only with a pre-declared selection rule."""
    entries = [
        {
            "model_id": "hist_act_a0",
            "role": "historical ACT instance (ACT A0)",
            "weights_path": HISTORICAL_ACT,
            "policy_type": "act",
            "task_id": "pusht_so100_mujoco",
            "training_data_provenance": "external workspace dataset so100-pusht "
                                        "(C:/Users/28389/Desktop/lerobot/so101-workspace/work/data/so100-pusht); "
                                        "exact split and recipe not recorded in this repo",
            "exposure_role": "historical deployed instance; first-round off-the-shelf "
                             "selection candidate (plan G01 default scope)",
            "checkpoint_selection_rule": "final_model of checkpoints_2026-08-27_23-14; "
                                         "rule not recorded in this repo (external artifact)",
            "serving_variant": "act_a0",
            "first_round_candidate": True,
        },
        {
            "model_id": "hist_diffusion",
            "role": "historical Diffusion instance",
            "weights_path": HISTORICAL_DIFFUSION,
            "policy_type": "diffusion",
            "task_id": "pusht_so100_mujoco",
            "training_data_provenance": "external workspace dataset so100-pusht "
                                        "(C:/Users/28389/Desktop/lerobot/so101-workspace/work/data/so100-pusht); "
                                        "exact split and recipe not recorded in this repo",
            "exposure_role": "historical deployed instance; first-round off-the-shelf "
                             "selection candidate (plan G01 default scope)",
            "checkpoint_selection_rule": "published model directory; rule not recorded "
                                         "in this repo (external artifact)",
            "serving_variant": "diffusion",
            "first_round_candidate": True,
        },
    ]
    for cohort in ("queue_a", "queue_b"):
        for arm in ("ABS", "EE_REL"):
            for seed in (4421, 4422):
                entries.append({
                    "model_id": f"rc0_{cohort}_{arm}_{seed}",
                    "role": "RC0 replication-arm student",
                    "weights_path": f"{RC0_RUN}/train_{cohort}_{arm}_seed{seed}/checkpoints/step_005000",
                    "policy_type": "act",
                    "task_id": "pusht_so100_mujoco",
                    "training_data_provenance": (
                        f"runs/l1_rc0_replication_v2_cohort_{cohort}/bundles/bundle_cohort.json "
                        f"(24 train families, family-disjoint; protocol "
                        f"L1_RC0_COHORT_REPLICATION_V2); arm {arm}"),
                    "exposure_role": "replication-arm student; inventory-only; NOT a "
                                     "first-round selection candidate",
                    "checkpoint_selection_rule": "final step_005000, never validation-best "
                                                 "(frozen config training.checkpoint_selection)",
                    "serving_variant": "act_a0",
                    "first_round_candidate": False,
                })
    return entries


def static_inventory(entry):
    path = Path(entry["weights_path"])
    out = {
        "model_id": entry["model_id"],
        "weights_path": entry["weights_path"],
        "exists": path.is_dir(),
        "files": {},
    }
    if out["exists"]:
        for item in sorted(path.iterdir()):
            if item.is_file():
                out["files"][item.name] = {
                    "bytes": item.stat().st_size, "sha256": sha256_file(item)}
        out["weights_sha256"] = out["files"].get("model.safetensors", {}).get("sha256")
        out["config_sha256"] = out["files"].get("config.json", {}).get("sha256")
        out["inference_weights_bytes"] = out["files"].get(
            "model.safetensors", {}).get("bytes")
        pre = out["files"].get("policy_preprocessor.json", {}).get("sha256")
        post = out["files"].get("policy_postprocessor.json", {}).get("sha256")
        pre_norm = out["files"].get(
            "policy_preprocessor_step_3_normalizer_processor.safetensors", {}).get("sha256")
        post_norm = out["files"].get(
            "policy_postprocessor_step_0_unnormalizer_processor.safetensors", {}).get("sha256")
        out["normalization_stats_sha256"] = {"preprocessor_json": pre, "postprocessor_json": post,
                                             "preprocessor_weights": pre_norm,
                                             "postprocessor_weights": post_norm}
        out["preprocess_path"] = "policy_preprocessor.json (+normalizer safetensors)"
        out["postprocess_path"] = "policy_postprocessor.json (+unnormalizer safetensors)"
        for name, key in (("config.json", "config"), ("policy_preprocessor.json", "preprocessor"),
                          ("policy_postprocessor.json", "postprocessor")):
            if name in out["files"]:
                out[key] = json.loads(
                    (path / name).read_text(encoding="utf-8-sig"))
    return out


PROBE_CHILD = r'''
import json, os, sys
ROOT = sys.argv[1]
weights = sys.argv[2]
policy_type = sys.argv[3]
verify_receipt = sys.argv[4] == "1"
for key, value in {"HF_HOME": ".runtime/cache/hf", "HF_HUB_CACHE": ".runtime/cache/hf/hub",
                   "HF_DATASETS_CACHE": ".runtime/cache/datasets", "TORCH_HOME": ".runtime/cache/torch",
                   "XDG_CACHE_HOME": ".runtime/cache", "TEMP": ".runtime/tmp", "TMP": ".runtime/tmp",
                   "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "PYTHONNOUSERSITE": "1",
                   "PYTHONUTF8": "1", "CUDA_VISIBLE_DEVICES": ""}.items():
    os.environ[key] = value if value in ("1", "") else str(os.path.join(ROOT, value))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)
out = {"weights_path": weights, "loadable": False, "error": None}
try:
    import torch
    import lerobot
    out["versions"] = {"python": sys.version.split()[0], "torch": torch.__version__,
                       "lerobot": lerobot.__version__, "cuda_visible": False}
    receipt = None
    if verify_receipt:
        from spatial.student_train import verify_checkpoint
        receipt = verify_checkpoint(weights)
        out["checkpoint_receipt_verified"] = True
        out["checkpoint_step"] = receipt.get("step")
    from lerobot.policies.factory import get_policy_class
    policy = get_policy_class(policy_type).from_pretrained(weights)
    policy.eval()
    module = getattr(policy, "model", None) or getattr(policy, "diffusion", None)
    if module is None:
        raise AttributeError("policy exposes neither .model nor .diffusion")
    count, bytes_total, dtypes, breakdown = 0, 0, set(), {}
    for name, parameter in module.named_parameters():
        count += parameter.numel()
        bytes_total += parameter.numel() * parameter.element_size()
        dtypes.add(str(parameter.dtype))
        head = name.split(".")[0]
        breakdown[head] = breakdown.get(head, 0) + parameter.numel()
    out.update({
        "loadable": True,
        "select_action_available": hasattr(policy, "select_action"),
        "parameter_count": count,
        "inference_weights_bytes_on_load": bytes_total,
        "dtypes": sorted(dtypes),
        "parameter_breakdown_top_level": dict(sorted(breakdown.items())),
    })
    config = policy.config
    out["config"] = {
        "type": policy_type,
        "input_features": {k: {"type": v.type.name if hasattr(v.type, "name") else str(v.type),
                               "shape": list(v.shape)}
                           for k, v in config.input_features.items()},
        "output_features": {k: {"shape": list(v.shape)} for k, v in config.output_features.items()},
        "n_obs_steps": getattr(config, "n_obs_steps", None),
        "chunk_size": getattr(config, "chunk_size", None),
        "horizon": getattr(config, "horizon", None),
        "n_action_steps": getattr(config, "n_action_steps", None),
        "num_train_timesteps": getattr(config, "num_train_timesteps", None),
        "noise_scheduler_type": getattr(config, "noise_scheduler_type", None),
        "num_inference_steps": getattr(config, "num_inference_steps", None),
        "prediction_type": getattr(config, "prediction_type", None),
        "normalization_mapping": {k: str(v) for k, v in
                                  getattr(config, "normalization_mapping", {}).items()},
        "vision_backbone": getattr(config, "vision_backbone", None),
    }
except Exception as exc:  # noqa: BLE001 - the probe must report, not crash
    out["error"] = f"{type(exc).__name__}: {exc}"
print("@@PROBE@@" + json.dumps(out))
'''


def load_probe(entry):
    """CPU-only loadability probe in the production interpreter. Read-only."""
    child = ROOT / ".runtime" / "tmp" / "deployment_efficiency_probe.py"
    child.parent.mkdir(parents=True, exist_ok=True)
    child.write_text(PROBE_CHILD, encoding="utf-8")
    cmd = [str(PRODUCTION_PYTHON), "-B", str(child), str(ROOT),
           str(Path(entry["weights_path"]).resolve()), entry["policy_type"],
           "1" if entry["weights_path"].startswith(RC0_RUN) else "0"]
    try:
        proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True,
                              timeout=900, encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired:
        return {"model_id": entry["model_id"], "loadable": False,
                "error": "probe timed out after 900s"}
    line = next((l for l in (proc.stdout or "").splitlines()
                 if l.startswith("@@PROBE@@")), None)
    if line is None:
        return {"model_id": entry["model_id"], "loadable": False,
                "error": f"probe produced no result (rc={proc.returncode})",
                "stderr_tail": (proc.stderr or "")[-800:]}
    result = json.loads(line[len("@@PROBE@@"):])
    result["model_id"] = entry["model_id"]
    return result


class CatalogDriftError(RuntimeError):
    """Raised when re-verification cannot proceed because recorded asset
    identity no longer matches the bytes on disk (fail closed)."""


def reverify_entry(entry, previous, *, include_tensors=False, buffer_numel=None):
    """Re-hash every file the previous catalog recorded for this entry and
    compare byte-for-byte. For model.safetensors additionally parse the safe
    header (tensor names/shapes/dtypes): the header carries parameters PLUS
    persistent buffers, so its numel can only be explained by the measured
    parameter_count when the tensor-semantics reconciliation receipt supplies
    the buffer numel. Without that receipt the check is unreconciled and the
    entry fails closed. Returns (reverification record, drift list)."""
    path = Path(entry["weights_path"])
    rev = {"weights_path": entry["weights_path"], "exists": path.is_dir(), "files": {}}
    drift = []
    if not path.is_dir():
        drift.append("weights directory missing")
        return rev, drift
    previous_files = previous.get("files", {})
    current_files = {}
    for item in sorted(path.iterdir()):
        if not item.is_file():
            continue
        digest = sha256_file(item)
        size = item.stat().st_size
        current_files[item.name] = {"bytes": size, "sha256": digest}
        prev = previous_files.get(item.name)
        if prev is None:
            drift.append(f"file not present in previous catalog: {item.name}")
        elif prev.get("sha256") != digest:
            drift.append(f"sha256 drift: {item.name}")
        elif prev.get("bytes") != size:
            drift.append(f"byte size drift: {item.name}")
    for name in previous_files:
        if name not in current_files:
            drift.append(f"file removed since previous catalog: {name}")
    rev["files"] = current_files
    weights = path / "model.safetensors"
    if weights.is_file():
        meta = safetensors_metadata(weights, include_tensors=include_tensors)
        rev["safetensors"] = {k: v for k, v in meta.items() if k != "tensors"}
        if include_tensors:
            rev["safetensors"]["tensors"] = meta["tensors"]
        rev["header_tensor_numel"] = meta["total_numel"]
        previous_params = previous.get("parameter_count")
        if previous_params is not None:
            if buffer_numel is None:
                drift.append(
                    f"header/parameter semantics unreconciled: header tensor numel "
                    f"{meta['total_numel']} vs measured parameter_count "
                    f"{previous_params}; run tensor_semantics.py first")
            elif meta["total_numel"] != previous_params + buffer_numel:
                drift.append(
                    f"header tensor numel {meta['total_numel']} does not equal "
                    f"parameter_count {previous_params} + buffer numel {buffer_numel}")
            else:
                rev["buffer_numel"] = buffer_numel
                rev["state_dict_numel_reconciled"] = True
        current_weights = current_files.get("model.safetensors", {})
        previous_weights = previous_files.get("model.safetensors", {})
        if current_weights and previous_weights and \
                current_weights["bytes"] != previous_weights.get("bytes"):
            drift.append("model.safetensors byte size drifted")
    return rev, drift


def build_catalog_reverified(rev_001_path=REV_001_CATALOG,
                             semantics_path=None):
    """G01 rev_002: byte-level re-verification of the rev_001 inventory.

    The rev_001 load probes ran in the production interpreter on CPU; because
    re-verification proves the bytes are unchanged, those probe results
    transfer to the identical bytes. The safetensors header/parameter-count
    check consumes the tensor-semantics reconciliation receipt produced by
    tensor_semantics.py; without it the check fails closed. Any drift blocks
    the affected entry, clears comparable, and sets catalog status
    ASSET_DRIFTED so no protocol freeze can qualify drifted assets."""
    previous_doc = json.loads(Path(rev_001_path).read_text(encoding="utf-8-sig"))
    semantics_path = semantics_path or (ROOT / "reports/deployment_direction_20261002"
                                        "/rev_002/TENSOR_SEMANTICS_RECONCILIATION.json")
    semantics = {}
    if Path(semantics_path).is_file():
        doc = json.loads(Path(semantics_path).read_text(encoding="utf-8-sig"))
        semantics = doc.get("models", {})
    previous_by_id = {e["model_id"]: e for e in previous_doc["entries"]}
    entries, drifted = [], []
    for entry in candidates():
        previous = previous_by_id.get(entry["model_id"])
        if previous is None:
            raise CatalogDriftError(
                f"model {entry['model_id']!r} has no rev_001 record to re-verify against")
        include_tensors = entry["first_round_candidate"] or \
            entry["weights_path"].startswith(RC0_RUN)
        receipt = semantics.get(entry["model_id"]) or {}
        buffer_numel = None
        if receipt.get("reconciled"):
            probe = receipt.get("probe") or {}
            buffer_numel = probe.get("buffer_count", receipt.get("buffer_count"))
        reverification, drift = reverify_entry(entry, previous,
                                               include_tensors=include_tensors,
                                               buffer_numel=buffer_numel)
        record = dict(entry)
        record["reverification"] = reverification
        record["drift"] = drift
        record["drift_free"] = not drift
        for key in ("load", "loadable", "parameter_count", "inference_weights_bytes",
                    "dtype", "contract", "config_sha256", "weights_sha256",
                    "normalization_stats_sha256"):
            if previous.get(key) is not None:
                record[key] = previous[key]
        if drift:
            record["comparable"] = False
            record["blocked_reason"] = "ASSET_DRIFT: " + "; ".join(drift)
            drifted.append(entry["model_id"])
        else:
            record["comparable"] = bool(previous.get("comparable"))
            record["blocked_reason"] = previous.get("blocked_reason")
        record["load_probe_provenance"] = (
            "load/contract fields carried from the rev_001 CPU load probe; "
            "re-verification proved the checkpoint bytes are identical, so the "
            "probe result applies to these bytes")
        entries.append(record)
    return {
        "schema": "deployment-model-catalog-v2",
        "written_by": "research/deployment_efficiency/model_catalog.py "
                      "(G01 rev_002 re-verification)",
        "scope": "byte-level re-verification of every rev_001 file hash plus "
                 "safetensors header shapes and an independent header parameter "
                 "count; no GPU, no rollout, no checkpoint execution",
        "previous_catalog": str(rev_001_path),
        "previous_catalog_sha256": sha256_file(rev_001_path),
        "drift_policy": "fail closed: any byte drift blocks the affected entry and "
                        "sets catalog status ASSET_DRIFTED; protocol freeze then "
                        "refuses to qualify assets",
        "status": "ASSET_DRIFTED" if drifted else "REVERIFIED_OK",
        "drifted_entries": drifted,
        "first_round_candidates": previous_doc["first_round_candidates"],
        "entries": entries,
    }


def build_catalog():
    versions = None
    entries = []
    for entry in candidates():
        record = dict(entry)
        record.update(static_inventory(entry))
        probe = load_probe(entry)
        record["load"] = probe
        record["loadable"] = bool(probe.get("loadable"))
        if versions is None and probe.get("versions"):
            versions = probe["versions"]
        if record["loadable"]:
            record["parameter_count"] = probe["parameter_count"]
            record["inference_weights_bytes"] = probe["inference_weights_bytes_on_load"]
            record["dtype"] = probe["dtypes"]
            record["contract"] = probe["config"]
            record["comparable"] = entry["first_round_candidate"]
            record["blocked_reason"] = None if entry["first_round_candidate"] else \
                "inventory-only: adding an RC0 student to a measurement round requires a " \
                "pre-declared selection rule (plan G01); not auto-qualified as a teacher"
        else:
            record["parameter_count"] = None
            record["comparable"] = False
            record["blocked_reason"] = f"load probe failed: {probe.get('error')}"
        entries.append(record)
    return {
        "schema": "deployment-model-catalog-v1",
        "written_by": "research/deployment_efficiency/model_catalog.py (G01)",
        "scope": "existence, hashes, contract fields and CPU loadability; no GPU, no rollout",
        "production_interpreter": str(PRODUCTION_PYTHON),
        "versions": versions,
        "first_round_candidates": ["hist_act_a0", "hist_diffusion"],
        "entries": entries,
    }


if __name__ == "__main__":
    catalog = build_catalog_reverified()
    target = ROOT / "reports/deployment_direction_20261002/rev_002/MODEL_CATALOG.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + "\n",
                      encoding="utf-8")
    print("status:", catalog["status"])
    for entry in catalog["entries"]:
        print(entry["model_id"], "drift_free=", entry["drift_free"],
              "params=", entry.get("parameter_count"),
              "header_numel=", entry["reverification"].get("header_tensor_numel"),
              "blocked=", entry.get("blocked_reason"))
    raise SystemExit(1 if catalog["drifted_entries"] else 0)
