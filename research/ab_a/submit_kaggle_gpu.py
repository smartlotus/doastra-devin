"""Guarded one-shot Kaggle submission for the AB-A GPU qualification kernel.

The command performs read-only quota and dataset checks first.  It calls
``save_kernel`` only when the provider reports enough unreserved GPU time for
the frozen contract.  A blocked preflight is a normal result and never
replays a submission.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import traceback


ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "reports/ab_a/A02"
CONTRACT_PATH = REPORT / "KAGGLE_GPU_CONTRACT.json"
KERNEL_PATH = ROOT / "research/ab_a/kaggle_gpu_kernel.py"
TOKEN_PATH = ROOT / ".runtime/kaggle_adapter_20261024/private/access_token"
SLUG = "lotus30/doastra-ab-a-g05-teacher-input-20261107-001"
VERSION = 2


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def as_dict(value):
    return value.to_dict() if hasattr(value, "to_dict") else value


def seconds(value) -> float:
    match = re.match(r"\s*([0-9]+(?:\.[0-9]+)?)", str(value))
    if not match:
        raise ValueError(f"provider returned a nonnumeric duration: {value!r}")
    return float(match.group(1))


def quota_fields(value) -> dict[str, object]:
    """Read quota object properties directly; SDK ``to_dict`` loses the bonus quota."""
    if hasattr(value, "time_used"):
        duration = lambda item: float(item.total_seconds())
        return {
            "timeUsed": f"{duration(value.time_used)}s",
            "timeReserved": f"{duration(value.time_reserved)}s",
            "totalTimeAllowed": f"{duration(value.total_time_allowed)}s",
            "minimumTimeAllowed": f"{duration(value.minimum_time_allowed)}s",
            "hasEverRun": bool(value.has_ever_run),
            "isPayToScaleEnabled": bool(getattr(value, "is_pay_to_scale_enabled", False)),
        }
    return as_dict(value)


def load_api():
    token = TOKEN_PATH.read_text(encoding="utf-8").strip()
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.config_values.update(token=token, username="lotus30", auth_method="access_token")
    return api


def run(output: Path) -> dict:
    contract = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    kernel_sha = sha256_file(KERNEL_PATH)
    expected_kernel_sha = contract["kernel_source"]["sha256"]
    if kernel_sha != expected_kernel_sha:
        raise ValueError(f"kernel sha changed: {kernel_sha} != {expected_kernel_sha}")

    api = load_api()
    result: dict[str, object] = {
        "schema": "ab-a-kaggle-gpu-submit-preflight-v1",
        "observed_utc": datetime.now(timezone.utc).isoformat(),
        "contract": str(CONTRACT_PATH),
        "kernel_sha256": kernel_sha,
        "dataset_slug": SLUG,
        "dataset_version": VERSION,
        "scientific_queries": 0,
        "optimizer_steps": 0,
        "provider_mutations": 0,
        "automatic_replay": False,
    }

    # Use one client context for all read-only checks.  No save/delete call is
    # reachable until every frozen input and quota condition below passes.
    with api.build_kaggle_client() as client:
        quota_obj = client.kernels.kernels_api_client.get_accelerator_quota_statistics().gpu_quota
        quota = quota_fields(quota_obj)
        used = seconds(quota["timeUsed"])
        reserved = seconds(quota["timeReserved"])
        total = seconds(quota["totalTimeAllowed"])
        remaining = total - used - reserved
        result["quota"] = {
            "raw": quota,
            "time_used_seconds": used,
            "time_reserved_seconds": reserved,
            "total_time_allowed_seconds": total,
            "remaining_seconds": remaining,
            "required_seconds": float(contract["lease_seconds"] + contract["shutdown_reserve_seconds"]),
        }

        status = as_dict(api.dataset_status(SLUG))
        files_obj = api.dataset_list_files(f"{SLUG}/{VERSION}")
        files = as_dict(files_obj)
        file_rows = files.get("datasetFiles", []) if isinstance(files, dict) else []
        file_names = sorted(str(row.get("name")) for row in file_rows)
        model_rows = [row for row in file_rows if row.get("name") == "model.safetensors"]
        result["dataset_readback"] = {
            "status": status,
            "file_names": file_names,
            "model_bytes": model_rows[0].get("totalBytes") if model_rows else None,
        }
        if not model_rows or int(model_rows[0].get("totalBytes", -1)) != 1066229968:
            raise ValueError("provider dataset version does not expose the verified model size")
        status_value = status.get("status", status) if isinstance(status, dict) else status
        if str(status_value).lower() not in {"ready", "ok"}:
            raise ValueError(f"provider dataset is not ready: {status}")
        if remaining < float(contract["lease_seconds"] + contract["shutdown_reserve_seconds"]):
            result["status"] = "QUOTA_BLOCKED_NO_SUBMISSION"
            return result

        from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest, KernelExecutionType

        request = ApiSaveKernelRequest()
        request.slug = f"lotus30/{contract['provider_name']}"
        request.new_title = "Doastra AB-A A02 GPU teacher query 20261108"
        request.text = KERNEL_PATH.read_text(encoding="utf-8")
        request.language = "python"
        request.kernel_type = "script"
        request.is_private = True
        request.enable_gpu = True
        request.enable_tpu = False
        request.enable_internet = False
        request.dataset_data_sources = [
            contract["dataset_sources"][0]["slug"],
            f"{SLUG}/{VERSION}",
        ]
        request.session_timeout_seconds = int(contract["max_total_wall_seconds"])
        request.machine_shape = contract["machine_shape"]
        request.kernel_execution_type = KernelExecutionType.SAVE_AND_RUN_ALL
        submitted = client.kernels.kernels_api_client.save_kernel(request)
        result["provider_mutations"] = 1
        result["status"] = "SUBMITTED_ONCE_REQUIRES_EXACT_READBACK"
        result["submission"] = as_dict(submitted)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(REPORT) or output.exists():
        parser.error("Output must be a new file under reports/ab_a/A02")
    try:
        result = run(output)
    except Exception as error:
        result = {
            "schema": "ab-a-kaggle-gpu-submit-preflight-v1",
            "observed_utc": datetime.now(timezone.utc).isoformat(),
            "status": "PREFLIGHT_FAILED_NO_REPLAY",
            "scientific_queries": 0,
            "optimizer_steps": 0,
            "provider_mutations": 0,
            "automatic_replay": False,
            "error_type": type(error).__name__,
            "error": str(error)[:500],
            "traceback": traceback.format_exc(),
        }
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(result["status"])
    return 0 if result["status"] in {
        "SUBMITTED_ONCE_REQUIRES_EXACT_READBACK",
        "QUOTA_BLOCKED_NO_SUBMISSION",
    } else 2


if __name__ == "__main__":
    raise SystemExit(main())
