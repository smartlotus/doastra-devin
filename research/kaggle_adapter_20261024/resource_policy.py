"""Kaggle resource policy derived from the existing Colab lifecycle contract.

This module validates declarations only. It never allocates, cancels, uploads,
or writes runtime state. A future Kaggle submitter must pass this check before
calling the provider adapter.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
POLICY_SCHEMA = "doastra.kaggle.resource-policy.v1"
COLAB_SOURCE = "doastra-colab"
GENERIC_NAMES = {"run", "job", "test", "training", "evaluation", "server", "kaggle"}
_NAME = re.compile(r"^[a-z0-9](?:[a-z0-9-]{1,62}[a-z0-9])?$")


def task_slug(task_name: str) -> str:
    """Return the normalized task-derived provider name."""
    if not isinstance(task_name, str) or not task_name.strip():
        raise ValueError("task_name must be explicit")
    value = re.sub(r"[^a-zA-Z0-9]+", "-", task_name.strip()).strip("-").lower()
    if not _NAME.fullmatch(value) or value in GENERIC_NAMES:
        raise ValueError("task name must be descriptive and slug-like")
    return value


def build_policy(task_name: str, *, purpose: str, lease_seconds: int,
                 shutdown_reserve_seconds: int, max_total_wall_seconds: int,
                 platform: str = "kaggle") -> dict[str, Any]:
    """Build a declaration that inherits the Colab lifecycle invariants."""
    name = task_slug(task_name)
    if platform != "kaggle":
        raise ValueError("this adapter policy targets Kaggle")
    if not isinstance(purpose, str) or not purpose.strip():
        raise ValueError("purpose must describe the task")
    values = (lease_seconds, shutdown_reserve_seconds, max_total_wall_seconds)
    if not all(type(v) is int and v > 0 for v in values):
        raise ValueError("timing values must be positive integers")
    if lease_seconds <= shutdown_reserve_seconds:
        raise ValueError("lease must leave release reserve")
    if lease_seconds > max_total_wall_seconds:
        raise ValueError("lease exceeds cumulative wall budget")
    return {
        "schema": POLICY_SCHEMA,
        "status": "DECLARATION_ONLY",
        "platform": "kaggle",
        "provider_name": name,
        "purpose": purpose.strip(),
        "inherited_colab_workflow": {
            "source": COLAB_SOURCE,
            "preserve_frozen_scope_and_inputs": True,
            "reuse_environment_when_hash_compatible": True,
            "drive_or_provider_byte_hash_readback_before_acceptance": True,
            "stop_on_sync_backpressure": True,
            "bounded_readonly_observation": True,
            "retain_unknown_and_failed_units": True,
            "purchase_more_units": False,
            "reset_cumulative_budget_on_recovery": False,
        },
        "lifecycle": {
            "allocation_must_bind_task_name": True,
            "max_lease_seconds": lease_seconds,
            "shutdown_reserve_seconds": shutdown_reserve_seconds,
            "stop_new_work_before_release": True,
            "release_after_use": True,
            "release_before_unbounded_review_wait": True,
            "verify_endpoint_released": True,
            "release_evidence_required": True,
        },
        "budget": {
            "max_total_wall_seconds": max_total_wall_seconds,
            "includes_setup_sync_failures_and_release": True,
        },
        "kaggle_boundary": {
            "working_directory": "/kaggle/working",
            "session_identity_required": True,
            "cancel_requires_exact_kernel_session_id": True,
            "never_delete_kernel_as_stop_substitute": True,
        },
    }


def validate_policy(value: dict[str, Any]) -> list[str]:
    """Return deterministic declaration errors; no network or file writes."""
    errors: list[str] = []
    if not isinstance(value, dict) or value.get("schema") != POLICY_SCHEMA:
        return ["schema must be doastra.kaggle.resource-policy.v1"]
    try:
        task_slug(value.get("provider_name", ""))
    except ValueError as exc:
        errors.append(f"provider_name: {exc}")
    if value.get("platform") != "kaggle":
        errors.append("platform must be kaggle")
    purpose = value.get("purpose")
    if not isinstance(purpose, str) or not purpose.strip():
        errors.append("purpose must be explicit")
    inherited = value.get("inherited_colab_workflow")
    required_inherited = (
        "preserve_frozen_scope_and_inputs", "reuse_environment_when_hash_compatible",
        "drive_or_provider_byte_hash_readback_before_acceptance", "stop_on_sync_backpressure",
        "bounded_readonly_observation", "retain_unknown_and_failed_units",
    )
    if not isinstance(inherited, dict) or inherited.get("source") != COLAB_SOURCE:
        errors.append("inherited_colab_workflow.source must be doastra-colab")
    else:
        for key in required_inherited:
            if inherited.get(key) is not True:
                errors.append(f"inherited Colab rule {key} must remain true")
        for key in ("purchase_more_units", "reset_cumulative_budget_on_recovery"):
            if inherited.get(key) is not False:
                errors.append(f"inherited Colab rule {key} must remain false")
    life = value.get("lifecycle")
    budget = value.get("budget")
    if not isinstance(life, dict) or not isinstance(budget, dict):
        errors.append("lifecycle and budget objects are required")
        return errors
    for key in ("release_after_use", "stop_new_work_before_release",
                "release_before_unbounded_review_wait", "verify_endpoint_released",
                "release_evidence_required", "allocation_must_bind_task_name"):
        if life.get(key) is not True:
            errors.append(f"lifecycle.{key} must remain true")
    lease, reserve, total = (life.get("max_lease_seconds"), life.get("shutdown_reserve_seconds"),
                             budget.get("max_total_wall_seconds"))
    if not all(type(v) is int and v > 0 for v in (lease, reserve, total)):
        errors.append("lease, shutdown reserve and cumulative wall budget must be positive integers")
    elif lease <= reserve or lease > total:
        errors.append("lease must leave shutdown reserve and fit cumulative wall budget")
    if budget.get("includes_setup_sync_failures_and_release") is not True:
        errors.append("budget must include setup, sync, failures and release")
    boundary = value.get("kaggle_boundary")
    if not isinstance(boundary, dict):
        errors.append("kaggle_boundary is required")
    else:
        for key in ("session_identity_required", "cancel_requires_exact_kernel_session_id",
                    "never_delete_kernel_as_stop_substitute"):
            if boundary.get(key) is not True:
                errors.append(f"kaggle_boundary.{key} must remain true")
    return errors


def write_example(path: Path) -> dict[str, Any]:
    value = build_policy(
        "act-time-formal36-kaggle-repair",
        purpose="ACT-TIME formal36 runtime repair and bounded validation",
        lease_seconds=1800,
        shutdown_reserve_seconds=180,
        max_total_wall_seconds=2400,
    )
    errors = validate_policy(value)
    if errors:
        raise ValueError(errors)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return value


if __name__ == "__main__":
    print(json.dumps(build_policy(
        "act-time-formal36-kaggle-repair",
        purpose="ACT-TIME formal36 runtime repair and bounded validation",
        lease_seconds=1800, shutdown_reserve_seconds=180,
        max_total_wall_seconds=2400,
    ), ensure_ascii=False, indent=2))
