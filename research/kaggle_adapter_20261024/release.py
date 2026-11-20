"""Exact-session Kaggle release helper.

The public API does not resolve a notebook ref to a session ID. The caller
must supply a session identity obtained from provider evidence, not a notebook
ID. A positive integer alone cannot establish that identity.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


def validate_session_id(session_id: Any) -> int:
    if type(session_id) is not int or session_id <= 0:
        raise ValueError("an explicit positive kernel_session_id is required")
    return session_id


def cancel_exact_session(api: Any, session_id: int, *, kernel_id: int | None = None) -> dict[str, Any]:
    """Cancel one exact session and return a small receipt.

    `api` is an authenticated KaggleApi-compatible object. No notebook delete
    endpoint is reachable through this function.
    """
    session_id = validate_session_id(session_id)
    if kernel_id is not None and session_id == kernel_id:
        raise ValueError("kernel notebook ID cannot be used as kernel_session_id")
    from kagglesdk.kernels.types.kernels_api_service import ApiCancelKernelSessionRequest
    request = ApiCancelKernelSessionRequest()
    request.kernel_session_id = session_id
    with api.build_kaggle_client() as client:
        response = client.kernels.kernels_api_client.cancel_kernel_session(request)
    return {
        "schema": "doastra.kaggle.exact-session-release.v1",
        "operation": "CancelKernelSession",
        "kernel_session_id": session_id,
        "requested_at_utc": datetime.now(timezone.utc).isoformat(),
        "response": response.to_dict() if hasattr(response, "to_dict") else str(response),
        "kernel_deleted": False,
        "release_confirmed": False,
        "verification_required": "Read provider status after cancellation; request success alone is not release confirmation.",
    }
