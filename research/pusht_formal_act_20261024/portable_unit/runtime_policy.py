"""Runtime limits for the prospective formal ACT package.

The user removed artificial CU/wall caps for new work.  Scientific counts,
provider lease deadlines, checkpoint capacity and explicit stop requests still
bound execution.  This module refuses to invent a deadline when the provider
does not supply one.
"""
import os
import math
import time


def require_no_user_cap(budget):
    if budget.get("policy_mode") != "NO_USER_CAP":
        raise ValueError("Formal package must use the current NO_USER_CAP policy")
    if budget.get("max_cu") is not None or budget.get("max_wall_seconds_per_model") is not None:
        raise ValueError("Artificial CU/wall cap remains in the formal package")


def provider_deadline_seconds(reserve_seconds=300.0):
    value = os.environ.get("DOASTRA_PROVIDER_DEADLINE_EPOCH")
    if value is None:
        return None  # The installed SDK does not expose a VM lease deadline.
    try:
        deadline, reserve = float(value), float(reserve_seconds)
        if not math.isfinite(deadline) or not math.isfinite(reserve) or reserve < 0:
            raise ValueError
        remaining = deadline - time.time() - reserve
    except (TypeError, ValueError):
        raise RuntimeError("Provider lease deadline is malformed") from None
    if remaining <= 0:
        raise RuntimeError("Provider lease closeout reserve is unavailable")
    return remaining


def provider_identity():
    endpoint = os.environ.get("DOASTRA_PROVIDER_ENDPOINT")
    if not endpoint:
        raise RuntimeError("Explicit provider endpoint is required")
    return endpoint
