"""Pre-outcome assignment and action substitution rules for the four pilot policies."""
import numpy as np


ARMS = ("original", "fixed_sibling", "random_sibling", "fixed_reflected")
FIXED_BOUNDARY = 120


def intervention_step(arm, reset_seed):
    if arm == "original":
        return None
    if arm == "random_sibling":
        rng = np.random.Generator(np.random.PCG64(reset_seed + 711))
        return 60 + 6 * int(rng.integers(0, 21))
    if arm in ("fixed_sibling", "fixed_reflected"):
        return FIXED_BOUNDARY
    raise ValueError("Unregistered pilot policy")


def deliver(arm, original, sibling, validate):
    """Choose the entire alternative block or fall back to the original float32 block."""
    if arm not in ARMS[1:]:
        raise ValueError("An intervention requires a registered alternative")
    if original.shape != (6, 2) or original.dtype != np.float32 or not np.isfinite(original).all():
        raise ValueError("Original H6 block unavailable")
    if sibling is None:
        return original.copy(), None, "REFUSED_NONFINITE_SIBLING"
    if sibling.shape != (6, 2) or sibling.dtype != np.float32:
        raise ValueError("Unexpected sibling H6 ABI")
    with np.errstate(over="ignore", invalid="ignore"):
        candidate = ((2.0 * original.astype(np.float64) - sibling.astype(np.float64)).astype(np.float32)
                     if arm == "fixed_reflected" else sibling.copy())
    try:
        selected = validate(candidate)
    except ValueError:
        return original.copy(), candidate, "REFUSED_OUTSIDE_ENVELOPE_OR_NONFINITE"
    return selected, candidate, "DELIVERED"
