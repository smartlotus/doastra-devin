"""H8 adjudication primitives (pure, offline, no worker startup).

Extracted from the restart-arm driver's result reading per the 20260926
adjudication plan: the primary endpoint is EXACTLY the preregistered delivery
target with ALL delivered models passing the VALIDATION dx gate. Conditional
test-partition passes, lift milestones and missing analyses are recorded but
never substitute for the primary verdict. Plateau classification applies only
to seeds whose 1000-update screening actually completed; technical exits and
infrastructure aborts are distinct statuses and never count as plateau.
"""
import math

PLATEAU_THRESHOLD = 0.40
WINDOW_START, WINDOW_END = 751, 1000
WINDOW_LENGTH = WINDOW_END - WINDOW_START + 1
PROTOCOL_DELIVERY_TARGET = 3
CANDIDATE_POOL_SIZE = 6

SCREEN_COMPLETED = "screen_completed"
SCREEN_TECHNICAL_EXIT = "screen_technical_exit"
SCREEN_INFRA_ABORT = "screen_infra_abort"
SCREEN_NOT_STARTED = "screen_not_started"


def plateau_window_mean(loss_rows, *, start=WINDOW_START, end=WINDOW_END):
    """Mean training loss over [start, end].

    Requires exactly one finite loss per consecutive integer step in the
    window; anything else raises ValueError so the caller records 'unknown'
    instead of inventing a value.
    """
    by_step = {}
    for row in loss_rows:
        step = row.get("step")
        loss = row.get("loss")
        if not isinstance(step, int) or not math.isfinite(float(loss)):
            raise ValueError("non-integer step or non-finite loss in window")
        if step in by_step:
            raise ValueError(f"duplicate step {step} in window")
        by_step[step] = float(loss)
    expected = list(range(start, end + 1))
    missing = [s for s in expected if s not in by_step]
    if missing:
        raise ValueError(f"window steps missing: {missing[0]}..{missing[-1]} ({len(missing)} of {len(expected)})")
    extra = [s for s in by_step if s not in set(expected)]
    if extra:
        raise ValueError(f"steps outside window: {sorted(extra)[:5]}")
    return sum(by_step[s] for s in expected) / len(expected)


def screen_verdict(window_mean, threshold=PLATEAU_THRESHOLD):
    """Plateau classification for a COMPLETED screening only."""
    if window_mean is None:
        raise ValueError("screening window unknown; plateau classification refused")
    return "plateau" if window_mean > threshold else "continue"


DEEP_BAND_ACCEPT = 0.31
BOUNDARY_DISCARD = 0.38


def rule_v3_verdict(window_mean, *, accept=DEEP_BAND_ACCEPT, boundary=BOUNDARY_DISCARD):
    """D1 deep-band selection rule (rule v3), frozen before the D1 arm runs.

    Calibrated on every known endpoint: learn-mode windows <= 0.3007, failed
    windows >= 0.3327 (879401's 0.3914 and S1's 0.3757 both failed after
    passing the 0.38 boundary). <= accept -> deliver; accept < w <= boundary
    -> a second independent window (updates 1751-2000) must also be <=
    accept; > boundary -> discard.
    """
    if window_mean is None:
        raise ValueError("window unknown; rule v3 refused")
    if window_mean <= accept:
        return {"verdict": "accept", "second_window_required": False}
    if window_mean <= boundary:
        return {"verdict": "pending_second_window", "second_window_required": True}
    return {"verdict": "discard", "second_window_required": False}


def rule_v3_second_window(window_mean, *, accept=DEEP_BAND_ACCEPT):
    if window_mean is None:
        raise ValueError("second window unknown; rule v3 refused")
    return "accept" if window_mean <= accept else "discard"


def merge_attempts(attempts):
    """Merge decision-log attempts across driver runs without double counting.

    Two attempts are the same event iff (seed, event, run, marker) match, where
    marker is any driver-provided uniqueness hint (defaults to the empty string
    so repeated identical log lines collapse).
    """
    merged = {}
    for attempt in attempts:
        key = (attempt.get("seed"), attempt.get("event"),
               attempt.get("run"), attempt.get("marker", ""))
        merged.setdefault(key, {**attempt, "occurrences": 0})
        merged[key]["occurrences"] += 1
    return list(merged.values())


def candidate_screening_status(candidate):
    """Screening status for one candidate from its merged attempts.

    Returns one of SCREEN_COMPLETED / SCREEN_TECHNICAL_EXIT /
    SCREEN_INFRA_ABORT / SCREEN_NOT_STARTED. A technical exit (non-zero CLI
    exit with a non-pause error) is never reclassified as plateau. A seed that
    reached the 1000-update checkpoint completed screening regardless of what
    happened afterwards (delivered, paused, or later infrastructure abort).
    """
    if candidate.get("screened_to_1000"):
        return SCREEN_COMPLETED
    status = candidate.get("status")
    if status == "BUDGET_OVERRUN":
        return SCREEN_INFRA_ABORT
    if candidate.get("infra_abort"):
        return SCREEN_INFRA_ABORT
    if candidate.get("technical_exit"):
        return SCREEN_TECHNICAL_EXIT
    if candidate.get("paused_at") is not None and candidate["paused_at"] >= 1000:
        return SCREEN_COMPLETED
    return SCREEN_NOT_STARTED


def dx_gate(validation_amplitude, validation_mae, *, amplitude_gate=0.25, mae_gate=0.75):
    """The preregistered dx gate: VALIDATION amplitude ratio and MAE."""
    if validation_amplitude is None or validation_mae is None:
        return None
    return bool(validation_amplitude >= amplitude_gate and validation_mae <= mae_gate)


def adjudicate(ledger):
    """Adjudication verdict for the H8 candidate ledger.

    ledger fields: candidates (list of per-candidate records with seed,
    screening_status, window_mean, delivered, validation_dx_amplitude,
    validation_dx_mae, test_dx_amplitude, test_dx_mae, lifted_count,
    home_successes, home_attempts), plus protocol metadata. Missing analyses
    yield None gates and pending_analysis status - never a scientific failure.
    """
    candidates = ledger["candidates"]
    screened = [c for c in candidates if c["screening_status"] == SCREEN_COMPLETED]
    classifiable = [c for c in screened if c.get("window_mean") is not None]
    unclassifiable = [c for c in screened if c.get("window_mean") is None]
    plateaus = [c for c in classifiable if screen_verdict(c.get("window_mean")) == "plateau"]
    continued = [c for c in classifiable if screen_verdict(c.get("window_mean")) == "continue"]
    delivered = [c for c in candidates if c.get("delivered")]
    infra_aborts = [c for c in candidates if c["screening_status"] == SCREEN_INFRA_ABORT]
    technical_exits = [c for c in candidates if c["screening_status"] == SCREEN_TECHNICAL_EXIT]

    validation_gates = {}
    for candidate in delivered:
        amplitude = candidate.get("validation_dx_amplitude")
        mae = candidate.get("validation_dx_mae")
        if amplitude is None or mae is None:
            validation_gates[candidate["seed"]] = None
        else:
            validation_gates[candidate["seed"]] = dx_gate(amplitude, mae)

    pending = [seed for seed, gate in validation_gates.items() if gate is None]
    known_gates = [gate for gate in validation_gates.values() if gate is not None]
    delivery_target_met = len(delivered) == PROTOCOL_DELIVERY_TARGET and len(pending) == 0
    primary_endpoint_met = bool(delivery_target_met and all(known_gates) and len(known_gates) == PROTOCOL_DELIVERY_TARGET)
    conditional_test_passes = sum(1 for c in delivered
                                  if c.get("test_dx_amplitude") is not None and c.get("test_dx_amplitude") >= 0.25
                                  and (c.get("test_dx_mae") is None or c.get("test_dx_mae") <= 0.75))
    full_task_attempts = sum(c.get("home_attempts", 0) for c in delivered)
    full_task_successes = sum(c.get("home_successes", 0) for c in delivered)

    pool_exhausted = len(candidates) >= CANDIDATE_POOL_SIZE
    if primary_endpoint_met:
        scientific_status = "preregistered_target_met"
    elif pending:
        # analyses outstanding: the scientific verdict is undetermined, so a
        # pool/target failure must not be declared before they complete
        scientific_status = "pending_analysis"
    elif pool_exhausted and len(delivered) < PROTOCOL_DELIVERY_TARGET:
        scientific_status = "preregistered_target_not_met"
    else:
        scientific_status = "delivered_below_target"
    operational_status = "pool_exhausted_with_infrastructure_attrition" if infra_aborts and pool_exhausted else (
        "pool_exhausted" if pool_exhausted else "pool_open")

    return {
        "protocol_delivery_target": PROTOCOL_DELIVERY_TARGET,
        "candidate_pool_size": len(candidates),
        "delivered_complete": len(delivered),
        "screened_completed": len(screened),
        "screened_plateau_discards": len(plateaus),
        "screened_continued": len(continued),
        "screened_unclassifiable_windows": len(unclassifiable),
        "infrastructure_aborts": len(infra_aborts),
        "technical_exits": len(technical_exits),
        "primary_endpoint_met": primary_endpoint_met,
        "delivered_validation_gates": validation_gates,
        "delivered_validation_passes": sum(1 for gate in validation_gates.values() if gate),
        "pending_analysis_seeds": pending,
        "conditional_test_passes": conditional_test_passes,
        "full_task_successes": full_task_successes,
        "full_task_attempts": full_task_attempts,
        "pool_exhausted": pool_exhausted,
        "scientific_status": scientific_status,
        "operational_status": operational_status,
        "screened_out_final_outcomes": "unobserved",
    }
