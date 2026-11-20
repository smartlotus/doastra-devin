"""Confirmation statistics for the CubePlace programme (C7).

Independent confirmation treats an entire demonstration queue as the replication unit, not a
single demonstration or a single optimiser seed. This module provides only the arithmetic the
programme's gates need: Wilson intervals for a success rate, an exact paired difference between
two arms measured on the same resets, and a minimum-detectable-effect helper for
pre-registration. No hypothesis test is run on a validation loss.
"""
import math


def wilson_interval(successes, total, z=1.96):
    """Wilson score interval for a binomial proportion."""
    if total <= 0:
        raise ValueError("total must be positive")
    if not 0 <= successes <= total:
        raise ValueError("successes outside 0..total")
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    spread = (z * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total))
              / denominator)
    return {"rate": proportion, "low": max(0.0, center - spread), "high": min(1.0, center + spread),
            "successes": int(successes), "total": int(total), "z": z}


def _tail_at_least(p, k, total):
    """P(X >= k) for X ~ Binomial(total, p); strictly increasing in p."""
    return sum(math.comb(total, i) * p ** i * (1 - p) ** (total - i) for i in range(k, total + 1))


def _solve_tail(level, k, total):
    """Solve P(X >= k | p) = level for p by bisection (the tail is increasing in p)."""
    low, high = 0.0, 1.0
    for _ in range(200):
        mid = (low + high) / 2
        if _tail_at_least(mid, k, total) < level:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def paired_difference(before, after):
    """Paired contrast on the same reset schedule; only discordant pairs carry information."""
    before, after = list(before), list(after)
    if len(before) != len(after) or not before:
        raise ValueError("paired arms need the same nonempty schedule")
    gains = sum(1 for b, a in zip(before, after) if a and not b)
    losses = sum(1 for b, a in zip(before, after) if b and not a)
    discordant = gains + losses
    if discordant == 0:
        return {"gains": 0, "losses": 0, "discordant": 0, "difference_pp": 0.0,
                "discordant_gain_rate": None, "exact_ci_low_pp": None, "exact_ci_high_pp": None,
                "n": len(before), "note": "no discordant pairs; no evidence of a difference"}
    # Clopper-Pearson bounds on the discordant gain rate, two-sided alpha = 0.05:
    # lower solves P(X >= gains) = 0.025, upper solves P(X >= gains + 1) = 0.975.
    low = 0.0 if gains == 0 else _solve_tail(.025, gains, discordant)
    high = 1.0 if gains == discordant else _solve_tail(.975, gains + 1, discordant)
    scale = 100.0 * discordant / len(before)
    return {"gains": gains, "losses": losses, "discordant": discordant,
            "difference_pp": 100.0 * (sum(after) - sum(before)) / len(before),
            "discordant_gain_rate": gains / discordant,
            "exact_ci_low_pp": scale * (2 * low - 1), "exact_ci_high_pp": scale * (2 * high - 1),
            "n": len(before)}


def minimum_detectable_effect(total, power=.8, alpha=.05, alternative=.8):
    """Smallest discordant-pair count whose exact two-sided test reaches `power`.

    The test is exact binomial on discordant pairs with p = 0.5 under the null and `alternative`
    under the hypothesis of interest; it answers "how many resets must flip" before a real effect
    can be seen at all.
    """
    if not 0 < alternative < 1:
        raise ValueError("alternative must lie strictly between 0 and 1")
    for discordant in range(1, total + 1):
        critical = None
        for observed in range(discordant + 1):
            tail = sum(math.comb(discordant, k) * .5 ** discordant for k in range(observed, discordant + 1))
            if 2 * tail <= alpha:
                critical = observed
                break
        if critical is None:
            continue
        achieved = 1 - sum(math.comb(discordant, k) * alternative ** k * (1 - alternative) ** (discordant - k)
                           for k in range(critical))
        if achieved >= power:
            return {"total": total, "detectable_discordant_pairs": discordant, "power": power,
                    "alpha": alpha, "alternative": alternative,
                    "note": "exact two-sided binomial on discordant pairs; gains must exceed losses"}
    return {"total": total, "detectable_discordant_pairs": None, "power": power, "alpha": alpha,
            "alternative": alternative, "note": "not detectable at the requested power"}


def confirmation_summary(arms, *, primary_endpoint, gate):
    """Summarise a confirmation matrix; `arms` are queue-level records."""
    rows = []
    for arm in arms:
        record = {"queue": arm["queue"], "label": arm.get("label", arm["queue"])}
        for endpoint in primary_endpoint:
            successes, total = arm[endpoint]["successes"], arm[endpoint]["total"]
            record[endpoint] = wilson_interval(successes, total)
        if "paired_before" in arm and "paired_after" in arm:
            record["paired"] = paired_difference(arm["paired_before"], arm["paired_after"])
        rows.append(record)
    primary = primary_endpoint[0]
    pooled_successes = sum(row[primary]["successes"] for row in rows)
    pooled_total = sum(row[primary]["total"] for row in rows)
    pooled = wilson_interval(pooled_successes, pooled_total)
    return {"schema_version": "c7-confirmation-v1", "status": "complete",
            "primary_endpoint": primary, "gate_low_bound": gate,
            "pooled": pooled, "queue_rows": rows, "gate_result": "PASS" if pooled["low"] >= gate else "FAIL",
            "interpretation": "Queue is the replication unit; the pooled Wilson lower bound is "
                              "compared with the pre-registered gate. A FAIL means the endpoint is "
                              "not established, not that the method is refuted."}
