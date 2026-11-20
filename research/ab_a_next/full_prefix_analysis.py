"""Summarize the registered full-prefix contrasts by physical root."""

import argparse
from collections import Counter
from fractions import Fraction
import json
import random
from pathlib import Path

from prospective_strata import AGES, ARMS, EPOCHS, assign, root_success_bounds

HEADS = (6101, 6102)
NEW, OLD, FIRST = "COMPLETE_NEW_PREFIX", "COMPLETE_OLD_TAIL", "NEW_FIRST_ACTION_ONLY"
CUT_KNOWN = {"ELIGIBLE", "PARENT_SUCCESS", "INVALID_INITIAL", "PARENT_ENVELOPE_REFUSAL"}
CUT_UNKNOWN = {"UNKNOWN", "NOT_RUN"}
BRANCH_Y = {"SUCCESS": 1, "TIMEOUT": 0, "ENVELOPE_REFUSAL": 0, "VALID_POLICY_FAILURE": 0}
BRANCH_UNKNOWN = {"UNKNOWN", "NOT_RUN"}


def index_rows(rows, fields, allowed, statuses):
    indexed = {}
    for row in rows:
        if set(row) != set(fields) | {"status"}:
            raise ValueError("Unexpected ledger fields")
        key = tuple(row[field] for field in fields)
        if key not in allowed or key in indexed or row["status"] not in statuses:
            raise ValueError("Unexpected, duplicated, or invalid ledger row")
        indexed[key] = row["status"]
    return indexed


def mean_bounds(required, optional_count):
    """Bound the eligible mean when some planned roots may enter it."""
    if not required:
        return None
    lower = sum(Fraction(row["lower"]) for row in required)
    upper = sum(Fraction(row["upper"]) for row in required)
    denominator = len(required) + optional_count
    return (lower - optional_count) / denominator, (upper + optional_count) / denominator


def interval(bounds):
    if bounds is None:
        return {"lower": None, "upper": None, "point": None}
    lower, upper = bounds
    return {"lower": float(lower), "upper": float(upper),
            "point": float(lower) if lower == upper else None}


def label_class(value):
    if value is None:
        return "unknown"
    if value > 0:
        return "positive"
    if value < 0:
        return "negative"
    return "tie"


def quantile(values, probability):
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    left = int(position)
    right = min(left + 1, len(ordered) - 1)
    return ordered[left] + (ordered[right] - ordered[left]) * (position - left)


def bootstrap_intervals(groups, observed, settings):
    """Resample whole planned roots within the six fixed primary strata.

    A draw with an empty conditional denominator supplies the full [-1,1]
    range. The reported envelope contains the original identification bounds
    and the bootstrap endpoint percentiles. Both contrasts share every draw.
    """
    if set(settings) != {"seed", "replicates", "confidence"}:
        raise ValueError("Freeze the bootstrap seed, replicate count, and confidence")
    seed, replicates, confidence = (settings[key] for key in ("seed", "replicates", "confidence"))
    if (type(seed) is not int or type(replicates) is not int or replicates < 2
            or type(confidence) not in (int, float) or not 0 < confidence < 1):
        raise ValueError("Invalid bootstrap settings")
    if len(groups) != 6 or any(not group for group in groups):
        raise ValueError("The six planned primary strata are required")
    if any(value["lower"] is None for value in observed.values()):
        return dict(status="UNDEFINED_CONDITIONAL_ESTIMAND", seed=seed,
                    replicates_requested=replicates, replicates_completed=0,
                    nominal_confidence=confidence, contrasts={})
    rng = random.Random(seed)
    samples = {name: {"lower": [], "upper": []} for name in observed}
    empty_by_stratum = [0] * len(groups)
    for _ in range(replicates):
        endpoints = {name: [0.0, 0.0] for name in observed}
        for index, group in enumerate(groups):
            draw = [group[rng.randrange(len(group))] for _ in group]
            required = [row for row in draw if row["eligibility"] == "eligible"]
            optional = sum(row["eligibility"] == "eligibility_unknown" for row in draw)
            if not required:
                empty_by_stratum[index] += 1
            for name in observed:
                bounds = mean_bounds([row[name] for row in required], optional)
                lower, upper = (-1.0, 1.0) if bounds is None else map(float, bounds)
                endpoints[name][0] += lower / len(groups)
                endpoints[name][1] += upper / len(groups)
        for name, (lower, upper) in endpoints.items():
            samples[name]["lower"].append(lower)
            samples[name]["upper"].append(upper)
    tail = (1 - confidence) / 2
    contrasts = {}
    for name, samples_for_contrast in samples.items():
        contrasts[name] = dict(
            lower=min(observed[name]["lower"], quantile(samples_for_contrast["lower"], tail)),
            upper=max(observed[name]["upper"], quantile(samples_for_contrast["upper"], 1 - tail)),
        )
    return dict(
        status="STRATIFIED_ROOT_BOOTSTRAP_COMPUTED",
        method="Percentile endpoint envelope with original identification bounds",
        nominal_confidence=confidence, seed=seed,
        replicates_requested=replicates, replicates_completed=replicates,
        independent_planned_roots=sum(len(group) for group in groups),
        sampled_unit="One physical root containing both heads and all branch outcomes",
        empty_conditional_draws_by_primary_stratum=empty_by_stratum,
        contrasts=contrasts,
        assumptions="Independent root clusters and an appropriate prospective sample within each fixed stratum",
        coverage="Approximate bootstrap sampling uncertainty; empirical degenerate support can underrepresent population variation",
    )


def summarize(root_ids, cut_rows, branch_rows, *, hold_qualified, bootstrap=None):
    """Consume normalized native dispositions after provenance verification.

    Missing ledger rows become explicit NOT_RUN. Both heads must have an
    eligible cut for a root to enter either contrast. If cut eligibility is
    unresolved, the root can be excluded or contribute any contrast in [-1,1].
    A stratum with no confirmed eligible roots may have an empty denominator.
    """
    if type(hold_qualified) is not bool:
        raise ValueError("An explicit frozen hold-arm qualification is required")
    design = assign(root_ids)
    arms = tuple(arm for arm in ARMS if hold_qualified or arm != "NOOP_OR_PREVIOUS_ACTION")
    cut_keys = {(root, head) for root in root_ids for head in HEADS}
    cuts = index_rows(cut_rows, ("root_id", "head"), cut_keys, CUT_KNOWN | CUT_UNKNOWN)
    branch_keys = {(root, head, arm) for root, head in cut_keys for arm in arms
                   if cuts.get((root, head)) == "ELIGIBLE"}
    branches = index_rows(branch_rows, ("root_id", "head", "arm"), branch_keys,
                          set(BRANCH_Y) | BRANCH_UNKNOWN)
    summaries = []
    stratum_bounds = {"primary": [], "sequence_vs_first": []}
    primary_clusters = []
    for epoch in EPOCHS:
        for age in AGES:
            roots = [row["root_id"] for row in design
                     if (row["nominal_time_epoch"], row["old_age"]) == (epoch, age)]
            cut_counts, branch_counts, root_counts = Counter(), Counter(), Counter()
            contrasts = {"primary": [], "sequence_vs_first": []}
            support = {name: {"exact_root_labels": Counter(),
                              "head_labels": {str(head): Counter() for head in HEADS},
                              "opposite_head_signs": 0} for name in contrasts}
            clusters = []
            for root in roots:
                per_head = {head: cuts.get((root, head), "NOT_RUN") for head in HEADS}
                cut_counts.update(per_head.values())
                for head, status in per_head.items():
                    if status == "ELIGIBLE":
                        branch_counts.update(branches.get((root, head, arm), "NOT_RUN")
                                             for arm in arms)
                    else:
                        branch_counts[status] += len(arms)
                if any(status in CUT_KNOWN - {"ELIGIBLE"} for status in per_head.values()):
                    root_counts["excluded"] += 1
                    clusters.append({"root_id": root, "eligibility": "excluded"})
                    continue
                if any(status in CUT_UNKNOWN for status in per_head.values()):
                    root_counts["eligibility_unknown"] += 1
                    clusters.append({"root_id": root, "eligibility": "eligibility_unknown"})
                    continue
                root_counts["eligible"] += 1
                cluster = {"root_id": root, "eligibility": "eligible"}
                for name, comparator in (("primary", OLD), ("sequence_vs_first", FIRST)):
                    pair = {
                        str(head): {
                            NEW: BRANCH_Y.get(branches.get((root, head, NEW))),
                            OLD: BRANCH_Y.get(branches.get((root, head, comparator))),
                        }
                        for head in HEADS
                    }
                    bounds = root_success_bounds(pair)
                    contrasts[name].append(bounds)
                    cluster[name] = bounds
                    support[name]["exact_root_labels"][label_class(bounds["point"])] += 1
                    head_signs = set()
                    for head, labels in pair.items():
                        difference = None if None in labels.values() else labels[NEW] - labels[OLD]
                        category = label_class(difference)
                        support[name]["head_labels"][head][category] += 1
                        head_signs.add(category)
                    support[name]["opposite_head_signs"] += {"positive", "negative"} <= head_signs
                clusters.append(cluster)
            entry = {
                "nominal_time_epoch": epoch, "old_age": age, "primary_eligible": age <= 3,
                "planned_roots": len(roots),
                "cut_dispositions": dict(sorted(cut_counts.items())),
                "branch_dispositions": dict(sorted(branch_counts.items())),
                "root_eligibility": {key: root_counts[key] for key in
                                     ("eligible", "excluded", "eligibility_unknown")},
                "label_support": support,
            }
            for name, pairs in contrasts.items():
                bounds = mean_bounds(pairs, root_counts["eligibility_unknown"])
                entry[name] = interval(bounds)
                if age <= 3:
                    stratum_bounds[name].append(bounds)
            summaries.append(entry)
            if age <= 3:
                primary_clusters.append(clusters)
    overall = {}
    for name, bounds in stratum_bounds.items():
        if any(item is None for item in bounds):
            overall[name] = interval(None)
        else:
            overall[name] = interval(tuple(sum(item[index] for item in bounds) / len(bounds)
                                           for index in range(2)))
    result = {
        "planned_roots": len(design), "heads": list(HEADS), "arms": list(arms),
        "primary_strata": 6, "contrasts": overall, "strata": summaries,
        "interval_kind": "observed-data identification bounds",
    }
    if bootstrap is not None:
        result["bootstrap"] = bootstrap_intervals(primary_clusters, overall, bootstrap)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    payload = json.loads(args.ledger.read_bytes())
    result = summarize(**payload)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
