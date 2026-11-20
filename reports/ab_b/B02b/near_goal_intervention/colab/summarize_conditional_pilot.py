"""Interpret independently audited root endpoints under the conditional contract."""
from collections import Counter
import json
import sys

import operate_native_prefix as operator
import prepare_conditional_pilot as preparation


def decision(readout, audits, plan):
    primary = [study["contrasts"]["original:fixed_sibling"] for study in readout["per_seed"].values()]
    timing = [study["contrasts"]["fixed_sibling:random_sibling"] for study in readout["per_seed"].values()]
    direction = [study["contrasts"]["fixed_sibling:fixed_reflected"] for study in readout["per_seed"].values()]
    caps = plan["timing"]
    over = any(not audit["time_caps_pass"] for audit in audits)
    all_closed = len(audits) == plan["denominator"]
    primary_complete = all(item["complete"] for item in primary)
    decision_status = "FEASIBILITY_INCONCLUSIVE"
    directional = "DIRECTIONAL_PREFERENCE_UNRESOLVED"
    temporal = "FIXED_TIMING_UNRESOLVED"
    def harm_exceeds_ceiling(item):
        if item["complete"]:
            return item["harm"] is not None and item["harm"] > .10
        harm = item["harm"]
        return harm["bounds"] is not None and not harm["undefined_possible"] and harm["bounds"][0] > .10

    definite_harm = any(harm_exceeds_ceiling(item) for item in primary)
    if over or definite_harm:
        decision_status = "CLOSE_FEASIBILITY_RECIPE"
    if primary_complete and all_closed:
        if all(item["complete"] for item in timing):
            if all(item["net"] >= 0 for item in timing):
                temporal = "FIXED_TIMING_PREFERENCE_CLOSED"
        if all(item["complete"] for item in direction):
            if all(item["net"] >= 0 for item in direction):
                directional = "REFLECTED_MATCHES_OR_EXCEEDS_SIBLING"
            elif all(item["net"] <= -.125 for item in direction) and all(item["harm"] == 0 for item in primary):
                directional = "DIRECTION_SELECTION_REMAINS_HYPOTHESIS"
        primary_key = "original:fixed_sibling"
        primary_cells = [cell for cell in readout["cells"] if cell["arm"] in ("original", "fixed_sibling")]
        original = {(cell["root"], cell["seed"]): cell["outcome"]["status"] for cell in primary_cells
                    if cell["arm"] == "original"}
        discordant = {cell["root"] for cell in primary_cells if cell["arm"] == "fixed_sibling"
                      and cell["outcome"]["status"] != original[cell["root"], cell["seed"]]}
        exposure = [study["contrasts"][primary_key] for study in readout["per_seed"].values()]
        enough = (all(item["net"] >= .125 and item["table"]["10"] == 0 for item in primary)
                  and len(discordant) >= 2
                  and all(item["second_triggered_baseline_successes"] > 0
                          and item["second_triggered_baseline_failures"] > 0 for item in exposure))
        if enough and decision_status == "FEASIBILITY_INCONCLUSIVE":
            decision_status = "CONDITIONAL_FEASIBILITY_SIGNAL_OBSERVED"
    spent = sum(audit["paid_lease_seconds"] for audit in audits)
    if spent > caps["eight_root_lease_seconds"]:
        decision_status = "CLOSE_FEASIBILITY_RECIPE"
    return dict(disposition=decision_status, per_seed_primary_complete=primary_complete,
                timing_selectivity=temporal, direction_selectivity=directional,
                successor_validation_permission_created=False, observed_lease_seconds=spent,
                original_g03_g04_states_unknown=50, evidence_scope="CONDITIONAL_OPERATIONAL_FEASIBILITY")


def main():
    plan = operator.read(preparation.PLAN)
    assert plan["physical_scope"] == "CONDITIONAL_VETO_ONLY"
    sys.path.insert(0, str(operator.HERE.parent/"prospective"))
    from audit_pilot_matrix import summarize

    audits = []
    for index, root in enumerate(plan["roots"], 1):
        file = preparation.root_result_path(index)/"INDEPENDENT_AUDIT.json"
        if file.exists():
            audit = operator.read(file)
            assert audit["root"] == root and audit["release"]["status"] == "RELEASE_CONFIRMED"
            audits.append(audit)
    receipts = [row for audit in audits for row in audit["rows"]]
    report = summarize(receipts, [row["id"] for row in plan["roots"]])
    report.update(decision=decision(report, audits, plan), roots_independently_audited=len(audits),
                  charges=dict(sum((Counter(a["counts"] or {}) for a in audits), Counter())))
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
