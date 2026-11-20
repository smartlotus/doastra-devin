"""Create the finite descriptive B02b closeout from the audited 120 cells."""
from collections import Counter
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def summarize(report):
    endpoints = {}
    for shard in report["matrix_shards"]:
        for endpoint in shard["endpoints"]:
            rows = [r for r in shard["evaluations"] if r["endpoint_id"] == endpoint["id"]]
            failures = [r for r in rows if r["status"] != "SUCCESS"]
            classes = Counter()
            for row in failures:
                position = row["first_position_threshold_step"] is not None
                orientation = row["first_orientation_threshold_step"] is not None
                classes[("both_separately" if orientation else "position_only") if position
                        else ("orientation_only" if orientation else "neither")] += 1
            endpoints[endpoint["id"]] = dict(
                arm=endpoint["arm"], seed=endpoint["seed"], source_contract_id=shard["source_contract_id"],
                status=dict(Counter(r["status"] for r in rows)), failure_threshold_classes=dict(classes),
                failure_plateau_at_least_120=sum(r["terminal_scalar_error_plateau_controls"] >= 120 for r in failures),
                failure_plateau_median=median(r["terminal_scalar_error_plateau_controls"] for r in failures),
                success_controls=[r["controls"] for r in rows if r["status"] == "SUCCESS"],
                train_mae_mm=endpoint["final_fit"]["partitions"]["train"]["physical_xy_mae_mm"],
                diagnostic_mae_mm=endpoint["final_fit"]["partitions"]["validation"]["physical_xy_mae_mm"],
                train_smooth_l1=endpoint["final_fit"]["partitions"]["train"]["normalized_smooth_l1_mean"],
                diagnostic_smooth_l1=endpoint["final_fit"]["partitions"]["validation"]["normalized_smooth_l1_mean"])
    comparisons = {}
    all_rows = [r for shard in report["matrix_shards"] for r in shard["evaluations"]]
    lookup = {(r["endpoint_id"], r["root_id"]): r for r in all_rows}
    for arm in ("fte384", "fte256_v"):
        for seed in (1, 2):
            base, candidate = f"fte256-s{seed}", f"{arm}-s{seed}"
            roots = sorted(root for endpoint, root in lookup if endpoint == base)
            comparisons[candidate] = dict(
                rescue_roots=[root for root in roots if lookup[candidate, root]["status"] == "SUCCESS"
                              and lookup[base, root]["status"] != "SUCCESS"],
                loss_roots=[root for root in roots if lookup[base, root]["status"] == "SUCCESS"
                            and lookup[candidate, root]["status"] != "SUCCESS"])
    return dict(endpoints=endpoints, comparisons=comparisons, analysis=report["analysis"],
                counts=report["cumulative_attempts"], timing=report["timing"],
                independent_physical_roots=20, endpoint_evaluations=120,
                interpretation="Descriptive development comparison with two fixed training seeds and 20 shared physical roots.")


if __name__ == "__main__":
    source = json.loads((HERE / "FULL_MATRIX_001.json").read_bytes())
    result = summarize(source)
    with (HERE / "COMPLETE_SUMMARY_001.json").open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
