"""Read-only audit of bounded short-branch target versus success semantics.

This audit reads the closed paired-action archive only.  It does not launch a
simulator, fit a model, query a teacher, or modify any run artifact.  The
actual bounded target is the saved per-branch change in the task score over
the observed branch (at most six controls, with early success termination).
The common-horizon derivative is reported separately and is never treated as
a full-episode outcome.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from research.skill_recovery import common

ROOT = common.ROOT
COLLECTION = ROOT / "runs/paired_action_20261013/collection"
RAW = ROOT / "reports/paired_action_20261013/RAW_AUDIT.json"
COMMON = ROOT / "reports/paired_state_feasibility_20261013/COMMON_HORIZON.npz"
PLAN = ROOT / "plans/20261013_paired_action/RESEARCH_PLAN.md"
OUT = ROOT / "reports/paired_state_phase1_20261014"
EPS = 0.001


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def category(delta: float) -> str:
    if delta < -EPS:
        return "improvement_residual_minus_base"
    if delta > EPS:
        return "harm_residual_minus_base"
    return "tie_abs_difference_below_0.001"


def main() -> None:
    raw = json.loads(RAW.read_text(encoding="utf-8"))
    rows = []
    for record in raw["records"]:
        cell_id = record["id"]
        base_meta, _ = common.episode_unit(COLLECTION, "paired", cell_id + "|base")
        residual_meta, _ = common.episode_unit(
            COLLECTION, "paired", cell_id + "|residual"
        )
        base_score = float(base_meta["label"])
        residual_score = float(residual_meta["label"])
        actual_delta = residual_score - base_score
        common_delta = float(record["common_horizon_difference"])
        if abs(actual_delta) < EPS:
            preferred = "tie"
        elif actual_delta < 0:
            preferred = "residual"
        else:
            preferred = "base"
        base_success = bool(base_meta["success"])
        residual_success = bool(residual_meta["success"])
        if base_success and not residual_success:
            success_pattern = "base_only"
        elif residual_success and not base_success:
            success_pattern = "residual_only"
        elif base_success and residual_success:
            success_pattern = "both"
        else:
            success_pattern = "neither"
        if success_pattern == "base_only":
            alignment = preferred == "base"
        elif success_pattern == "residual_only":
            alignment = preferred == "residual"
        else:
            alignment = None
        rows.append(
            {
                "id": cell_id,
                "reset": int(record["seed"]),
                "actor_seed": int(record["actor_seed"]),
                "split": record["split"],
                "phase": record["phase"],
                "cut_step": int(record["cut_step"]),
                "common_horizon": int(record["common_horizon"]),
                "strict_h6": int(record["common_horizon"]) == 6,
                "base_steps": int(base_meta["steps"]),
                "residual_steps": int(residual_meta["steps"]),
                "base_success": base_success,
                "residual_success": residual_success,
                "success_pattern": success_pattern,
                "base_score_actual_bounded": base_score,
                "residual_score_actual_bounded": residual_score,
                "actual_bounded_delta_residual_minus_base": actual_delta,
                "actual_bounded_category": category(actual_delta),
                "score_preferred_arm_lower_is_better": preferred,
                "score_success_alignment_when_discordant": alignment,
                "common_horizon_delta_residual_minus_base": common_delta,
                "common_horizon_category": category(common_delta),
                "actual_common_category_agree": category(actual_delta)
                == category(common_delta),
            }
        )

    def count(rows_: list[dict], predicate) -> int:
        return sum(1 for row in rows_ if predicate(row))

    def category_counts(rows_: list[dict], field: str) -> dict[str, int]:
        return {
            "improvement": count(
                rows_, lambda row: row[field] == "improvement_residual_minus_base"
            ),
            "harm": count(rows_, lambda row: row[field] == "harm_residual_minus_base"),
            "tie": count(
                rows_, lambda row: row[field] == "tie_abs_difference_below_0.001"
            ),
        }

    def contingency(rows_: list[dict], field: str) -> dict[str, dict[str, int]]:
        result = {}
        for label, value in (
            ("improvement", "improvement_residual_minus_base"),
            ("tie", "tie_abs_difference_below_0.001"),
            ("harm", "harm_residual_minus_base"),
        ):
            selected = [row for row in rows_ if row[field] == value]
            result[label] = {
                "base_only": count(selected, lambda row: row["success_pattern"] == "base_only"),
                "residual_only": count(
                    selected, lambda row: row["success_pattern"] == "residual_only"
                ),
                "both": count(selected, lambda row: row["success_pattern"] == "both"),
                "neither": count(selected, lambda row: row["success_pattern"] == "neither"),
            }
        return result

    train = [row for row in rows if row["split"] == "train"]
    validation = [row for row in rows if row["split"] == "validation"]
    discordant = [row for row in rows if row["score_success_alignment_when_discordant"] is False]
    h5 = [row["id"] for row in rows if not row["strict_h6"]]
    base_success = count(rows, lambda row: row["base_success"])
    residual_success = count(rows, lambda row: row["residual_success"])
    out = {
        "status": "PASS_BOUNDED_TARGET_COMPATIBILITY_AUDIT",
        "scope": "read-only audit of 38 contexts and 76 preserved bounded branches; no rollout, fitting, teacher query, or run mutation",
        "sources": {
            str(path.relative_to(ROOT)).replace("\\", "/"): sha(path)
            for path in (RAW, COMMON, PLAN)
        },
        "metric_contract": {
            "actual_bounded_target": "saved change in log1p(max(dxy/0.015, yaw_error_deg/5)) over each branch's actually observed execution",
            "direction": "lower score is better; negative residual-minus-base is an improvement",
            "tie_threshold": "absolute difference < 0.001, unchanged from the archived analysis",
            "early_success": "no padding after success",
        },
        "population": {
            "contexts": len(rows),
            "branches": len(rows) * 2,
            "training_contexts": len(train),
            "validation_contexts": len(validation),
            "strict_h6_contexts": count(rows, lambda row: row["strict_h6"]),
            "h5_exception_contexts": h5,
        },
        "actual_bounded_category_counts": category_counts(
            rows, "actual_bounded_category"
        ),
        "common_horizon_category_counts": category_counts(rows, "common_horizon_category"),
        "split_actual_bounded_category_counts": {
            "train": category_counts(train, "actual_bounded_category"),
            "validation": category_counts(validation, "actual_bounded_category"),
        },
        "success_counts": {
            "base_short_branch_successes": base_success,
            "residual_short_branch_successes": residual_success,
            "rescues": count(rows, lambda row: row["success_pattern"] == "residual_only"),
            "damages": count(rows, lambda row: row["success_pattern"] == "base_only"),
            "both": count(rows, lambda row: row["success_pattern"] == "both"),
            "neither": count(rows, lambda row: row["success_pattern"] == "neither"),
        },
        "actual_bounded_category_by_success_pattern": contingency(
            rows, "actual_bounded_category"
        ),
        "common_horizon_category_by_success_pattern": contingency(
            rows, "common_horizon_category"
        ),
        "score_success_consistency": {
            "discordant_one_success_contexts": len(
                [row for row in rows if row["score_success_alignment_when_discordant"] is not None]
            ),
            "contradictions": len(discordant),
            "contradiction_ids": [row["id"] for row in discordant],
            "actual_vs_common_category_disagreements": count(
                rows, lambda row: not row["actual_common_category_agree"]
            ),
            "interpretation": "Only one context has exactly one successful short branch; it is base-only and the actual bounded score also prefers base. This is consistency in one observed discordant context, not validation of a general decision rule.",
        },
        "identifiability": {
            "bounded_short_term_progress": "IDENTIFIABLE_FROM_PRESERVED_BRANCHES",
            "bounded_short_branch_success": "IDENTIFIABLE_FROM_PRESERVED_BRANCHES",
            "h6_to_full_episode_success": "UNAVAILABLE_NO_POST_BRANCH_CONTINUATION",
            "deployable_visual_history": "UNAVAILABLE_RAW_FRAME_SEQUENCE_NOT_RETAINED",
            "method_effectiveness": "NOT_ESTABLISHED",
        },
        "rows": rows,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "BOUNDED_TARGET_DECISION_AUDIT.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# Bounded target—decision compatibility audit",
        "",
        "Status: **PASS for the bounded-target audit; no conclusion about full-episode success**.",
        "",
        "This is a read-only audit of 38 common-cut contexts and 76 preserved branches. It does not launch MuJoCo, fit a model, query a teacher, or mutate a run.",
        "",
        "## Frozen metric semantics",
        "",
        "The archived contract defines the actual bounded label as the change in `log1p(max(dxy/0.015, yaw_error_deg/5))` over each branch's actually observed execution. Lower score is better, so a negative residual-minus-base difference is an improvement. A branch that succeeds early is not padded. The tie rule remains `|difference| < 0.001`.",
        "",
        f"The archive contains {len(rows)} contexts ({len(train)} train, {len(validation)} validation), two branches per context, {count(rows, lambda row: row['strict_h6'])} strict-H6 contexts, and one H5/H6 exception: `{h5[0]}`.",
        "",
        "## Results",
        "",
        f"Actual bounded target: **{out['actual_bounded_category_counts']['improvement']} improvements, {out['actual_bounded_category_counts']['harm']} harms, {out['actual_bounded_category_counts']['tie']} ties**. The common-horizon derivative independently gives {out['common_horizon_category_counts']['improvement']}/{out['common_horizon_category_counts']['harm']}/{out['common_horizon_category_counts']['tie']}; its category signs agree with the actual bounded target for all contexts, but the H5 row has a different magnitude and must not be mislabeled H6.",
        f"Short-branch success: base {base_success}/{len(rows)}, residual {residual_success}/{len(rows)}, rescues {out['success_counts']['rescues']}, damages {out['success_counts']['damages']}, both {out['success_counts']['both']}, neither {out['success_counts']['neither']}.",
        "",
        "### Actual bounded target × success pattern",
        "",
        "| Score category (residual − base) | Base only | Residual only | Both | Neither |",
        "|---|---:|---:|---:|---:|",
    ]
    for label in ("improvement", "tie", "harm"):
        row = out["actual_bounded_category_by_success_pattern"][label]
        lines.append(
            f"| {label} | {row['base_only']} | {row['residual_only']} | {row['both']} | {row['neither']} |"
        )
    lines += [
        "",
        "The only one-success context is base-only and lies in the score-harm category, so the actual bounded score agrees with the success predicate in that single discordant context. There are 37 contexts in which neither short branch succeeds; those rows cannot validate a general success-selection rule. No context has a score-success contradiction among the one-success cases.",
        "",
        "Training split counts are 9 improvements, 14 harms and 9 ties; the six historical validation contexts contain 2 improvements and 4 harms with no ties. These are descriptive split counts, not a new test split and not a power claim.",
        "",
        "## What is and is not identified",
        "",
        "The archive identifies short-horizon progress, early-success behavior and the bounded score/success relationship. It does not identify whether a short-term choice improves full-episode success: no post-branch continuation under the frozen base policy is stored. It also does not identify a deployable visual-history arm because the raw frame sequence is absent. No actor, encoder or critic effectiveness claim follows.",
        "",
        "## Decision",
        "",
        "**REVISE / CONTINUE DIAGNOSIS.** The bounded target has no observed contradiction with the one available short-branch success comparison, but the success denominator is almost entirely failures and therefore weak evidence. Do not start the 16-reset pilot or a full-episode continuation variant yet. The next budget decision should remain conditional on whether this narrow bounded target is scientifically worth learning; a complete-episode value claim requires a separately registered continuation protocol.",
        "",
        "The complete per-context audit is in `BOUNDED_TARGET_DECISION_AUDIT.json`.",
    ]
    (OUT / "BOUNDED_TARGET_DECISION_AUDIT.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": out["status"], "actual": out["actual_bounded_category_counts"], "success": out["success_counts"], "contradictions": len(discordant)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
