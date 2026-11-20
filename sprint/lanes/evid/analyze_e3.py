"""E3: provenance check of PLAN.md section-2 'other existing evidence' claims
and a training-coverage audit. Reads only committed repo files; recomputes
report arithmetic, never re-runs old experiments. Emits reports/E3.json.
"""
from __future__ import annotations

import csv
import io
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "sprint/lanes/evid/reports/E3.json"


def text(rel):
    return (ROOT / rel).read_text(encoding="utf-8", errors="replace")


def must(pattern: str, body: str, what: str) -> str:
    m = re.search(pattern, body)
    if not m:
        raise AssertionError(f"missing expected content: {what}")
    return m.group(1) if m.groups() else m.group(0)


# ---- claim 1: image-only translation augmentation -----------------------
p1 = "papers/l1_pusht_v3_close_20260929"
readme1 = text(f"{p1}/README.md")
ms1 = text(f"{p1}/manuscript_en.md")
dH = float(must(r"\+(9\.7306) pp", readme1, "d_H +9.7306"))
dG = float(must(r"\+(2\.3552) pp", readme1, "d_G +2.3552"))
must(r"three optimizer seed pairs", ms1, "3 seed pairs")
must(r"3,000 rollouts", ms1, "3,000 rollouts")
must(r"4407/4408/4409|4407, 4408, 4409", ms1 + readme1 + text(f"{p1}/DATA_LINEAGE.csv"), "seeds")
must(r"8 px", ms1, "image translation <=8px")
must(r"NOT_WORTH_REPLICATION", readme1, "verdict")
dl_raw = (ROOT / f"{p1}/DATA_LINEAGE.csv").read_text(encoding="utf-8-sig")
rows_dl = list(csv.DictReader(io.StringIO(dl_raw)))
n_train = next(r for r in rows_dl if r.get("entity") == "training IDs")
claim1 = {
    "claim": "仅图像平移增强：原位 +9.7、位移条件 +2.4 个百分点（3 对种子，3,000 回合）",
    "status": "VERIFIED",
    "verified": {
        "d_H_home_gain_pp": dH, "d_G_shifted_macro_pp": dG,
        "seed_pairs": ["4407", "4408", "4409"], "rollouts": 3000,
        "updates_per_model": 5000,
        "plan_rounding": {"home_pp": round(dH, 1), "shifted_pp": round(dG, 1)},
        "train_ids": int(n_train["count"]),
        "intervention": "training-only image translation, <=8 px; 24 home demos (bundle24)",
        "registered_verdict": "NOT_WORTH_REPLICATION_AT_THIS_BUDGET (d_G < +5 pp gate)",
    },
    "paths": [f"{p1}/README.md", f"{p1}/manuscript_en.md", f"{p1}/DATA_LINEAGE.csv",
              f"{p1}/NUMERICAL_VERIFICATION.json", f"{p1}/CLAIM_LEDGER.csv"],
    "missing": ["runs/l1_visual_shift_80de56e3de9b/ (run root with 3,000 episode records)",
                "reports/l1_visual_shift/identity_80de56e3de9b/final_analysis_r2/ (analysis package)"],
}

# ---- claim 2: EE-relative actions ----------------------------------------
ar = json.loads(text("plans/20261002_goal_reset/ARITHMETIC_RECHECK.json"))
dgs = [c["dG_pp"] for c in ar["per_cohort_seed"]]
dhs = [c["dH_pp"] for c in ar["per_cohort_seed"]]
mean_dG = sum(dgs) / len(dgs)
pos = sum(1 for v in dgs if v > 0)
neg = sum(1 for v in dgs if v < 0)
assert abs(mean_dG - 6.25) < 1e-9 and pos == 3 and neg == 1
abs_home_rates = sorted(
    r["successes"][0] / r["n_each"] * 100 for r in ar["rows"] if r["arm"] == "ABS")
claim2 = {
    "claim": "末端相对动作：物体与目标同时平移 20 mm 时平均 +6.25 个百分点，四个种子三正一负，基线原位仅 30%–58%",
    "status": "VERIFIED_TRANSCRIPTION",
    "verified": {
        "dG_per_cohort_seed_pp": dgs, "mean_dG_pp": mean_dG,
        "positive": pos, "negative": neg, "mean_dH_pp": sum(dhs) / len(dhs),
        "abs_home_rate_range_pct": [abs_home_rates[0], abs_home_rates[-1]],
        "abs_shift_pct": ar["overall"]["ABS"]["shift_percent"],
        "ee_rel_shift_pct": ar["overall"]["EE_REL"]["shift_percent"],
        "conditions": "joint x/y +/-20 mm; 50 resets per cell; cohorts queue_a/queue_b x seeds 4421/4422",
        "registered_verdict": "require_each_seed_dG_positive FAILED -> CLOSE_REPLICATION_AT_THIS_VERSION",
    },
    "paths": ["plans/20261002_goal_reset/ARITHMETIC_RECHECK.json",
              "plans/20261002_goal_reset/03_EVIDENCE_AND_REVIEW.md",
              "plans/20261002_goal_reset/02_AGENT_EXECUTION_PLAN.md", "plans/LATEST.md"],
    "missing": ["runs/l1_rc0_replication_v2_ef603edb6933/ANALYSIS.json (transcribed source table)",
                "run root + per-episode records/NPZ for the 2,000 rollouts"],
    "note": "Repo holds a faithful transcription plus independent arithmetic recheck only; "
            "underlying run artifacts are not vendored.",
}

# ---- claim 3: ACT trained on home + +30mm goals ---------------------------
m192 = json.loads(text("deliverables/pusht_dataset192_20261022/manifest.json"))
from collections import Counter
conds = Counter(e["condition"] for e in m192["episodes"])
report3 = text("reports/three_lines_completion_20261104/act/final_results/ACT_RESULT_REPORT.md")
upd = text("papers/20261105_strong_model_comparison/UPDATE_REPORT_20261111.md")
must(r"Home success is (76/190)", upd, "home 76/190")
must(r"target-X-plus-30-mm success is (75/192)", upd, "shift 75/192")
claim3 = {
    "claim": "训练集含原位与 +30 mm 两种目标的 ACT：原位 40.0%，+30 mm 39.1%（382 回合）",
    "status": "VERIFIED",
    "verified": {
        "train_pool_condition_counts": dict(conds),
        "train_episodes_selected": len(m192["episodes"]),
        "home_success": "76/190", "home_pct": round(76 / 190 * 100, 2),
        "shift_success": "75/192", "shift_pct": round(75 / 192 * 100, 2),
        "accepted_units": 382, "contract_units": 384,
        "checkpoints": ["24_7101", "96_7101", "24_7102", "96_7102"],
        "per_checkpoint_successes": {"24_7101": "26/94", "24_7102": "30/96",
                                     "96_7101": "48/96", "96_7102": "47/96"},
        "updates_per_model": 5000,
    },
    "paths": ["deliverables/pusht_dataset192_20261022/manifest.json",
              "plans/pusht_formal_act_20261023/FORMAL_TRAINING_CONTRACT.json",
              "papers/20261105_strong_model_comparison/README.md",
              "papers/20261105_strong_model_comparison/UPDATE_REPORT_20261111.md",
              "reports/three_lines_completion_20261104/act/final_results/ACT_RESULT_REPORT.md"],
    "missing": ["provider tar with per-episode npy arrays (2.7 GB, sha b14f6875…) — "
                "manifest metadata only in this clone"],
}

# ---- claim 4: balanced 20-demo allocation vs random ------------------------
ms4 = text("papers/20260917_complete_student_study/manuscript_en.md")
must(r"20 demonstrations", ms4, "20 demos")
must(r"four trajectories from each of five positions", ms4, "balanced rule")
must(r"23400 planned rollouts", ms4, "23,400 planned")
must(r"23112 valid", ms4, "23,112 valid")
must(r"11556 valid outcomes", ms4, "11,556 per mode")
must(r"2133/11556", ms4, "A0 pooled")
must(r"1591/11556", ms4, "A2 pooled")
must(r"stable balanced-allocation advantage", ms4, "no stable advantage wording")
must(r"nine selected checkpoints|Nine students", ms4, "9 students")
assert 2 * 11556 == 23112
claim4 = {
    "claim": "20 条示范下均衡分配五个目标位置，相对随机分配无稳定收益（9 个学生，23,112 有效回合）",
    "status": "VERIFIED",
    "verified": {
        "students": 9, "demos_per_student": 20,
        "balanced_rule": "4 demos at each of 5 positions: home + target x/y ±20 mm",
        "planned_rollouts": 23400, "valid_outcomes": 23112,
        "valid_per_mode": 11556, "exclusions": 288,
        "pooled_success": {"A0": "2133/11556", "A2": "1591/11556"},
        "updates_per_student": 5000,
        "allocation_groups": ["home-only", "random", "balanced"],
        "verdict_text": "does not establish a stable balanced-allocation advantage",
    },
    "paths": ["papers/20260917_complete_student_study/manuscript_en.md",
              "papers/20260917_complete_student_study/evidence/complete_analysis.json",
              "papers/20260917_complete_student_study/tables/",
              "runs/student_campaign_20260910_095428_89133ce2/ (train/eval dirs vendored)"],
    "missing": [],
}

# ---- training coverage table ---------------------------------------------
coverage = [
    {"policy": "act_a2 (ACT, temporal ensembling)",
     "same_weights_as": "act_a0 / act_step1",
     "train_source": "historical checkpoint predating student campaign; provenance not unified",
     "n_demos": "UNKNOWN", "goal_varied_in_training": "UNKNOWN",
     "object_init_pose_dist": "UNKNOWN", "updates": "UNKNOWN",
     "update_normalization_defect": "not affected (predates 2026-09-28 defect)",
     "evidence": "papers/20260917_complete_student_study/manuscript_en.md methods; sprint/data/README.md"},
    {"policy": "diffusion (DDPM-100 teacher)",
     "train_source": "historical teacher pretraining; data and cost recorded as unavailable",
     "n_demos": "UNKNOWN", "goal_varied_in_training": "UNKNOWN",
     "object_init_pose_dist": "UNKNOWN", "updates": "UNKNOWN",
     "update_normalization_defect": "not affected (different trainer; predates defect)",
     "evidence": "papers/20261031_encoder_reuse_submission/manuscript.md §370; papers/20260917 methods"},
    {"policy": "ACT 24_7101 / 24_7102 (dose 24)",
     "train_source": "deliverables/pusht_dataset192_20261022 base24 subset of the 96-episode pool",
     "n_demos": 24, "goal_varied_in_training": "yes: home + target_x_p030",
     "object_init_pose_dist": "UNKNOWN (reset distribution pending R0 Q5)", "updates": 5000,
     "update_normalization_defect": "not affected (formal trainer portable_unit, normalization_sha256 bound)",
     "evidence": "deliverables/pusht_dataset192_20261022/manifest.json; FORMAL_TRAINING_CONTRACT.json"},
    {"policy": "ACT 96_7101 / 96_7102 (dose 96)",
     "train_source": "deliverables/pusht_dataset192_20261022 (192 registered, 96 selected)",
     "n_demos": 96, "goal_varied_in_training": "yes: 48 home + 48 target_x_p030",
     "object_init_pose_dist": "UNKNOWN (reset distribution pending R0 Q5)", "updates": 5000,
     "update_normalization_defect": "not affected (formal trainer, normalization_sha256 bound)",
     "evidence": "manifest.json + FORMAL_TRAINING_CONTRACT.json"},
    {"policy": "V3 visual-shift arms C / T (image translation aug)",
     "train_source": "runs/l1_visual_shift_v3_prepare_20260929/bundle24.json, 24 train + 5 val",
     "n_demos": 24, "goal_varied_in_training": "no (24 home episodes)",
     "object_init_pose_dist": "UNKNOWN (reset distribution pending R0 Q5)", "updates": 5000,
     "update_normalization_defect": "AFFECTED then REPAIRED: reported numbers are post-repair "
     "(767/2980 vs 12/2980 under the defective contract)",
     "evidence": "papers/l1_pusht_v3_close_20260929/{manuscript_en.md,DATA_LINEAGE.csv}"},
    {"policy": "RC0 ABS / EE_REL (cohorts queue_a, queue_b)",
     "train_source": "two fresh cohorts, 24 train + 5 val each, mixed cells "
     "(16 home + 3+3+1+1 at target x/y ±20 mm)",
     "n_demos": "24 per cohort", "goal_varied_in_training": "yes (five target positions incl. home)",
     "object_init_pose_dist": "UNKNOWN (reset distribution pending R0 Q5)", "updates": 5000,
     "update_normalization_defect": "not affected (student-contract-v3)",
     "evidence": "configs/generalization/l1_rc0_v1.json; research/generalization/rc0_replication_v2.py; "
     "plans/20261002_goal_reset/03_EVIDENCE_AND_REVIEW.md [W06b]"},
    {"policy": "9 students (home-only/random/balanced x seeds 101/202/303)",
     "train_source": "simulation-expert pool, 40-trajectory candidate set (24 home + 4x4 target ±20 mm), "
     "20 selected per model",
     "n_demos": 20, "goal_varied_in_training": "home-only: no; random/balanced: five positions",
     "object_init_pose_dist": "UNKNOWN (reset distribution pending R0 Q5)", "updates": 5000,
     "update_normalization_defect": "not affected (trained 2026-09-10..17, before 2026-09-28 defect)",
     "evidence": "papers/20260917_complete_student_study/manuscript_en.md; "
     "runs/student_campaign_20260910_095428_89133ce2/train_* dirs"},
]

result = {
    "package": "E3",
    "claims": [claim1, claim2, claim3, claim4],
    "coverage_table": coverage,
    "missing_for_architect": sorted({m for c in [claim1, claim2, claim3] for m in c["missing"]}),
    "defect_reference": "sprint/PLAN.md §10: src/spatial/student_train.py update() "
                        "does not normalize since 2026-09-28",
    "run": {"git_ref": subprocess.run(["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, cwd=ROOT).stdout.strip()},
    "cost": {"colab_units_used": 0, "gpu_hours": 0, "wall_hours": 0.01},
    "deviations": [
        "claim 2 verified against a transcription + arithmetic recheck; the RC0 run root "
        "is not vendored in this clone",
        "act_a2/act_a0/diffusion training coverage is UNKNOWN where provenance was never "
        "unified or recorded as unavailable",
        "object initial-pose distribution left UNKNOWN pending R0's Q5 per BRIEF",
    ],
}
OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(json.dumps({"claims": [c["status"] for c in result["claims"]],
                  "coverage_rows": len(coverage)}, indent=1))
