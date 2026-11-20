# Execution Task Card

Priority: repair reporting correctness before interpreting the completed N6F study. The planner does not own runtime execution.

1. Claim actual ownership of analysis files/tests. Coordinate with the existing N7 operator.
2. Preserve completed N6F and the old analysis outputs.
3. Fix paired_risk_difference: the current SE misses a sqrt(n) denominator. Do not call a normal interval Miettinen.
4. Remove or repair the independent-binomial “exact paired power” calculation. Use mutually exclusive multinomial discordance cells.
5. Replace tests that repeat the same faulty formulas. Add independent vector and small multinomial references.
6. Tighten PF-2 duplicate, completeness, condition, validity and initial-state checks.
7. Fix frozen-manifest reading and dynamic completed/running classification; missing identity must remain unknown.
8. Correct PF-3 physical action units and sample/full audit wording. Investigate RNG mapping instead of assuming it.
9. Regenerate PF-1/PF-2/PF-3 into separate stage subdirectories of a new final package; include both optimizer seeds.
10. Existing operator verifies authorization and current state, then completes prepared N7 if not already running/completed. Do not rerun N6F.
11. Freeze the N7 contrast matrix before inspecting outcomes: eight same-update ACT/DP model pairs, plus four clearly labeled 1000-vs-4000 comparisons.
12. Deliver corrected synthesis and a new English paper edition. No automatic further training.

Independent record fixtures:
- Seed 4201: 150 resets, 148 valid; baseline 4, follow-up 6; gains 5, losses 3, both 1, neither 139; delta +1.35135 pp; exact p 0.7265625.
- Seed 4202: 150 resets, 148 valid; baseline 4, follow-up 18; gains 15, losses 1, both 3, neither 129; delta +9.45946 pp; exact p 0.000518798828125.
- Correct plug-in SEs: 0.0190786846901 and 0.0258843543976. These are scaling fixtures, not endorsements of a particular publication interval.

N7 scope: four existing ACT checkpoints, 600 total home evaluations, shared N6D/F reset window, two-hour cap, no training. The reviewed filesystem had no N7 run yet; recheck rather than assuming this remains true.

Full requirements: NEXT_TASK_PLAN.md. Save final evidence under a new reports package. All writes stay in doastraforgpt; finished runs, doastra and lerobot remain untouched.

