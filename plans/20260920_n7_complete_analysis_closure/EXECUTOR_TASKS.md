# Execution Checklist — Complete N7 Reporting, No New Experiment

The planner has reviewed completed N7 and the corrected v3 package. Do not launch N7 again.

## Work order

1. Claim the analysis files and tests; coordinate with the existing runtime owner.
2. In pf_evidence.paired_risk_difference, allocate alpha_total/2 to each marginal Clopper–Pearson interval. For a 95% target, each component must be 97.5% (alpha=0.025). Keep Wald separately named.
3. Fix pf4_n7_matrix.prepared to parse the real label runs/n7_act_paired/eval_g_d8_3101_final. Current split('/',1) produces a seed token g.
4. Require the frozen matrix checksum, exact manifest node identities, complete registered jobs, unique seeds, full trace/state coverage and matched validity.
5. Reject a partial comparison set in final mode. Preserve 8+4 Holm families.
6. Add real-schema integration and negative tests. Do not mirror the production formula in the reference test.
7. Create a new v4 package with separate PF stage directories. Copy the original contrast matrix byte-identically; never --freeze after outcomes exist.
8. Regenerate PF-2 confidence bounds and complete PF-4 for all 12 comparisons.
9. Include all 600 N7 records in the final ledger/audit, with presence-versus-hashing scope clear.
10. Deliver a final synthesis and new English manuscript. Stop before new training.

## Result anchors

N7 ACT:
- d8/3101: 22/148; d8/3102: 19/148.
- d24/3101: 35/148; d24/3102: 39/148.
- Four gates PASS; 600/600 records; COMPLETE at 2026-09-20 13:55 China time.

N6D Diffusion:
- d8/4201: 8/148; d8/4202: 7/148.
- d24/4201 and 4202: 4/148 each.

N6F Diffusion:
- d24/4201: 6/148; d24/4202: 18/148.

All use window 86000–86149 for this comparison. N6E's 87000–87149 outcomes stay separate.

## Files

Primary changes: scripts/pf_evidence.py, scripts/pf4_n7_matrix.py, tests/test_pf_evidence.py and focused PF-4 tests. Touch PF-1/2/3 reporting only as required for corrected metadata/output. Do not edit runtime launchers or finished runs.

Final expected output: reports/post_n7_final_v4_<timestamp>/ with pf1/pf2/pf3/pf4, INDEX.md, SOURCE_HASHES.json, METHOD_CORRECTIONS.md, TEST_EVIDENCE.md, FINAL_SYNTHESIS.md and CLAIMS_AND_LIMITATIONS.md.

Full plan: NEXT_TASK_PLAN.md. All actions remain subject to the user's actual implementation authorization and current file ownership.

