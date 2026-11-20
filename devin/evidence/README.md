# Portable evidence

Run the compact evidence checks from the repository root with Python 3.11 or newer. They use the standard library.

```bash
python3 -B devin/evidence/verify.py
python3 -B devin/evidence/verify.py --group recovery
```

The optional synthetic scorer test requires NumPy 2.2.6 and SciPy 1.15.3. Install it in a local virtual environment when you need this test.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --no-cache-dir 'numpy==2.2.6' 'scipy==1.15.3'
.venv/bin/python -B plans/20261118_recovery_execution/prospective_pilot_v1/check_score_pilot.py reports/ab_b/B02b/near_goal_intervention/prospective
```

The inventory binds copied evidence by relative path, file length and SHA-256. Preserve the recorded bytes when moving the checkout. The verifier checks compact ACT ledger semantics, A closeout receipt links, B completed-root acceptance, S1 source files and template quotations, and both recovery measurements. Historical receipts and summaries are snapshots. The verifier performs no experiment, writes no state, and uses no provider credentials.

| Scope | Start at | What the small checkout supports |
| --- | --- | --- |
| S1 scientific draft | [Nature-structured manuscript](../../papers/20260922_nature_structure/manuscript_en.md) and [source audit](../../papers/20260922_nature_structure/evidence/source_audit.json) | Read the delivered draft and verify all 55 hashed manifest/table inputs and generated quotes. The original verifier uses Windows path separators inside the historical audit. The portable verifier normalizes only those references. The full build reads 25,500 original episode JSON files from the historical run trees. |
| L1 A | [A2 reproduction](../../reports/ab_a_next/negative_result/REPRODUCTION.md) and [closure](../../reports/ab_a_next/negative_result/CLOSURE.json) | Verify eight accepted original shards, original analysis, the retrospective diagnostic and evidence-limited manuscript from compact receipts. The archived version stays closed. |
| L1 B | [Conditional feasibility](../../reports/ab_b/B02b/near_goal_intervention/prospective/CONDITIONAL_FEASIBILITY_001.md) and [captured status](b_runtime/CAPTURE.json) | Read the observed owner and exact completed-root audits. Contract provenance records are safe projections with the digest of the original contract. Treat the old attempt IDs as evidence and reconcile the current owner, root order, exact provider session, STOP and budget before requesting a transition. |
| Recovery plan and manuscripts | [Execution plan](../../plans/20261118_recovery_execution/EXECUTION_PLAN.md), [result](../../plans/20261118_recovery_execution/EXECUTION_RESULT.md), [component attainment](../../papers/20261031_component_attainment_rss2027/revision_20261118/manuscript.pdf) and [same-state intervention](../../plans/20261118_recovery_execution/SAME_STATE_MEASUREMENT.md) | Verify the 480 compact receipts and declared trajectory digest chain plus the nine existing suffix rows. Recreate the component event-table analysis with NumPy and Matplotlib. Use the [verified private Drive overlay](ARTIFACTS.md#optional-recovery-npz-overlay) or the original mount for full NPZ decoding. The prospective v1 scorer test uses synthetic outcomes. |
| ACT comparison | [Final results](../../reports/three_lines_completion_20261104/act/final_results/ACT_RESULT_REPORT.md) and [English comparison PDF](../../papers/20261105_strong_model_comparison/main-act382.pdf) | Read publication sources and PDF and verify the final ACT ledger without simulation. Preserve both original UNKNOWNs. The historical comparison build has Windows drive paths and separate heavy historical-counter and Smol054 inputs. |
| Archived models, full traces and runtime | [Artifact index and owner instructions](ARTIFACTS.md) | Verify Drive metadata and one named small object after the account authorizes access. Open full archive streaming or exact-version Kaggle mount in the assigned cloud compute/publisher only. |

`EXTERNAL_INPUTS.json` records the checked source identifiers for omitted historical bulk. Local originals referenced there require the old project's private storage or a separately authorized, immutable artifact binding. Compact evidence is already copied. Restoring missing historical physical state would require authentic original evidence.

The historical research branch identities in `INVENTORY.json` identify source worktrees. Individual evidence digests bind the exact exported bytes, including newer receipts that may postdate those commits. The dedicated migration branch does not take over writers. Preserve the original private repositories and original provider records.

