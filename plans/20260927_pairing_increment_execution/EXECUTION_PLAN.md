# L1-P0 Pairing Increment — Local Execution Plan v1

> Completed: NO_MATERIAL_AGGREGATE_INTERVENTION. Distances1/1, deletion passes2/10. See reports/l1_pairing_increment/RUN_SUMMARY.json. Preserve this specification; do not rerun with tuned parameters. The next task is [candidate selection](../20260928_next_candidate/NEXT_CANDIDATE_PLAN.md).

Date: 2026-09-27. Track: L1 / PushT.
Task: implement and execute ONE bounded CPU-only analysis of existing N9 evidence.
No expert generation, policy loading/inference, simulation, training, GPU job or formal campaign is included.

## 1. Research purpose and programme position

Determine whether correct home/shift pairing changes the final aggregate planned expert-attempt allocation under the existing selector, beyond a matched raw-failure score and pairing-destroyed inputs.

This is a decision about whether a downstream utility experiment is worth designing. It is not a test of student improvement, causal spatial failure, accepted demonstration yield or novelty.

N9 is complete. S1 remains complete and separate. CubePlace belongs to its existing owner.
The previous six-coordinate intervention is CLOSED under the verified RGB-plus-five-joint-state input contract.
The earlier 480-rollout repeat-home proposal and 18-model selection pilot are DEFERRED, not automatically authorized follow-ons.

## 2. Authoritative sources and precedence

1. Current user request and project AGENTS.md.
2. This local execution plan and OFFLINE_BINDING_DRAFT.json.
3. webhelp/r5/R4_REPLACEMENT_PARAGRAPHS.md overrides quota terminology in r4.
4. webhelp/r4/L1_FINAL_OFFLINE_PAIRING_SPEC.md supplies computation and verdict rules.
5. webhelp/r4/L1_FINAL_TARGETED_LITERATURE.md supplies external interpretation, not local facts.

Preserve all source files. Hash these documents in the new analysis manifest.
The retired power simulation is historical context, not a dependency. Do not install its dependencies, rerun it or postpone this task over its flattened attachment layout.

## 3. Fixed local input

Run: runs/n9_spatial_response_5703c375964a.
Final package: reports/n9_spatial_response_5703c375964a/final.
Teachers: act_d24_3101 and act_d24_3102, ACT A0.
Resets: every integer 91000 through 91099.
Conditions, in tensor order:
home, joint_x_m020, joint_x_p020, joint_y_m020, joint_y_p020.

Read the ten exact cell directories named eval9_<model_id>_<condition_id>.
Expected: 1,000 records, each uniquely identified by teacher, condition and reset.
All records in this subset must be valid and technically complete. Require the exact reset set; do not silently intersect incomplete inputs. Fail as BLOCKED_INPUT on mismatch.

Validate each gate, jobs table, checkpoint/execution identity and referenced evidence. Reuse the existing read-only verification functions. Hash selected input records and identity artifacts; reconcile counts against the final report. Do not rerun the whole 7,800-episode campaign or load model weights merely to inspect binary outcomes.
Record missing inference metadata as unknown; do not claim matched policy noise.

Materialize H with shape(100,2), binary home success, and F with shape(100,2,4), binary shifted failure. Preserve original stage provenance; mark this reuse as development analysis without editing N9.

## 4. Binding the allocator before any scientific output

Inspected implementation: research/generalization/acquisition.py:
upper_wilson uses z=1.96;
aggregate_scores(..., method='conservative_mean') averages eligible teacher scores equally;
allocate uses ceil(budget*home_fraction), one initial shifted attempt per condition, then maximizes score/(1+current_quota), breaking ties by condition name.

The current callable supports the scenario below. These are EXPLICIT parameters of this new offline attempt-budget scenario, not a claim that an old frozen collection used them:
- budget=24 expert-generation attempts;
- home_fraction=1/3, require computed home quota exactly8;
- shifted total16;
- max_per_cell=None: resolved algorithmic cap24 attempts per condition, inherited default; not a qualified-pool capacity;
- strategy='paired_risk' for every scored formula, so allocation mechanics do not change across comparisons;
- allocator contains no stochastic choice;
- initial exploration: one attempt per shifted condition;
- tie order: the actual Python lexical ordering of condition IDs, not tensor column order;
- balanced descriptive reference: home8 and shifted(4,4,4,4).

Do NOT change max_per_cell to8 because an earlier selection plan used8 accepted trajectories. That would confuse two different contracts.
Do NOT use the allocator's default home_fraction=.2.
Do NOT optimize these parameters after inspecting N9 score/quota outputs.

Before calculation write BINDING_MANIFEST.json once: source/function hashes, relevant source text, explicit parameters, resolved defaults, quotas units, versions, inputs and reference documents.
Validate this binding with synthetic score vectors. If live code semantics differ materially from the description, report BLOCKED_ALLOCATOR and exact mismatch instead of changing the scientific scenario.

Required metadata:
quota_semantics=expert_generation_attempts
execution_status=proposed_only
qualified_pool_selection_performed=false

No real pool is needed. Do not map quotas to accepted trajectory IDs.
Equal attempts do not imply equal accepted counts, runtime or training datasets.

## 5. Scores and aggregation

For teacher t and direction g, on retained reset indices I:
n=|I|; f=sum(F); h=sum(H); l=sum(H*F).

RP=f/n.
RW=upper_wilson(f,n).
CP=l/h.
CW=upper_wilson(l,h).

Use identical z=1.96 for both upper endpoints. These are heuristics, not calibrated confidence claims.
Require h>=5 for BOTH teachers for CP/CW. Full-sample failure -> INSUFFICIENT_CONDITIONAL_SUPPORT. A deletion with insufficient support counts as a failed deletion screen; never let fallback pass a scientific gate.

For each formula:
1. Calculate both teachers separately.
2. Average their scores equally for each direction.
3. Allocate ONCE from the same initial parameters.
Never pool teacher counts, average ranks/quotas, select a teacher or weight by home success.

Export teacher counts, all four scores, aggregate scores, all quotas and Wilson bonuses.
Verify:
CP-RP = empirical_cov(H,F)/mean(H), with divisor n.
CW-RW = (CP-RP)+(CW-CP)-(RW-RP).
Optional mandated scalar denominator diagnostic: evaluate the Wilson endpoint at fixed point probability CP with denominator h versus n. Fractional pseudo-count CP*n is a function evaluation, not observed data or a confidence interval.
Do not add a quota gate for this diagnostic or assign additive causal percentages to integer quota differences.

## 6. Frozen descriptive pairing perturbation

Ten analytical groups: 91000–91009, ..., 91090–91099.
They are convenience groups, not ACT inference batches or verified independent/randomization blocks.

Use NumPy Generator(PCG64(SeedSequence([20260927,731]))).
For each of1,000 draws, for each group in ascending order:
draw permutation(10) until all indices move; at most10,000 attempts per group, otherwise RNG_FAILURE.
Store the complete (1000,100) global index bank and hash before computing its quota summaries.

Move both teacher home outcomes together: H_new[i,:]=H[permutation[i],:].
Keep the full F tensor fixed. The same mapping applies across teachers and all directions.
Preserve group membership, each teacher's home counts, shifted marginals, cross-teacher home relationships and the full shifted vector relationships.
Unknown chronological/RNG dependence is not guaranteed preserved.

Recompute CP/CW and aggregate quotas for each shuffle. RP/RW must remain unchanged.
Derangements move reset identities but may preserve equal binary labels. Do not demand mean shuffled CP equals global RP.
This is a descriptive input perturbation, never a permutation significance test.

## 7. Full-sample and deletion screens

Q*=aggregate correctly paired CW quota.
Qraw=aggregate RW quota.
Qb=aggregate shuffled CW quota.
Shifted vectors must sum to16.

D(a,b)=0.5*sum(abs(a-b)), in planned expert-attempt units.
d_raw=D(Q*,Qraw).
d_pairing=median over1,000 D(Q*,Qb), with the ordinary even-sample median.

Full-sample screen: d_raw>=2 AND d_pairing>=2.

For each of ten groups, remove it from H and F jointly; recompute all scores and quotas on90 resets.
Restrict the existing shuffle bank to remaining groups; do not redraw.
When using compact arrays, explicitly remap old row indices to retained row indices and test the mapping.
Recompute both distances. Require both conditions in at least8/10 deletions.
Unsupported h counts as a failed deletion, not a skipped favorable denominator.

Apply these gates ONLY to the aggregate selector. Teacher-level diagnostics have no veto or alternative pass rule.
Export every deletion's quota vectors. Passing does not imply identical choices across deletions.
The thresholds are investment screens with possible false positives/negatives, not significance or efficacy criteria.

## 8. Deterministic verdict

Priority order:
1. BLOCKED_INPUT / BLOCKED_ALLOCATOR / RNG_FAILURE: invalid prerequisite or computation.
2. INSUFFICIENT_CONDITIONAL_SUPPORT: full-sample h guard fails.
3. NO_MATERIAL_AGGREGATE_INTERVENTION: either full-sample distance<2.
4. DISTINCT_BUT_SAMPLE_SENSITIVE: full-sample passes, fewer than8 deletions pass.
5. DISTINCT_ENOUGH_TO_DESIGN_UTILITY_TEST: both full-sample thresholds and >=8 deletions pass.

Emit one verdict. Never switch RP/RW comparator, teachers, quota cap, groups, seeds or thresholds after seeing results.
A negative result closes this CW/aggregate/allocation version as the immediate candidate, not every use of pairing.
A favorable result permits drafting a small utility comparison only. It neither authorizes nor requires new collection/training.
Such a later comparison must address correct versus destroyed pairing under the same scoring formula, actual data differences, accepted yields, expert costs and independent evaluation.

## 9. Implementation scope and work order

Owner: one execution Agent; no GPU ownership needed. Do not interfere with other tasks.
Suggested new files:
- research/generalization/pairing_increment.py
- tests/test_pairing_increment.py
- optionally a narrow CLI entry in research/generalization/cli.py
- reports/l1_pairing_increment/<binding_digest>/...

Reuse acquisition.py without changing its allocation algorithm. Implement missing RP/RW/CP/CW adapters in the new module; do not alter historical acquisition semantics to obtain a pass.

Steps:
E0: Read project rules and this plan; inspect exact designated modules and source cells.
E1: Implement pure calculations and tests using synthetic fixtures, without inspecting real score/quota outputs.
E2: Validate real input identities/completeness; write the binding manifest and immutable normalized export.
E3: Execute one fixed analysis, bounded to one active CPU hour after input export/binding. Record actual timing. Do not install dependencies globally.
E4: Independently recompute simple counts, distance and verdict from output tables; verify hashes and deterministic output on fixtures.
E5: Write the decision report and update only the current planning pointer/status. Preserve source plans and N9 outputs.

Technical errors may be fixed and the identical specification rerun with a new attempt record. No parameter tuning and no repeated search for a favorable verdict.
If one-hour analysis limit is exceeded, report COMPUTATION_INCOMPLETE as an execution status with no scientific verdict; preserve partial files and explain the bottleneck.

## 10. Required tests

- Boolean types, duplicate/missing keys, wrong teachers/mode/condition/reset and invalid rows refuse.
- Exactly1,000 expected records and H/F axis order.
- Hand-checkable score/covariance identities, zero losses, all losses and h<5.
- Equal-weight score aggregation differs correctly from pooled-count/rounded-quota aggregation.
- Every call starts fresh; deterministic lexical ties and total8+16; no accidental .2 default.
- Wilson uses same z; RP/RW unchanged under permutation.
- Derangements have no fixed row indices, stay within groups and preserve joint teacher-home rows.
- Stored bank restriction works for all ten deletions without out-of-range indexing.
- Allocation distance symmetry, integer reassignment distance and even median.
- Boundary tests d=2, deletion counts7/8, low-h deletion, aggregation cancellation.
- Fixtures for every verdict and an intentionally corrupted output count.
- Existing acquisition/adapter tests affected by shared imports; no model loading, simulator, collection or training.
- Output containment, write-once destination and source-file preservation.

Do not run retired power simulations as a substitute for these tests.

## 11. Output contract

BINDING_MANIFEST.json
INPUT_AUDIT.json
NORMALIZED_OUTCOMES.json
TEACHER_SCORES.csv
AGGREGATE_ALLOCATIONS.csv
SHUFFLE_BANK.npy
SHUFFLE_ALLOCATIONS.csv
LEAVE_ONE_GROUP_OUT.csv
DECISION.json
PAIRING_INCREMENT_DECISION.md
TEST_EVIDENCE.md
SOURCE_HASHES.json
OUTPUT_HASHES.json

DECISION.json must include the binding digest, units, proposed_only status, d_raw, d_pairing, deletion pass count, unsupported deletions, verdict, runtime and prohibited interpretations.
The Markdown report should lead with the actual decision, a small allocation table and the next action. Avoid reprinting the entire research history.
Retain full distribution outputs, not only a favorable example shuffle.
Paths above are planned deliverables, not already implemented facts.

## 12. Scientific and literature boundaries

r4 identified CFNBC as a close paired-perturbation selection precedent. It preserves expert actions under visual nuisances; physical object/target shifts need not. Its existence weakens broad novelty claims but does not decide this offline outcome.
No further broad literature search is a prerequisite for the computation.
No selected-demo, yield, equal-training-set or method-effectiveness claim is permitted from attempt quotas.
No S1 rewriting, coordinate/perception port, CubePlace action, N9 rerun, repeated-home rollout or student pilot is part of this task.

## 13. Return to the planner

Return exact artifact paths, input audit, fixed allocator parameters, test results, aggregate quota vectors, both distances, all ten deletion outcomes and the single verdict. State what was not executed.
Then stop. The planner and user decide whether to design a downstream experiment or close this candidate.
