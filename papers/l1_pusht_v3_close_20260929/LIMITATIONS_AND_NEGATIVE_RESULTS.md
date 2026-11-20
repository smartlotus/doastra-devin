# Limitations and negative results

Authoritative limitation list for `manuscript_en.md`. Read with `CLAIM_LEDGER.csv`, which assigns a status
to each claim, and `EXPOSURE_LEDGER.csv`, which records when each outcome became selectable.

## 1. Output type, declared

This is an **empirical pilot** with an integrated **technical audit**. It is not:

* an independently replicated study — one historical demonstration pool, zero untouched cohorts;
* a method paper — no comparison against a nearest method, no second architecture;
* an inferential negative result — see §3;
* a submission-ready manuscript — no venue formatting, no verified external citations, no author
  contributions, and no publication authorization.

## 2. Design limits

| Limit | Consequence |
|---|---|
| One historical pool, 29 in-scope episodes (24 train + 5 validation) | nothing here is a held-out generalization test; the same 24 episodes supplied both the statistics and the training batches |
| Three optimizer seed pairs (4407/4408/4409) | the replication budget is three, whatever the 3,000 rollouts imply |
| ACT only, PushT only | no cross-architecture or cross-task statement is available |
| Custom MuJoCo PushT predicate (planar distance ≤ 0.015 m and yaw error ≤ 5°, 1,000 step cap) | rates are not comparable to standard benchmark numbers, to the CubePlace harness, or to any published PushT figure |
| Fixed 5,000 updates | the endpoint is "gain at this budget", not "gain at convergence" |
| Development loop, not blind | the planner's review already stated d_G ≈ 0.0236 before this closure was written; see EXPOSURE_LEDGER X04/X05 |

## 3. The negative result, stated precisely

What the study establishes: **the registered endpoint missed a threshold that was fixed before the run**,
so the frozen rule declines a larger replication at this budget.

What it does not establish: that the augmentation has no shifted benefit. The descriptive three-pair
interval for d_G is [−2.36, +7.07] pp — it contains zero *and* the +5 pp gate. This is **low precision,
not an excluded effect**, and the distinction is the whole content of the difference between a negative
result and a declined investment.

Aggregation does not rescue it either: macro +2.3552 pp, endpoint-pooled +2.3490 pp, whole-matrix pooled
+3.8255 pp. All three are below +5 pp. (The first version of the analysis package presented the last of
these as "the pooled endpoint", which conflated two estimands; corrected in §5.5 of the manuscript and
documented in `reports/l1_visual_shift/identity_80de56e3de9b/final_analysis/ERRATA_R1.md`.)

## 4. Direction heterogeneity

Per-direction macro effects: x − 20 mm **−3.684 pp**, x + 20 mm +5.367 pp, y − 20 mm +3.690 pp,
y + 20 mm +4.047 pp. One registered direction is negative on average and every direction has at least one
seed pair disagreeing in sign with its own macro mean.

Therefore: a uniform-robustness claim is unsupported, and no direction may be promoted to the endpoint
after seeing which ones look favourable. The per-direction breakdown is exploratory — it was not part of
the frozen decision, and with three pairs it cannot be tested.

## 5. An endpoint-design confound that this study cannot separate

The four shifted conditions are of kind `joint` with |delta| = 0.020 m, which displaces the target sign
**and** the block by the same vector (`src/spatial/backend.py:83-86`, `src/spatial/core.py:76-85`). The
relation the success predicate measures is therefore preserved, while absolute scene position **and** the
absolute action targets the policy must emit both change. The treatment is a training-only image
translation of at most 8 px.

So the endpoint conflates a visual-shift demand with an absolute-action-distribution shift, and the
treatment addresses only the first. This is read off the harness code, not measured: the study did not
decompose it, and no claim here attributes the small shifted gain to it. It is, however, the reason the
result should not be described as "the policy failed to become view-invariant".

## 6. Statistical caveats

* Intervals are descriptive t intervals over three paired effects (`df = 2`, t = 4.3027). They are not a
  powered test and are reported as approximations.
* A bootstrap over rollout rows cannot substitute for learning replications; none is used to support any
  claim.
* The non-negative-mean home screen can fail by sampling variation even under a true zero effect; that is
  an accepted property of the frozen spending policy, not re-thresholded here.
* The frozen verdict set is closed (four verdicts). No fifth verdict was invented to describe the
  direction heterogeneity.

## 7. Integrity caveats that remain open

* `FREEZE.json` does not store the bound source list, so the run digest is re-derivable only from the
  repository as it stood at analysis time. The reproduction is labelled
  `recomputed_at_analysis_time` in `INPUT_MANIFEST.json`.
* Run digests are working-tree specific (`core.autocrlf=true`, no `.gitattributes`), so they are not
  reproducible on a fresh clone. This paper does not claim otherwise.
* The cost figure (7.36382 h) is a receipt subtotal for this identity under the frozen counting rule, not
  a certified all-attempt campaign total across retired identities.
* 20 tests in `tests/test_n9_spatial_acceptance.py` fail on this box for an unrelated reason
  (`.gitignore:9` removed `training_state.pt`), and one `test_n6_chain` test fails because the disk is
  below a registered floor. Both are reported as failing, not silenced; neither touches these numbers.

## 8. Corrected and retired runs, disclosed

| Run | Status | Use here |
|---|---|---|
| `bba838ac665e` (V1) | retired; defective training contract; supervisor later recorded FAILED after all 30 cells completed | excluded from every decision number; used only as the descriptive before/after contrast (12 of 2,980 successes) |
| `554a84961a4d` (first V3) | failed at update 0 on a string key in the statistics payload | technical failure, preserved; not a replicate |
| `80de56e3de9b` (V3) | the corrected run analysed here | all numbers |
| `final_analysis/` (r1) | superseded analysis package | preserved byte-for-byte with `ERRATA_R1.md`; cite `final_analysis_r2/` |

## 9. What would change the conclusion

Stated as decision inputs, not as a plan, and none of it is authorized by this document:

* **More learning replications** would sharpen d_G but cost ~2.45 h per seed pair — the route the verdict
  already declined.
* **An offline re-analysis of the 3,000 trajectories already on disk** (per-episode distance and yaw are
  recomputable with the read-only verifier) could address the §5 confound without a single new rollout.
  This is the only cheap discriminator available, and it has not been tried.
* **A different endpoint** — one that shifts the block relative to the target, or that holds absolute
  action targets fixed — would test a different hypothesis than the one registered here. Choosing one
  after seeing these results requires saying so explicitly.

## 10. Claims deliberately not made

No new architecture; no cross-task transfer; no ACT-versus-Diffusion or method-family superiority; no
independent-cohort effectiveness; no claim that spatial generalization is solved or impossible; no
statement that the augmentation "fails" or "does not help"; no use of the home gain as the endpoint; no
implied journal acceptance, novelty guarantee, or data release; S1 is untouched and is not reopened by
this report.
