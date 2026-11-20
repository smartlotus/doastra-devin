# D1 closure — bounded conclusions and one recommended route

> **CORRECTED 2026-09-29T21:47 — §4's E1-vs-E2 weighting below is superseded** by
> `INSTRUMENT_CORRECTION_20260929T2147.md`: the near-miss split is 1 behavioural : 4 metric-sensitive,
> not 4 : 1. Pool verdicts, gate arithmetic and the NOT_ESTABLISHED confirmation are unchanged.

Task L1-CUBEPLACE-D1-CLOSE step 7 + deliverable `DECISION.md` · 2026-09-29 20:33 (+08), the SOURCE_MANIFEST review time
Evidence: `CANDIDATE_LEDGER.csv` (12 candidates), `POOL_VERDICTS.json`, `EPISODE_FAILURES.csv`
(20 episodes), `OFFLINE_FOLLOWUP_ANALYSIS.json`, `DISCREPANCIES.md`, `SOURCE_MANIFEST.json`.
No training, rollout, evaluation, resume or pool start was performed for this closure.

## 1. The registered confirmation is NOT established, and cannot be recovered by finishing pool 1

- **Pool 2 is a valid, complete negative gate.** Six registered candidates all reached a scientific
  disposition: three delivered, three screened out by rule v3 (two on the correlated second window, one
  above 0.38). Zero technical attrition. Endpoint: **1 of 3 delivered policies home-positive = 0.333**,
  below the frozen 2/3; episode level 1 of 12.
- **Pool 1 is not evaluable as a pool.** Two delivered policies, both home-negative (0 of 8 episodes),
  one scientific discard, and **three candidates technically interrupted** (881001 boundary band with
  the second window never produced; 881031 and 881051 accepted then lost by defect D-2). Logged
  endpoint `0/2` is descriptive only.
- **Conjunction logic.** The protocol requires both pools to pass. Pool 2's gate already FAILS on a
  complete pool, so every reachable pool 1 outcome — pass, fail or partial — keeps
  `confirmation = false`. Truth table: `PASS ∧ FAIL = FAIL`. Completing pool 1 cannot retroactively
  convert pool 2's accounted six candidates into an incomplete pool, and no registered rule replaces a
  failed pool with an incomplete one.
- **What pool 2's validity does not buy.** Its gate failure is a result **on one dataset
  (`m1_research_20260925_001`), one task (`cube_place`), one recipe (uniform, 10 000 updates) and four
  reused development home resets (880300-880303)**. It is not independent-cohort refutation of a
  general mechanism, and the earlier "method-tier ceiling" framing stays corrected per the adopted
  r2 addendum: a failed screen is negative within its stated scope.

## 2. What D1 did establish

1. **The screen mechanism is reproducible and was actually exercised.** All twelve `w1` values
   recomputed from the recorded loss traces match the logged values bit-for-bit, as do the four
   registered second-window values. Both rule branches occurred on real candidates:
   accepts at 0.247449-0.325659 and discards at 0.383648/0.409102, plus two band-clearing decisions at
   0.268162/0.231190 versus two failures at 0.319792/0.369899. The 0.31 boundary separated them
   exactly as registered.
2. **Nominal task competence was not demonstrated.** 1 of 20 home episodes and 1 of 5 delivered
   policies succeeded. No statement in these outputs asserts reliable nominal capability, and by the
   assignment's stop rule nothing downstream may assume it.
3. **The deep-band profile did not carry delivery.** All five delivered policies pass the validation dx
   gate with deep-band windows, yet four of five are home-negative: passing the proxy is **insufficient**
   for the endpoint. Nothing here shows the proxy is worthless, and no threshold is refit on these
   endpoints.
4. **Recording defects were real and are now bounded.** Pool 1's `pending_analysis` diagnostic entries
   are stale records — the artifacts exist, are identity-matched and pass (D-1). Three candidates'
   checkpoints run ahead of their reports because the driver judged a resume from the previous stage's
   report (D-2). Pool 1's log under-reports 881051's `FAILED` at step_009250 (D-3). Each is documented
   with its artifact resolution; no immutable record was edited.
5. **Cost picture.** Recorded active compute over all twelve candidates is **5 361.3 s = 1.49 h**
   (below the preregistration's 2.5-3 h GPU estimate), while 21 pool 1 `screen_error` attempts and the
   multi-hour retry loops left **no** active-seconds record at all, because the budget contract's active
   clock starts after input verification and resource preflight. Waiting is infrastructure cost, not
   compute, and is not erased here either.

## 3. Does extra pool 1 execution have separate value?

Split, because the two possible answers are different:

- **For the registered endpoint: no.** Nothing pool 1 can produce changes §1. Spending GPU time to make
  the table look complete would buy a cosmetic `delivered_count` and, worse, would invite reading an
  0/2 as a completed negative pool.
- **For the diagnosis: limited and bounded, and it is the only defensible reason to spend it.**
  881031 (`w1 = 0.247449`, checkpoint `step_001000` intact) and 881051 (`w1 = 0.261252`,
  `step_009250`, 750 updates short) are accepted, undelivered deep-band policies. Completing them would
  add up to 8 home episodes from 2 more policies, i.e. delivered policies 5 → 7 and episodes 20 → 28,
  which is genuinely more resolution for the failure-localization question — and specifically for the
  E1/E2 split in §4, where the current signal rests on 4 near-misses from one policy plus one
  contradictory episode.
- **Precondition if it is ever done:** the driver must stop judging a resume from a stale report
  (D-2/DT-09), or accepted seeds can be silently lost again — which is exactly how 881031 was lost.
  This closure changed no driver and launched nothing; that fix belongs to the runtime owner.

## 4. The one bottleneck, two explanations, and the minimum separating measurement

The decision-relevant bottleneck is **post-release conjunction: getting the cube to rest inside the goal
tolerance while the gripper releases, withdraws ≥ 45 mm and everything stays still for 5 consecutive
steps.** Six of twenty episodes reached everything except `retreat`; in five of those six, `retreat` was
the *sole* failing conjunct.

- **E1 (behavioural):** the policy releases and then re-contacts. Pool 1 881011 — four of four lifts,
  four of four at the settle test — held its placement for only 1, 1, 3 and 0 steps with
  `recontact_after = true` throughout and a minimum gripper-to-cube distance of 0.005-0.008 m. The
  capability gap is real and no metric change fixes it.
- **E2 (endpoint sensitivity):** the conjunction can reject a physically correct placement. Pool 2
  882051 episode 003 held the cube contact-free inside tolerance for 8 steps and still failed the
  registered endpoint, so the conjunct is not provably innocent either.

Available traces favour E1 at 4 of 5 and cannot decide the remainder, because nothing records why
contact re-established and because my persistence threshold (≥ 5 steps) is an instrument choice, not a
registered one.

**Minimum new measurement to separate them — a design, not an authorization:** re-evaluate the **same
five frozen checkpoints** on the same four resets with the per-step conjunction vector written into each
episode receipt (`planar`, `supported`, `released`, `retreat`, `stable`, `lifted`, plus object velocity
since first release), changing no training, no threshold and no acceptance rule. Evaluation-only,
60.3 s for five policies last time. E1 predicts the recontact/immediate-loss pattern repeats; E2
predicts contact-free persistence becomes the majority while only `retreat` fails.

## 5. Recommended next route (exactly one)

Take the **Stage06 mechanism-design route, scoped to this one testable distinction** — the registered
default applies because the offline diagnosis did produce a discriminating question rather than a dead
end:

1. **Do not** resume pool 1, launch pool 2 again, start pool 3 or begin any spatial-generalization
   campaign on D1. The conjunction is already failed and nominal competence is not established.
2. Design the Stage06 question around the release-and-withdraw mechanism: one hypothesis, the
   instrumentation above as its discriminating measurement, and a pre-declared rule for what E1 versus
   E2 changes. If E1 wins, the next object is a method change to the release/retreat phase within the
   same recipe; if E2 wins, the endpoint definition itself must be argued and frozen before any
   capability claim, not tuned on these twenty episodes.
3. Keep the untested pool 1 candidates and the 1.49 h compute record in the ledger as scope
   disclosure for whatever is written up: D1's status is *screen mechanism verified, delivery path
   never completed, nominal competence not demonstrated* — and if Stage06 declines to run the
   discriminating measurement, **close D1 with exactly that information gap stated**, rather than
   extending the pool.

## 6. Claims these outputs forbid

No reliable nominal competence; no independent-data or independent-cohort confirmation; no probability
≥ 2/3 claim about a general success-profile mechanism; no universal predictor from dx or window values;
no refit threshold on these endpoints; no statement that a method-family ceiling is confirmed; no
reading of pool 1 as a completed negative pool; no inference of contact, intent or causality from a
termination label; and no treatment of repeated `pool_start` events as additional candidates.
