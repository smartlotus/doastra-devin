# D1 r2 Protocol Amendment — PROPOSED, not frozen

Task: Stage05 `05_CURRENT_ASSIGNMENT_D1_R2.md` items 2 and 6 · Date: 2026-09-28
Status: **draft for planner and user review.** A draft amendment is not a preregistration, and nothing
here was applied to `plans/20260928_d1_deepline/D1_PREREGISTRATION.md`, which stays byte-identical
(sha256 `919c95f0f788bc2c…`). The r2 code implements only what is already unambiguous; everything
labelled PROPOSED awaits a signed decision before any launch.

Thresholds are unchanged throughout: rule v3 accept ≤ 0.31, boundary ≤ 0.38, correlated second window
1751-2000 must also be ≤ 0.31, dx gate `moving_amplitude_ratio ≥ 0.25` and `mae ≤ 0.75` on validation,
primary gate `with_home ≥ max(1, ceil(2·delivered/3))` with `delivered ≥ 1`, both pools required for
confirmation, six registered candidates per pool, home resets 880300-880303.

## CC-02 — the second window is correlated, not an independent replication

Original, `D1_PREREGISTRATION.md` §1:

> 边界带（0.31–0.38）用**同 run 第二窗口**（updates 1751–2000）双跑确认，两个独立窗口都 ≤0.31 才接受。

The clause is internally inconsistent: it says 同 run (same run) and then 两个独立窗口 (two independent
windows). §2's table and the code never claim independence.

Revised wording (proposed):

> The boundary band (0.31-0.38) is resolved by a **second correlated window of the same run**
> (updates 1751-2000); both windows of that one trajectory must be ≤ 0.31 to accept. Two windows of
> one learning trajectory are repeated measurements of one policy, **not independent replications**;
> replication in D1 comes only from the disjoint seed groups within a pool.

No independent training job was added as an editorial correction. Mechanism, thresholds and the accept
rule stay exactly as registered.

Implementation evidence (r2 driver): the event is recorded as `correlated_second_window_verdict` with
`"independent_replication": false` and `window_kind: later_window_of_the_same_learning_trajectory`;
the primary screening is labelled `primary_window_of_this_trajectory`.
`CorrelatedWindowNamingTests` fails if those names revert to an independence claim.

## CC-03 — candidate accounting never shrinks

Original, §3:

> **主门（每池独立）：** 该池交付种子中 home `recorded_success ≥ 1` 者占比 ≥2/3。
> 随行（非门）：… 技术退出单列。

The arithmetic is preserved verbatim as a **descriptive field**. What the original text does not say is
what a verdict means when infrastructure prevented execution — that gap is what r1's log filled with
three `delivered_count: 0, primary_gate_met: false` records that read like outcomes.

Proposed additions, in this exact order of interpretation:

1. `primary_gate_met` — unchanged arithmetic over delivered seeds only. Descriptive.
2. `denominator` and `delivered_only_home_share` — the share is `None` when the denominator is 0. No
   division by zero, and an empty pool is never reported as a percentage.
3. `candidate_yield` — delivered ÷ 6 registered. This is the honest productivity number.
4. `untrained_candidates` — seeds whose disposition is `not_started` or `resource_blocked`.
5. `verdict_valid` — false unless every registered candidate holds a **scientific** disposition
   (`delivered` or `screened_discard`), every delivered candidate has a verified complete home
   episode set, and no technical attrition remains unresolved.
6. `scientific_branch` — `gate_met` / `gate_not_met` only when `verdict_valid`; otherwise
   `undetermined_technical_attrition`; and `no_delivery_after_complete_scientific_screening` when all
   six were screened and rejected by rule v3.
7. `tiny_denominator_disclosure` — present whenever the denominator is 1 or 2, stating the yield in
   words ("home arithmetic rests on 1 of 6 registered candidates; this is a yield figure, not
   population confirmation").
8. `confirmation_claimed` — always `false` from a single-pool disposition, with
   `single_pool_is_not_confirmation` naming the both-pool requirement.

Interpretation rules proposed for the text:

- A pool with **no delivered models** reports no delivery. It is not evidence that home capability is
  disproven for models that were never trained.
- If every candidate was screened and discarded, that **is** a valid scientific result for the
  selection rule (rule v3 found no deep-band candidate), and it must not be recorded as an
  infrastructure failure either.
- A single delivered, successful seed may satisfy the original arithmetic. It must be reported with
  its yield and must not be labelled reliable task competence or population confirmation.

## CC-04 — diagnostics must exist and be identity-matched before any confirmation statement

Original, §3 and §6:

> 随行（非门）：交付种子的 dx 门通过率… ；诊断缺失 = pending_analysis。

The original keeps the dx rate outside the gate but never says whether a pool whose diagnostics are
missing may still be *confirmed*. r1's broken reader would have made that question permanent.

Proposed rule, split so that no value is traded for completeness:

1. **Completeness requirement (proposed):** every delivered candidate must have a diagnostic output
   that exists, parses, reports `status: complete`, covers exactly `{train, validation}`, and whose
   recorded `identity.checkpoint` equals that candidate's `step_010000`. Any failure sets
   `verdict_valid: false` with reason `diagnostics_unverified:<seed>`.
2. **Value independence (unchanged):** a *completed* diagnostic may report dx gate FAIL. Completeness
   never means the value passed, and the dx value remains companion evidence, not a gate.
3. **No invention:** `pending_analysis` is never treated as success, and no threshold was added or
   moved to make the two statements compatible.
4. **Home-only arithmetic stays separate** from the dx / learning-profile hypothesis, both as fields and
   in the docs: `home_successes`, `home_planned`, `lifted` describe the task; `dx_gate`,
   `dx_amplitude`, `dx_mae` describe the profile. r2's delivered record carries
   `separation: full_task_success_is_independent_of_the_dx_proxy`.

**Unresolved scientific clause, returned for review:** does confirmation require the dx clause to
*pass*, or only to be *measurable*? The preregistration text supports "measurable" (§3 lists it as 非门)
while §1's hypothesis claims a high dx pass rate. r2 implements the conservative reading (measurable
required, value not gated) and labels it PROPOSED. Choosing the other reading changes what D1 tests, so
it is the planner's decision, not an execution default.

## CC-08 — resource waiting is infrastructure status, and cost is reported in separated categories

Original, §5:

> 筛选 1k ~2 分钟/候选；边界带续筛 +1k；交付 10000u ~16 分钟… 两池合计 ~2.5–3 小时 GPU。

Measured against 27 completed 10000-update research runs in this repository, the original screening
figure is roughly **2× pessimistic** (median 53.8 s per 1000 updates) and the delivery figure is close
to an upper bound (median 538.2 s, max 948.3 s for 10000 updates). The 2.5-3 h total is retained as a
statement of intent only; `RESOURCE_AND_COST_SPEC.json` gives the recomputed scenario table.

What the original text never anticipated is a **waiting** category at all. Proposed definitions:

| Category | Meaning | Source |
|---|---|---|
| `waiting_wall_seconds` | time spent inside a bounded resource wait | ledger, r2 |
| `resource_probe_ms` | CPU time of the cheap exclusivity probe (~0.2-0.3 s) | measured |
| `worker_reload_avoided_seconds` | estimate of the ~9 s worker reload no longer paid per retry | measured component, **estimate at the aggregate** |
| `measured_spawn_seconds`, `measured_active_compute_seconds`, `measured_wall_seconds` | real stage and training durations | run report fields |
| `unknown_durations` | anything the record cannot answer | explicit `None` plus a name list |

Rules:

1. A resource block **reserves no candidate attempt** and **does not advance** to the next scientific
   candidate. r1's 240-retry loop did neither: it silently consumed the seed.
2. Waiting is never called GPU compute. Equally it is not erased: one r1 candidate occupied
   16:43:21 → 19:51 ≈ **3 h 08 m** of wall clock for zero updates, and that interval is recorded.
3. The split of that interval is **derived, not measured**: `verify_dataset` alone costs 8.9-9.9 s per
   attempt (measured), the r1 loop slept 30 s between up to 240 attempts, and the budget contract's
   active clock starts *after* input verification and resource preflight, so none of it ever appeared in
   any recorded seconds field.
4. Future execution needs bounded waits — r2 uses a 60 s poll against an explicit
   `--resource-budget-seconds` (default 21600) and stops the pool at exhaustion rather than widening a
   budget. No budget in a frozen config was increased.
5. If the platform cannot answer the resource question at all (missing or failing `nvidia-smi`), the
   probe reports `unknown`, the driver stops the pool immediately and records
   `resource_probe_failed`; it does not spend hours guessing.

## Technical replacement, and the phrasing of "two pools"

- The verified pre-optimizer path failures (18 attempts across three launches) are classified as
  **engineering attempts**. They produced no policy, no evaluation and no observation.
- An r2 restart may therefore target the **same six registered scientific candidates** under the new
  execution identity `_20260928_002`. Re-checked at 22:22 for this task: `runs/training` holds no
  `d1_*` directory, `runs/evaluation` holds no `d1*` directory, and the pool-1 log still ends at
  `screen_error` for 881001. **That is a snapshot, not a permanent licence** — if any training or
  evaluation outcome appears before the takeover, the classification must be re-derived.
- r2 is **not** a newly generated independent data pool. Pool 1 and pool 2 share
  `datasets/m1_research_20260925_001` (bundle sha256 `563afa5719db42bf…`) and differ only by training
  seed; each seed's `sampler_seed` is `seed + 1`. The accurate phrasing is **two disjoint seed groups
  on one dataset**. The home resets 880300-880303 are a reused development-regression profile, so D1's
  task-success measurement is not blind to the same reset geometry used in earlier arms; that disclosure
  belongs in any confirmation statement.
- Nothing historical is deleted: r1's log, the three earlier `pool_verdict` records and all attempt
  history are preserved and bound into `REPLACEMENT_MAP.json` as parent history.

## What this amendment does not do

It does not unfreeze or replace the preregistration, does not add an experiment arm, does not change a
threshold or window, does not authorise a launch, and does not decide the two open scientific questions
(CC-04's gate-combination clause and CC-03's eligibility rule). Those go back to the planner with the
r2 code implementing the conservative reading in the meantime.
