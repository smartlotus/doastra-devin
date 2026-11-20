# AB-A execution plan for the current workspace

Observed 2026-11-07 10:22 UTC. This file is the local execution plan for AB-A after installing the planning package. It does not freeze a scientific contract and does not authorize model, teacher, simulation, provider, or Git operations.

## Current decision

AB-A is the primary line for this handoff. The research question is whether a fixed-query executor can decide between continuing an aligned, still-valid old action tail and adopting a new aligned plan. The candidate is the internal working proposal **A-CPR (Continuation-Value-Constrained Plan Replacement)**. The name is provisional and must not be presented as a novel method until the direct-prior audit is complete.

The minimum scientific claim that would justify continuing is narrower than “replanning helps”: paired continue/replace interventions must expose a reproducible replacement loss that is not explained by query count, generic smoothing, or delayed ensembling, and a gate trained from those interventions must improve a preselected strong baseline under the same query schedule. If the direct-prior audit shows that this decision variable or supervision is already covered, the candidate closes before expensive runs.

## Stage graph and gates

| Stage | Purpose | Current status | Exit evidence |
|---|---|---|---|
| A00 | Pin the project, runtime, evidence, and input availability | **COMPLETE: CPU starter** | `reports/ab_a/A00/BASELINE_IDENTITY.json`, `INPUT_AVAILABILITY.json`, `FAILURE_HISTORY.md` |
| A01 | Audit PACE v4, BCP, random-delay/ensemble, and dynamic-horizon prior | **UNRESOLVED**; local package records the required sources, but web review is paused by the project handoff | A novelty matrix with full-text/version/license evidence, or `NOT_DISTINCT`/`UNRESOLVED` stop |
| A02-design | Specify isolated adapter, plan bank, gate interface, counters, and tests | **COMPLETE: design+tests**; qualification still blocked | API and import-level tests under `research/ab_a/` and `tests/ab_a/` |
| A02-qualification | Verify restore, alignment, RNG separation, shadow-query isolation, and accounting | **PENDING: A01 and new runtime qualification. Original teacher bundle verified.** | A bounded qualification receipt; engineering-only data |
| A03 | Six-arm mechanism screen, 2 source heads × 24 new roots | **NOT AUTHORIZED** | Frozen A03 contract, qualified inputs, and a valid finite run |
| A04 | Paired-fork gate learning | **NOT AUTHORIZED** | Train/validation split, two sealed gate endpoints, full cost ledger |
| A05 | Development selection under native and common-query views | **NOT AUTHORIZED** | Strong baselines qualified before opening the matrix |
| A06 | Independent confirmation | **NOT PLANNED FOR LAUNCH**; sample size and family correction remain to be frozen | Sealed confirm roots, pre-registered estimand and missingness rule |

The A03/A04/A05 numbers remain proposals from the planning package: 512 qualification controls; 288 A03 episodes; 80,000 A04 controls including capture; and 800 A05 episodes. They are not silently converted into launch budgets.

## Scientific contract to preserve

- Freeze the base policy weights. A changes only execution and a light two-action adoption rule.
- Keep query decision `Q_t` separate from adoption decision `G_t`.
- Use only deployment-available observations: RGB history, proprioception, executed-action history, plan age/remaining length, and time-aligned old/new chunks.
- Never expose goal/object truth, success, future frames, teacher phase, or ground-truth contact to the adoption rule.
- Use `k = t - s` for a plan queried at control `s`; never use a future lane as the current action and never repeat an expired final action.
- For a training cut, save the complete simulator state, observation history, plan bank, policy/environment RNGs, and normalizer. Continue and replace branches must share the same frozen continuation rule.
- Keep engineering fixtures, train, development/validation, and confirm roots separate by physical-root ancestry.
- Preserve all failures and UNKNOWNs. A technical UNKNOWN is not a failure and cannot be replayed to improve a result.

## Immediate next actions

1. Complete the local A01 matrix only to the level supported by the project’s allowed evidence sources. With web review paused, leave any unverified full-text prior as `UNRESOLVED`; do not write a novelty claim from search absence.
2. Implement only the A02 CPU interface skeleton and tests in the AB-A write scope. Static imports must not start the old runtime or touch frozen modules.
3. Before any qualification control, bind real checkpoint/normalizer/split/environment identities and recheck the active ACT owner, physical storage alias, free bytes, and STOP state.
4. Freeze an A02 contract only after the above evidence exists. A template remains `DRAFT`, `execution_enabled=false`, and launch-blocked.
5. Stop A-CPR if the prior audit shows the same decision variable/supervision, if restore differences can alter the outcome, or if the pilot cannot distinguish adoption from query/smoothing effects.

The current intervention record is `reports/ab_a/A02/HUMAN_INTERVENTION_REQUIRED.md`. The recovered original bundle passed the byte check in `reports/ab_a/A02/TEACHER_RESTORE_CHECK.json`. Bind that explicit bundle path when preparing a new A02 runtime contract. The earlier `A02_INPUT_AUDIT.json` records the historical missing-path observation.

## Current blockers and non-goals

- The current checkout is dirty and its HEAD is `1b0372b8836ed85fa24b6bba8d9a9e282514134b`; the package snapshot’s `6a5eb51dab` is historical and cannot be used as the current source identity.
- ACT PID 42600 owns the existing queue and is currently processing revision 49. A worktree/commit operation that would change its source identity is deferred until its ownership is explicitly safe.
- `E:` is a `SUBST` alias of `D:`; the measured free space is about 12.8 GB on the same physical volume. The A package’s proposed 2 GiB output plus 8 GiB reserve is not a provider lease or a launch approval.
- No A checkpoint, normalizer, split, environment source, policy source, confirm pool, or resource lease is currently bound by an A contract.
- No model, teacher, simulation, remote provider, or historical ACT control was run for this A00 delivery.

The next reviewable milestone is A02-design plus a complete A01 evidence matrix, not A03 launch.
