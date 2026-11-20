# Prospective signal pre-registration — sustained-divergence mediator test

- Spec version: `a-sustained-divergence-v1` (frozen 2026-11-19, lane A, `codex/devin-a`)
- Author session: `devin-09dc039f462341178ef4976e373a5d0f` — https://app.devin.ai/sessions/09dc039f462341178ef4976e373a5d0f
- Machine-readable twin: `devin/work/a/prospective_signal.json` — identical content; on conflict the JSON is authoritative for fields, this file for rationale.
- Status: PRE-REGISTERED SPECIFICATION. No prospective run is authorized; this freezes the test that a future authorized experiment would execute. A2 stays closed; original A3/A4 ineligible.

## Hypothesis under test

Residual-sequence commitment (H1 vs H2 in `a-line.md`): the new prefix's post-first-action lanes carry outcome value beyond the replaced first action. If so, outcome differences between `COMPLETE_NEW_PREFIX` and `NEW_FIRST_ACTION_ONLY` must be mediated by trajectory divergence that develops after the shared first action — not by anything at control 1.

## Population and denominators

- Unit: physical root (cluster unit, per protocol). Pairing unit: matched head pair `(root, head)` with normalized outcome rows in both `COMPLETE_NEW_PREFIX` (NEW) and `NEW_FIRST_ACTION_ONLY` (FIRST).
- Inclusion: matched heads with `shared_controls_up_to_48 >= 6` ("six-observation heads"). Registered retrospective denominators (all strata): 42 heads / 22 roots; primary strata: 34 heads / 18 roots.
- Stratification: protocol strata `(nominal_time_epoch, old_age)` — primary analysis restricted to the six primary strata; root-clustered within stratum (a root contributes both heads, never split across arms).
- Exclusions: heads without ≥6 aligned shared controls; heads lacking control-24 pose data (counted separately as `six_obs_no_24` — never silently dropped).

## Signal definition (frozen)

For each matched head, delivered pose gap between FIRST and NEW at control index *c* = `max(dist_mm(xy), |delta_yaw_deg|)` in the diagnostic's units (mm xy, degrees yaw — the `gap()` convention in `a2_commitment_diagnostic.py`).

- **Divergent-at-6:** peak gap over controls 1..6 > ε, ε = 2.0 (coarsest registered resolution).
- **Sustained divergence:** divergent-at-6 AND gap at control 24 > ε.
- **Transient divergence:** divergent-at-6 AND gap at control 24 <= ε.
- **Non-divergent:** peak gap over controls 1..6 <= ε.

Registered retrospective baseline (FIRST arm, all strata, ε = 2.0): of 42 six-observation heads, 11 diverge within the first 6 controls and have control-24 data; 7 re-converge (transient), 4 remain divergent (sustained).

## Comparison

Outcome-pair table (`NEW_status / FIRST_status`, same order convention as the diagnostic) stratified by divergence class {sustained, transient, non_divergent} per matched head, root-clustered within stratum. Primary contrast: fraction of heads with NEW beating FIRST (NEW SUCCESS & FIRST non-SUCCESS) minus NEW losing (FIRST SUCCESS & NEW non-SUCCESS), compared across sustained vs transient classes. Report per-stratum and pooled root-clustered counts with explicit denominators; intervals by the registered method (stratified root-cluster bootstrap, seed at analysis time, 5000 replicates, percentile envelope).

## Failure condition (falsification)

The residual-sequence explanation fails if sustained divergence does not separate outcomes — i.e., sustained-divergence heads show NEW>FIRST minus NEW<FIRST at the same rate as transient/non-divergent heads (difference of class contrasts overlapping zero within the root-clustered interval), or the NEW>FIRST excess lives entirely in the transient/non-divergent classes. In that case trajectory separation is not the mediator and contact/refusal or terminal-phase effects dominate.

## What existing evidence cannot establish

Retrospective data on 22 roots / 43 heads cannot randomize the mediator; discordant counts (6 NEW>FIRST vs 3 NEW<FIRST) carry wide uncertainty; pose gaps are post-step qpos projections with 2 native-flag disagreements (native journals authoritative); outcome-linked cut exclusions (PARENT_SUCCESS/INVALID_INITIAL) mean conditional counts cannot establish an unconditional mediator effect. Hence prospective execution under a new authorized plan.

## Inputs required at analysis time

Per-head shared-control pose journals (per-control FIRST/NEW delivered xy + yaw) and `shared_controls_up_to_48` per matched head — the archive journals or a derived per-head block-gap table (missing-input manifest item 3 in `reproduction/COVERAGE.json`). Offline scaffold: `devin/work/a/prospective_signal_check.py` validates the computation on synthetic fixtures and emits `INPUT_REQUIRED` on real data until vendored.
