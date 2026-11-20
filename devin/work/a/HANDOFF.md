# Lane A handoff — package 1: offline A2 statistic reproduction

- Session: `devin-09dc039f462341178ef4976e373a5d0f` — https://app.devin.ai/sessions/09dc039f462341178ef4976e373a5d0f
- Branch: `codex/devin-a` branched from verified base `6fb1dc28ce0cda407bce5dbf9a708f285e0db7ad`
- Scope: `devin/work/a/` only. A2 closed; A3/A4 ineligible; no provider writes, GPU/Colab/Kaggle launches, replay, gate changes or shared-study edits.

## Read and applicable rules

Read: `AGENTS.md`, `.ops/PROJECT.md`, `.ops/PROTOCOL.md`, full `doastra-research` SKILL, `science-first.md`, `project-map.md`, `versioning.md`, full `doastra-scientific-discovery` SKILL plus `a-line.md`, `project-map.md`, `claim-quality.md`; `devin/SOURCE_MAP.md`, `devin/evidence/README.md`, `devin/evidence/ARTIFACTS.md`, `devin/FIRST_MESSAGES.md`, `devin/CONTINUATION.md`.

Applicable rules: one writer per lane (`devin/work/a/`); claim-level discipline (offline recomputation ≠ learned behavior or mechanism evidence); root = statistical unit; preserve UNKNOWN/negative results; commit only reviewed small evidence; verify remote SHA after push; runtime authority READ_ONLY — original provider objects are receipts, not writable endpoints.

## Continuation check

`python3 devin/continuation_check.py --lane a --verify-evidence --expect-head 6fb1dc28ce0cda407bce5dbf9a708f285e0db7ad` → PASS (branch `codex/devin-a`, evidence group `a` verified, `runtime_authority: READ_ONLY`). Interpreter: uv-managed CPython 3.11 (`uv python find 3.11`); system python is 3.10 and too old.

## Reproduction delivered

Script: `devin/work/a/reproduce_a2_stats.py` (stdlib only, no provider queries).

Command:
```bash
python3 devin/work/a/reproduce_a2_stats.py   # exit 0 on PASS
```

Inputs (11 files, hashes recorded in `reproduction/INPUT_MANIFEST.json`): frozen protocol `A2_SCOPED_PILOT_PROTOCOL_001.json`, registered `FINAL_ANALYSIS.json`, registered `MECHANISM_RESULT.json`, and the eight accepted shard journals `reports/ab_a_next/scoped_pilot_s0{1..8}/VERIFICATION.json`.

Reproduced registered statistics (all asserted, `reproduction/RESULT.json` → `REPRODUCTION_PASS`):

| Statistic | Registered | Reproduced |
|---|---|---|
| observed normalized branch cells | 129 | 129 of 192 planned (63 PARENT_SUCCESS/INVALID_INITIAL cells not vendored) |
| branch dispositions | SUCCESS 52 / TIMEOUT 71 / ENVELOPE_REFUSAL 6 | identical |
| matched heads/roots per arm vs COMPLETE_NEW_PREFIX | 43 / 22 | identical for both compared arms |
| outcome_pairs NEW_FIRST_ACTION_ONLY | S/T 6, S/S 13, T/T 19, E/E 2, T/S 3 | identical (pair order NEW_PREFIX/other) |
| outcome_pairs COMPLETE_OLD_TAIL | S/S 15, T/T 20, E/E 2, T/S 2, S/T 4 | identical |

## Prospective falsifiable signal (distinct follow-up mechanism)

**Mechanism:** residual-sequence commitment — the new prefix's post-first-action lanes carry outcome value beyond the replaced first action (H1 vs H2 in `a-line.md`). The diagnostic shows FIRST-vs-NEW delivered poses stay close over the shared first 6 controls (median peak gap 20.9 mm xy / 11.9° yaw, vs OLD-vs-NEW 319.3 mm / 263.8°) yet NEW still beats FIRST on 6 and loses on 3 of 43 matched heads; divergence that later develops must mediate that difference.

**Signal:** among prospectively matched FIRST-vs-NEW head pairs with ≥6 aligned observations, the fraction whose delivered pose gap exceeds ε = 2.0 (mm xy or degrees yaw, the diagnostic's units and coarsest registered resolution) within the first 6 controls **and remains above ε at control 24** ("sustained divergence"). Registered baseline (FIRST arm, all strata, ε = 2.0): 11 of 42 six-observation heads diverge within the first 6 controls and have control-24 data; 7 of those 11 re-converge below ε at control 24, 4 stay divergent.

**Comparison:** outcome pair table (NEW/FIRST) stratified by sustained-vs-transient divergence status, per matched head, root-clustered.

**Failure condition:** sustained divergence does not separate outcomes — sustained-divergence heads tie at the same rate as transient ones, or transient heads carry the NEW>FIRST differences — then trajectory separation is not the mediator and the residual-sequence explanation fails (contact/refusal or terminal-phase effects dominate instead).

**What existing evidence cannot establish:** the diagnostic is retrospective on 22 roots/43 heads — it cannot randomize the mediator; discordant counts (6 vs 3) carry wide uncertainty; pose gaps are post-step qpos projections with 2 native-flag disagreements (native journals authoritative); and PARENT_SUCCESS/INVALID_INITIAL cells excluded from the 129 normalized cells are outcome-linked, so conditional counts cannot establish an unconditional mediator effect.

## Checks, cost, next action

- Checks: `continuation_check.py --lane a --verify-evidence` PASS; reproduction PASS (10/10 assertions); `scripts/devin/check_bundle.py` not run (optional smoke; scoped edits only under `devin/work/a/`).
- Compute: none requested; stdlib JSON reads only. Cumulative experimental cost: 0.
- Remote verification: `git ls-remote origin refs/heads/codex/devin-a` matches the pushed tip recorded by R0 via remote branch watch.
- Next bounded action: extend the reproduction to primary-stratum restricted matched counts (34 six-observation heads) by joining `MECHANISM_RESULT.json` `primary` block against protocol `primary_eligible` flags; or, if raw journals are wanted, request the s01–s08 archive subset or a per-head block-gap table from the authorized Drive owner (`doastra-ab-a-20261108`).
