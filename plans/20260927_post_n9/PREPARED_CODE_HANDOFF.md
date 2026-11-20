# Post-N9 prepared-code handoff (2026-09-27)

Status: preparation complete, verified offline. **Nothing was launched.** The next actions are the
operator's: run P0, read its decision evidence, then decide on P1. The document of record for the
science remains [NEXT_RESEARCH_PLAN.md](NEXT_RESEARCH_PLAN.md) with [RESEARCH_FINDINGS.md](RESEARCH_FINDINGS.md).

## What was prepared

| Plan section | Code | Entry |
|---|---|---|
| P0 transition/ranking audit | `research/generalization/n9_diagnostics.py`, `acquisition.py` (raw-failure baseline + two-teacher aggregation), CLI `n9-audit` | `python -B research/generalization/cli.py n9-audit ...` (exact invocation in [../../research/generalization/README.md](../../research/generalization/README.md)) |
| P1 repeat-home diagnostic | `research/generalization/repeatability.py` (identity, streams, budget, pause contracts), `scripts/p1_repeat_eval.py` (bounded runner), `scripts/p1_operations.py`, `scripts/p1_monitor.py`, `operations/p1/entry.ps1` | BATs: 发车P1诊断 / 恢复P1诊断 / 暂停P1诊断 / 监控P1诊断 / 查看P1状态 |
| P2 protocol pieces | `research/generalization/selection_pilot.py`, CLI `prepare-selection` | `python -B research/generalization/cli.py prepare-selection ...` |
| Draft configs (nonlaunchable) | `configs/generalization/post_n9_repeatability_draft.json`, `post_n9_selection_draft.json` | both `DESIGN_ONLY_NOT_LAUNCHABLE`, `execution_enabled: false` |

Untouched frozen scope: the completed N9 run, its final package, `scripts/n9_spatial_eval.py`,
`scripts/n9_operations.py`, their BAT entries and the `src/spatial` rollout engines. The P1 runner
imports the verified engines read-only; it does not modify them.

## Verified evidence (this session)

- Tests: 39 new (`test_generalization_n9_diagnostics.py`, `test_generalization_repeatability.py`,
  `test_generalization_selection_pilot.py`) plus 47 existing research tests, all passing.
- P0 real-data verification into `.runtime/p0_verification_20260927/` (kept out of `reports/post_n9_*`
  so the operator's own run owns the canonical outputs): 78/78 cells and all 7,800 episode rows
  reconciled with the final package; 15,991 input-hash entries recorded, final-package output hashes
  re-verified; RESPONSE_CURVES.csv reconciled against every cell gate.
  Computed decision input at budget 16, cap 8: balanced 4/4/4/4, raw shifted-failure 4/4/4/4,
  paired risk 4/4/3/5 — **the paired component produces a distinct allocation, so P1/P2 are not
  degenerate on the point estimate.** The full 2,000-replicate rank-stability run is the operator's.
- P1 plan (`prepare-repeat`): run path `runs/l1_repeat_home_4a1272f998bc`, 12 cells, 480 jobs,
  zero key overlap with the 200 N9 home job keys, 3.2654 estimated active hours against the 5-hour
  cap. Inference streams derive from `digest([stage, model, repeat, reset])` in a registered range.
- P2 plan (`prepare-selection`): 18 training runs, 5,400 evaluation episodes, 240 candidate attempts.
- Checkpoint provenance: the six frozen checkpoints are inference-only (their `training_state.pt` is
  no longer on disk). `repeatability.checkpoint_digests` hashes the policy files, checks them against
  each checkpoint receipt, and binds them to the completed N9 cell manifests. The full-checkpoint
  verification path is used automatically when the training state exists.

## Not covered (stated, not implied)

- No GPU run: the P1 runner's engine path mirrors the verified N9 `evaluate_cell` shape but has not
  executed end-to-end; the first launch is its real acceptance.
- `PAUSE_AND_IDENTITY_ACCEPTANCE.json` is `PENDING_REAL_CYCLE` until a real pause/resume pair.
- The P2 end-to-end collection/train/eval coordinator is deliberately not built: it follows W3's
  frozen statistical design after P0/P1, per the plan's dependency chain.
- N9 BAT entries, monitor and operations are untouched; the P1 control scope (`.runtime/p1_control`,
  `stage: post_n9_p1_repeat_home`) is ignored by N9 by design.

## Operator sequence

1. P0 full run into `reports/post_n9_<date>/` with `--replicates 2000`; read `METHOD_DECISION.md`
   inputs (coincidence and rank stability). Decide: degenerate → keep the simpler rule, skip P1.
2. If P1 proceeds: `发车P1诊断.bat` (Start refuses if the run already exists; it requires the P0
   receipt and committed sources). Monitor with `监控P1诊断.bat`; pause with `暂停P1诊断.bat`; resume
   with `恢复P1诊断.bat`.
3. After completion: `repeat-analysis` writes `REPEAT_HOME_TRANSITIONS.csv` and
   `NOISE_VS_SHIFT_DIAGNOSTIC.md`; compare against N9's fixed contrasts on the same 40 resets.
4. P2 proceeds only after the statistical design is frozen (W3); the P2 config stays nonlaunchable.

## Notes for the next agent

- One conceptual owner per shared file: P0 analytics (`n9_diagnostics.py`), P1 runtime
  (`repeatability.py` + `scripts/p1_*`), P2 protocol (`selection_pilot.py`). The P2 coordinator will
  need a runtime owner, not just a protocol file.
- Every weight deletion or checkpoint change must go through `checkpoint_digests` binding; a digest
  mismatch against the N9 manifest refuses rather than warns.
