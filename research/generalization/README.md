# Long-term generalization research preparation

Track: **L1, research and development**. The completed S1 empirical paper is a separate deliverable.
See [track definitions](../../docs/RESEARCH_TRACKS.md) and the
[long-term research programme](../../plans/20260922_long_term_generalization/RESEARCH_PROGRAM.md).

The design, acquisition and statistical modules use Python's standard library. The source-data adapter
reuses the existing NumPy quality/cache code, and its CPU batch check uses the existing PyTorch loader.
It performs offline preparation, not policy execution. There is no collect/train/launch command.
No dependencies were installed and no historical runtime files were changed to introduce this package.

## Implemented

| Module | Capability | Boundary |
|---|---|---|
| `contracts.py` | Non-launchable plan compilation; split/window checks; metadata catalog audit; deterministic equal-count selection | Metadata does not prove trajectory quality or independent collection |
| `acquisition.py` | Paired home-success/shift-failure scores, guarded allocation, uniform baseline | Candidate heuristic; no demonstrated policy gain |
| `analysis.py` | Paired condition effects, optimizer averages within cohort, cohort summaries and optional bootstrap sensitivity | Cohort IDs require real provenance; no automatic effectiveness or novelty verdict |
| `adapters.py` | Full attempt import and source quality recheck; train-only normalization verification; ACT-compatible bundles and requests; verified development-outcome import; bounded collection requests | Preparation only; no new simulation replay, independent cohort, optimizer update or policy rollout |
| `cli.py` | Local commands with write-once, project-contained output | No execution adapter |
| `n9_diagnostics.py` | Completed-N9 import and reconciliation; four-state transition ledger; balanced / raw shifted-failure / paired-risk rankings at one budget; joint block resampling; allocation-coincidence check; deterministic trace sample | Descriptive and offline; not a simulator replay and no causal spatial claim |
| `repeatability.py` | P1 repeat-home diagnostic contracts: repeat-aware job identity and registered inference streams, first-40-by-index subset, batch tables, cost bound, pause/identity acceptance, scope-aware STOP | Preparation only; execution needs the explicit diagnostic-launch instruction |
| `selection_pilot.py` | P2 protocol pieces: shared-pool provenance, exact-size equal arms, first-eight frozen candidate view, quota-capacity checks, design-only plan | No collection, training or evaluation; coordinator is a later work package |

## Commands

From the project root, under the existing read-only interpreter/contained environment:

```text
python -B research/generalization/cli.py plan --design plans/20260922_long_term_generalization/PILOT_DESIGN.json --out reports/generalization_preparation_20260922/NEW_PLAN.json
python -B research/generalization/cli.py propose --design plans/20260922_long_term_generalization/PILOT_DESIGN.json --outcomes plans/20260922_long_term_generalization/SYNTHETIC_ACQUISITION_INPUT.json --out reports/generalization_preparation_20260922/NEW_SYNTHETIC_PROPOSAL.json
python -B research/generalization/cli.py audit-legacy --dataset runs/campaign_20260906_133552_3b44e6f2/expert_collection/dataset.json --out reports/generalization_preparation_20260922/NEW_LEGACY_AUDIT.json
```

An existing destination is refused. `plan --catalog <json>` binds qualified demonstration IDs;
without it, planned data membership remains explicitly absent. `--occupied <json>` accepts a list of
named `{start, end, source}` seed windows and rejects overlaps. This is not a complete global seed audit.
Compiled identities bind the design, local implementation and selected demonstration metadata/source
hashes. Reordering a catalog does not change them; changing declared data identity does. The adapter now
rehashes actual source trajectories and re-evaluates their existing quality predicate. It does not rerun
the physics replay whose error is recorded in the source metadata.

`audit-catalog --catalog <json> --out <path>` expects a list of records containing `id`, `sha256`,
`cohort`, `cell`, `seed`, `split`, `source`, `accepted`. Sources must be `simulation_expert`; splits are
train, validation or confirmation. The catalog is the declared qualified candidate view; preserve the
complete generation-attempt ledger separately. A reused seed may represent paired conditions within
one cohort/split, but may not cross cohorts or train/held-out roles.

The acquisition input binds one checkpoint and a registered development window. Initial-success or
otherwise invalid outcomes are removed from the joint denominator. Confirmation-labelled data and
out-of-window seeds are rejected. Low anchor competence causes an explicit uniform fallback.
The supplied fixture is synthetic; its proposal is not an empirical result.

For analysis, `summarize --design <json> --input <json> --endpoint shifted|home --out <path>` requires
`design_digest`, `split: development` and episode `records`. Each record has `cohort`, `optimizer_seed`,
`method`, `condition`, `reset_seed`, `valid`, `success`. It first validates the full crossed design, then
reports the predeclared primary conditions or home. Methods and endpoints come from the design, not
from post-outcome input choices. The confirmation-analysis adapter is deliberately not implemented.


## Post-N9 preparation (2026-09-27)

Prepared for [plans/20260927_post_n9/NEXT_RESEARCH_PLAN.md](../../plans/20260927_post_n9/NEXT_RESEARCH_PLAN.md) stages
P0-P2. Nothing here launches; user control is BAT-based.

P0 offline audit (reproduces N9 counts from the completed final package):

```text
python -B research/generalization/cli.py n9-audit ^
  --run runs/n9_spatial_response_5703c375964a --config configs/n9_spatial_response.json ^
  --final-report reports/n9_spatial_response_5703c375964a/final/REPORT.json ^
  --budget 16 --max-per-cell 8 --replicates 2000 --min-anchor 5 ^
  --out-dir reports/post_n9_<date> --out reports/post_n9_<date>/AUDIT.json
```

Writes TRANSITIONS.csv, RANK_STABILITY.json, TRACE_DIAGNOSTICS.md and METHOD_DECISION.md (decision left
UNRESOLVED for the analyst) into the dated directory. Balanced, raw shifted-failure and paired-risk
allocations are compared at the same budget, with the two fixed ACT teachers aggregated equally; if
the rules coincide, do not launch a nominally different arm.

P1 run plan (the six frozen checkpoints, home only, resets 91000-91039, repeats 1 and 2, 480 episodes,
about 3.27 estimated active hours against a 5-hour cap):

```text
python -B research/generalization/cli.py prepare-repeat ^
  --config configs/generalization/post_n9_repeatability_draft.json --out reports/post_n9_<date>/P1_RUN_PLAN.json
```

Launch only through the BAT entries: 发车P1诊断.bat, 恢复P1诊断.bat, 暂停P1诊断.bat, 监控P1诊断.bat,
查看P1状态.bat, sharing `operations/p1/entry.ps1`. The worker (`scripts/p1_repeat_eval.py`) reuses the
verified N9 rollout engines without modifying frozen code, binds repeat identity into every job key,
honours its own scoped STOP at batch boundaries, and never expands its cap. After a real pause/resume
cycle it writes PAUSE_AND_IDENTITY_ACCEPTANCE.json; the post-run ledger comes from `repeat-analysis`:

```text
python -B research/generalization/cli.py repeat-analysis ^
  --run runs/l1_repeat_home_<id> --n9-run runs/n9_spatial_response_5703c375964a ^
  --config configs/generalization/post_n9_repeatability_draft.json ^
  --out-dir reports/post_n9_<date> --out reports/post_n9_<date>/REPEAT_AUDIT.json
```

P2 protocol plan:

```text
python -B research/generalization/cli.py prepare-selection ^
  --config configs/generalization/post_n9_selection_draft.json --out reports/post_n9_<date>/P2_PLAN.json
```

The frozen N9 checkpoints are inference-only: their training_state.pt is no longer on disk, so
`repeatability.checkpoint_digests` hashes the policy files directly and binds them to the completed
N9 cell manifests instead of claiming a full-checkpoint verification. A missing weight is never
substituted with a placeholder digest.
## Verification

From PowerShell, the tested invocation is:

```powershell
.\scripts\run.ps1 -Command test -Rest @('-p','test_generalization_research.py')
```

Tests cover leakage, duplicate content and resets, fixed data across optimizer seeds, invalid inputs,
capacity, fallback, paired exclusions, incomplete cells and cohort-level inference. Reports of a real
collection's metadata are separate from synthetic demonstrations of algorithm behaviour.

The full module check now includes the data adapters:

```powershell
.\scripts\run.ps1 -Command test -Rest @('-p','test_generalization*.py')
```

See [verified adapter workflow](ADAPTER_WORKFLOW.md) and
[real offline acceptance](../../reports/generalization_adapters_20260922/DEVELOPMENT.md).
