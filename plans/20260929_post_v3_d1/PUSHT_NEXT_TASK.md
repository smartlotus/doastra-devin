# PushT Assignment: Close Corrected V3 Evidence

Task ID: L1-PUSHT-V3-CLOSE. Scope: Stage03 analytical closure and Stage07 evidence preparation. Read [the decision review](RESULTS_AND_NEXT_PLAN.md), AGENTS.md and the frozen run before work.

## Authority and ownership

Work only in doastraforgpt. This assignment permits implementation of a narrow offline analysis adapter, CPU checks and new reports. It does not authorize training, rollouts, data collection, process control, checkpoint selection changes or remote publication. Preserve all existing evidence and concurrent edits. Do not import an experiment entrypoint that launches jobs as a side effect.

## Execute in order

1. Snapshot the exact FREEZE.json, manifests, state and source identities for `runs/l1_visual_shift_80de56e3de9b`. Record hashes and analysis time. Use frozen values rather than today's mutable configuration. Inspect the shared `research/generalization/visual_shift_analysis.py` and reuse its valid statistics/decision semantics. Do not silently use an older V1 default path.
2. Verify six final checkpoints at5,000 and all30 expected cells. Reconcile episode JSONs, reset IDs, success fields, eligibility reasons and gate counts. Verify C/T matching within each seed/condition, including exclusion masks; report any disagreement rather than forcing pairing. Validate referenced trace/checkpoint/source hashes with existing read-only verifiers where available. Separate execution completeness from integrity acceptance.
3. Reproduce the review's30cell counts, per-seed effects and macro means. Report the full condition table, absolute success and denominators. Retain all seed pairs and conditions. Do not pool rollout rows to estimate learning-level uncertainty.
4. Evaluate every frozen screen, including cumulative cost admissibility. Preserve failed prefix/identity receipts and state which costs the protocol charges. Missing costs remain UNKNOWN rather than silently zero. The observed shifted improvement is approximately0.02355219 and misses0.05. Do not modify either number to obtain an advance verdict.
5. Produce descriptive seed-level intervals using the existing three-pair procedure with its assumptions. State that this is conditional, small-sample, same-data evidence. Any condition-specific or home-versus-shift comparison is exploratory and cannot replace the primary endpoint.
6. Create English figures from actual analysis outputs: paired shifted/home rates by seed, all four shift-direction effects, and an optional cost table. Never generate scientific result plots with image generation. Label percentages versus percentage points correctly.
7. Deliver the report and a claim ledger. Default route: close this augmentation candidate at this budget. Send a concise decision-ready input to Stage06, without designing an automatic larger replication.

## Deliverables

Create `reports/l1_visual_shift/identity_80de56e3de9b/final_analysis/` without overwriting existing artifacts. If it exists, validate/reuse it or create a versioned sibling with explicit provenance.

- `INPUT_MANIFEST.json`: exact input paths/hashes, source identity and snapshot.
- `CELL_COUNTS.csv`, `PAIRED_EFFECTS.csv`: all counts and per-seed effects.
- `INTEGRITY_AND_COST.md`: checks, exclusions, retry accounting, discrepancies and limitations.
- `DECISION.json`: the unmodified frozen screens and verdict, or an explicit technical blocker.
- `RESULTS.md`, `CLAIM_LEDGER.md`, `figures/`: self-contained English evidence package.
- `HANDOFF.md`: reproducible command, changed files, checks actually run, remaining blockers and next route.

If an adapter must be written, isolate it from runtime code and require an explicit run argument. Test missing cell refusal, count/gate mismatch, wrong identity, known threshold failure and macro-versus-pooled aggregation. Synthetic checks must remain labeled as such.

## Acceptance and stop

All30 cells and all6 policies are accounted for; independent recomputation matches source receipts; every exclusion/cost/integrity limitation is visible; no retired run enters the efficacy estimate; the decision follows frozen precedence. If new evidence differs from the review, document the exact source and calculation before revising conclusions.

Stop after delivery. Do not add seeds, lower the5pp gate, lengthen training, or enter independent confirmation. Stage06 may propose a genuinely new discriminating study only under its separate design task.
