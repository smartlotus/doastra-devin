# Independent confirmation preparation after Student636 development gain

Status: **DRAFT_NOT_FROZEN_NOT_LAUNCHED**.

The completed targeted-correction run is a positive development result on two correlated B states that were included in training. This document defines the evidence needed before calling the result an independent confirmation. It does not authorize new resets, training, inference or evaluation.

## Claim to test

The candidate recipe that adds a small amount of real student-induced correction supervision, while preserving the old coupled supervision, improves closed-loop behavior beyond the matched reused control on states that were not used for point-label selection, training or checkpoint decisions.

## Non-negotiable independence

- Reserve a reset interval disjoint from every N33, Q1, Q2, teacher-continuation, point-correction training and development-evaluation interval.
- Do not use outcomes from the confirmation pool to alter point dose, optimizer seed, checkpoint, endpoint, threshold or analysis.
- Freeze the candidate and control checkpoints from the completed run before opening the pool.
- Keep candidate and control evaluation identical: same reset IDs, observations, horizon, original `15 mm AND 5°` endpoint and action provenance.
- Reserve a separate old-skill retention pool. The single `retention870` state is development evidence and cannot serve as independent retention confirmation.

## Proposed comparison

Use the two frozen candidates and their two matched controls on the same preregistered independent reset pool. The primary estimand is the paired full-episode success difference for each optimization seed, summarized by the predeclared seed-level rule. Secondary measurements are failure stage, first-H6 physical effect, distance/yaw trajectories, query cost and invalid/technical counts. Old-skill retention is reported as a separate endpoint and cannot be traded against B recovery.

The read-only scan in `SEED_REGISTRY_AUDIT_20261015.json` finds 1,067 distinct eight-digit seed values across the bounded JSON evidence set and shows that several tempting intervals are already present in plans or records. This is not a complete authoritative registry of every attempted reset. The final reset count, power/precision basis and pool construction must therefore be decided after a contract-bound manifest audit and a new web decision. Until then, sample size and cost are **UNKNOWN**; do not choose a convenient count from observed outcomes.

A second text-evidence scan is recorded in `RESET_REGISTRY_TEXT_SCAN_20261015.json`. It observes 803 distinct eight-digit tokens across text-like files under `runs/`, `reports/` and `plans/`; it finds no occurrence of the probe interval 20340001–20340020. This is only a negative text-evidence probe: the interval is **not reserved**, and absence from text does not prove simulator freshness, binary metadata absence, or disjointness from external/runtime records. It cannot be used to launch a confirmation pool.

The first file-source coverage audit is recorded in `RESET_REGISTRY_AUTHORITY_AUDIT_20261015.json`. It read 75,117 JSON files (452 manifests, 273 result files and 76 pipeline states) and found one unreadable JSON source, `reports/l1_model_master_20260929/m05_design/pilot/RC1_PILOT_PROTOCOL_DRAFT.json`. That file is an out-of-scope CubePlace/RC1 draft with invalid JSON string concatenation; it was preserved and not repaired as part of this PushT task. The audit status is `INCOMPLETE_SOURCE_COVERAGE_READONLY`: it is a coverage map, not a certified reset registry. The audit file itself mentions the probe interval, so token presence there is not execution evidence. Missing binary/external/runtime provenance and semantic classification remain blocking unknowns.

The current L1 semantic ledger is recorded in `CURRENT_L1_RESET_USAGE_LEDGER_20261015.json`. It binds 20300005 as already training/development/evaluation-used, 20292018 as a development retention state, and 20340001–20340020 as mention-only, not reserved and not qualified. This is a focused anti-reuse ledger, not a global registry or an independent confirmation pool.

The targeted historical source closure is recorded in `CURRENT_L1_SOURCE_CLOSURE_20261015.json`. It found additional observed development identities 20300014 and 20292005 in the two historical evaluation roots; both roots contain `RESULT.json` but no `MANIFEST.json` or pipeline state. These identities are now also excluded from any independent pool, and the missing manifests are an explicit provenance gap rather than an excuse to infer freshness.

The broader `L1_20261012_RESULT_HISTORY_SCAN_20261015.json` finds 105 distinct reset identities across 15 result-bearing 20261012 L1 runs, including historical paper-prior/sampler and recovery/development diagnostics. Until each relevant source is semantically classified, the entire observed set is conservatively ineligible for independent confirmation.

The source closure now also records parent `PIPELINE_STATE`/`RUNTIME_SOURCE_IDENTITY` bindings for recovery, initial, angular and banked runs. Their stored result hashes match the actual `RESULT.json` hashes, which closes code/result provenance at the run level. It does **not** replace the missing evaluation-level manifest or prove reset-to-physical-state identity, so the independent-pool gate remains open.

`STUDENT636_UPSTREAM_INPUT_HASH_RECONCILIATION_20261015.json` reconciles all 303 project-relative `input_files` and `sources` entries in the frozen targeted-correction contract; all 303 hashes match. External `lerobot` resources were not read, in accordance with the project boundary. This closes current training/label/control input drift, not future confirmation-pool independence.

`UPSTREAM_TRAINING_CACHE_IDENTITY_REVIEW_20261015.md` records the remaining upstream gap: the dense-cache manifest carries split/group/hash metadata but no original reset IDs, physical initial-state summaries or source-run registry. Cache integrity is therefore established within scope, while training-vs-future-pool semantic disjointness remains `UNKNOWN`.

`UPSTREAM_EXPERT_DATASET_PROVENANCE_20261015.json` now records a project-local source dataset hash match and expert seed/split identities: 168 train episodes (42000–45703), 38 validation episodes (52000–55700) and 37 test episodes (62000–65700). These identities are an upstream exclusion input, not proof that future physical states cannot overlap across task/simulator versions.

`L1_EXPERT_TO_STUDENT_LINEAGE_CHECK.md` records the remaining row-level gaps between dataset episodes, bundle catalog, dense-cache groups, action statistics and the frozen Student636 endpoints. The next evidence collection is limited to these mappings; no new global scan or experiment is required.

`EXPERT_BUNDLE_LINEAGE_CHECK_20261015.json` closes one of those mappings: all 49 bundle catalog entries match dataset episode IDs, seeds, splits and source hashes. It also records that the 49 catalog cache hashes do not occur in the F4 dense-cache manifest, so the catalog-to-dense transformation remains an explicit UNKNOWN rather than an inferred link.

`EXPERT_DENSE_CACHE_LINEAGE_CHECK_20261015.json` closes the F4-specific mapping: all 27 dense-cache groups match `FTE_SPLIT.json` by episode ID, split and step count, recovering 27 train/validation reset identities. These identities are now an explicit exclusion input; the older 49-row bundle catalog is a separate cache layer and is not conflated with F4.

The forward-pool design and its web pressure review are now recorded in `L1_FORWARD_CONFIRMATION_POOL_DESIGN.md` and `webhelp/chatgpt_review/student636_forward_pool_design_review_20261015_v1/LOCAL_REVIEW.md`. The design remains `DESIGN_ONLY / NOT_FROZEN / NOT_RESERVED / NOT_AUTHORIZED`; its Level B wording, model-blind refill rules, physical-state identity, two-seed decision rule and old-skill damage criteria were tightened before any future contract.

## Stop and interpretation rules

- Any source, reset, camera, native-state or action-provenance mismatch is a technical failure, not a scientific negative.
- If the candidate advantage is absent under the frozen primary rule, close this recipe without extra updates, seeds or dose searches.
- If recovery improves but old-skill retention declines, classify the recipe as a tradeoff and close it unless a separately justified preservation intervention is designed.
- If both seeds improve on the independent pool and retention remains within the preregistered bound, the result supports a reproducible development-to-confirmation transition; it still does not establish novelty without a separate literature and mechanism comparison.

## Required next preparation

1. Audit all used reset IDs and define a disjoint candidate confirmation interval.
2. Ask the existing Chrome/ChatGPT/doforastra workflow to review this design against the new positive result and closest correction/continual-learning literature.
3. Freeze a new contract only after that review and local source/seed/throughput verification.
4. Obtain the specific launch authorization for the independent confirmation. The completed targeted-correction authorization does not extend to this pool.
