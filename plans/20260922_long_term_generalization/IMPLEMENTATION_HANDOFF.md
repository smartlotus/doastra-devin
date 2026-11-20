# L1 implementation handoff

Read [RESEARCH_TRACKS.md](../../docs/RESEARCH_TRACKS.md) first. **S1 is COMPLETE.** This handoff concerns
L1 research preparation, not additional requirements for the completed S1 manuscript.

## Delivered code

`research/generalization/` contains a standard-library design compiler, demonstration metadata
auditor, deterministic member selection, paired-failure acquisition candidate, uniform allocation
baseline, cohort-level analysis and a write-once local CLI. Its data adapter also reuses the existing
NumPy quality code and ACT loader. The initial preparation checks are recorded in
[the development receipt](../../reports/generalization_preparation_20260922/DEVELOPMENT.md).

Compiled job identity binds the design, implementation digest and selected member metadata, including
declared source hashes. Catalog reordering does not change identity. This does not replace rehashing
source trajectories when an execution adapter actually loads them.

The current compiler supports the initial independent-cohort baseline pilot. It does not compile or
execute every future stage of the research programme. Candidate acquisition and the baseline pilot
are distinct designs; do not treat the current pilot's home-only/balanced comparison as a test of M1.

## Adapter increment delivered

The [source-data adapter delivery](../../reports/generalization_adapters_20260922/DEVELOPMENT.md)
now implements the qualified-candidate importer, compatible training bundle/request preparation,
verified N9 development-outcome import and bounded initial-collection requests. It rechecked all
248 historical expert attempts and loaded real data through the existing ACT CPU batch interface.
These are historical development checks, not new cohorts or training results.

## Remaining integration units and acceptance

1. **Qualified-candidate adapter — implemented, new-cohort use pending.** Convert a new simulation-expert collection into the normalized
   catalog. Preserve the complete attempt ledger, failed attempts and surplus accepted records;
   select the candidate pool by a rule fixed before student evaluation. Verify actual source bytes,
   original quality gates and cohort provenance. Do not relabel the historical collection as three
   independent cohorts.
2. **Training input adapter — implemented; dispatch and real training acceptance pending.** Map a compiled job to the existing ACT dataset and processor contract.
   Bind source IDs, normalization hash, model config, optimizer recipe and checkpoint rule. Keep the
   same selected IDs across optimizer seeds. Prepare and test the adapter before any real training.
3. **Evaluation adapter.** Emit the complete predeclared model/condition/reset membership and retain
   raw outcomes and exclusions. Preserve fixed job and batch identities. Feed the analysis CLI only
   the registered endpoint and window; final-test data cannot become acquisition scores.
4. **Development-outcome import — implemented for registered N9 development runs.** Convert verified episode records into the single-checkpoint paired
   development schema. Bind job/trace integrity and original split provenance, not just a caller's
   `split` string. Imported payloads are now rederived before proposal; no policy-noise replay is claimed.
5. **Budgeted acquisition bridge — initial collection request prepared, adaptive loop pending.** Translate proposed quotas into bounded expert attempts, recording
   query cost, accepted/rejected demonstrations and training cost. The proposal is not permission to
   execute. Preserve the existing coordinator and GPU discipline; do not add a competing global
   pipeline state machine.
6. **M1 experiment contract.** Freeze comparator rules and cost accounting before using real M1
   outcomes. Start with one development question, then add necessary ablations and independent
   confirmation if supported. A new method claim requires evidence beyond prototype tests.

## Acceptance for these units

Add meaningful tests for actual data leakage, hash mismatch, incomplete membership, incorrect action
units, invalid padding/normalization and recovery as those interfaces are introduced. Use existing
evidence for unchanged code; do not reflexively rerun the historical full experiment suite.

New modules are not registered into the historical runtime or N9 import closure. The data adapter
imports their existing validators/loaders read-only; it does not modify their source or launch them.
The current formal experiment identity and the manipulation extension's source/state are not to be
changed as incidental preparation. Real collection, training and rollout need their applicable explicit
operator instruction; none is granted by this handoff.

## Reporting vocabulary

- S1: completed empirical manuscript; publication administration is separate.
- L1 design: protocol and proposed budgets exist.
- L1 implementation: offline tools and tests exist.
- L1 experiment: only say executed when raw records and gates exist.
- L1 method: effectiveness and novelty remain unestablished until the specified evidence is obtained.
