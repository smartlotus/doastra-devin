# C01 analysis specification — C-NOMINAL-SUPPORT-V1 (frozen before any result)

Protocol `C-NOMINAL-SUPPORT-V1` · 2026-09-30 · parent `L1_MODEL_MASTER_20260929_V1_EVIDENCE_GATED` §8.2 ·
admission basis `../c00_support_audit_20260930/` (COMPATIBLE, no equivalent experiment).

## Registered endpoint and read

- Endpoint: the registered cube_place full-task success predicate, **unchanged from D1**
  (contact → grasp → lift → 18 mm placement → release → 45 mm withdrawal → 5-row settle at
  10 Hz). No relaxation of retreat or settle; "released without withdrawal" is never a success.
- Primary quantities, per model (2 arms × 2 seeds = 4 students, 50 fresh home resets each):
  - `s_{arm,k} = successes / 50` with `successes` recomputed from the raw traces by the
    episode receipts' own predicate (D1 closure precedent: receipt agrees with raw-trace
    recomputation; mismatches are reported, not averaged away).
- Arm levels: `S_small = mean(s_SMALL13,·)`, `S_merged = mean(s_MERGED77,·)` over the two
  seeds. Per-seed effects stay visible in every output; seeds are never pooled into
  independent replication.

## Frozen gate (applied once)

1. **Completeness**: 4/4 students COMPLETE at `step_010000`; 200/200 episodes recorded;
   any technical attrition without a declared bounded retry → **TECHNICALLY_INADMISSIBLE**
   (no effect numbers computed from an incomplete design).
2. **Capability**: both MERGED77 seeds reach ≥ 10/50 full successes.
3. **Support effect**: `S_merged − S_small ≥ +10 pp`.
4. **Cost**: within the 2 active-hour cap with the lab's own ledgers.

Pass of 2+3+4 → **SUPPORT_QUALIFIED_DESIGN_SPATIAL_PILOT** (design a small spatial pilot
only; no reliability, generalization-boundary or novelty claim). Failure of 2 or 3 →
**CLOSE_DATA_SUPPORT_ROUTE** for this version: no追加到 500 条, no switching to lift-only
or placement-only metrics, no threshold refit. Validation loss is never the endpoint.

## What the read may and may not claim

It answers one question: does doubled-plus demonstration support produce full-task home
competence at the frozen recipe? It does not test spatial generalization, does not copy
the PushT matrix, does not establish any method novelty, and does not by itself qualify
independent confirmation (cohort_a is probe-exposed development material — see
`CUBE_EXPOSURE_LEDGER.json`).

## Bound inputs

- Seeds 883101 / 883201 (structured-scan clear), reset window 890000–890199 assigned
  contiguously per fixed model order; no reuse of 880300–880303 or 830xxx.
- Small arm: `m1_research_20260925_001 splits.train` (13 IDs, frozen by that bundle).
- Merged arm: the 77 IDs bound in `C01_PROTOCOL.json` (dedup five-fold verified in C00);
  merged-bundle construction is a bound CPU prep step whose output is validated against
  the protocol's properties (exact 77-ID train partition, train-only statistics over
  those 77) before any training starts.
- Recipe: D1's uniform 10,000-update configuration byte-for-byte; no phase sampling; no
  early-loss screening; final checkpoints only.
