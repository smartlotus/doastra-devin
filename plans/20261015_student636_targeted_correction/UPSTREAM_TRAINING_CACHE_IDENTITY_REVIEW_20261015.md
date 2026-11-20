# Upstream training-cache identity review — 2026-10-15

## What is established

The frozen Student636 contract binds and locally reconciles 303 project-relative input/source hashes. The dense-cache manifest at `runs/f4_learning_20261010/dense_cache/MANIFEST.json` records the feature groups, train/validation split, group/step counts and file hashes. `runs/fte_bridge_20261007/ACTION_STATS.json` records train-split action normalization from 24 teacher episodes.

This is sufficient to detect current input drift and to reproduce the frozen cache identities used by the development run.

## What remains unknown

The dense-cache manifest does not record the original reset IDs, physical initial-state summaries, source run/attempt identities or an upstream source-dataset manifest. The action-stats receipt also identifies its split and episode count, but not a reset-to-physical-state registry.

Therefore the cache manifest alone cannot prove that a future confirmation reset pool is disjoint from every training source or model-selection state. This is a provenance gap, not evidence that the cache is invalid.

Additional project-local metadata is now available in `UPSTREAM_EXPERT_DATASET_PROVENANCE_20261015.json`: the bundle-declared dataset hash matches the actual expert dataset hash; the dataset contains 243 `simulation_expert` episodes, 248 attempts and 5 rejected attempts, with 168 train seeds (42000–45703), 38 validation seeds (52000–55700) and 37 test seeds (62000–65700). These seed/split identities should be added to future exclusion checks. They improve upstream provenance, but numeric seed ranges still do not prove physical-state disjointness across task or simulator versions.

`EXPERT_BUNDLE_LINEAGE_CHECK_20261015.json` now closes the 49-row bundle-catalog mapping: every catalog ID matches a dataset episode's seed, split and source SHA-256. It also identifies the next missing edge: none of the 49 catalog cache hashes occurs in the F4 dense-cache manifest, so the catalog-to-dense transformation receipt is still unresolved.

`EXPERT_DENSE_CACHE_LINEAGE_CHECK_20261015.json` closes the operative F4 path separately: all 27 dense-cache groups match `FTE_SPLIT.json` by episode ID, split and step count, with 27 corresponding reset seeds (24 train groups and 4 validation groups plus the recorded materialized group). These 27 identities must be excluded from future confirmation pools. This F4 path is distinct from the 49-row bundle catalog path.

## Disposition

- Keep the frozen development result and its input-hash reconciliation valid within scope.
- Keep future confirmation-pool eligibility `UNKNOWN` until an upstream source manifest or an equivalent contract-bound exclusion proof is available.
- Do not infer freshness from a numeric reset gap or from a feature-cache filename.
- Any actual state reconstruction or new reset qualification requires a separate contract and authorization.

No reset, simulation, forward pass, training, teacher query or evaluation was performed.
