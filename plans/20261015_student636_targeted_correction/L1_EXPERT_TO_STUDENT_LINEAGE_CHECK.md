# Expert dataset to Student636 lineage check — 2026-10-15

## Question

Does the project-local `simulation_expert` dataset provide a complete, auditable source chain for the dense cache, action statistics, and frozen Student636 endpoints?

## Evidence already established

| Link | Evidence | Status |
|---|---|---|
| `dataset.json` → `bundle.json` | Dataset SHA-256 equals the bundle-declared hash `786e7c7503210df15e4821220932ea91a7a79a08adcb7cf473b03d983daa178e` | PASS within project metadata |
| Expert dataset identity | 243 accepted episodes, 248 attempts, 5 rejected; source `simulation_expert` | PASS as dataset metadata |
| Dataset split identities | 168 train, 38 validation, 37 test episodes with recorded seed/path entries | PASS as dataset metadata |
| Frozen Student636 inputs | 303 project-relative contract `input_files` and `sources` hashes match | PASS for file integrity |
| Dense cache | Train/validation group counts, steps, feature-file hashes and split hash are recorded | PASS for cache integrity |
| Action statistics | Train-split source and 24 teacher episodes are recorded | PASS for receipt metadata |

## Broken or incomplete links

### Dataset to bundle catalog

The bundle exposes 49 catalog records, 40 train IDs and 5 validation IDs, while the source dataset has 243 accepted episodes. The current row-level check maps all 49 catalog IDs to dataset episodes with matching seed, split and source SHA-256. The selection from the remaining accepted episodes is still not explained by this mapping.

### Bundle/dataset to dense cache

The catalog cache hashes do not occur in the F4 dense-cache manifest. This confirms that there is an unrecorded transformation or cache layer between the bundle catalog and the dense cache. The dense-cache manifest records feature groups and hashes, but does not carry the original episode IDs, reset IDs, physical initial-state summaries or a source-run map. Filename hashes alone cannot establish the physical-state lineage.

An additional source path is now closed for the actual F4 cache: `runs/fte_bridge_20261007/FTE_SPLIT.json` maps all 27 dense-cache groups by episode ID, split and step count, and supplies the corresponding reset seeds (24 train groups and 4 validation groups plus the recorded materialized group). This is the operative F4 split-to-cache lineage; the earlier 49-row bundle catalog is a different cache layer and should not be conflated with it.

### Dense cache/action statistics to Student636 training endpoints

The frozen contract binds the cache, action stats and checkpoint hashes, but the current local evidence does not prove which original expert episodes produced every dense group or all 24 action-stat episodes used upstream of the frozen endpoints.

The action-stat scope is now clarified in `EXPERT_ACTION_STATS_LINEAGE_CHECK_20261015.json`: one train-split `ActionStats` object is applied to all 24 `FTE_SPLIT` train entries by `dense_cache.py`; one 10-step train entry (`reset_seed=46015`) yields no legal horizon-6 group, so 23 train dense groups are materialized. The aggregate still has no per-episode contribution IDs.

### Rejected attempts

Five rejected attempts are counted. Their actual reset identity and whether each state was materialized or only rejected before execution remain unresolved.

## Scientific disposition

The current evidence supports input integrity and a bounded project-local provenance chain. It does not certify Level A strict historical non-overlap for a future confirmation pool. Keep Level A `UNKNOWN`; continue preparing a Level B prospective pool with an explicitly narrower claim.

## Smallest useful next read-only evidence

1. Match the 49 bundle catalog entries to exact dataset episode IDs and split/source rows.
2. Match the 24 action-stat episodes to exact source episode IDs.
3. Identify any available cache-generation receipt that maps dense groups to source episodes.
4. Classify the five rejected attempts as materialized/attempted versus rejected before state creation.
5. Record what remains unavailable; do not infer missing lineage from hashes or filename order.

No model, simulator, reset or training action is authorized by this document.
