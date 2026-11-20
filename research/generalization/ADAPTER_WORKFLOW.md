# L1 verified data and request preparation

This is an offline workflow. It does not execute expert collection, policy training or rollout.
S1 remains complete. Historical-data checks below are engineering evidence for L1 input handling,
not new independent scientific cohorts.

## Import an expert collection

```text
python -B research/generalization/cli.py import-collection --collection runs/campaign_20260906_133552_3b44e6f2/expert_collection --design plans/20260922_long_term_generalization/PILOT_DESIGN.json --cohort legacy_development --purpose historical_development --out reports/NEW_COLLECTION_IMPORT.json
```

The importer binds terminal, gate, dataset, jobs and every attempt receipt; verifies the NPZ source
hashes and existing quality predicate; and retains rejected and surplus attempts. Candidate members
are the first qualified records per cell in `(seed, ID)` order. Validation stays separate. New cohorts
use `--purpose new_cohort` and must lie in the design's collection window. Reusing one collection
under multiple cohort labels is refused by `assemble_catalog()`; historical imports are ineligible.

## Prepare a compatible bundle

```text
python -B research/generalization/cli.py prepare-bundle --collection-receipt reports/NEW_COLLECTION_IMPORT.json --design plans/20260922_long_term_generalization/PILOT_DESIGN.json --directory data/l1/NEW_BUNDLE --out reports/NEW_BUNDLE_RECEIPT.json
```

The adapter rederives state/action normalization from the declared calibration bundle's train caches,
checks image constants, verifies cached bytes/shapes and reuses valid existing caches read-only.
Missing caches are written only into the new destination. The resulting `student-data-v1` bundle can
be loaded by the existing `CachedDataset`. The final observation is not incorrectly paired with an
extra action: training arrays have T frames, and the chunk loader applies its existing padding mask.

## Prepare a training request

```text
python -B research/generalization/cli.py prepare-training --bundle-receipt reports/NEW_BUNDLE_RECEIPT.json --collection-receipt reports/NEW_COLLECTION_IMPORT.json --design plans/20260922_long_term_generalization/PILOT_DESIGN.json --allocation balanced --optimizer-seed 8101 --hours 2 --run-path runs/l1_NEW_TRAINING --out reports/NEW_TRAINING_REQUEST.json
```

The request binds exact training IDs, validation cells, recipe, source evidence, trainer identity and
output path. It declares the **final-step checkpoint**, not the validation-best `terminal.checkpoint`
returned by the historical trainer. `verify_training_request()` rechecks the preparation before use.
The request has `execution_enabled: false`; it is not an executable authorization. Runtime source and
resource freezing, global budget accounting, shared-lock/GPU checks and a real short acceptance run
remain required before an execution adapter may dispatch it.

## Import development outcomes

```text
python -B research/generalization/cli.py import-outcomes --run .runtime/n9_recovery --config configs/n9_recovery_check_dev.json --model act_d24_3101 --out reports/NEW_DEVELOPMENT_OUTCOMES.json
```

Only a registered N9 development configuration/run is accepted. A formal freeze marker, mismatched
window, incomplete condition, invalid raw record or mixed checkpoint identity refuses import. The
`propose` command rederives an imported payload before scoring it; editing a success label is detected.
Old development resets still cannot enter the new pilot window merely because the input is verified.

## Prepare bounded initial collection requests

```text
python -B research/generalization/cli.py prepare-collection --design plans/20260922_long_term_generalization/PILOT_DESIGN.json --cohort cohort_01 --hours 5 --out reports/NEW_COLLECTION_REQUEST.json
```

For the current design this specifies 54 train attempts and 10 validation attempts per cohort, with
distinct cohort windows. Five hours bounds the 64 attempts' individual maximum reservations; it does
not prove the entire research programme fits its proposed aggregate cap. Candidate quotas must still
be checked after collection; the historical collector's minimum-per-cell PASS is insufficient by itself.
The three prepared requests do not start or authorize 192 new attempts.

All outputs are write-once. New destinations avoid modifying historical evidence. The CLI has no
execution dispatcher; calling existing runtime functions outside their control contract is not a
supported shortcut.
