# ACT final descriptive results

All 382 executable units of the original 384-unit contract have been accepted after a full original-evidence rehash. The two original UNKNOWN units remain UNKNOWN and were not replayed. No known units remain unexecuted.

**Registered confirmation is unavailable: it requires all 384 valid outcomes.** The following counts and fractions are descriptive. No confirmatory intervals or hypothesis-test claims are produced.

Accepted outcomes: {"FAILURE": 231, "SUCCESS": 151}.

| Group | Registered | Accepted | Success | Failure | Invalid initial | UNKNOWN |
|---|---:|---:|---:|---:|---:|---:|
| model:24_7101 | 96 | 94 | 26 | 68 | 0 | 2 |
| model:96_7101 | 96 | 96 | 48 | 48 | 0 | 0 |
| model:24_7102 | 96 | 96 | 30 | 66 | 0 | 0 |
| model:96_7102 | 96 | 96 | 47 | 49 | 0 | 0 |
| condition:home | 192 | 190 | 76 | 114 | 0 | 2 |
| condition:target_x_p030 | 192 | 192 | 75 | 117 | 0 | 0 |
| model_condition:24_7101/home | 48 | 46 | 13 | 33 | 0 | 2 |
| model_condition:96_7101/home | 48 | 48 | 25 | 23 | 0 | 0 |
| model_condition:24_7102/home | 48 | 48 | 17 | 31 | 0 | 0 |
| model_condition:96_7102/home | 48 | 48 | 21 | 27 | 0 | 0 |
| model_condition:24_7101/target_x_p030 | 48 | 48 | 13 | 35 | 0 | 0 |
| model_condition:96_7101/target_x_p030 | 48 | 48 | 23 | 25 | 0 | 0 |
| model_condition:24_7102/target_x_p030 | 48 | 48 | 13 | 35 | 0 | 0 |
| model_condition:96_7102/target_x_p030 | 48 | 48 | 26 | 22 | 0 | 0 |

## Recorded costs and evidence limits

Native formal episode costs from ACT029 onward: `{"controls": 217772, "neural_queries": 36420, "physics_steps": 10888600}`.
Known cumulative qualification queries through ACT062: 188. These are separate from formal episode queries.

CSV controls are the exact recorded result steps. Physics and query counts are copied from recorded counters. Empty cells mean unavailable; missing queries are never estimated from the serving prefix. The JSON records totals, the number of contributing episodes, and every missing counter ID.

Historical accepted episodes without retained trajectories: 2036103200/home/96_7101, 2036103200/home/24_7102, 2036103200/home/96_7102, 2036103200/target_x_p030/24_7101, 2036103200/target_x_p030/96_7101, 2036103200/target_x_p030/24_7102, 2036103200/target_x_p030/96_7102. Their original outcomes and available exact counters are retained; trajectory mechanisms cannot be reconstructed for them.

## Frozen experimental controls

```json
{
  "incomplete_policy": "No confirmatory interval with UNKNOWN,NOT_RUN,INVALID_INITIAL,missing,duplicate or foreign rows; preserve384 denominator",
  "max_controls": 1000,
  "metric_scope": "Pose-reaching success; does not claim ten-control sustained placement. Expert hold10 remains a data qualification criterion.",
  "paired_initial_state": "Identical native snapshot AND camera pixels within root/condition across four models",
  "primary_contrast": "target_x_p030 success: mean over two registered optimization seeds of 96 minus24, then mean over48roots",
  "secondary_contrasts": [
    "home:96minus24",
    "dose contrast on shift minus dose contrast on home"
  ],
  "serving": {
    "chunk_size": 16,
    "executed_prefix": 6,
    "model_eval_mode": true,
    "temporal_ensemble": false
  },
  "statistical_unit": "root",
  "success_rule": "FIRST_POSE_REACH_DXY_LE015_YAW_LE5",
  "training_seed_scope": "Conditional on registered seeds7101 and7102; not population-level training-seed uncertainty"
}
```

The CSV follows the original contract order and includes both UNKNOWN rows. The JSON embeds the byte-proof audit and terminal provider identities. This delivery establishes executable-queue completion and descriptive behavior only; it does not establish a new method, causal mechanism, registered confirmation, or population-level training-seed generalization.

## Cloud verification of historical originals

The complete original output inventories for ACT043, ACT044, ACT045, ACT046, ACT047, ACT048, ACT049, ACT050, ACT051, ACT052, ACT053, ACT054 were rehashed in a private Kaggle CPU runtime. The compact audit binds their original provider versions, accepted manifests, native results and trajectory hashes. The summary JSON retains the audit identity and receipt proofs.
