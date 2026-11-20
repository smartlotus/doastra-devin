# Same-state action direction changes the outcome on two of three opened roots

A Colab T4 completed the three registered full-horizon reflected continuations. All three started at exactly the original frozen cut. The test delivered six equally displaced actions in the opposite direction from the sibling block, then returned control to the original head. Each run used the same 1,000-control absolute cutoff and simultaneous 15 mm position and 5° yaw criterion. The archived original and sibling rows came from Kaggle 145369822 v1. [Original comparison](../AUDIT_001.json) · [Independent Colab audit](live_20261120/FORMAL_001_INDEPENDENT_AUDIT.json)

| Physical root | Cut | Original | Sibling block | Reflected block |
|---|---:|---:|---:|---:|
| r06 | 126 | Timeout at 1,000 | Success at 412 | Timeout at 1,000 |
| r07 | 132 | Timeout at 1,000 | Success at 258 | Timeout at 1,000 |
| r08 | 156 | Timeout at 1,000 | Success at 294 | Success at 169 |

On all three roots, the reflected block produced lower position and absolute yaw errors after six controls than the untouched block. The reflected r06 and r07 continuations later reached both thresholds at separate times and never met both simultaneously. On r08, the reflected branch first entered the position band at control 160 and reached the joint criterion at 169. Either tested direction rescued this root, with the reflected direction finishing earlier. These outcomes support heterogeneous responses to the two directions. Immediate pose improvement alone did not predict rescue in the three opened cases. [Six-step comparisons](../CPU_PREFIX_REPORT.md)

The reflected branches used 1,755 controls, 87,750 substeps, three restores, 297 native policy queries and 306 total FTE calls including historical parity. All 18 prefix control, image/joint, and integration identities matched the independent CPU comparison. The 778,240-byte private Drive archive passed full-byte SHA-256 readback and an independent raw-action, terminal-predicate, and budget audit. Worker duration including input and environment staging was 958.117 seconds. The original runtime was confirmed absent after release. There were zero optimizer updates, resets or teacher calls.

The pre-outcome pilot retains the reflected fourth arm because one of three reflected cases succeeded. It keeps the fixed-time sibling intervention, unmodified reference, and frequency-matched random-time comparison. The opened-case contrast supplies no estimate of prospective benefit, conditional harm, or efficacy on independent roots. [Registered decision](../NEXT_DECISION_001.md)
