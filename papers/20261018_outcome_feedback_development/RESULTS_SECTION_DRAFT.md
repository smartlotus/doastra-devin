# Development results: outcome-trained feedback refinement

**Draft results section based on the completed development campaign. This is not a complete method paper or evidence of independent validation.** The delivered short01 V2 manuscript is unchanged.

## Complete-task outcome

Both residual learners completed their registered training schedule. The final deterministic policies were evaluated alongside the frozen base on the same 20 previously opened development roots. All 60 evaluation units were valid. The base completed 11 tasks, whereas both residual policies completed five.

| Comparison | Base or reference successes | Candidate successes | Rescues / losses | Difference | Pointwise paired 95% interval |
|---|---:|---:|---:|---:|---|
| Fresh joints versus frozen base | 11/20 | 5/20 | 1 / 7 | −30 pp | [−55, −5] pp |
| Held joints versus frozen base | 11/20 | 5/20 | 2 / 8 | −30 pp | [−55, 0] pp |
| Fresh versus held joints | 5/20 | 5/20 | 4 / 4 | 0 pp | [−30, 30] pp |

The intervals are descriptive paired root-bootstrap intervals under the fixed development protocol. They do not provide an independent confirmation test or replication across training seeds. Neither residual met the prospective gain and retention screen. The fresh-versus-held comparison remains unresolved; identical success counts do not establish equivalent policies, as their four rescues and four losses show.

## Training exposure and exclusions

Each arm retained all 128 registered training attempts. Reset 2710181029 was already successful at initialization in both arms; it generated no controls or updates and was not replaced. Thus each arm supplied 127 valid training episodes. The fresh learner generated 89,931 real controls and completed 21,459 SAC update bundles; the held learner generated 98,379 controls and completed 23,571 bundles. Their corresponding visual-query counts were 15,036 and 16,444. Equal schedules and upper budgets did not produce equal realized exposure because the independently interacting policies induced different trajectories and episode lengths.

The learners achieved 43 and 39 exploratory training successes, respectively. These nonstationary outcomes did not predict a final improvement over the base. They must not be interpreted as the success rate of either final deterministic endpoint. No earlier checkpoint was selected, and no update count, action bound, entropy coefficient, reward or training reset was changed after inspecting outcomes.

## Resources and verification

Worker activity comprised 47.524 seconds of preparation, 5,774.924 seconds of training, 285.419 seconds of final evaluation and 10.850 seconds of the original saved-data audit. Including the external report and additional archive checks, the campaign accounted for 6,133.866 seconds under its prospective 14,400-second aggregate limit. Earlier preparation and resource-study costs of 154.354 seconds remain separately retained. The new allowance did not revise either preceding resource-screen failure.

The full archive contained 230,753 applied transitions across training and evaluation. Independent reconstruction checked physical commands, both joint-history inputs, current and next transition joints, query indices, native position and yaw errors, success/deadline masks, and the hashes of all 1,692 stored RGB frames. All 279 frozen source/input identities and recorded counters matched. The archive occupied approximately 341.5 MiB. Since only a subset of RGB frames was retained, these checks do not reconstruct every original neural inference from pixels. No fresh-process deployment latency or memory measurement was performed for the final residual actors.

## Interpretation and scope

This experiment provides a complete negative development result for one bounded sparse-reward residual-SAC recipe on a fixed task-trained visual interface. Direct task-outcome optimization did not preserve the frozen base's complete-task capability under this recipe. Allowing current joint feedback between visual queries did not establish an additional gain over holding that joint block fixed.

These outcomes do not isolate the underlying cause. Exploration-induced distribution shift, delayed sparse reward, partial observability, optimization and the fixed residual parameterization remain competing explanations. In particular, joint measurements need not reveal the object's contact dynamics. The result neither proves that the visual encoder discarded required information nor rejects residual reinforcement learning as a method family.

Residual policy refinement and per-step feedback are established prior art, as discussed in [ResiP](https://arxiv.org/html/2407.16677v2), [Policy Decorator](https://arxiv.org/html/2412.13630v1) and [Residual Off-Policy RL for Finetuning Behavior Cloning Policies](https://arxiv.org/html/2509.19301v2). This campaign was a capability baseline and an information ablation. Its unsuccessful development screen supplies no basis to launch independent confirmation or claim a novel effective method. The exact recipe is closed; any future study must state a distinct, falsifiable question and preserve the present negative outcomes and costs.

Evidence: `reports/first_outcome_campaign_20261018/RESULT_REPORT.md`, `ALL_PAIRED_ROOTS.csv`, `ALL_TRAINING_ATTEMPTS.csv`, `FINAL_ARCHIVE_AUDIT.json`; immutable run result `runs/first_outcome_campaign_20261018/RESULT.json` (SHA-256 `1a312317c36307d174e3368022c08ea1ce89aefd20542b8fca9adb9939f7599c`).
