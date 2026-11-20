# F4 execution aligned learning pilot

## Why this stage follows F3

F3 established a deployment-side fact: temporal aggregation recovers H6 point-estimate success at both fixed models, while the single-lane H1 arm loses 37.5 percentage points. TE costs roughly six times the queries of H6. F2 and F3 therefore point to preserving executable plan information, not querying newer observations more often.

F4 asks a new learning question: can an execution-aligned action target make a compact student retain that information when deployed with ordinary H6 queue following? It does not call TE a new method and does not use the F3 development result as an independent confirmation.

## Two-arm contract

`uniform_dense` and `execution_aligned` use the same 24 teacher training trajectories, four validation trajectories, frozen conditioning features, six-action output, two seeds, update count, batch, optimizer and fixed endpoint. The only arm difference is the execution-aligned loss term. Dense groups are generated for target t with six contexts t−5…t and six real future actions per context. The aligned prediction from context i is lane 5−i, so all six predictions target the same physical action time.

```text
L_sup = mean SmoothL1(P_context,lane, real_action_at_context+lane)
weights = softmax(-0.01 * [5,4,3,2,1,0])
A_hat_t = sum_i weights[i] * P_(t-5+i)[5-i]
L_exec = SmoothL1(A_hat_t, real_action_t)
uniform: L = L_sup
candidate: L = (L_sup + L_exec) / 2
```

The candidate does not force all predictions to be identical. It supervises their common execution-time action against the recorded action. This avoids turning temporal consistency into a constant-action objective.

## Data and evaluation

Dense cache extraction uses the original real RGB/conditioning path and train/validation split. It rejects cross-episode groups, pseudo terminal labels and incomplete six-action windows. Cache identity includes every source and split hash. New development states are disjoint from G2, F1/F2 and F3 pools. The evaluation uses four trained model arms (two seeds × two losses) in H6 and TE, plus two old FTE H6 references: 200 episodes, paired by identical physical initial states.

Primary decision: candidate H6 minus uniform H6, per seed. Secondary: candidate H6 minus old FTE H6, per seed. TE is reported as a deployment-cost comparison. No checkpoint selection by evaluation score, no extra seeds, no sample expansion and no automatic downstream run.

## Stopping rules

- Technical failure: preserve the exact run and inputs, do not count it as policy failure, and repair through an append-only verified revision.
- Candidate improves both seeds in H6: prepare, but do not automatically launch, a new independent confirmation contract.
- Candidate only helps TE: report the cost dependency and stop this low-query objective.
- Candidate does not beat uniform dense control: close F4 and retain the negative result.

## Entrypoints and current state

Preparation code is in `research/f4_learning/`, contract in `plans/20261010_f4_learning/CONTRACT.json`, and read-only preparation/status entry in `operations/f4_learning/entry.ps1`. `准备F4执行对齐学习试点.bat` materializes the contract. `发车F4执行对齐学习试点.bat` is deliberately a hold message until the execution contract and budget receive a separate launch instruction. Current state is `PREPARED_NOT_LAUNCHED`; no F4 training or GPU cache extraction has run.
