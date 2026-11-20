# Stage-one scientific assessment

## Article and contribution

This is a completed empirical study of a concrete deployment choice: retain an existing task teacher's visual conditioning, replace its iterative action generator with a compact deterministic head, and measure the resulting capability and cost. It now contains a same-graph visual-weight intervention, an accelerated DDIM25 teacher, a frozen robot-oriented representation recipe, paired reset uncertainty and reproducible numerical evidence. It claims neither a new distillation algorithm nor a validated generalization/recovery method.

## Claim-by-claim assessment

| Claim | Evidence and supported scope |
|---|---|
| Both retained FTE heads outperform the tested same-additional-data ImageNet BC recipes | Original 800-episode audit, four positive paired contrasts, pointwise intervals and original four-test Holm family. Complete recipes differ in readout/preprocessing/prior resources. |
| Complete inherited visual weights add capability over a fixed untrained realization in the same graph | Two fixed 3,000-update controls, unchanged labels/window order/joints/action coordinates and endpoint sampler alignment; 200 raw-audited episodes; +46 [36,56] and +31 [21,41] pp. One untrained encoder realization, two retained heads, inspected retained pool. No generic-versus-task-pretraining or individual-layer attribution. |
| Smaller/faster generation incurs a capability deficit | Encoder-inclusive parameter counts, 11 actual synchronized timing records, cold/loading peaks and paired outcomes. FTE is 83--88 times faster than DDIM25 generation but 24--33 pp lower in success. Rendering/physical execution/energy and whole-training cost are excluded. |
| The specific frozen-R3M GAP recipe does not close the deficit | Both fixed endpoints/all 200 outcomes remain visible at 3/100 and 5/100. This is not a rejection of R3M generally or a matched-readout pretraining comparison. |
| Offline fitting/local recovery do not establish full-reset benefit | Both 1,000-update correction arms achieve 10/20 despite lower correction MAE; the later prospective 120-episode residual comparison rescues no base failure; the controlled three-branch cut shows local first-command harm. Selected cases and later heads remain separate from P1. |
| Numerical results are reproducible from the anonymous supplied data | Four actual archived scripts run in isolation without cached outputs; 1,300 outcomes, 15 contrasts, four separate Holm families, 11 timings and supplied correction predictions reconcile with source audits. This is not independent scientific replication or a full pixel/model/simulator rerun. |

## Residual limitations and venue relevance

The study covers one custom SO100 planar simulation and home states. It does not demonstrate physical-robot performance, spatial out-of-distribution generalization or cross-task transfer. Original teacher pretraining data/cost and full serving image records remain incomplete; these unknowns are disclosed rather than filled in. Two heads and one untrained encoder do not measure population-level training variability. Later retained-pool supplements do not create untouched confirmation evidence.

The controlled weight comparison closes the most immediate attribution gap for this paper's bounded question. Existing representation reuse and fast generative-policy literature are explicitly discussed; their reported cross-task performance is not imported as a local baseline. The manuscript's coherent contribution is a conditional empirical finding and deployment tradeoff. RA-L editors may still consider its single-task scope or incremental contribution insufficient. That editorial judgment and acceptance cannot be certified by a local formatting or data audit.

The manuscript is scientifically reviewable as a stage-one empirical article, with complete methods, adverse results, uncertainty and limitations. This assessment is by the executing agent; it is not a claim of independent peer review. Technical/numerical/visual readiness is recorded separately in the final verification receipt. Human factual declarations are deferred by user instruction. No public release or actual submission is authorized by this assessment.

The archived full ChatGPT-web review v4 independently read the 18 permitted text/table inputs and checked primary literature. It found the two governing conclusions supportable at their stated fixed-endpoint, single-task scope and identified no contradiction between supplied tables and summary statistics. It did not execute numerical scripts, inspect the PDF or audit raw trajectories. Local verification and that assistance remain separate. Accepted edits make the inspected-pool and multiplicity limits more prominent and acknowledge the expanded Diffusion Policy journal article's visual-encoder ablation. No extra experiment is needed to assert these existing qualified conclusions; broader source-pretraining or population/generalization claims would require new evidence and are omitted. Single-task breadth and incremental contribution remain real RA-L adequacy risks.

## Subsequent method paper

Continue method research in its own current project plan/run. The stage-one data and original negative studies remain fixed. A new-method article requires its own mechanism, meaningful difference from closest methods, appropriate independent confirmation and an overlap statement. Do not promote a promising development diagnostic or a reused-pool gain into a validated novel method, and do not keep adding unrelated exploratory studies to this closed empirical paper.
