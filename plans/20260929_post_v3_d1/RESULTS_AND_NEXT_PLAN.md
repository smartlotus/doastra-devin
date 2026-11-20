# Post-V3 and D1 Research Decision and Execution Plan

Snapshot: 2026-09-29 evening, after V3 completion at 19:48 China time. This is a planning review, not a launch authorization. Recheck exact receipts at takeover. Relative paths below are project-root-relative unless linked.

## Decision

Corrected PushT V3 has completed its six training jobs and 30 evaluation cells. Its observed shifted success improvement is positive but below the frozen five-percentage-point investment threshold. Close its scientific analysis before considering another candidate. Do not start independent confirmation of this candidate.

CubePlace D1 pool2 delivered three policies but missed its primary gate. Pool1 has two delivered policies and unresolved technical attrition; it is not a complete negative pool. Reconcile its records and diagnose existing trajectories offline. Do not automatically resume partial training, launch pool3, or describe the two pools as independent data cohorts.

The immediate assignments are [PushT result closure](PUSHT_NEXT_TASK.md) and [CubePlace evidence closure](CUBEPLACE_NEXT_TASK.md). Afterwards use [the conditional Stage06 design task](STAGE06_DECISION_TASK.md). Stage06 means choosing a justified next question or stopping a candidate; it does not mean automatically running a larger experiment.

## Verified PushT observations

Run: `runs/l1_visual_shift_80de56e3de9b`; digest `80de56e3de9b7afb4ecbdf94dc5f34bc21018fa6da9eacdcff2ccd817e793752`.

State records COMPLETE. Six final-step policies reached 5,000 updates. Thirty evaluation gates report PASS. The review counted 3,000 episode records, 2,980 eligible records, and 100 distinct reset identifiers per cell; episode counts and success totals matched cell gates. This review did not freshly certify every trajectory hash or the full cumulative cost ledger. Final analysis must close those remaining checks.

C is the control; T is training-time visual-shift augmentation. Rates are macro-averaged over conditions within seed and then over three seed pairs, not pooled across all episodes.

| Seed pair | C home | T home | C shifted | T shifted | Shifted gain (pp) | Home gain (pp) |
|---|---:|---:|---:|---:|---:|---:|
|4407|28.2828%|39.3939%|20.4545%|24.7475%|4.2929|11.1111|
|4408|35.3535%|43.4343%|19.6970%|21.9697%|2.2727|8.0808|
|4409|32.0000%|42.0000%|25.2500%|25.7500%|0.5000|10.0000|
|Macro mean|31.8788%|41.6094%|21.8005%|24.1557%|2.3552|9.7306|

Reconciliation counts, ordered home / x−20 / x+20 / y−20 / y+20:

| Seed | Eligible per cell | C successes | T successes |
|---|---:|---|---|
|4407|99|28 / 30 / 17 / 13 / 21|39 / 24 / 22 / 22 / 30|
|4408|99|35 / 25 / 12 / 18 / 23|43 / 26 / 17 / 16 / 28|
|4409|100|32 / 33 / 24 / 15 / 29|42 / 27 / 30 / 19 / 27|

The frozen mean shifted-gain screen (at least +5 pp) fails. The positive-seed screen passes (3/3), and observed mean home retention passes. Subject to remaining technical and cost admissibility checks, the existing analysis logic yields `NOT_WORTH_REPLICATION_AT_THIS_BUDGET`. If admissibility fails, report its technical verdict separately; do not conceal the observed threshold miss.

This is an investment decision, not proof of zero benefit. The larger home gain cannot replace the registered shifted endpoint. Home gains exceed shifted gains in every seed; this is a useful descriptive clue, not a demonstrated mechanism. Direction-specific effects vary, so a claim of uniform spatial robustness is unsupported.

The sum of direct terminal training durations is about 2.65 hours and evaluation durations about 4.73 hours, totaling 7.38 hours. This is a receipt subtotal, not a certified all-attempt campaign cost. Reconcile retries, prefixes and the frozen 24-hour accounting rule before final budget acceptance.

The pilot uses one historical demonstration pool and three optimizer seed pairs. Three thousand rollouts are not three thousand independent learning replications. Do not claim independent-cohort effectiveness, a new architecture, cross-task transfer, or superiority of ACT over Diffusion from this ACT-only pilot.

Preserve V1 as retired efficacy evidence and earlier failed V3 identity `554a84961a4d` as a technical failure. Neither is a valid additional treatment/control replicate of the corrected run.

## Verified CubePlace observations

Sources: `extensions/manipulation_lab/reports/d1_deepline_20260928/d1_pool1/DECISION_LOG.json`, the corresponding pool2 log, per-policy training receipts, and home episode records under `extensions/manipulation_lab/runs/evaluation/`.

| Pool | Delivered policies | Home successes per delivered policy | Primary gate | Interpretation |
|---|---|---|---|---|
|1|881011, 881021|0/4, 0/4|No demonstrated pass; technical incompleteness remains|Do not label a fully executed negative pool|
|2|882011, 882031, 882051|1/4, 0/4, 0/4|1/3 home-positive policies, below 2/3|Observed negative gate outcome|

Pool2 has one successful episode out of twelve. This episode rate is different from the primary fraction of delivered policies with at least one home success. All three delivered pool2 policies pass the recorded dx diagnostic. Diagnostic passage therefore does not guarantee home success in these observations; it does not establish that the diagnostic has no value.

Pool1 has checkpoint/report discrepancies: 881001 latest step1,500 versus report1,000; 881031 stops at1,000 despite screen acceptance; 881051 latest step9,250 versus report1,000. Seed881041 was scientifically screened out. Preserve these distinctions. The pool1 log also retains pending diagnoses despite later repair notes; inspect the actual diagnosis receipts rather than treating the stale log as current truth.

Both pools use `datasets/m1_research_20260925_001` and home resets880300–880303. They are optimizer-seed groups with reused development evaluation, not independent demonstration collections or untouched confirmation cohorts. The planned conjunction requires both pools to pass; pool2's valid failure prevents that conjunction even if pool1 were completed. Additional pool1 GPU work is not automatically justified merely to finish a checklist.

## Stage map after this review

| Stage | Current interpretation | Next action |
|---|---|---|
|01|Contract audit delivered|Preserve; do not rerun unrelated history|
|02|Corrected V3 executed successfully at job/cell level|Close remaining result admissibility checks|
|03|Real execution complete; formal scientific closure pending|Run offline analysis and record frozen decision|
|04|Repairs enabled D1 progress; residual error/stale-state evidence remains|Reconcile scoped defects; no blanket repair-complete claim|
|05|Pool2 result available; pool1 technically incomplete|Offline candidate accounting and failure localization|
|06|Conditional decision/design stage|No confirmation launch; at most one justified new hypothesis per task|
|07|Available for accepted terminal results, including negative gates|Produce a bounded L1 evidence report; keep S1 separate|

Thus “01–05 have all run” is understandable operationally, but is not equivalent to “all five scientific acceptance gates passed.” Do not rerun completed work; finish the missing analytical deliverables.

## Research direction and decision value

The long-term goal remains an effective, reproducible spatial-generalization method. These trials narrow the search: visual jitter shows a small conditional improvement but not the prespecified investment-sized gain; CubePlace screening has not established reliable nominal task competence. Neither result warrants a broad claim that spatial generalization is solved or impossible.

PushT next needs a discriminating explanation for the limited shifted benefit before another expensive method study. CubePlace first needs evidence about where nominal task execution breaks before a spatial-generalization campaign. They need different next experiments, not matching stage numbers.

Close the current candidates, retain reproducible empirical results, then decide whether one next study changes a meaningful decision. Avoid repeated pilot extensions, seed replacement, threshold relaxation, or generating plans that automatically queue more plans. S1 remains a completed scientific draft, not a published paper; this L1 review does not reopen S1 or establish a publishable novel method by itself.
