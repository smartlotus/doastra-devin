# Stage-one empirical manuscript

**Title:** Task-Trained Visual Encoders for Compact Visuomotor Control: A Paired Capability--Cost Study.

`manuscript.pdf` is the eight-page anonymous English reading/submission-preparation copy; `manuscript.tex` is editable. The expanded earlier manuscript remains in `papers/20261008_task_representation/submission_ral/revision_20261012`. This stage-one paper is distinct from the project's previously completed S1 manuscript and from later novel-method research.

## Evidence

The primary/supplement comparison contains 1,300 episodes from 13 policy instances sharing 100 physical resets. The original 800 episodes are supplemented by 100 DDIM25, 200 frozen-R3M and 200 same-graph untrained-encoder episodes. Training/data/sampler alignment and raw receipts were audited. Trained FTE achieves 50/100 and 41/100; the fixed same-graph untrained encoder achieves 4/100 and 10/100. Trained-minus-untrained differences are +46 pp [36,56] and +31 pp [21,41], with a separate two-test Holm family. These intervals condition on fixed endpoints and one untrained encoder realization; this is not independent confirmation or a population estimate over encoder initializations.

The manuscript retains adverse recovery and fitting results. Separate 36 known-state continuations, 120 prospective residual-edit outcomes and three common-cut branches are not pooled into the 1,300 denominator. Eleven policy instances have actual timing measurements; the two untrained controls have no invented timings. Teacher historical pretraining data/cost remain unknown, and not every serving image is retained.

## Prepared delivery

- `manuscript.pdf` and `manuscript.tex`: complete manuscript and editable source.
- `source_bundle.zip`: manuscript, official class, referenced figures/tables and source instructions.
- `anonymous_review_data.zip`: numerical evidence and four standalone reproduction scripts, with no models, credentials or private repository access requirement.
- `REVIEW_PACKAGE_AUDIT.json`: exact archive/source audit binding and numerical reproduction scope.
- `VISUAL_REVIEW.json`: all eight inspected pages bound to the precise PDF and render hashes.
- `FINAL_VERIFICATION.json`: final artifact, numerical, table, font, anonymity and source-bundle checks.
- `SCIENTIFIC_ASSESSMENT.md`, `SUBMISSION_GUIDE.md`, `COVER_LETTER_DRAFT.md`: contribution assessment and preparation handoff.

This is a local preparation package. No journal submission or public release has occurred. Human author identities, affiliations, funding, conflicts and ownership declarations remain intentionally deferred.

## Rebuild and reproduce

With Tectonic 0.17.0 (or a compatible local LaTeX installation), compile `manuscript.tex` alongside its included assets. On the project host, regeneration is:

```powershell
C:/Users/28389/anaconda3/python.exe -B reports/paper_encoder_control_20261013/audit_completed.py
C:/Users/28389/anaconda3/python.exe -B papers/20261008_task_representation/submission_ral/revision_20261012/export_stage_one_data.py
C:/Users/28389/anaconda3/python.exe -B papers/20261008_task_representation/submission_ral/revision_20261012/build_stage_one.py --tectonic tmp/paper_toolchain/tectonic/tectonic.exe
```

For reviewer numerical reproduction, extract `anonymous_review_data.zip`, enter `review_data`, and run `python reproduce_statistics.py` with Python/NumPy. Run `reproduce_development.py`, `reproduce_fresh.py` and `reproduce_shared_cut.py` for the separate recovery studies. These are numerical calculations on supplied evidence, not a new experiment, model-training rerun or full simulator replication.

After any manuscript or data edit, regenerate the PDF and renew affected visual/verification receipts. Do not reuse this closeout to certify another PDF or a future novel-method paper.

## Completed web-review revision

The full author-side ChatGPT review v4 and focused follow-up v5 are preserved under `webhelp/chatgpt_review`, with complete answers, source links, input fingerprints and local decisions. The current article adds the checked Diffusion Policy journal-version precedent, clarifies conditional effects and four statistical families, and fixes bibliography punctuation/order. It still has eight pages; all numerical evidence and original tables are unchanged. The final local verification actually reruns the four archived numerical scripts and checks 14 reference entries and the exact source package. Human factual declarations remain deferred; no submission or acceptance is claimed.

The same Chrome connection and model were retained. Event-driven completion and the bounded fallback are documented in `webhelp/chatgpt_review/WAITING_MECHANISM_20261013.md`; live v5 completion arrived after 138,095 ms with no intermediate progress polling. This browser-workflow result is separate from research efficacy.
