# Editorial revision — 15 October 2026

This separate professional-English revision improves the question-driven introduction and consolidates statistical scope. Original figures and the anonymous numerical archive remain byte-identical; every table value remains unchanged, with confidence intervals formatted consistently in brackets. It adds verified references for spatial-softmax readouts, Group Normalization, and action chunking. The prior prepared manuscript remains unchanged in `../20261013_stage_one_encoder_study/`.

`manuscript.pdf` is the eight-page reading copy; `manuscript.tex` and `source_bundle.zip` provide editable source with the original official class. `anonymous_review_data.zip` provides the unchanged four-script numerical reproduction package. Human factual declarations and actual submission remain deferred.

The user-supplied Gemini PDF informed editorial decisions. Its assessment and specific corrections are in `../../reports/paper_editorial_20261015/COMPARISON.md`. In particular, this revision separates the 20-reset corrective-fine-tuning comparison from the 120-episode residual study, preserves DDIM uncertainty, and avoids claiming that the failure mechanism has been causally identified.

The completed author-side ChatGPT review `stage_one_editorial_comparison_20261015_v1` returned READY_WITH_MINOR_EDITS. Its full answer and local decisions are preserved under `../../webhelp/chatgpt_review/`. Accepted edits distinguish the 13 Holm-adjusted contrasts from two unadjusted references, specify outcome-level archive records, clarify the 15 base-failure opportunities among 40 seed-specific base evaluations, define the contact category, and improve common-cut wording and CI typography. The exact reviewed input is retained in `editorial_history/review_v1_input/`; the review is not misrepresented as having read the subsequently edited input.

Rebuild from the project root with:

```powershell
C:/Users/28389/anaconda3/python.exe -B reports/paper_editorial_20261015/build_revision.py
```

This command writes only this revision and checks that the parent final-artifact hashes still match. Compilation, visual inspection, numerical reproduction, and subsequent author-side web review have separate records. Neither AI review nor these artifact checks imply peer-review acceptance, a new method result, or journal submission.

`FINAL_VERIFICATION.json` binds the final PDF, source, source archive and numeric archive to the completed local checks. Human identities and declarations remain deferred. Later L1 state-qualification diagnostics are separate research and are not inserted into this empirical manuscript.
