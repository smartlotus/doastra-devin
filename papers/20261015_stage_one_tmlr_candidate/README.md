# TMLR-format stage-one candidate

This separate anonymous English manuscript is the preferred **submission-preparation candidate** following the completed author-side venue-fit review. No venue commitment, public upload, journal submission or peer-review decision has occurred. The official template's standard under-review header is preparation styling, not evidence of an actual submission.

The current PDF has13 single-column pages. Its scientific evidence is the verified eight-page IEEE manuscript in `../20261015_stage_one_editorial_revision/`, with one bounded final Introduction paragraph explaining the reader-facing lessons. All numerical tables, figure assets,17 reference-entry texts and the anonymous numerical archive retain their original bytes. Citation presentation changes to natbib author–year labels with alphabetical references. The official style files are unchanged at the commit recorded in `TEMPLATE_PROVENANCE.json`.

## Files

- `manuscript.pdf`: anonymous reading copy.
- `manuscript.tex` and `source_bundle.zip`: editable TMLR-format source and required assets.
- `anonymous_review_data.zip`: unchanged numerical reproduction data and four scripts; outcome-level records, not a complete simulator/model distribution or all1,300 raw trajectory NPZ files.
- `SOURCE_README.md`: standalone source compilation.
- `COVER_LETTER_DRAFT.md`: editor-facing scientific description; human declarations deferred.
- `BUILD_RECEIPT.json`: exact conversion scope, source/PDF identities and rendered-page hashes. Its pending state records the build phase; final validation is recorded separately.

The venue-fit review read the final IEEE text and supporting tables. A separate limited review concerns only the exact new Introduction paragraph and presentation changes, not a fresh full-PDF or numerical review. Neither author-side AI review establishes independent peer review, acceptance, new-method effectiveness or scientific replication.

Author identities, author consent, originality/exclusive-submission declarations, conflicts, funding, release rights, OpenReview eligibility and acceptance of the public-review/licensing model remain factual author decisions. They are deliberately not filled in. Later L1 recovery-learning results remain separate from this paper.

Rebuild from the project root with the existing project-local TeX toolchain:

```powershell
C:/Users/28389/anaconda3/python.exe -B reports/paper_editorial_20261015/build_tmlr_candidate.py
```

This preserves the parent IEEE package, checks the exact permitted content changes and uses the unchanged numeric archive. A new build requires its own relevant layout/identity checks before reuse.
