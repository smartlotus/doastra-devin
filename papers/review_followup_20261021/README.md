# PAPER-02: internal S1 clarification revision

This English internal draft follows the PAPER-01 claim/evidence review and R0's decision to prioritize S1 as the primary capability–cost manuscript. It preserves both existing manuscript directories. It adds no experiment, model outcome or new method claim. No venue, author identity, submission or publication is assigned.

## Read and review

- `main.pdf`: the compiled revision, after its own build and visual acceptance.
- `main.tex` includes `manuscript.tex`; the supplied class, table sources and five figure PDFs are copied byte-for-byte from S1.
- `REVISION_CHANGE_MAP.csv` and `REVISION.diff`: every text change and its reason.
- `SOURCE_MANIFEST.json`: original S1/L1 file fingerprints, copied assets and PAPER-01 inputs.
- `SOURCE_PROVENANCE_ORIGINAL.md`: the exact inherited source-provenance statement, including the transparent V1 reconstruction from the trusted 15 October source. The exact editable source of the selected optimized 17 October PDF was unavailable. This revision does not claim to recover that source.
- `BUILD_RECEIPT.json`, `VISUAL_ACCEPTANCE.json` and `FINAL_ACCEPTANCE.json`: distinct build, observed page inspection and final source/evidence checks. An older PDF's visual acceptance does not transfer to this revision.

The five mapped changes identify the draft as internal, clarify fixed-seed ACT endpoints and shared-root denominators, narrow the ACT hardware-provenance wording, and disclose the companion's shared evidence and the inherited reconstruction. Original results, tables, figures, confidence intervals, Holm conclusions, family definitions and references remain unchanged. No F3/F4/Step4 narrative or unfinished R2/MIX/SmolVLA/pi0 score is added.

## Shared evidence and companion scope

The preserved S1 source is `../20261017_fte_paper_v2_act/`. Its anonymous numerical archive remains there; it is not copied or reexecuted by this editorial task. The preserved companion is `../20261019_capability_envelope_resource_study_v1/`. It contributes spatial-scan and teacher-screen analyses, with development-root and validity limitations recorded in PAPER-01. Its retained home-state outcomes, ACT contrasts and resource records overlap S1 and count once. Distinct analyses and a second manuscript are not independent replication.

The claim map, overlap analysis and editorial decisions are in `../../reports/project_realignment_20261021/evidence_digest/paper_review/`. Those records recommend one primary manuscript plus a linked diagnostic supplement/report. The companion is preserved intact; this task does not rewrite it or silently merge its analyses into a larger new-results paper.

## Build and limits

Run `python -X utf8 -B papers/review_followup_20261021/build_revision.py` from the repository root. It uses the existing project-local Tectonic engine and cached TeX resources, then PyMuPDF for CPU page rendering. No global environment installation, GPU or simulator is used. Local output is bounded to this small paper package. It does not retrain models, rerun historical bootstrap intervals, check references online or establish target-venue compliance.

Real author/funding/conflict/licensing facts, a venue decision and any submission remain outside this package. The completion criterion is an internally reviewable, compiled and visually inspected revision with exact private backup.
