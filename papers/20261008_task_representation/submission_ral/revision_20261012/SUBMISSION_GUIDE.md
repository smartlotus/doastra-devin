# Author handoff for the anonymous RA-L draft

## Prepared artifacts

- `manuscript.pdf`: 8-page official IEEE conference-format initial-review draft, US Letter, double columns, anonymous byline space.
- `manuscript.tex`, generated tables and figure sources: editable source of the current draft; original and reviewed October9 files remain preserved.
- `anonymous_review_data.zip`:1100 primary/supplement outcomes/11 models,plus separate36 known-state,120 prospective-reset 20 temporal outcomes and3 common-cut branches, raw100-sample warm timings per instance, standalone statistics code, manifest and numerical reproduction result. It contains no private-repository link, local username, model weights or credentials.
- `REVIEW_PACKAGE_AUDIT.json`:13 contrasts and11 cost records agree with the separate raw-evidence audits to absolute tolerance1e-12; archive files match their SHA-256 hashes.
- `SCIENTIFIC_REVIEW.md`: contribution scope and remaining scientific concerns. Audit PASS does not imply journal acceptance or sufficient innovation.

The data archive is statistical source material, not additional manuscript text or figures to bypass the page ceiling. It is prepared locally; no reviewer upload or public release has occurred.

## Human factual fields intentionally deferred

Authors must determine actual author order/contributions, affiliations, contact details, funding, conflicts, ownership/permission for model and data release, prior publication/overlap, and any ethical declarations. None are fabricated here. Complete the submission system's author fields while preserving the anonymous review PDF. AI-assisted drafting, code and review require actual author checking and applicable disclosure; the current descriptive paragraph is not a substitute for their factual statement.

The original teacher's complete pretraining data/cost are unknown and are explicitly disclosed in the manuscript. New head experiments cannot recover those historical facts. Do not assert fully open data/model access or a training-from-scratch24-demonstration claim.

## Format and venue checks

Official [RA-L author instructions](https://www.ieee-ras.org/publications/ra-l/ra-l-information-for-authors/) were checked2026-10-12. Initial submission uses the RAS conference class, US Letter, double columns and an anonymous byline. The normal length is six pages; the current 8-page draft lies within the eight-page maximum, with extra-page charges applying as specified by the venue. If reducing length, edit substantive prose/figure allocation without reducing mandated fonts/margins or deleting unfavorable results. Camera-ready formatting is a later requirement after acceptance.

The paper's current empirical contribution may still be judged too incremental for RA-L. This concern is documented in `SCIENTIFIC_REVIEW.md`; no acceptance probability is assigned. Do not submit before the final contribution decision and human factual review. The active Goal does not authorize journal submission or public release.

## Reproduction

Extract the anonymous data archive and run `python reproduce_statistics.py` with NumPy. It has no model, simulator, private repository or network dependency. Also run reproduce_development.py, reproduce_fresh.py, reproduce_temporal.py and reproduce_shared_cut.py for their separate denominators. Run reproduce_action_effect.py for the saved auxiliary-predictor validation and reproduce_paired_effect.py for the six validation contrasts, 32 training contrasts and fixed paired criterion. These offline predictions are not additional closed-loop success episodes. It reproduces outcomes/statistics and timing arithmetic; it cannot replay the physical episodes or validate missing historical pretraining information.

The local full evidence/build scripts use the project-pinned run paths and retained model/environment inputs. `build_revision.py --tectonic PATH` regenerates tables/figures and checks the manuscript's PDF/logs. Visual and scientific review receipts apply only to their exact PDF SHA.

