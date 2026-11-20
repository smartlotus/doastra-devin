# Anonymous TMLR manuscript source

Compile `manuscript.tex` in this directory with Tectonic0.17.0 or a compatible LaTeX installation. The package includes the unchanged official TMLR style files, their Apache2.0 license, all ten table inputs and all four figure PDFs, plus the original PNG versions. The standard anonymous template is used without accepted/preprint options. No author identity or publisher submission record is supplied.

The bibliography uses natbib author–year labels and alphabetically ordered entries. The17 reference-entry texts are retained from the verified IEEE manuscript. The official template permits a consistent reference-entry style. No `.bib` processing is necessary for this source, whose bibliography is embedded in the TeX file.

Numerical reproduction material is provided separately as `anonymous_review_data.zip`; follow its README to run the four Python/NumPy scripts. The archive supplies outcome-level statistics and specified correction arrays, not complete training data, all raw trajectories, checkpoints or a simulator installation. The original package's actual numerical reproduction is reused because this archive is byte-identical.

The title, citation presentation, float widths, table font and disclosure heading are format adaptations. One bounded final Introduction paragraph explains the existing comparisons; no new result or claim of general method validity is introduced. The official `tmlr.sty`, `fancyhdr.sty` and `tmlr.bst` are unmodified, with exact upstream commit and hashes in `TEMPLATE_PROVENANCE.json`.

The official example TeX, historical drafts, local renders, build logs and author-side review materials are excluded from this anonymous source ZIP. The template's standard under-review heading does not mean that this preparation copy has been submitted.
