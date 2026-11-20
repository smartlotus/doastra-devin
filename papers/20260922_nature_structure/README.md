# Nature-structured empirical manuscript

**Track S1: SHORT-TERM COMPLETE**, as explicitly classified by the user on 2026-09-22.
This completion covers the empirical research manuscript and its delivered evidence package.
Author metadata and submission remain follow-up activities. Pending L1 method experiments do not
reopen this short-term research deliverable; see [the track definitions](../../docs/RESEARCH_TRACKS.md).

Prepared 2026-09-22 from completed project evidence. This is a complete scientific draft with pending
author metadata, not a claim of Nature-level novelty or a submission-ready package.

- [English manuscript](manuscript_en.md)
- [Standalone reading/printing HTML](manuscript_en.html), with all four figures embedded
- [Verified bibliography](references.bib)
- [Source audit](evidence/source_audit.json)
- [Build receipt](evidence/build_receipt.json) and [verification](evidence/verification.json)
- [Source-data tables](tables/)
- [Submission preparation and scope](SUBMISSION_NOTES.md)

The draft follows the ordering in Nature's current
[formatting guide](https://www.nature.com/nature/for-authors/formatting-guide): title and author
information, referenced summary, main text, references, tables, figure legends, Methods with separate
data/code availability, and declarations. It is not a facsimile of the journal's typesetting.

The summary contains 149 words, the main text about 2,004 words and the complete manuscript about
4,508 words, including methods, legends, references and declarations. Four main figures and one main
table are supplied. The source audit reopens 25,500 episode JSON records across 18 evaluation nodes;
it does not claim a new full trace audit or simulation replay. All plotted data are from completed
local confirmation, student and diffusion-recipe experiments. No formal N9 result is included.

## Rebuild

Use the project's read-only interpreter and contained cache environment. No training or rollout runs.

```text
python -B papers/20260922_nature_structure/build_paper.py
python -B papers/20260922_nature_structure/verify_paper.py
```

Edit `manuscript.template.md` for prose; generated values use named substitutions. Rebuild before
reviewing. The verifier rejects manual edits to the generated manuscript, verifies source hashes and
checks structure and local figure assets. A deliberate change of 3.21% to 9.99% was rejected during QA.
The four PNG figures were visually inspected; editable SVG equivalents are retained for publication.

Earlier English and Chinese manuscripts remain unchanged. This manuscript combines completed evidence
into one argument about conditional performance and recipe sensitivity; it does not describe a new
successful acquisition method or claim architecture superiority.
