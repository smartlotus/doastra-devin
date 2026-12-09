# HUMAN_TODO — items only the user can complete

The sprint delivers a submission-ready manuscript package. The following
items require the user's decision or action. Nothing here blocks the internal
W3 acceptance; everything here blocks actual submission.

## 0. Status on 2026-12-09 (architect revision for submission)

The manuscript was revised after a full read-through; `manuscript/main.pdf`
is rebuilt from the current source (38 pages, no overfull boxes).

- Related work now cites the closest prior work (DemoGen, LIBERO-PRO, Xie et
  al.) and the introduction states what is and is not new.
- All tables fit the page; the three widest are on landscape pages.
- "Pre-registered" is replaced by "pre-specified", with its meaning stated.
- An implementation-details appendix lists the training and execution
  settings, taken from the configuration files and job code in this repository.
- The cross-hardware statement reports the home-cell agreement (197/300)
  instead of the figure inflated by cells that agree trivially.
- Abstract: 248 words. Highlights: five, each under 85 characters. Secondary
  sources quoting the journal's guide give a 250-word limit and say
  highlights are required; confirm on the official page.

### Robotica version (added 2026-12-08)

`robotica/main.tex` is generated from `manuscript/main.tex` by
`build/make_robotica.py` (Cambridge `ROB-New` class), so the two versions
cannot drift apart; `robotica/main.pdf` is the built result. Requirements
read from the journal's own pages on 2026-12-08:

- abstract of at most 250 words in one paragraph (ours: 246 as typeset);
- no keywords on the manuscript — they are chosen in the submission system;
- single-anonymised review, so the submitted PDF carries the author's name;
- first submission uploads the PDF only (ScholarOne); LaTeX source and
  separate figure files are requested after provisional acceptance;
- statements above the references: author contributions, financial support,
  competing interests, data availability. The version also keeps a
  statement on the use of generative AI. All five are placeholders.

Cover letter draft: `cover_letter_robotica.md`.

**Authorship decision (user, 2026-12-08): single author.** The manuscripts
in this repository keep the `[AUTHORS]` placeholders; author-visible PDFs
are built outside the repository (`make_robotica.py --author-block FILE
--out FILE` for Robotica).

**One venue at a time.** A TMLR-formatted version of this work exists outside
this repository. TMLR and Elsevier both forbid parallel submission of the
same work, so submit to one venue only.

## 1. Authorship (required before submission)

- [ ] Fill in author names, affiliations, corresponding email in
  `manuscript/main.tex` — placeholders `[AUTHORS]`, `[AFFILIATION]`,
  `[EMAIL]` must not ship.
- [ ] Funding and acknowledgements — currently placeholder text.
- [ ] Author contributions statement — placeholder `[DECLARED AT SUBMISSION]`
  in the Declarations section.

## 2. Journal choice (required before submission)

Architect's shortlist (queried 2026-11-23; verify against the user's
institution's own lists):

| Journal | IF (2026 release) | Notes |
|---|---|---|
| Robotics and Autonomous Systems (Elsevier) — **primary target** | 6.0, JCR Q1 | hybrid, no fee in subscription mode; median 32 days to first decision |
| Robotica (Cambridge) — backup | 2.9 | hybrid |
| IEEE Access — fallback | 4.2 | full OA, $2,160 APC; on CAS 2020 warning list per third-party aggregators |

- [ ] Confirm target journal.
- [ ] **Check the journal's official author guidelines before submission** —
  abstract word limit, whether highlights are mandatory, reference format.
  Update 2026-12-03: secondary sources quoting the RAS guide for authors
  give abstract ≤ 250 words and numbered citations in citation order; the
  manuscript abstract is now ~249 words and the bibliography is
  `elsarticle-num`, both consistent. Elsevier's own page could not be
  fetched programmatically (403), so confirm on the official page before
  submission; nothing else in the package relies on unverified guideline
  details.
- [ ] Manuscript is already in `elsarticle` (`preprint,review` option,
  `elsarticle-num` bibliography) matching the primary target.

## 3. Declarations (required before submission)

`manuscript/main.tex` and `declarations.md` carry placeholders, per the
sprint rule that their final wording is decided by the user:

- [ ] **Conflict of interest** statement.
- [ ] **Data availability** statement — decide the public release scope of
  code, checkpoints and run rows (see §4 of this file).
- [ ] **Generative AI use** statement — this manuscript was drafted with
  substantial AI assistance (Devin/Cognition and related tooling) under human
  direction. Most journals (Elsevier included) require disclosure of
  generative-AI use in writing; the exact wording is the user's decision.
  A suggested starting point is in `declarations.md`.

## 4. Data and code release scope (decision needed)

Recommendation from the sprint (see also REPRODUCE.md):

- **Release**: the paper build (`sprint/lanes/paper/`), the metric library
  (`sprint/lib/goalmetrics.py`), experiment runners, accepted run rows and
  summary JSONs — sufficient for full figure/table regeneration.
- **Optional**: trained checkpoints (large; host on a model hub rather than
  in the repo).
- **Do not release**: anything containing credentials, Drive tokens, or
  cloud instance keys (none are in the repo by construction; verify once more
  before making the repository public).

- [ ] Decide scope; [ ] flip repository visibility or prepare a release repo.

## 5. Real-robot validation (user decision, per AGENTS.md)

The paper is entirely simulation-based (low-cost arm simulation + public
PushT benchmark). The manuscript's limitations section states this. If the
user wants a real-robot validation experiment (the physical low-cost arm
exists in the original project), that requires explicit instruction — it is
out of sprint scope, and no robot motion may be commanded without it.

- [ ] Decide: submit without real-robot validation, or commission a bounded
  real-robot check first.

## 6. Submission itself

- [ ] Submission to the journal is a user action. Per project rules no
  third-party messages or submissions are sent by the agents.
- [ ] After submission: replace `[DECLARED AT SUBMISSION]` placeholders,
  upload `highlights.txt` if the journal requires highlights, adapt
  `cover_letter.md`.
