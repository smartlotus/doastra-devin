# RESPONSE — point-by-point reply to the RT1 red-team review

Review answered: `review/RT1.md` (independent red team, PUB lane; accepted on
main in PR #61). Every must-fix item is answered below with the manuscript
change made. All changes are on branch `sprint/paper-w3`; every number
regenerates through `build/build_all.py`.

## MUST-FIX

### M1: wide/matched rows evaluated on different hardware, but Discussion made a causal range attribution
**Response.** Agreed and fixed in writing (option ②+③ of the review; option ①,
a same-hardware re-evaluation of the wide-range rows, is a new experiment and
is referred to the architect — note the experiment freeze on 2026-12-08).
The "Why the range matters" paragraph now: (a) states the range attribution
as "the plausible reading of large effects, not a controlled isolation of the
range variable"; (b) quantifies the measurable noise floor — control-arm
cross-hardware agreement is 96.2% of paired first-hit outcomes, a few points
against the ~20-point swing of the image-only home effect across ranges —
while explicitly stating the agreement is measured on the control only;
(c) Table `tab:pubmatched` carries a caption note that wide- and
matched-range rows were evaluated on different hardware set-ups, with all
models within each row sharing one set-up.
**Manuscript change.** Discussion paragraph rewritten; `tab:pubmatched`
caption extended.

### M2: the motivating joint-shift scenario was missing from the public-benchmark remedy evidence
**Response.** Agreed — and the gap turned out to be in the writing, not the
evidence. The accepted P7 package already contains the joint-72px evaluation
of the matched-range arms (`key_results.g3_joint_first`, rows on main); it
had not been written into the manuscript. It is now reported in the remedy
results: under a joint 72px shift of block and goal together — exactly the
re-fixturing scenario of the introduction — the fixed rule again scores the
matched-range label-consistent arm *effective* under first-hit (follow
+38.3 points, per-seed +35.8 to +40.5; home −1.0). No new experiment was
needed. A new macro family (`GateMatchedEqJointFirst*`) is generated from the
P7 summary through `goalmetrics.gate_g3` like every other gate number.
**Manuscript change.** §5.1 results paragraph extended.

### M3: pilot-leakage bias direction not analysed
**Response.** Agreed; analysis added. The direction is bounded in the text:
the leakage (budget chosen and first seed selected on the same 50 initial
states used in evaluation) can only flatter the baseline's *home* evaluation,
so it inflates the control's home success and therefore *overstates* the
24-point home cost attributed to varied-goal demonstrations — the remedy
verdicts, which become stricter as home cost grows, are conservative with
respect to this bias. The displaced-goal following gain is measured far from
the selection objective and is unaffected. What cannot be excluded is a
residual bias on the baseline's absolute home numbers. A budget-sensitivity
re-run at 20k/30k updates would quantify the effect but is outside the
experiment freeze; this is stated explicitly.
**Manuscript change.** Limitations, pilot-leakage item expanded.

### M4: C-16 — prose macro vs Table 1 mutually inconsistent (74–80 vs 76–82)
**Response.** Confirmed and root-caused: Table 1 read the S5 final evaluation
(an earlier standalone run of the checkpoints) while the prose macros read
the paired S6 evaluation of the same checkpoints on the same initial states;
the two runs differ by a few points of run-to-run variance. Fixed at the
build level: `tbl_baseline_arm` now reads the S6 paired-evaluation home cells
(seeds 101/102/103 → 74/80/78%, mean 77.3%), so table and prose are the same
numbers by construction. `claims.csv` C-16 updated to match, with the
evidence path corrected.
**Manuscript change.** Table 1 regenerates from S6; no prose edit needed
(the prose was already the S6 numbers).

### M5: C-03 directionally wrong vs Table 3
**Response.** Confirmed: the registered claim said ACT completes at the
memorised home more often than Diffusion, but `tab:cls40` shows the opposite
ordering in the first-hit terminated pack (Diffusion stale 25/79 = 31.6% vs
ACT 15/79 = 19.0%). The manuscript body never asserted the false ordering
(checked: no comparative ACT-vs-Diffusion stale claim in the text; the
Discussion's "dominant displaced failure is *stale*" statement is about the
platform, not a policy ordering). The registry itself was the error and has
been corrected: C-03 now states the factual content — both checkpoints
complete at the memorised goal in a sizeable minority of rollouts, with no
uniform ordering between policies.
**Manuscript change.** `claims.csv` C-03 rewritten; no text change required.

## SHOULD-FIX

- **S1 (pooled Wilson independence).** Done at final pass — the
  statistical protocol now states that Wilson intervals are computed only
  within one model's rollouts and that pooled-across-seeds rates are
  reported as per-seed mean and range precisely because pooled rollouts
  are not independent; the historical-checkpoint figure caption notes
  that no cross-seed pooling enters its intervals.
- **S2 (gate threshold sensitivity).** Done — the remedy results now state
  the margins: follow gain +35.3 points against the 20-point effectiveness
  threshold, home change −1.0 against the 5-point allowance, so the
  first-hit verdict is insensitive to the exact threshold values.
- **S3 (amplitude non-monotonicity).** Done — rewritten with the accepted P9
  evidence: extended scan places the peak at 32px (54.6% first-hit), the
  integer-pixel reading is directionally supported in every seed, but the
  pre-registered 8-point test did not hold (margins 6.5–12.2), so
  continuous-translation training was not run and the dependence is reported
  as unexplained.
- **S4 (architectural methods boundary).** Done — new Discussion paragraph
  "Scope against architectural solutions": the data-level and
  architecture-level approaches are orthogonal and composable; this paper
  scopes itself to the zero-architecture-change question.
- **S5 (expert discard rates).** Done at final pass — acceptance rates are
  now reported in the method paragraph from the S4 dataset manifest: 100%
  of the first 100 home-goal attempts and 96.2% of the first 104
  varied-goal attempts passed the quality gate. Position-resolved discard
  breakdown is not in the archived evidence (discarded episodes were not
  retained), but with at most four discards the uniform-disc coverage
  cannot be materially skewed; the manuscript states this bound.
- **S6 (evaluation seed provenance).** Done — the statistical protocol now
  states the seed ranges: public benchmark reset seeds 3000–3383 (100 paired
  initial states per cell), arm platform 61000–61049.

## NIT

- **N1.** Done — abstract now reads "complete the task at neither location at
  a usable rate, despite partial endpoint tracking of small shifts".
- **N2.** Done — the Colab control training hardware is now specified as
  "NVIDIA L4 or T4 instances, varying by allocation" (per the P5 record).
- **N3.** Done — the abstract's follow gain is annotated "at the largest
  tested shift (72px)".
- **N4.** Done — the "merely rare" phrasing is replaced by "geometrically
  possible there but rare in practice".
- **N5.** Done in the submission package — `declarations.md` now carries
  drafted conflict-of-interest, data-availability and generative-AI-use
  statements as user-finalisation placeholders, and `HUMAN_TODO.md` itemises
  the repository/DOI decisions. The in-manuscript placeholders remain
  `[DECLARED AT SUBMISSION]` per the sprint rule that their final wording is
  the user's.

## Verification after revision

- `python3 -B sprint/lanes/paper/build/build_all.py` + `build.sh`: 31 pages,
  zero undefined references, zero LaTeX errors.
- No internal codenames in the PDF text (grep-checked source per pass).
- The two consistency errors the review flagged are fixed at the generation
  layer, so they cannot regress independently of the data.

## Items dependent on undelivered packages (freeze 2026-12-08)

S6b has since landed and is integrated: the EE-relative rows of the remedy
table are the corrected re-evaluation, the results section reports the
corrected verdict (not effective under both criteria at a near-zero home
cost), and claim C-30 was rewritten accordingly.

All dependent packages have since landed. S7b delivered the matched
diffusion-policy control: the controlled comparison is now in the results
(section 5.2), the "no matched control" limitation is replaced by the
noise and coverage caveats, and claim C-29 was rewritten. No freeze
fallback remains.
