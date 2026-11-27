# RESPONSE — point-by-point reply to the RT1 red-team review

Status: **SKELETON — awaiting RT1.** This file will be filled with the
point-by-point response once `review/RT1.md` (independent red-team review,
PUB lane) is accepted on `main`. Per the work order, every must-fix item gets
an individual response; no numbers that depend on undelivered packages
(S3b, S7b, S6b, P9) may appear in the manuscript before acceptance.

## Format

For each RT1 must-fix item:

```
### MF-<n>: <RT1 item title>
**Reviewer point.** <verbatim or close paraphrase from RT1.md>
**Response.** <what we changed / why we disagree, with evidence reference>
**Manuscript change.** <section, what text/number changed, or "none —
disagreement justified below">
```

For should-fix items, a one-line disposition each (done / deferred /
declined with reason).

## Pre-registered responses to issues already known

The following items are known manuscript limitations independent of RT1 and
are already drafted in the text; if RT1 flags them, the response points to
the existing passages:

1. **Relative-action arm inconclusive.** The end-effector-relative action
   variant failed even at the home goal in S6 (1.3% hold-10); the diagnosis
   was a serving-wrapper statistics mismatch (expert actions decoded with
   stale dataset statistics). Verdict: no conclusion about relative actions
   is drawn; S6b re-evaluates with the fixed wrapper. Manuscript: remedy
   section states this verbatim per the architect's instruction.
2. **DP arms lack matched control until S7b.** `DP-ABS-DIV` reaching
   12–23% at 40 mm is reported without comparison to ACT baselines and
   without a cross-policy replication claim.
3. **Training hardware heterogeneity** — disclosed in the statistical
   protocol subsection, with the 2,597/2,700 cross-hardware first-hit
   agreement check.
4. **Threshold sensitivity is a post-hoc analysis** — labelled as such in
   the text.

## Items dependent on undelivered packages

| Package | What it may change | Freeze fallback (2026-12-08) |
|---|---|---|
| S3b | arm depth/rotation decomposition numbers | written into limitations if undelivered |
| S7b | DP-ABS-HOME control arm — converts the S7 caveat into a controlled comparison | written into limitations |
| S6b | re-evaluation of ACT-REL-HOME (3 seeds × 20 cells × 50 inits) with fixed wrapper | limitation |
| P9 | subpixel hypothesis test; possibly EQ14S continuous-translation arm | non-monotonicity reported as unexplained observation |

## Response completion checklist (run when RT1 lands)

- [ ] Every must-fix item has a response and either a manuscript change or
  an evidence-backed disagreement.
- [ ] `claims.csv` updated for every number RT1 recomputed differently.
- [ ] No internal codenames (CTRL/INV/EQ/_S500/ACT-ABS-HOME etc.) anywhere in
  the PDF — grep the final text.
- [ ] Rebuild passes with zero undefined references; `accept.py --package W3`
  green.
