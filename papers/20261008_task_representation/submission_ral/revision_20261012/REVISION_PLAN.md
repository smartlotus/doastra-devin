# Publication revision: scope, evidence, and remaining research

**Current2026-10-12 closeout:** Both DDIM25/R3M supplements,correction provenance,1100-outcome anonymous statistics package and seven-page draft are complete/audited. Read `PROGRESS.md` and `SCIENTIFIC_REVIEW.md` for current next work. The sections below preserve the earlier preparation rationale; their old outstanding-step descriptions are historical,not permission to rerun completed experiments. The active Goal still requires the contribution-strength decision.

## Objective and authorization

The user's active goal is to improve this paper to a complete, high-quality submission candidate, verify all data, and run supplementary experiments where evidence is insufficient. Human identity fields are explicitly deferred. Submission to a journal, public release, real robots and CubePlace are not authorized by this goal. Work remains within PushT and the existing project runtime/protocol.

## Current completed work

- The original `submission_ral` files and the reviewed October 9 artifacts are preserved.
- `audit_evidence.py` independently checks all 800 committed NPZs/receipts, 619,010 executed controls, actual initial physical-array pairing, first simultaneous task success, H6 cadence, finite signals, descriptive buckets, all eight timing records and statistics. The main reported outcomes reproduce.
- Four BC contrasts additionally receive Holm multiplicity correction. This is retrospective analysis, not a new experiment or new preregistration. Pointwise bootstrap intervals stay labeled pointwise.
- `manuscript.tex` removes unsupported multimodal-collapse causation, >200 Hz control, population recovery rates, and post-hoc method-family rejection. It identifies later N32 heads separately from P1 endpoints and includes the later temporal-aggregation non-confirmation.
- Tables are generated from the checked evidence rather than copied or manually combined across instances. Paper format uses the official `ieeeconf` class, letter paper and double columns. Human authors are absent in the anonymous draft.

## What must still be done

1. Compile and inspect every page; resolve all missing formulas, oversized tables, plot legibility, references and page-limit problems. Verify paper values against the audit after rendering.
2. Verify historical correction-arm labels against their raw data and model provenance; qualify references using primary sources. Complete a claim-to-evidence matrix and reviewer-facing reproducibility package without exposing author identities or unauthorized source material.
3. Strengthen the deployment comparison against an accelerated teacher. DDPM100 is a slow reference and is insufficient to claim a generally competitive deployment frontier. A standalone fixed DDIM25 teacher on the retained 100-state P1 pool is the first minimal supplementary experiment. Keep original weights, two-frame/two-camera inputs, action normalization, raw16[1:7], H6, inference-seed rule, physical initial states, 1000-action horizon and 15mm/5deg criterion. No training or checkpoint selection. Reuse original P1 outputs for paired contextual contrasts; label the new comparison as a later serving study on the retained test pool, not independent confirmation. Report quality and synchronized p50/p95 together, and report any regression rather than changing the sampler after results. Scientific ceiling: 100 valid episodes, at most 16,700 serving calls plus a separately counted 111-call latency probe; technical retries require a registered allowance and retain attempted-call costs. Time is advisory. Freeze after old-state sampler, action-lane and STOP/resume validation. Reuse existing owner/lock/worker/monitor infrastructure, with an exact new run; do not alter or resume completed P1.
4. Decide the second supplementary comparison from the deployment result and current implementation inspection. A matched representation/readout intervention is needed only for an encoder-weight causal claim; the current recipe claim does not require inventing that attribution. A fair compact generative comparator may be necessary for a strong deployment paper, but an unqualified port or guessed 10ms latency is not evidence. Fix data/update budgets and predictions before any new training.
5. Assess the final paper against actual RA-L contribution requirements and close scientific gaps. A correctly formatted baseline paper does not by itself prove high-quality submission readiness. Do not mark the goal complete while the key comparator/reproducibility work is outstanding.

## Delivery and handoff

Runtime remains owned by existing workers. This document is an editorial/research handoff, not a competing run state. All new experiments need their own bounded prospective contracts; old outcomes/hashes/thresholds remain immutable. Manual STOP remains authoritative. Follow-up resources wait for a verified active owner rather than deleting a lock. Commit only this revision's verified files to the existing private task branch and verify remote SHA. Original teacher-training provenance is currently unknown and cannot be repaired by wording or new head experiments.
