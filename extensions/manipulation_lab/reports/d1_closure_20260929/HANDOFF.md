# HANDOFF — what was actually checked, on which files, with what result

Task L1-CUBEPLACE-D1-CLOSE · CubePlace D1 · 2026-09-29 20:33 (+08) review time, written 20:55 · git HEAD `1bd322f2f`
**No-launch status: nothing was trained, resumed, evaluated, paused or terminated. All inputs were read
only. No immutable log, checkpoint, receipt or report was modified.**

## Deliverables in `extensions/manipulation_lab/reports/d1_closure_20260929/`

| File | Content |
|---|---|
| `SOURCE_MANIFEST.json` | review timestamp, git HEAD/branch, 43 artifact file SHA-256s (configs, run manifests, training reports, decision logs, diagnostics), protocol and code digests, instrument digests, shared-input disclosure |
| `CANDIDATE_LEDGER.csv` | 12 rows: logged vs recomputed `w1`/`w2` with match flags, rule v3 verdicts, four-way disposition, technical event types and `screen_error` counts, latest checkpoint, checkpoint-ahead-of-report flag, training receipt and cumulative progress cost, home episode counts and successes, diagnostic identity and gate from artifact vs from log |
| `DISCREPANCIES.md` | D-1 … D-7 plus what was checked and found clean |
| `POOL_VERDICTS.json` | per pool: delivered / screened-out / interrupted / unresolved counts, accounting completeness, endpoint fraction and value, episode totals, dx passes, gate status, meaning; conjunction block |
| `FAILURE_CODING_SPEC.md` | version 1 coding contract, written before outcome inspection |
| `EPISODE_FAILURES.csv` | 20 coded episodes, byte-identical across two runs (`a33e8728…`) |
| `_code_episodes.py` | the coding instrument, so the CSV is regenerable |
| `OFFLINE_FOLLOWUP_ANALYSIS.json` + `_analyse_offline_followups.py` | conjunct census, persistence-after-release test, retreat-dropped counterfactual |
| `FAILURE_ANALYSIS.md` | stage distribution, per-policy cross-tabulation, the two families, bottleneck and E1/E2 |
| `DECISION.md` | bounded conclusions, whether extra pool 1 execution has value, one route |

## Checks actually executed (not inferred)

| Check | Method | Result |
|---|---|---|
| Screen windows independent of the log | `torch.load` of `step_001000` / `step_002000` / `step_010000` `state.pt`, `adjudication.plateau_window_mean` with frozen bounds | 12/12 `w1` and 4/4 registered `w2` match the logged values exactly |
| Episode receipts agree with raw traces | `specs.SuccessTracker` recomputation per step | `success` and `lifted` agree in 20/20; 0 disagreements |
| Trace integrity | `file_hash(trace.npz)` vs `episode.json.trace_sha256` | 20/20 match |
| Evaluation identity binding | manifest `digest(identity) == identity_hash`, purpose, `train_step`, checkpoint path, seeds | all 5 manifests pass; seeds exactly 880300-880303; checkpoint = the candidate's own `step_010000` |
| Diagnostic correctness vs log | `d1_execution.read_dx_gate` on each delivered candidate's artifact | 5/5 present, `status complete`, partitions `train,validation`, test-partition flag false, gate true — pool 1's `pending_analysis` log lines are stale (D-1) |
| Pool 2 reproduction of the review's numbers | `POOL_VERDICTS.json` | 1/12 episode successes and 1/3 home-positive delivered policies, gate FAIL, attrition 0 |
| Candidate coverage | ledger row count and dispositions | 12/12 candidates classified; pool 1 has 3 `TECHNICALLY_INTERRUPTED`, so no pool-level negative is asserted |
| Coder determinism | two consecutive runs compared by `cmp` | byte-identical CSV |
| Episode coverage | row count grouped by policy | 5 policies × 4 = 20 rows, zero `UNKNOWN_*` |
| Compute total | sum of `progress.json` cumulative active seconds | 5 361.3 s = 1.49 h; waiting recorded separately as unmeasured by design |

## Implementation changes

**None to runtime code.** This assignment forbade unrelated runtime repair, and none was done. New files
are the closure report directory above. Two instruments are committed with the outputs because the CSV and
JSON are their products; both read the same paths this assignment read and write only inside the closure
directory.

Carried forward, unchanged and unaddressed here by design (they belong to the runtime owner and are
documented, not fixed): DT-03 stale diagnostic log lines for pool 1, DT-09 resume-judged-from-stale-report,
the doubled `d1_d1_` evaluation directory prefix, and the `.venv-train` interpreter-path match in
`runtime.preflight` (see `../d1_r2_protocol_closure_20260928/RUNTIME_OWNER_PATCH_PROPOSAL.md`). The r2
driver prepared in Stage04/05 remains unlaunched.

## What is preserved

Partial checkpoints of all twelve candidates, including `881031/step_001000` and
`881051/step_009250`; the trainer's `run/STOP` recovery probes; every `pool_start`, `screen_error`,
`screened`, `second_window`, `resume_error` and `pool_verdict` record in both decision logs; the r1
driver's still-uncommitted log delta; the user's BAT controls; and all live processes, which were read
by pid only.

## Acceptance against the assignment

- 12/12 frozen seeds accounted for, or explicitly recorded as never started — **met**.
- 20/20 home episodes of the five delivered policies coded, none silently missing — **met**.
- Pool 2 reproduces 1/12 episode successes and 1/3 home-positive delivered policies — **met**.
- All technical attrition visible (3 interrupted in pool 1, 21 `screen_error` records, 5 `pool_start`
  events vs 6 registered candidates) — **met**.
- No statement asserting reliable nominal competence or independent-data confirmation — **met**, and the
  forbidden-claim list is restated at the end of `DECISION.md` §6.

## Open items for the planner, none of which need GPU time to decide

1. Whether the 5-of-6 non-grasp-family episodes (10 of 20 episodes never complete a grasp) deserve their
   own offline pass before any new method study — the coding already separates them, and the traces
   contain the approach geometry.
2. Whether Stage06 adopts the E1/E2 discriminating measurement in `DECISION.md` §4, or D1 is closed with
   the stated information gap. Both are legitimate; running neither silently is not.
3. Whether the runtime owner fixes DT-09 before any future D1-family driver is used at all — this
   closure lost two accepted candidates to it, and would lose more.
