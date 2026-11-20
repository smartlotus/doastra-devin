# R2 Readiness — what is closed, what is still unmeasured (Stage05 item 8)

Date: 2026-09-28 22:49 (+08) · git HEAD `f31754c38` · execution identity `_20260928_002`,
revision tag `3948916839c8` (semantic-bytes digest; the raw-byte digest currently equals it because
the working copy is LF).

Stage04 completion is **not** launch readiness, and this document is the difference. Everything below
was verified on CPU only. No GPU stage has ever run under r2, because no D1 stage has ever run at all.

## Closed with executed evidence

| Item | Status | Evidence |
|---|---|---|
| Path construction can repeat the `d1_` prefix | closed | one resolver, guard raises, test reproduces the r1 template string |
| Config discovered missing after the child started | closed | static preflight before an attempt is reserved, including the null-config fail-open found by these tests |
| Diagnostic reader dropped the pool directory | closed | writer and reader take the same value from `candidate_paths`; a payload at the old r1 reader path is ignored |
| Return codes swallowed | closed | `stage_outcome` with artifact confirmation; a zero exit without artifacts is not COMPLETE |
| Home episodes counted from whatever directories exist | closed | manifest checksum, purpose, train_step, checkpoint path, four reset seeds, exact episode index set, `runner.verify_episode` recomputation |
| Lock deleted on a malformed or PID-only match | closed | archiving requires run-binding plus provable absence; live, reused, damaged, foreign and unverifiable owners all refuse |
| Loss window renumbered | closed | raw steps pass through; the r1 expression is demonstrated to hide a damaged trace |
| Contention reload per retry | closed | ~0.2 s probe instead of a ~9 s worker reload; bounded wait; no advancement to the next candidate; operator stop honoured inside the wait; unanswerable probe fails fast |
| CC-03 accounting | implemented as PROPOSED | `denominator`, `delivered_only_home_share` (`None` when zero), `candidate_yield`, `tiny_denominator_disclosure`, `untrained_candidates`, `confirmation_claimed` always false |
| CC-04 completeness before confirmation | implemented as PROPOSED | `diagnostics_unverified` blocks `verdict_valid`; a completed diagnostic may still report FAIL |
| CC-02 wording | implemented | `correlated_second_window_verdict`, `independent_replication: false`, trajectory-labelled windows |
| Stage05 item 5 dispatch | prepared | 5 ASCII+CRLF launchers, a 12-arm r2 monitor spec generated from the same resolver; r1 BATs and r1 monitor spec untouched |
| Execution identity versus autocrlf | closed | semantic-bytes digest for the driver, raw plus semantic for scientific inputs, tested both ways |
| Costs | measured, not assumed | 27 completed 10000-update research runs: active median 538.2 s, per-update median 53.8 ms; home evaluation median 16.7 s; diagnostic output span median 23.7 s (lower bound) |

Suite at this moment: `77` tests in `tests/test_d1_execution_r2.py`, `222` in the whole lab suite
(`145` pre-existing, unchanged), all passing. Mapping of the sheet's acceptance list to test names is
in `CPU_TEST_RESULTS.json`, 77 of 77 mapped.

## Still untested on real GPU paths — every one of these is unverified, not merely "expected to work"

1. **Nothing has executed.** Zero `d1_*` training directories, zero evaluation directories, zero
   diagnostic documents exist. No rule v3 verdict, no dx gate value, no home success has ever been
   computed for a D1 candidate.
2. **`report_losses` against a real `state.pt`.** The loss trace is exercised only through synthetic
   rows; `torch.load(..., weights_only=False)` of a live checkpoint, its `losses` field shape and step
   numbering are unverified.
3. **The real `verify_episode` on a real trace.** The identity-drift refusal is tested with the real
   verifier, but a genuine four-episode home evaluation has never been read by `read_home_outcome`.
   The `lifted` recomputation path in particular is untested against real physics.
4. **Diagnostics reuse.** The writer refuses to overwrite existing outputs (`FileExistsError`), and r2
   sidesteps that by reading an existing payload first. That interaction has only been tested against
   fixtures I authored, not against the real script's output document, so the field names I navigate
   (`baselines_and_offset0.validation.policy_clipped[].dx`) are confirmed from *prior-stage* artifacts,
   not from a D1 one.
5. **Probe race (TOCTOU).** `bounded_resource_wait` is tested with an injected clock, sleeper, probe and
   spawn. The real sequence — probe clears, another track takes the GPU mid-second, the spawned worker
   is refused — is handled by `blocked_after_clear_probe` in logic but has never happened in anger.
6. **The evaluation and resume return codes.** r2 trusts `returncode` 0/3 semantics from
   `__main__.py`; only the unit mapping is tested, not a real paused research evaluation.
7. **The launchers were parsed, not pressed.** `Launch_D1_Pool1_R2.bat` and friends were byte-checked
   (ASCII, CRLF, working directory pinned, exactly one driver referenced) and their PowerShell status
   reader was executed read-only. Clicking one is the user's gesture and remains unexercised.
8. **The r2 monitor spec has never been rendered.** `Monitor_D1_R2.bat` points at a spec whose paths are
   proven equal to the resolver's, but `sampling-monitor` itself was not run against it.
9. **Budget realism.** `RESOURCE_AND_COST_SPEC.json` derives a per-pool GPU-serial estimate of about
   14 to 47 minutes depending on how many of the six seeds rule v3 accepts (worst boundary-band case
   about 63 minutes). That is arithmetic over medians, **not** a measured r2 run, and the acceptance-rate
   basis is the preregistration's own disclosed 50-80 per cent calibration band.

## Preconditions before any r2 pool-1 execution may start

1. **Runtime ownership resolved.** At 22:49 the r1 pool-1 driver (pid 33268 → 33720, since 16:43:21) is
   still alive and still queueing on the same contention; the pool-1 log is unchanged since 19:51
   (26 entries). Its owner must retire or finish it. Two drivers on one pool is not a configuration this
   task will create.
2. **Planner decision on CC-03 and CC-04.** `verdict_valid`, the diagnostics-completeness requirement
   and the no-delivery branch are implemented as PROPOSED. If the planner rejects them, the code
   changes but the thresholds do not.
3. **Explicit user instruction for this exact pool and revision.** No BAT was clicked, no
   `--resource-budget-seconds` value was chosen on anyone's behalf, and pool 2 stays untouched; starting
   pool 2 because pool 1 started is explicitly not authorised.
4. **Re-derive the replacement classification at takeover.** The same-candidate retargeting is licensed
   by today's zero-outcome observation. If any training or evaluation outcome appears first, that
   reasoning must be rebuilt from the new evidence.
5. **GPU serialisation stays as registered.** r2 does not weaken `runtime.preflight`; a resident
   `manipulation_lab` process whose interpreter path contains `train` is itself counted as research by
   that scan, so an idle r2 driver left alive blocks other `manipulation_lab` GPU work. Do not park one.

## Next allowed action

Nothing beyond this planning closure is authorised by the task sheet. The CubePlace owner proposes r2
pool-1 execution only after items 1 to 4 above are settled, then uses `05_CUBEPLACE_SCIENTIFIC_STAGE.md`
for the capability analysis. Until then the accurate one-line status of D1 is: **protocol closure and
tooling complete on CPU; the experiment has not started.**
