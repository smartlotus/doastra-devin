# N9 spatial response — operator guide

Current operator design: [N9_RUNTIME_DESIGN.md](N9_RUNTIME_DESIGN.md). Use `发车N9.bat`,
`恢复N9.bat`, `暂停N9.bat` and `监控N9.bat`. Since 2026-09-26 the TUI is strictly read-only:
F/R/P and arrow keys never control the campaign; Q closes only the monitor. A single dedicated driver chains recovery, acceptance,
freeze, evaluation and reporting. It requires committed runtime sources and uses the matrix-digest
run path. The older N6/N8 chain does not own N9. Direct per-stage commands below are diagnostic
entrypoints and do not replace the operator driver's sequencing and pause controls.

## Current repair and budget — 2026-09-26

Use `恢复N9.bat` for the existing run; `发车N9.bat` deliberately refuses to restart an existing run.
Use `暂停N9.bat` to request a stop at the current episode/batch boundary and `查看N9状态.bat`
for a status snapshot. Control BAT windows now remain open so success/refusal messages are visible.
Close any monitor opened before the repair and reopen `监控N9.bat` to load the read-only implementation.

For `runs/n9_spatial_response_5703c375964a`, the explicit operational amendment adds the user's
30 hours: **102 total active hours**, with the original 72-hour freeze and accumulated time preserved.
The per-cell cap remains 2 hours. References below to 72 hours describe the original contract.
The amendment names the original and approved runtime manifests; it does not rewrite old gates,
job identities or recovery receipts. See [repair evidence](../reports/n9_resume_repair_20260926/REPAIR_REPORT.md).

Resume skips completed, verified cells without starting their model subprocesses. Successful checkpoint
and completed-cell checks are cached against file membership, size, inode and nanosecond modification/
creation timestamps. Changed inputs are reverified; set `N9_FULL_VERIFY=1` for an explicit full audit.
This local cache does not protect against deliberate timestamp/cache manipulation or silent bit rot
that preserves all metadata. Full acceptance/integrity checks remain available.

Unrelated CPU Python programs are allowed. Actual reported GPU occupancy waits up to ten minutes
before a clear refusal, without terminating another task. A named STOP for another stage does not
pause N9; unscoped legacy STOP and project/all/N9 STOP remain effective.

Stage: N9. Config: `configs/n9_spatial_response.json`. Runner: `scripts/n9_spatial_eval.py`.
Report: `scripts/n9_spatial_report.py`. Design of record:
`plans/20260921_n9_spatial_design/SPATIAL_EXPERIMENT_PLAN.md`. Status updated 2026-09-22, after the
P1-P4 closure and the authorised recovery check: implementation, the 40-episode development rehearsal,
the enforcement work, and a real paused-and-continued development campaign are all evidenced; the formal
freeze and the 7,800-episode matrix have **not** run. The subsequent
[audited reporting delivery](../reports/n9_delivery_20260922/DELIVERY.md) adds source-backed training
support and final-report integrity. It retains the stricter pending acceptance: pause and resume a
single unfinished cell at 10/20. Campaign-level recovery is demonstrated; that intra-cell case is not.
This guide grants no execution authorization.

The subsequent [scheduled probe](../plans/20260922_next_stage/RECOVERY_PROBE_RUNBOOK.md) replaces
manual pause timing for the remaining intra-cell check. `recovery_probe` is development-only and
requires an isolated control root. The ordinary STOP path still owns the pause. The new read-only
`scripts/n9_recovery_check.py` captures a halted partial cell and verifies its continuation.
Formal freeze and launch now require the strict acceptance named in
`configs/n9_spatial_response.json:acceptance_evidence.recovery`. The receipt is re-derived against its
snapshot, runtime identity and final record hashes; missing or changed evidence refuses execution.
The requested recovery receipt does not yet exist, so formal readiness remains blocked on that real check.

## What ships

| Entry point | What it does | Writes |
|---|---|---|
| `--preflight` | validates the config, verifies all six checkpoints and their processors, runs the seed audit, **re-derives both acceptance receipts from the files themselves**, counts the runtime source closure, estimates storage from measured record sizes | nothing |
| `--audit-seeds` | prints `SEED_AUDIT.json` content | nothing |
| `--audit-support` | prints `TRAINING_SUPPORT_AUDIT` content | nothing |
| `--audit-geometry` | reset-level contract on the simulator: no policy, no GPU | nothing |
| `--freeze [--runs/…]` | writes the immutable protocol record and the audit artifacts. Refuses while a gate is unmet, where *met* means the N8 receipts and the four rehearsal cell receipts verify and hash to what is recorded, and every runtime source is hashed | `frozen_protocol.json`, `SEED_AUDIT.json`, `GEOMETRY_AUDIT.json`, `TRAINING_SUPPORT_AUDIT.json`, `manifest.json` |
| `--status` | 78-cell and 7,800-episode accounting. Accepts a formal `runs/n9_*` path only; a development run under `.runtime` is inspected directly | nothing |
| `--start-detached` | re-verifies the freeze **on your terminal** — config, matrix, code fingerprint, runtime sources, both acceptances, six checkpoints — then hands the coordinator to a detached process | run directory |
| `--pause` | writes the project `STOP` marker. `--control-root <dir>` redirects it for a development run and is refused for a formal one | `STOP` |
| `--launch --confirm-frozen` | the coordinator itself (what the detached child runs) | cells |
| `--launch --rehearsal --authorize-rehearsal` | the 4-cell development rehearsal under `.runtime` | `.runtime/n9_rehearsal` |
| `python -B scripts/n9_spatial_report.py --run … [--final]` | aggregation and CSVs | `reports/n9_spatial_response…` |

Wrappers at the project root: `发车N9.bat` (preflight, then a detached start), `监控N9.bat`
(read-only monitor over the 78 cells), `暂停N9.bat` (the `STOP` marker). A freeze and a preflight are
commands, not wrappers: a frozen matrix has to be read before it is written down.

## Protocol

Six existing checkpoints — ACT `d24` seeds 3101/3102 at `step_001000` (batch 1), Diffusion `d24`
seeds 4301–4304 at `step_004000` (batch 10) — against thirteen conditions: one home anchor, eight
joint target-plus-object translations at ±10 and ±20 mm on each axis, four target-only translations
at ±20 mm. One rollout per reset, 100 fresh resets per cell, 1,000 step limit, no outcome-based
stopping: 78 cells, 7,800 attempted episodes.

What is deliberately absent, and why: no object-only branch, no diagonal, no 40 mm grid, no rotation,
no new demonstrations, no training, no real robot. Each is a different question with a different cost,
and the plan lists them as later extensions rather than as gaps here.

Three identities are pinned, and a mismatch stops the run rather than reusing the directory:

* **job identity** — protocol, evaluator, code fingerprint, checkpoint hash, preprocessor and
  postprocessor hashes, the condition id *and* its kind and delta, the reset seed, the repeat, the
  inference seed and the step limit. A condition id reused with a different offset produces different
  jobs, which is the point: `runs/n6…/eval_*` semantics stay untouched while N9 cannot collide with
  them.
* **cell identity** — `episodes/<cell>/manifest.json` is compared on every entry. A changed checkpoint,
  processor, config or code identity is refused as `cell identity drift`.
* **batch table** — `batches.json` is written before the first rollout and compared, never recomputed,
  so a resume keeps each unfinished slot in the batch that seeded its shared RNG stream. Ten blocks of
  ten consecutive reset seeds, fixed slot order, no mixed conditions or checkpoints in a batch.

Budget: 2 active hours per cell, 72 active hours for the campaign, one GPU worker, no concurrent
render or training. The estimate is 53.06 h from measured anchors (33.58 s and 6.31 s per attempted
episode); the pessimistic anchors in the config give 60.09 h. Storage is estimated by `--preflight`
from measured per-record bytes of one completed ACT node and one completed Diffusion node, times 7,800,
plus 20 %; nothing in the config asserts a size that was not measured.

## Operations

From the project root, with the read-only environment `scripts/run.ps1` builds:

```
python -B scripts/n9_spatial_eval.py --preflight
python -B scripts/n9_spatial_eval.py --audit-seeds
python -B scripts/n9_spatial_eval.py --audit-support
python -B scripts/n9_spatial_eval.py --audit-geometry
```

The first three are file walks. `--audit-geometry` opens MuJoCo and no policy: it measures the joint
and target-only placements on a fixed reset seed, checks that a joint shift moves target and block by
exactly the requested delta and preserves their relative pose and yaw, that a target-only shift leaves
block, robot and coverage alone, and that `shifted → home → shifted` restores `model.body_pos` as well
as `qpos`. It reports feasibility as an implementation envelope, not as reachability.

Read `suggested_run` in the preflight output: it is `runs/n9_spatial_response_<first twelve digits of
the matrix digest>`, and freezing under that name is what makes a report traceable to one design.

```
python -B scripts/n9_spatial_eval.py --freeze  --run runs/n9_spatial_response_<id>
python -B scripts/n9_spatial_eval.py --status  --run runs/n9_spatial_response_<id>
python -B scripts/n9_spatial_eval.py --start-detached --run runs/n9_spatial_response_<id>
```

`--freeze` refuses while any of these is unmet: the seed window claimed by any config, run manifest or
demonstration bundle; a geometry check that failed; predicted storage that does not fit; an
active-hour estimate above the cap; **the N8 closure receipts not amounting to an accepted closure for
the checkpoints this matrix evaluates**; **the four rehearsal cell receipts not reproducing from their
own identity files**; a development configuration such as `configs/n9_recovery_check_dev.json`, which is
never a protocol. It writes once and will not overwrite a directory that already holds anything.

The gate block it writes reads `VERIFIED AGAINST <receipt>`. It is derived from what the code read, and
the config's own gate text — which is a declaration of what must be true, not evidence that it is — is
never copied into it.

`--start-detached` refuses unless that path already holds `frozen_protocol.json`, then re-checks the
config hash, the matrix digest, the code fingerprint, the N9 runtime source manifest, both acceptance
receipts against the hashes the freeze recorded, all six checkpoints and their processors. A resume
repeats the same checks, so a receipt edited after the freeze stops the run before a cell is started. `--launch` without `--confirm-frozen` is refused, and a rehearsal
without `--authorize-rehearsal` is refused: the presence of a frozen directory never implies permission.

Rehearsal, when separately authorised — one ACT checkpoint and Diffusion seed 4301, `home` plus
`joint_x_p020`, ten resets each, 40 episodes, `.runtime/n9_rehearsal`, never `runs/`:

```
python -B scripts/n9_spatial_eval.py --launch --rehearsal --authorize-rehearsal
```

Acceptance is integrity, finite actions and correct recovery. A low success rate in a rehearsal is a
result, not a fault, and no policy is tuned against it. Rehearsal records stay out of the final
evidence, and the two remaining transformation directions are covered by the reset-only checks.

Reporting:

```
python -B scripts/n9_spatial_report.py --run runs/n9_spatial_response_<id>
python -B scripts/n9_spatial_report.py --run runs/n9_spatial_response_<id> --final
```

The v2 reporter reads the configuration from the run's `frozen_protocol.json`. An optional `--config`
must match that frozen object. Each cell is bound to the frozen checkpoint/processors/code identity,
and its jobs, batches, episode metadata and trace checksums are re-verified before any final result.
Gate counts are compared with the re-derived counts. Missing, corrupt or duplicate evidence refuses
final admission. Archived analysis does not require current workspace code to equal historical code.

Outputs include three CSVs, three figures, `REPORT.json`, methods, limitations, a support-audit view,
verification notes, an index and output hashes. The default directory is
`reports/n9_spatial_response/<run-name>/n9-report-v2_<input-and-analysis-digest>`; an existing destination
is refused. `--out` may choose a new directory inside the project. No result package is overwritten.

Development evidence uses an explicit separate mode and cannot be final:

```
python -B scripts/n9_spatial_report.py --run .runtime/n9_recovery --config configs/n9_recovery_check_dev.json --development
```

The source-backed support audit verifies each checkpoint receipt against its training manifest, the
ordered 24 IDs and common bundle, the source dataset hash and all 24 trajectory hashes. It reads initial
object/target geometry from those trajectories. Validation membership is retained separately; empirical
coordinate bounds are not a full distribution or reachability certificate. Freeze stores the source
hashes and launch/resume checks for drift.

`--final` refuses anything short of all 78 cells accounted for, and says which are missing. Without it
you get a partial report naming the gaps. Paired estimates use the intersection of jointly valid
resets and print both sides' exclusions; the 10 mm and 20 mm summaries are equal-weight means of four
direction-specific estimates, never pooled condition rows; the batch-block bootstrap resamples the ten
frozen reset blocks with 10,000 replicates under the recorded analysis seed 20260921 and reports draws
whose denominator came out empty.

## Pause and recovery

`暂停N9.bat` (or `--pause`) writes the project-wide `STOP` marker. The coordinator checks it at each
cell boundary and the child checks it at each batch boundary **and before it loads a policy**, so a
pause lands after a whole batch, committed episodes are never thrown away, and honouring a pause does
not first spend the minutes it was asked to save. It does not stop mid-batch, and it does not clear
itself: an authorised start removes the marker, and a resume is the same `--start-detached --run <path>`,
never a different path.

A formal matrix answers to the project marker and nothing else. `--control-root <dir>` exists so a
development run — and only one — can be paused by a marker of its own, which is how the pause path is
tested without any test being able to clear a pause an operator really asked for; pass it for a formal
run and the runner refuses.

On resume the coordinator refuses while `state.json` still records a live child, then checks the
accumulated campaign budget, and only then re-verifies the checkpoints — so "something is already
writing this run" and "the cap is spent" are answered in milliseconds rather than after a 30 GB read.
A cell whose records all verify returns its existing `gate.json` without loading a model. A spent
per-cell cap raises before the model is loaded, so a restart cannot spend fresh time simply by starting.
`elapsed.json` accumulates across resumes. Nothing clears a `STOP` marker automatically and there is
exactly one coordinator per run.

`监控N9.bat` is read-only: 78 rows, each with episodes committed against 100, the batch number, the
tick, the gate verdict, elapsed minutes and successes, plus the run path, status, budget against the
72-hour cap, ETA and the header derived from the frozen config. `q` closes the monitor and stops nothing.

### After the run stopped on its own

The 2026-09-22 formal campaign halted at 78/100 inside its second cell when the window that had
started it was closed: supervisor, coordinator and rollout child share that console, so all three went
with it and nothing wrote a terminal record. If `监控N9.bat` shows a phase name while supervisor,
coordinator and worker all read `False`, nothing is running and nothing is computing.

1. Do not press `发车N9.bat` again. Start refuses any run that already has a `state.json`, and it is
   right to: the recorded path is the one bound to the frozen evidence.
2. Read the run before acting: `python -B scripts/n9_monitor.py --snapshot --json`, the cell's
   `progress.json`, and `run/logs/<cell>_<epoch>.log`. Committed episodes and completed gates survive an
   interruption; only the rollouts in flight are lost.
3. Use `恢复N9.bat` (or `python -B scripts/n9_operations.py --resume`). It re-verifies the freeze, folds
   the unaccounted interval into the budget once, disarms the dead identities and continues the halted
   cell at its batch boundary, keeping every committed record and its batch membership.
4. Keep the window that started the resume open for the whole campaign. Under the frozen code the
   process tree is not detached, so closing it stops the run again. Until the launcher is re-frozen on
   the hardened code, start a long campaign from a session you will not close.
5. Time really is spent while you deliberate. The budget meter counts the outage, so an interrupted
   campaign left for days can reach its 72-hour cap with no compute; check the meter before deciding
   to wait.
6. `暂停N9.bat` is not a no-op on a finished development probe: it drops a `STOP` marker there that the
   launch-time acceptance check reads back as a refusal. Under the frozen code, pause only the campaign.

## Acceptance

A closed N9 accounts for all 78 cells and reconciles 7,800 attempted episodes with valid, excluded and
technical-failure counts per condition, and reports:

* `frozen_protocol.json`, `SEED_AUDIT.json`, `GEOMETRY_AUDIT.json`, `TRAINING_SUPPORT_AUDIT.md`, and
  `REHEARSAL_ACCEPTANCE.md` before any result is read;
* per-cell `manifest.json`, `jobs.json`, `batches.json`, `episodes/`, `traces/`, `elapsed.json`,
  `progress.json`, `heartbeat.json`, `gate.json`, with every record re-audited through
  `spatial.workflow.verify_records`;
* `CELL_COMPLETENESS.csv`, `RESPONSE_CURVES.csv`, `PAIRED_CONTRASTS.csv`, `REPORT.json`, figures from
  the real records, `METHODS.md`, `CLAIMS_AND_LIMITATIONS.md`, `FINAL_REPORT.md`, `TEST_EVIDENCE.md`
  and an index that links them.

What the numbers may say: a finite-grid spatial response profile for these six checkpoints on this
reset window, with each denominator and every direction shown. What they may not: a generalization
boundary, an architecture ranking, a deployment claim, or an equivalence where none was detected. If
home and displaced success are both low, that is a floor-limited profile, not a narrow boundary; if no
change is resolved, that is unresolved precision, not equivalence.

## Current state, stated plainly

The [development rehearsal receipt](../reports/n9_rehearsal_20260922/REHEARSAL_ACCEPTANCE.md)
records four PASS cells, 40 episodes and 43 passing N9 tests after coordinator fixes. It also
records earlier seed/support/geometry checks, including the thirteen-condition reset audit. Those
numbers are history and are left exactly as they were written.

What has changed since, and what has not:

* **Enforced now.** `--freeze` and every launch read the acceptance evidence instead of trusting a
  directory name or a config string: the N8 closure is validated as fourteen derived checks against
  `ACCEPTANCE.json` and `INTEGRITY_RECEIPT.json`, and the rehearsal is re-derived from four identity
  receipts through the same job-key code the rollout used. The paths and hashes go into the freeze and
  are re-checked at launch and on resume.
* **Frozen now.** The coordinator and everything it imports — twelve project source files, including
  `scripts/n9_spatial_eval.py` and `scripts/n6c_batched_eval.py`, which no inherited fingerprint had
  ever covered — are hashed into the freeze. Report code is tracked separately, so rewriting a sentence
  about a result does not invalidate the evidence of how it was made.
* **Tested without touching your controls.** 94 N9 tests, no skips. The pause path is exercised against
  an injected control root: a marker arriving between two batches, the committed bytes and the frozen
  batch table surviving a resume, the elapsed accumulator surviving it, and a pause honoured before a
  model loads. The project `STOP` marker is asserted absent around every one of them.
* **Recovery demonstrated on real rollouts.** The bounded 80-episode development check ran on
  2026-09-22 under its own explicit authorisation. The campaign was paused in a genuinely unfinished
  state — two of four cells, 40 of 80 episodes, exit 3, the marker not self-clearing — and continued
  correctly: the twenty episode files, twenty traces and the batch/jobs/manifest tables that existed at
  the pause all re-hashed byte-identical afterwards, the frozen batch table kept its slot order,
  completed cells returned their gates without loading a model, and nothing duplicated or skipped.
  Receipt: [RECOVERY_ACCEPTANCE.md](../reports/n9_recovery_20260922/RECOVERY_ACCEPTANCE.md).
* **One property still unit-tested only, stated plainly.** A *single cell* resumed while half-committed
  inside its own frozen batch has not been observed. The marker is checked at the top of a batch, so it
  must land during a batch's roughly five-minute flight; both real attempts missed that window by
  thirteen seconds and by one, while every boundary behaved exactly as specified. Closing it needs one
  more bounded pass, pausing inside the flight.

The meter question the rehearsal left open is now answered on that real paused run: 1741.982 seconds
accumulated against 1742 seconds of active wall clock, or 0.01 %. The rehearsal's historical heartbeat
still records its own wrong 3102.8 seconds and was not edited; the account is in
[REHEARSAL_ACCUMULATOR_CORRECTION.md](../reports/n9_recovery_20260922/REHEARSAL_ACCUMULATOR_CORRECTION.md),
alongside the numbers it was measured against — 953.9 s of wall clock and 936.1 s summed across cells
for a 3.25× over-read. Correcting a meter and editing what it already wrote down are different acts.

Current standing under the subsequent project assessment: **intra-cell recovery pending; formal freeze
and launch not performed.** The earlier receipt's ready-to-freeze assessment accepted campaign-level
recovery and explicitly left intra-cell recovery unobserved; this is a difference in acceptance scope.
The current delivery retains the 10/20 criterion. See
[PRELAUNCH_READINESS.md](../reports/n9_prelaunch_readiness_20260922/PRELAUNCH_READINESS.md) for the
dated per-item receipt, and [CURRENT_HANDOFF.md](../plans/20260922_n9_prelaunch/CURRENT_HANDOFF.md) for
what P1–P4 changed.

## Battery guard

`守护N9电池.bat` starts `scripts/n9_battery_guard.py` (deliberately not routed through
`operations/n9/entry.ps1`: that file is inside the frozen runtime source manifest, so editing it
would break the campaign's resume identity)
detached. While the laptop runs on battery at or below 40% for two consecutive 30-second polls,
the guard writes the project-root `STOP` - the same control as the monitor's P - so the chain
finishes the current batch, folds the budget and exits. Resume is the ordinary path:
`恢复N9.bat` or R in the monitor re-enters at the last committed batch. After firing, the guard
stays latched until it has seen AC power and a charge of at least 50%, so an operator who
deliberately resumes on battery is not paused again. It never kills a process, never deletes
STOP, and never resumes on its own; AC-powered time and unreadable battery readings never
trigger anything. Guard state lives in `.runtime/n9_battery_guard/` (`heartbeat.json`,
`guard.log`); writing `.runtime/n9_battery_guard/STOP` stops the guard itself without touching
the campaign.

While armed the guard also holds a Windows system-awake power request (`ES_CONTINUOUS |
ES_SYSTEM_REQUIRED`, released when the guard exits; `keep_awake` in the heartbeat shows it).
This laptop is a Modern Standby (S0) machine, where the 'sleep after = never' timeout does not
apply: the display turning off is enough to enter standby (Kernel-Power 506, 'AC/DC Display
Burst') - that froze the campaign for ~6 h overnight on 2026-09-23 and the suspend time landed
inside the 2 h cell meter. With the request held, the screen may still turn off but the system
cannot idle-suspend. Lid close still sleeps regardless, so keep the lid open while a campaign
runs.

One deliberate exception: while the campaign is paused (STOP present) and the machine is on
battery, the guard releases the awake request so the machine may sleep instead of draining the
battery to a forced critical shutdown - on 2026-09-24 the pause at 40% protected the campaign
but the held request then burned the battery until Windows force-slept the machine at 03:01.
The request is re-acquired as soon as the campaign is active again or AC power returns, and the
release/re-acquire events are logged in `guard.log`.

