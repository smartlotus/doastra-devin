# N9 recovery check — prepared protocol, NOT EXECUTED

Status: **prepared, awaiting explicit operator authorization.** Nothing in this document has been run.
No rollout, freeze or formal activity was started to prepare it. Written 2026-09-22.

## Why this check still has to happen

The 40-episode development rehearsal proved the pipeline end to end on real rollouts, and completed-cell
re-entry proved the cheap-restart path. Neither of them exercised a pause, for a reason that is now
recorded rather than glossed over: the rehearsal runs ten resets per cell against a frozen batch size of
ten, so **one Diffusion cell is exactly one batch**. A pause is honoured at a batch boundary, which means
the first moment a pause can land is the moment the cell has already finished. There was no unfinished
state to recover from, so "we resume correctly" was never actually observed.

The isolated unit tests now cover the pause path itself — a marker appearing between two batches, the
committed bytes surviving, the batch table surviving, the elapsed accumulator surviving, and a pause
being honoured before any policy is loaded. Those tests use a synthetic checkpoint and never touch a
GPU. What they cannot establish is that the real coordinator, with real children and a real 3.1 GB
checkpoint load, lands where the unit tests say it lands. That gap is this check.

## Scope, and what it deliberately is not

`configs/n9_recovery_check_dev.json`. It is the frozen design with exactly one block widened:

| | Frozen rehearsal | Recovery check |
|---|---|---|
| Models | `act_d24_3101`, `diffusion_d24_4301` | unchanged |
| Conditions | `home`, `joint_x_p020` | unchanged |
| Resets per cell | 10 (one Diffusion batch) | **20 (two Diffusion batches)** |
| Episodes | 40 | 80 |
| Reset window | 90900–90909 | **90920–90939** |
| Run directory | `.runtime/n9_rehearsal` | **`.runtime/n9_recovery`** |
| Hours cap | 2 | unchanged |

The 78-cell matrix, the 7,800-episode budget, the 100-reset formal window, the 72-hour campaign cap and
the 2-hour cell cap are byte-identical to the design of record: `matrix_digest` is unchanged, which the
test suite asserts rather than trusts. The window is disjoint from both the rehearsal window and the
formal window, so no reset seed is reused and no directory is shared with the evidence that already
exists.

This configuration cannot be frozen — `--freeze` refuses it by name, because a widened development block
is not a protocol. It is not a measurement of anything either: twenty resets per cell cannot separate a
response from noise, and no success rate here is an outcome.

## Procedure

Estimated active time about 27 minutes: four Diffusion batches at the measured 33.58 s per episode, plus
40 ACT episodes at 6.31 s, plus six checkpoint verifications. Bounded by the existing 2-hour cap.

1. Confirm the starting state, and that nothing else is using the GPU. `--status` deliberately answers
   only for a formal `runs/n9_*` path, so a development run is inspected directly: the directory should
   not exist yet, and no campaign lock means no other coordinator holds the project.

   ```
   if exist .runtime\campaign.lock (echo BUSY - a coordinator holds the lock) else (echo IDLE)
   if exist .runtime\n9_recovery (echo PRESENT - investigate before starting) else (echo CLEAN)
   ```

2. Snapshot the rehearsal evidence that must survive untouched, so step 7 can prove it did.

   ```
   certutil -hashfile reports\n9_rehearsal_20260922\receipts\SHA256.txt SHA256
   ```

3. Start the bounded development run in a terminal that stays open — it is foreground here on purpose,
   so the pause in step 4 is a deliberate act rather than a race.

   ```
   python -B scripts/n9_spatial_eval.py --launch --rehearsal --authorize-rehearsal ^
       --config configs/n9_recovery_check_dev.json
   ```

4. Request the pause **while the first Diffusion batch is still in flight**, not after it lands. The
   child checks the marker at the *top* of each batch, so a marker written after batch 2 has started is
   not seen until that batch completes — and by then the cell is finished and the pause falls on a cell
   boundary instead, which leaves no unfinished cell to recover. Getting this wrong is how the first
   execution of this protocol actually happened, so it is written here as the constraint it is: to leave
   a cell at ten of twenty, press pause inside the first ~five-minute batch.

   ```
   python -B scripts/n9_spatial_eval.py --pause
   ```

   This is the project-wide marker, so it is also a pause for any other stage in this project: confirm
   none is running first.

   Expected: the child prints `PAUSED <cell>` and the coordinator returns exit code 3 after the running
   batch, with the cell holding **10 of 20** committed episodes. If the marker was written one boundary
   too late, the cell completes and the pause lands between cells instead — a real paused run, but not
   the half-committed cell this check exists for. Both are worth recording; only the second one is the
   reason the development scope was widened.

5. Record the incomplete state before touching it — this is the half of the evidence that makes the
   resume mean something.

   * `state.json`: `children` empty, `used_seconds` greater than zero, `active_since` null.
   * the paused cell: `episodes/` count, `batches.json` batch numbers and slot keys, `elapsed.json`,
     and the **absence** of `gate.json`.
   * a hash of every file in `episodes/` and `traces/` of that cell.

6. Resume the same run under the same control contract. The start is what clears the marker; nothing
   clears it by itself.

   ```
   python -B scripts/n9_spatial_eval.py --launch --rehearsal --authorize-rehearsal ^
       --config configs/n9_recovery_check_dev.json
   ```

   Expected: the two completed cells return their existing gates without loading a model, the paused
   cell keeps its first batch and runs only the second, and the remaining cells run once.

7. Accept only if all six of these hold, and publish the receipt either way — a failed recovery check is
   a result.

   1. A genuinely paused state was captured in step 5: one cell at 10 of 20, no gate, live child cleared.
   2. Every episode key committed before the pause is present after it, with **identical bytes**, and
      the pre-pause hashes from step 5 are the evidence, not a recollection.
   3. 80 episode files across four cells, 80 distinct keys, 80 distinct (cell, reset-seed) pairs, and
      no episode file that no job asked for.
   4. `batches.json` in the resumed cell still names the same two batches with the same slot order: the
      resumed work ran in the batch that seeded its shared RNG stream, and nothing was re-packed.
   5. No job is missing and none ran twice: the recomputed job table matches the committed set exactly.
   6. The repaired meter reads plausibly: `state.json:used_seconds` is within 10 % of the coordinator's
      wall-clock span, and is **not** a small-integer multiple of it. The historical rehearsal read 3.3×
      its own wall clock, which is the defect this criterion exists to keep fixed.

   Then re-run `spatial.workflow.verify_records` over all four cells and re-hash the rehearsal receipt
   bundle from step 2, and show that it is unchanged.

## Correction receipt, which is separate and not a rewrite

`.runtime/n9_rehearsal/heartbeat.json` still records `used_seconds: 3102.8` for a run of 953.9 seconds
of coordinator wall clock and 936.1 seconds summed across cells. That file is the record of what the
broken meter reported, and it stays exactly as it is. The recovery check publishes
`REHEARSAL_ACCUMULATOR_CORRECTION.md` alongside its own receipt, stating the three numbers, the
mechanism (`reconcile()` folded `now - active_since` without re-basing), the regression test that now
pins it, and the measured value from this check as the repaired-meter evidence. Correcting a meter is
not the same act as editing the number it already wrote down.

## What is required to proceed

One explicit instruction from the operator, in the same terms as the rehearsal was authorised: that this
bounded 80-episode development recovery check may run on the GPU. It is a real run under a real
checkpoint load, so it is not a routine test and is not folded into the prelaunch closure on the
strength of the unit tests. Until then: implementation complete, isolated tests complete, rollout not
authorised, formal matrix not frozen, not launched.
